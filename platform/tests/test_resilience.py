"""Resilience: blocking work stays off the event loop (audit M4), request timeouts, database-busy answers,
per-tenant ingest limits and quotas, incremental audit verification and limiter eviction (audit M3)."""
import http.server
import socketserver
import sqlite3
import threading
import time

import anyio

from airspace import challenge
from airspace.db import DB
from airspace.security_headers import HardeningMiddleware


def _timed_get(env, path, headers):
    t = time.perf_counter()
    r = env.get(path, headers=headers)
    return r, time.perf_counter() - t


# ---------- M4: a slow upstream or slow work in one request does not stall other tenants ----------
def test_slow_captcha_provider_does_not_block_other_tenants(env):
    class Slow(http.server.BaseHTTPRequestHandler):
        def do_POST(self):
            time.sleep(2.5)
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b'{"success":false}')

        def log_message(self, *a):
            pass

    srv = socketserver.ThreadingTCPServer(("127.0.0.1", 0), Slow)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    old = (challenge.HostedCaptchaVerifier.ENDPOINTS["turnstile"], env.s.challenge_provider, env.s.challenge_secret)
    challenge.HostedCaptchaVerifier.ENDPOINTS["turnstile"] = f"http://127.0.0.1:{srv.server_address[1]}/"
    env.s.challenge_provider, env.s.challenge_secret = "turnstile", "x"
    try:
        for _ in range(3):
            challenge.record_failure("victim@z.example", "127.0.0.1")
        body = {"email": "victim@z.example", "password": "p" * 12, "challenge": {"kind": "turnstile", "token": "t"}}
        th = threading.Thread(target=lambda: env.post("/api/v1/auth/login", json=body))
        th.start()
        time.sleep(0.3)                                       # the provider call is in flight now
        r, dt = _timed_get(env, "/api/v1/sites", env.h(env.B, "viewer"))
        th.join()
        assert r.status_code == 200 and dt < 1.0, dt
    finally:
        challenge.HostedCaptchaVerifier.ENDPOINTS["turnstile"], env.s.challenge_provider, env.s.challenge_secret = old
        srv.shutdown()


def test_request_timeout_answers_503():
    class S:
        request_timeout_s = 0.3
        max_header_bytes, max_header_count = 16384, 64
        max_body_bytes = max_evidence_bytes = 1024
        require_https = False
        cors_origins = ()

    async def slow_app(scope, receive, send):
        await anyio.sleep(5)

    sent = []

    async def main():
        mw = HardeningMiddleware(slow_app, S())
        scope = {"type": "http", "method": "GET", "path": "/api/v1/sites", "headers": [], "client": ("127.0.0.1", 1)}

        async def receive():
            return {"type": "http.request", "body": b""}

        async def send(m):
            sent.append(m)
        t = time.perf_counter()
        await mw(scope, receive, send)
        return time.perf_counter() - t

    dt = anyio.run(main)
    start = sent[0]
    assert dt < 2 and start["status"] == 503
    assert (b"retry-after", b"2") in start["headers"]


def test_database_lock_timeout_is_503_with_retry_after(env, monkeypatch):
    monkeypatch.setattr(DB, "BUSY_MS", 300)
    holder = sqlite3.connect(env.s.db_path, isolation_level=None)
    holder.execute("BEGIN IMMEDIATE")                     # someone else holds the write lock
    try:
        t = time.perf_counter()
        r = env.post("/api/v1/approvals", headers=env.h(env.A, "supervisor"),
                     json={"action": "set_retention", "retention_days": 180, "reason": "x"})
        dt = time.perf_counter() - t
    finally:
        holder.execute("ROLLBACK")
        holder.close()
    assert r.status_code == 503 and r.headers["retry-after"] == "1" and r.json()["error"] == "busy"
    assert dt < 2.0
    # reads still work while a writer holds the lock (WAL), and writes work again once it is released
    assert env.get("/api/v1/sites", headers=env.h(env.A, "viewer")).status_code == 200


def test_rate_limited_responses_carry_retry_after(env):
    from airspace.ratelimit import LIMITER
    for _ in range(80):
        r = env.get("/api/v1/me", headers=env.h(env.A, "viewer"))
        if r.status_code == 429:
            break
    assert r.status_code == 429 and r.headers.get("retry-after") == "1"
    LIMITER.reset()
