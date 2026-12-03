"""Resilience: blocking work stays off the event loop (audit M4), request timeouts, database-busy answers,
per-tenant ingest limits and quotas, incremental audit verification and limiter eviction (audit M3)."""
import http.server
import socketserver
import sqlite3
import threading
import time

import anyio
import pytest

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


# ---------- M3: incremental audit verification ----------
def test_audit_verify_is_incremental_and_still_detects_tampering(env, new_alert):
    from airspace import audit
    h = env.h(env.B, "tenant_admin")
    first = env.get("/api/v1/audit/verify", headers=h).json()
    assert first["ok"] and first["complete"]
    new_alert(env.B)
    db = env.db()
    cp = db.one("SELECT seq, records FROM audit_checkpoints WHERE tenant_id = ?", (env.B.id,))
    assert cp and cp["records"] == first["records"]
    db.close()
    second = env.get("/api/v1/audit/verify", headers=h).json()
    assert second["ok"] and second["records"] > first["records"]
    # bounded work per call: resumes where it stopped
    db = env.db()
    part = audit.verify(db, env.B.id, full=True, max_rows=2)
    assert part["ok"] and part["records"] == 2 and part["complete"] is False
    rest = audit.verify(db, env.B.id)
    assert rest["ok"] and rest["records"] == second["records"] and rest["complete"]
    # tampering with the checkpoint record, or after it, is caught by the incremental check
    db.conn.execute("DROP TRIGGER audit_no_update")
    try:
        last = db.one("SELECT seq, actor FROM audit_log WHERE tenant_id = ? ORDER BY seq DESC LIMIT 1", (env.B.id,))
        db.x("UPDATE audit_log SET actor = 'forged' WHERE seq = ?", (last["seq"],))
        assert audit.verify(db, env.B.id)["ok"] is False
        assert env.get("/api/v1/audit/verify", headers=h, params={"full": "1"}).json()["ok"] is False
        db.x("UPDATE audit_log SET actor = ? WHERE seq = ?", (last["actor"], last["seq"]))
        assert audit.verify(db, env.B.id, full=True)["ok"] is True
    finally:
        db.conn.execute("CREATE TRIGGER audit_no_update BEFORE UPDATE ON audit_log BEGIN SELECT RAISE(ABORT, 'audit log is append-only'); END")
        db.close()


# ---------- M3: per-tenant buckets and quotas ----------
import contextlib  # noqa: E402
import json  # noqa: E402
import os  # noqa: E402

from cryptography.hazmat.primitives import serialization  # noqa: E402
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey  # noqa: E402

from airspace import quotas  # noqa: E402
from conftest import JPEG, b64u, telemetry  # noqa: E402


@contextlib.contextmanager
def _quota(env, t, **vals):
    db = env.db()
    quotas.set_quota(db, t.id, vals)
    db.close()
    try:
        yield
    finally:
        db = env.db()
        quotas.set_quota(db, t.id, {k: None for k in vals})
        db.close()


def _device(env, t):
    key = Ed25519PrivateKey.generate()
    pub = key.public_key().public_bytes(serialization.Encoding.Raw, serialization.PublicFormat.Raw)
    r = env.post("/api/v1/devices", headers=env.h(t, "tenant_admin"), json={"site_id": t.site, "public_key": b64u(pub)})
    return r, key


def _revoke(env, t, did):
    env.post(f"/api/v1/devices/{did}/revoke", headers=env.h(t, "tenant_admin"))


def test_tenant_ingest_bucket_is_shared_by_all_its_devices(env):
    """The audit's noisy-tenant probe: more devices must not mean more ingest capacity, and the other tenant is unaffected."""
    r, key = _device(env, env.A)
    did = r.json()["id"]
    try:
        with _quota(env, env.A, ingest_per_s=0.01, ingest_burst=3):
            codes = [env.signed(env.A, "/ingest/v1/telemetry", telemetry(alerts=0), **kw)[0].status_code
                     for kw in ({}, {"key": key, "device_id": did}, {}, {"key": key, "device_id": did})]
            assert codes == [202, 202, 202, 429]
            r, _ = env.signed(env.A, "/ingest/v1/telemetry", telemetry(alerts=0), key=key, device_id=did)
            assert r.status_code == 429 and r.headers["retry-after"] == "1"
            assert env.signed(env.B, "/ingest/v1/telemetry", telemetry(alerts=0))[0].status_code == 202
    finally:
        _revoke(env, env.A, did)


def test_tracks_per_minute_quota(env):
    with _quota(env, env.A, tracks_per_min=600):              # 10/s, burst one batch of 500
        assert env.signed(env.A, "/ingest/v1/telemetry", telemetry(alerts=0, tracks=400))[0].status_code == 202
        r, _ = env.signed(env.A, "/ingest/v1/telemetry", telemetry(alerts=0, tracks=400))
        assert r.status_code == 429 and "track quota" in r.json()["message"]
        assert env.signed(env.A, "/ingest/v1/telemetry", telemetry(alerts=1, tracks=0))[0].status_code == 202   # alerts still flow
        assert env.signed(env.B, "/ingest/v1/telemetry", telemetry(alerts=0, tracks=400))[0].status_code == 202


def test_devices_per_site_cap(env):
    db = env.db()
    active = db.one("SELECT COUNT(*) n FROM devices WHERE tenant_id = ? AND site_id = ? AND active = 1", (env.B.id, env.B.site))["n"]
    db.close()
    with _quota(env, env.B, max_devices_per_site=active + 1):
        r, _ = _device(env, env.B)
        assert r.status_code == 201
        r2, _ = _device(env, env.B)
        assert r2.status_code == 409 and "device limit" in r2.json()["message"]
        _revoke(env, env.B, r.json()["id"])                   # revoked devices free their slot
        r3, _ = _device(env, env.B)
        assert r3.status_code == 201
        _revoke(env, env.B, r3.json()["id"])


def test_evidence_bytes_per_day_quota(env, new_alert):
    aid = new_alert()
    db = env.db()
    used = db.one("SELECT COALESCE(SUM(size), 0) n FROM evidence WHERE tenant_id = ? AND created_at > ?", (env.A.id, int(time.time()) - 86400))["n"]
    db.close()

    def files():
        return sum(len(f) for _, _, f in os.walk(env.s.evidence_dir))
    with _quota(env, env.A, evidence_bytes_per_day=used + len(JPEG) + 10):
        assert env.signed(env.A, f"/ingest/v1/evidence?alert_id={aid}", JPEG)[0].status_code == 201
        before = files()
        r, _ = env.signed(env.A, f"/ingest/v1/evidence?alert_id={aid}", JPEG)
        assert r.status_code == 429 and r.headers["retry-after"] == "3600"
        assert files() == before                              # nothing written for a refused upload
        assert env.signed(env.B, f"/ingest/v1/evidence?alert_id={new_alert(env.B)}", JPEG)[0].status_code == 201


def test_quota_cli_rejects_unknown_keys(env):
    db = env.db()
    try:
        with pytest.raises(ValueError):
            quotas.set_quota(db, env.A.id, {"unlimited": 1})
        with pytest.raises(ValueError):
            quotas.set_quota(db, "tn_nope", {"tracks_per_min": 5})
    finally:
        db.close()


def test_auth_challenge_is_rate_limited(env):
    codes = [env.post("/api/v1/auth/challenge").status_code for _ in range(30)]
    assert codes[0] == 200 and 429 in codes


def test_alert_evidence_list_is_paginated(env, new_alert):
    aid = new_alert()
    for _ in range(3):
        assert env.signed(env.A, f"/ingest/v1/evidence?alert_id={aid}", JPEG)[0].status_code == 201
    h = env.h(env.A, "operator")
    seen, cursor = [], None
    for _ in range(5):
        r = env.get(f"/api/v1/alerts/{aid}", headers=h, params={"evidence_limit": 2, **({"evidence_cursor": cursor} if cursor else {})})
        assert r.status_code == 200 and len(r.json()["evidence"]) <= 2
        seen += [e["id"] for e in r.json()["evidence"]]
        cursor = r.json()["evidence_next_cursor"]
        if not cursor:
            break
    assert len(seen) == len(set(seen)) == 3
    assert env.get(f"/api/v1/alerts/{aid}", headers=h, params={"evidence_cursor": "x" * 10}).status_code == 422


# ---------- M3: limiter eviction no longer resets a limited key ----------
def test_limiter_eviction_keeps_actively_limited_keys():
    from airspace.ratelimit import RateLimiter
    lim = RateLimiter(max_keys=100)
    t = 1000.0
    while lim.allow("victim", 0.01, 3, now=t):                # exhaust the victim's bucket
        pass
    for i in range(1000):                                       # flood with fresh keys
        lim.allow(f"flood{i}", 0.01, 3, now=t)
    assert lim.allow("victim", 0.01, 3, now=t) is False
    assert len(lim._b) <= 100


def test_failure_tracker_eviction_keeps_active_targets():
    from airspace.challenge import FailureTracker
    ft = FailureTracker(max_keys=100)
    t = 10_000.0
    for _ in range(5):
        ft.record("acct:victim", now=t)
    for i in range(1000):
        ft.record(f"ip:{i}", now=t - 600 + i * 0.5)             # older than the victim's latest failure
    assert ft.count("acct:victim", now=t) == 5
    assert len(ft._f) <= 100
