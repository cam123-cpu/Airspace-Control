"""HTTP API (Starlette). Routes are thin: authenticate -> parse/validate -> call the shared service layer."""
from __future__ import annotations
import ipaddress

import json
import re
import sqlite3
from typing import Callable

import anyio
import anyio.to_thread

from pydantic import ValidationError
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import JSONResponse, Response
from starlette.routing import Route

import hmac

from . import admin, alerts, approvals, audit, challenge, crypto, evidence, ingest, net, sessions
from .auth import AuthError, Principal, principal_from_access_token
from .config import Settings, load_settings
from .db import DB, migrate
from .errors import AppError, ForbiddenErr, Invalid, TooMany, Unauthorized, Unavailable
from .outputs import trim
from .security_headers import jlog
from .ratelimit import check
from .rbac import Forbidden, require
from .security_headers import HardeningMiddleware, json_depth_ok

_ID = re.compile(r"^[A-Za-z0-9_-]{6,64}$")


RT_COOKIE = "__Host-airspace_rt"        # refresh token: HttpOnly, never readable by page script
CSRF_COOKIE = "__Host-airspace_csrf"    # double-submit token: readable by the console, echoed in X-CSRF-Token


def create_app(settings: Settings | None = None) -> Starlette:
    s = settings or load_settings()
    migrate(s.db_path)
    crypto.install(s.keyring())

    def client_ip(req: Request) -> str:
        peer = req.client.host if req.client else "unknown"
        return net.client_ip(s, peer, {k.lower(): v for k, v in req.headers.items()})

    def out(name: str, data, status: int = 200, headers: dict | None = None) -> JSONResponse:
        body, dropped = trim(name, data, s.strict_outputs)
        if dropped:
            jlog(level="warn", event="response_fields_dropped", route=name, fields=dropped[:10])
        return JSONResponse(body, status_code=status, headers=headers)

    def body_json(req: Request) -> dict:
        if req.headers.get("content-type", "").split(";")[0].strip() != "application/json":
            raise Invalid("content-type must be application/json")
        raw = req.state.raw_body                 # read on the event loop by the route wrapper
        try:
            data = json.loads(raw, parse_constant=_reject_constant, object_pairs_hook=_no_duplicate_keys)
        except (ValueError, RecursionError):
            raise Invalid("malformed JSON")
        if not isinstance(data, dict) or not json_depth_ok(data, s.max_json_depth):
            raise Invalid("JSON must be an object of limited depth")
        return data

    def path_id(req: Request, name: str) -> str:
        v = req.path_params[name]
        if not _ID.match(v):
            raise Invalid("bad id")
        return v

    # Audit M4: handlers are plain functions. The wrapper reads the body on the event loop, then runs everything
    # that blocks (SQLite, scrypt, the hosted-CAPTCHA call, audit verification) in a worker thread, so one slow
    # request no longer stalls every tenant. The thread owns its DB connection from open to close.
    def _guarded(run: Callable[[DB], Response]) -> Response:
        db = DB(s.db_path)
        try:
            return run(db)
        except Forbidden:
            return _err(ForbiddenErr())
        except ValidationError:
            return _err(Invalid("input failed validation"))
        except AppError as e:
            return _err(e)
        except sqlite3.OperationalError as e:
            if _db_busy(e):                      # lock wait exceeded busy_timeout: tell the client to come back
                return _err(Unavailable("database busy, retry shortly"))
            raise
        finally:
            db.close()

    async def _in_thread(req: Request, run: Callable[[DB], Response], limiter=None) -> Response:
        req.state.raw_body = await req.body()
        return await anyio.to_thread.run_sync(_guarded, run, abandon_on_cancel=True, limiter=limiter)

    def authed(handler: Callable[[Request, DB, Principal], Response]):
        def run(req: Request, db: DB) -> Response:
            auth = req.headers.get("authorization", "")
            if not auth.startswith("Bearer ") or len(auth) > 4096:
                raise Unauthorized()
            try:
                p = principal_from_access_token(s, db, auth[7:].strip())
            except AuthError:
                raise Unauthorized()
            if not check("api_user", p.id):
                raise TooMany()
            return handler(req, db, p)

        async def wrapper(req: Request) -> Response:
            return await _in_thread(req, lambda db: run(req, db))
        return wrapper

    def public(handler: Callable[[Request, DB], Response]):
        async def wrapper(req: Request) -> Response:
            return await _in_thread(req, lambda db: handler(req, db))
        return wrapper

    # ---------- auth ----------
    def set_session_cookies(resp: JSONResponse, rt: str | None) -> JSONResponse:
        if rt is None:
            for name in (RT_COOKIE, CSRF_COOKIE):
                resp.set_cookie(name, "", max_age=0, path="/", secure=True, httponly=(name == RT_COOKIE), samesite="strict")
            return resp
        resp.set_cookie(RT_COOKIE, rt, max_age=s.refresh_ttl_s, path="/", secure=True, httponly=True, samesite="strict")
        resp.set_cookie(CSRF_COOKIE, sessions.csrf_token_for(s, rt), max_age=s.refresh_ttl_s, path="/", secure=True,
                        httponly=False, samesite="strict")
        return resp

    def require_allowed_origin(req: Request) -> None:
        """Cookie sessions only: the Origin header must be present and in the allowlist (blocks cross-site use)."""
        origin = req.headers.get("origin", "")
        if not origin or origin not in s.cors_origins:
            raise ForbiddenErr("origin not allowed")

    def cookie_refresh_token(req: Request) -> str:
        """Read the refresh cookie and enforce CSRF: allowed Origin + X-CSRF-Token equal to the CSRF cookie and to
        the value bound to this refresh token."""
        require_allowed_origin(req)
        rt = req.cookies.get(RT_COOKIE, "")
        sent = req.headers.get("x-csrf-token", "")
        cookie = req.cookies.get(CSRF_COOKIE, "")
        if not rt or not sent or not cookie:
            raise Unauthorized()
        expected = sessions.csrf_token_for(s, rt)
        if not (hmac.compare_digest(sent, cookie) and hmac.compare_digest(sent, expected)):
            raise ForbiddenErr("csrf check failed")
        return rt

    def cookie_mode(req: Request) -> bool:
        return req.headers.get("x-session-mode", "").lower() == "cookie"

    @public
    def auth_challenge(req, db):
        if not check("challenge_ip", client_ip(req)):
            raise TooMany()
        return out("challenge", challenge.issue_pow(s, client_ip(req)))

    @public
    def login(req, db):
        body = body_json(req)
        if cookie_mode(req):
            require_allowed_origin(req)            # login CSRF: a foreign site can't plant a session
        res = sessions.login(s, db, body, client_ip(req))
        if cookie_mode(req):
            rt = res.pop("refresh_token")
            res["csrf_token"] = sessions.csrf_token_for(s, rt)
            return set_session_cookies(out("login", res), rt)
        return out("login", res)

    @public
    def enroll(req, db):
        return out("enroll", sessions.enroll_totp(s, db, body_json(req), client_ip(req)))

    @public
    def refresh(req, db):
        body = body_json(req)
        if cookie_mode(req):
            if body:
                raise Invalid("cookie sessions send an empty JSON body")
            res = sessions.refresh(s, db, {"refresh_token": cookie_refresh_token(req)}, client_ip(req))
            rt = res.pop("refresh_token")
            res["csrf_token"] = sessions.csrf_token_for(s, rt)
            return set_session_cookies(out("refresh", res), rt)
        return out("refresh", sessions.refresh(s, db, body, client_ip(req)))

    @public
    def logout(req, db):
        body = body_json(req)
        if cookie_mode(req):
            if body:
                raise Invalid("cookie sessions send an empty JSON body")
            res = sessions.logout(db, {"refresh_token": cookie_refresh_token(req)})
            return set_session_cookies(out("logout", res), None)
        return out("logout", sessions.logout(db, body))

    @authed
    def me(req, db, p):
        return out("me", {"id": p.id, "tenant_id": p.tenant_id, "role": p.role})

    # ---------- read ----------
    @authed
    def sites(req, db, p):
        return out("sites", {"items": alerts.list_sites(db, p)})

    @authed
    def sensors(req, db, p):
        return out("sensors", {"items": alerts.site_sensors(db, p, path_id(req, "site_id"))})

    @authed
    def alert_list(req, db, p):
        qp = req.query_params
        return out("alert_list", alerts.list_alerts(db, p, qp.get("status"), qp.get("site_id") if qp.get("site_id") and _ID.match(qp.get("site_id")) else None,
                                                    qp.get("limit", 50), qp.get("cursor")))

    @authed
    def alert_get(req, db, p):
        qp = req.query_params
        return out("alert_get", alerts.get_alert(db, p, path_id(req, "alert_id"), qp.get("evidence_limit", alerts.MAX_PAGE),
                                                 qp.get("evidence_cursor")))

    @authed
    def tracks(req, db, p):
        qp = req.query_params
        site = qp.get("site_id", "")
        if not _ID.match(site):
            raise Invalid("site_id required")
        return out("tracks", {"items": alerts.list_tracks(db, p, site, qp.get("since", 0), qp.get("limit", 100))})

    # ---------- alert actions ----------
    @authed
    def alert_ack(req, db, p):
        return out("alert_ack", alerts.acknowledge(db, p, path_id(req, "alert_id")))

    @authed
    def alert_resolve(req, db, p):
        from .schemas import ResolveIn
        b = ResolveIn.model_validate(body_json(req))
        return out("alert_resolve", alerts.resolve(db, p, path_id(req, "alert_id"), b.note))

    @authed
    def alert_hold(req, db, p):
        b = body_json(req)
        if set(b) != {"hold"} or not isinstance(b["hold"], bool):
            raise Invalid("expected {\"hold\": true|false}")
        return out("alert_hold", alerts.set_legal_hold(db, p, path_id(req, "alert_id"), b["hold"]))

    @authed
    def alert_mcp_confirm(req, db, p):
        return out("mcp_confirmation", alerts.new_mcp_confirmation(db, p, path_id(req, "alert_id")))

    # ---------- evidence ----------
    @authed
    def ev_meta(req, db, p):
        return out("evidence_meta", evidence.metadata(s, db, p, path_id(req, "evidence_id")))

    @authed
    def ev_download(req, db, p):
        data, ctype, fname = evidence.download(s, db, p, path_id(req, "evidence_id"), req.headers.get("x-export-grant", ""))
        return Response(data, media_type=ctype, headers={"content-disposition": f'attachment; filename="{fname}"',
                                                          "x-content-type-options": "nosniff"})

    # ---------- two-person approvals ----------
    @authed
    def appr_create(req, db, p):
        return out("approval_create", approvals.request(s, db, p, body_json(req)), 201)

    @authed
    def appr_list(req, db, p):
        qp = req.query_params
        return out("approval_list", approvals.list_pending(db, p, qp.get("limit", approvals.MAX_PAGE), qp.get("cursor")))

    @authed
    def appr_approve(req, db, p):
        return out("approval_decide", approvals.decide(s, db, p, path_id(req, "approval_id"), True))

    @authed
    def appr_reject(req, db, p):
        return out("approval_decide", approvals.decide(s, db, p, path_id(req, "approval_id"), False))

    @authed
    def appr_grant(req, db, p):
        return out("export_grant", approvals.fetch_export_grant(db, p, path_id(req, "approval_id")))

    # ---------- admin ----------
    @authed
    def users_create(req, db, p):
        res = admin.create_user(s, db, p, body_json(req))
        return out("user_create", res, 202 if res["status"] == "pending_approval" else 201)

    @authed
    def users_disable(req, db, p):
        return out("user_disable", admin.disable_user(db, p, path_id(req, "user_id")))

    @authed
    def devices_revoke(req, db, p):
        return out("device_revoke", admin.revoke_device(db, p, path_id(req, "device_id")))

    @authed
    def devices_create(req, db, p):
        return out("device_create", admin.register_device(db, p, body_json(req)), 201)

    @authed
    def tokens_create(req, db, p):
        return out("token_create", admin.create_api_token(db, p, body_json(req)), 201)

    @authed
    def tokens_revoke(req, db, p):
        return out("token_revoke", admin.revoke_api_token(db, p, path_id(req, "token_id")))

    # ---------- audit ----------
    @authed
    def audit_list(req, db, p):
        require(p, "audit.read")
        tid = _audit_tenant(req, p)
        try:
            after = int(req.query_params.get("after", 0))
        except ValueError:
            raise Invalid("bad after")
        rows = db.q("SELECT seq, ts, actor, action, target, detail, hash FROM audit_log WHERE tenant_id = ? AND seq > ? ORDER BY seq LIMIT 200", (tid, after))
        return out("audit_list", {"items": rows})

    @authed
    def audit_verify(req, db, p):
        require(p, "audit.verify")
        full = req.query_params.get("full", "") in ("1", "true")
        return out("audit_verify", audit.verify(db, _audit_tenant(req, p), full=full))

    def _audit_tenant(req: Request, p: Principal) -> str:
        if p.role == "platform_auditor":   # cross-tenant by design, read-only
            tid = req.query_params.get("tenant_id", "")
            if not re.match(r"^(tn_[0-9a-f]{16}|_platform)$", tid):
                raise Invalid("tenant_id required")
            return tid
        return p.tenant_id or ""

    # ---------- device ingest (signed) ----------
    def ingest_handler(req: Request, db: DB) -> Response:
        raw = req.state.raw_body
        hdrs = {k.lower(): v for k, v in req.headers.items()}
        dev, site = ingest.verify_device(s, db, req.method, req.url.path + ("?" + req.url.query if req.url.query else ""), hdrs, raw)
        if req.url.path == "/ingest/v1/telemetry":
            try:
                data = json.loads(raw, parse_constant=_reject_constant, object_pairs_hook=_no_duplicate_keys)
            except (ValueError, RecursionError):
                raise Invalid("malformed JSON")
            if not isinstance(data, dict) or not json_depth_ok(data, s.max_json_depth):
                raise Invalid("bad JSON")
            return out("ingest_telemetry", ingest.ingest_telemetry(db, dev, site, data, req.headers.get("idempotency-key")), 202)
        alert_id = req.query_params.get("alert_id", "")
        if not _ID.match(alert_id):
            raise Invalid("alert_id required")
        return out("ingest_evidence", evidence.store(s, db, dev, site, alert_id, raw), 201)

    ingest_slots: dict = {}

    async def ingest_route(req: Request) -> Response:
        # device ingest gets its own, smaller share of worker threads: a flood of telemetry can't take the
        # threads that operators' API requests need
        if "limiter" not in ingest_slots:
            ingest_slots["limiter"] = anyio.CapacityLimiter(s.ingest_threads)
        return await _in_thread(req, lambda db: ingest_handler(req, db), ingest_slots["limiter"])

    async def healthz(req: Request) -> Response:
        return out("healthz", {"ok": True})

    routes = [
        Route("/healthz", healthz, methods=["GET"]),
        Route("/api/v1/auth/challenge", auth_challenge, methods=["POST"]),
        Route("/api/v1/auth/login", login, methods=["POST"]),
        Route("/api/v1/auth/enroll", enroll, methods=["POST"]),
        Route("/api/v1/auth/refresh", refresh, methods=["POST"]),
        Route("/api/v1/auth/logout", logout, methods=["POST"]),
        Route("/api/v1/me", me, methods=["GET"]),
        Route("/api/v1/sites", sites, methods=["GET"]),
        Route("/api/v1/sites/{site_id}/sensors", sensors, methods=["GET"]),
        Route("/api/v1/alerts", alert_list, methods=["GET"]),
        Route("/api/v1/alerts/{alert_id}", alert_get, methods=["GET"]),
        Route("/api/v1/alerts/{alert_id}/ack", alert_ack, methods=["POST"]),
        Route("/api/v1/alerts/{alert_id}/resolve", alert_resolve, methods=["POST"]),
        Route("/api/v1/alerts/{alert_id}/legal-hold", alert_hold, methods=["POST"]),
        Route("/api/v1/alerts/{alert_id}/mcp-confirmation", alert_mcp_confirm, methods=["POST"]),
        Route("/api/v1/tracks", tracks, methods=["GET"]),
        Route("/api/v1/evidence/{evidence_id}", ev_meta, methods=["GET"]),
        Route("/api/v1/evidence/{evidence_id}/download", ev_download, methods=["GET"]),
        Route("/api/v1/approvals", appr_create, methods=["POST"]),
        Route("/api/v1/approvals", appr_list, methods=["GET"]),
        Route("/api/v1/approvals/{approval_id}/approve", appr_approve, methods=["POST"]),
        Route("/api/v1/approvals/{approval_id}/reject", appr_reject, methods=["POST"]),
        Route("/api/v1/approvals/{approval_id}/grant", appr_grant, methods=["POST"]),
        Route("/api/v1/users", users_create, methods=["POST"]),
        Route("/api/v1/users/{user_id}/disable", users_disable, methods=["POST"]),
        Route("/api/v1/devices", devices_create, methods=["POST"]),
        Route("/api/v1/devices/{device_id}/revoke", devices_revoke, methods=["POST"]),
        Route("/api/v1/api-tokens", tokens_create, methods=["POST"]),
        Route("/api/v1/api-tokens/{token_id}/revoke", tokens_revoke, methods=["POST"]),
        Route("/api/v1/audit", audit_list, methods=["GET"]),
        Route("/api/v1/audit/verify", audit_verify, methods=["GET"]),
        Route("/ingest/v1/telemetry", ingest_route, methods=["POST"]),
        Route("/ingest/v1/evidence", ingest_route, methods=["POST"]),
    ]

    app = Starlette(routes=routes, exception_handlers={404: _route_404, 405: _route_405})
    app.add_middleware(HardeningMiddleware, settings=s)
    app.state.settings = s
    return app


async def _route_404(req, exc):
    return JSONResponse({"error": "not_found"}, status_code=404)


async def _route_405(req, exc):
    return JSONResponse({"error": "method_not_allowed"}, status_code=405)


def _reject_constant(c: str):
    raise ValueError("NaN/Infinity not allowed")


def _no_duplicate_keys(pairs: list[tuple[str, object]]) -> dict:
    """A repeated key means two parsers can read two different requests (a proxy that keeps the first value,
    this app that would keep the last). Refuse rather than pick one."""
    d: dict = {}
    for k, v in pairs:
        if k in d:
            raise ValueError("duplicate key")
        d[k] = v
    return d


def _db_busy(e: sqlite3.OperationalError) -> bool:
    msg = str(e).lower()
    return "locked" in msg or "busy" in msg


def _err(e: AppError) -> JSONResponse:
    body = {"error": e.code, "message": e.message if e.status < 500 else e.code}
    if "challenge" in e.extra:
        body["challenge"] = e.extra["challenge"]
    retry = e.extra.get("retry_after", e.retry_after)
    headers = {"retry-after": str(int(retry))} if retry else None
    return JSONResponse(trim("error", body)[0], status_code=e.status, headers=headers)
