"""Two-person rule. Sensitive actions are requested by one supervisor and executed only when a DIFFERENT
supervisor/tenant_admin of the same tenant approves before the request expires.

"Different" means independent, not just a second account (audit H1): an approver the requester provisioned, or
one created after the request was made, could be a sock puppet of the requester and is refused."""
from __future__ import annotations

import json
import time
import uuid

from . import audit, crypto
from .auth import ENROLL_TTL_S, Principal, new_enrollment_code, sha256_hex
from .config import Settings
from .db import DB
from .errors import Conflict, ForbiddenErr, Invalid, NotFound
from .evidence import create_export_grant
from .rbac import require
from .schemas import ApprovalIn

_REQUIRED = {
    "disable_sensor": ("sensor_id",), "enable_sensor": ("sensor_id",),
    "set_alert_threshold": ("site_id", "threshold"), "set_retention": ("retention_days",),
    "export_evidence": ("evidence_id",),
}
MAX_PAGE = 100


def request(s: Settings, db: DB, p: Principal, body: dict, now: int | None = None) -> dict:
    require(p, "approvals.request")
    now = int(now or time.time())
    a = ApprovalIn.model_validate(body)
    params = {k: getattr(a, k) for k in _REQUIRED[a.action]}
    if any(v is None for v in params.values()):
        raise Invalid(f"{a.action} needs {', '.join(_REQUIRED[a.action])}")
    # the target must exist in the requester's tenant
    if "sensor_id" in params and not db.one("SELECT id FROM sensors WHERE tenant_id = ? AND id = ?", (p.tenant_id, params["sensor_id"])):
        raise NotFound()
    if "site_id" in params and not db.one("SELECT id FROM sites WHERE tenant_id = ? AND id = ?", (p.tenant_id, params["site_id"])):
        raise NotFound()
    if "evidence_id" in params and not db.one("SELECT id FROM evidence WHERE tenant_id = ? AND id = ?", (p.tenant_id, params["evidence_id"])):
        raise NotFound()
    params["reason"] = a.reason
    with db.tx():
        aid = open_request(s, db, p, a.action, params, now)
    return {"id": aid, "status": "pending", "expires_at": now + s.approval_ttl_s}


def open_request(s: Settings, db: DB, p: Principal, action: str, params: dict, now: int) -> str:
    """Insert a pending request. Call inside the caller's transaction."""
    aid = uuid.uuid4().hex
    db.x("INSERT INTO approvals (id, tenant_id, action, params, requested_by, requested_at, expires_at) VALUES (?, ?, ?, ?, ?, ?, ?)",
         (aid, p.tenant_id, action, json.dumps(params), p.id, now, now + s.approval_ttl_s))
    audit.append(db, p.tenant_id, p.actor, "approval.requested", aid, {"action": action}, now)
    return aid


def list_pending(db: DB, p: Principal, limit: object = MAX_PAGE, cursor: object = None) -> dict:
    require(p, "approvals.read")
    lim = _limit(limit)
    before_ts, before_id = _cursor(cursor)
    rows = db.q("SELECT id, action, params, requested_by, requested_at, expires_at, status FROM approvals "
                "WHERE tenant_id = ? AND status = 'pending' AND (requested_at < ? OR (requested_at = ? AND id < ?)) "
                "ORDER BY requested_at DESC, id DESC LIMIT ?",
                (p.tenant_id, before_ts, before_ts, before_id, lim))
    nxt = f"{rows[-1]['requested_at']}.{rows[-1]['id']}" if len(rows) == lim else None
    return {"items": rows, "next_cursor": nxt}


def _limit(n: object) -> int:
    s = str(n)
    if not (s.isascii() and s.isdigit() and len(s) <= 6):
        raise Invalid("limit must be an integer")
    return max(1, min(MAX_PAGE, int(s)))


def _cursor(c: object) -> tuple[int, str]:
    """Keyset cursor "<requested_at>.<id>" (the last row of the previous page)."""
    if c in (None, ""):
        return 2 ** 62, ""
    ts, _, rid = str(c).partition(".")
    if not (ts.isascii() and ts.isdigit() and len(ts) <= 18 and 6 <= len(rid) <= 64 and rid.isascii() and rid.isalnum()):
        raise Invalid("bad cursor")
    return int(ts), rid


def decide(s: Settings, db: DB, p: Principal, approval_id: str, approve: bool, now: int | None = None) -> dict:
    require(p, "approvals.approve")
    now = int(now or time.time())
    expired = False
    with db.tx():
        ap = db.one("SELECT id, action, params, requested_by, requested_at, expires_at, status FROM approvals WHERE tenant_id = ? AND id = ?",
                    (p.tenant_id, approval_id))
        if not ap:
            raise NotFound()
        if ap["status"] != "pending":
            raise Conflict("already decided")
        if ap["expires_at"] <= now:
            # recorded outside the error path so the status change is committed, not rolled back
            db.x("UPDATE approvals SET status = 'expired' WHERE tenant_id = ? AND id = ?", (p.tenant_id, approval_id))
            expired = True
        else:
            if ap["requested_by"] == p.id:
                raise ForbiddenErr("the requester cannot approve their own request")
            if approve:
                _require_independent(db, p, ap)
            params = json.loads(ap["params"])
            result: dict = {}
            if approve:
                result = _execute(db, p.tenant_id, ap["id"], ap["action"], params, ap["requested_by"], now)
            elif ap["action"] == "create_user":
                _discard_pending_user(db, p.tenant_id, params, ap["requested_by"])
            db.x("UPDATE approvals SET status = ?, decided_by = ?, decided_at = ? WHERE tenant_id = ? AND id = ?",
                 ("executed" if approve else "rejected", p.id, now, p.tenant_id, approval_id))
            audit.append(db, p.tenant_id, p.actor, "approval.executed" if approve else "approval.rejected", approval_id,
                         {"action": ap["action"], "requested_by": ap["requested_by"]}, now)
    if expired:
        raise Conflict("approval expired")
    return {"id": approval_id, "status": "executed" if approve else "rejected", **result}


def _require_independent(db: DB, p: Principal, ap: dict) -> None:
    """Audit H1: refuse approvers the requester could control. An account the requester created (they chose its
    password), or any account created after the request was opened, is not a second person for this request."""
    me = db.one("SELECT created_by, created_at FROM users WHERE tenant_id = ? AND id = ?", (p.tenant_id, p.id))
    if not me or me["created_by"] == ap["requested_by"] or me["created_at"] > ap["requested_at"]:
        raise ForbiddenErr("this approver is not independent of the requester")


def _execute(db: DB, tenant_id: str, approval_id: str, action: str, params: dict, requester: str, now: int) -> dict:
    if action in ("disable_sensor", "enable_sensor"):
        db.x("UPDATE sensors SET enabled = ? WHERE tenant_id = ? AND id = ?", (0 if action == "disable_sensor" else 1, tenant_id, params["sensor_id"]))
        return {}
    if action == "set_alert_threshold":
        db.x("UPDATE sites SET alert_threshold = ? WHERE tenant_id = ? AND id = ?", (float(params["threshold"]), tenant_id, params["site_id"]))
        return {}
    if action == "set_retention":
        db.x("UPDATE tenants SET retention_days = ? WHERE id = ?", (int(params["retention_days"]), tenant_id))
        return {}
    if action == "export_evidence":
        # audit L1: the one-time grant is held for the REQUESTER (encrypted) and fetched only by them via
        # POST /api/v1/approvals/{id}/grant; the approver never sees it
        create_export_grant(db, tenant_id, params["evidence_id"], requester, now, approval_id=approval_id)
        return {}
    if action == "create_user":
        # activate the pending account. The enrolment code goes to the APPROVER: the requester chose the password,
        # so neither person alone can enrol the new account's authenticator.
        code = new_enrollment_code()
        n = db.x("UPDATE users SET active = 1, enroll_code_hash = ?, enroll_expires_at = ? "
                 "WHERE tenant_id = ? AND id = ? AND role = ? AND created_by = ? AND active = 0 AND totp_enrolled_at IS NULL",
                 (sha256_hex(code), now + ENROLL_TTL_S, tenant_id, params["user_id"], params["role"], requester))
        if n != 1:
            raise Conflict("the requested account is no longer pending")
        return {"enrollment_code": code, "enrollment_expires_at": now + ENROLL_TTL_S}
    raise Invalid("unknown action")


def _discard_pending_user(db: DB, tenant_id: str, params: dict, requester: str) -> None:
    db.x("DELETE FROM users WHERE tenant_id = ? AND id = ? AND created_by = ? AND active = 0 AND totp_enrolled_at IS NULL",
         (tenant_id, params["user_id"], requester))


def fetch_export_grant(db: DB, p: Principal, approval_id: str, now: int | None = None) -> dict:
    """The requester collects the grant an approved export produced. Delivered once; the sealed copy is then erased."""
    require(p, "approvals.request")
    now = int(now or time.time())
    with db.tx():
        g = db.one("SELECT id_hash, evidence_id, expires_at, sealed FROM export_grants WHERE tenant_id = ? AND approval_id = ? "
                   "AND user_id = ? AND sealed IS NOT NULL AND used_at IS NULL AND expires_at > ?",
                   (p.tenant_id, approval_id, p.id, now))
        if not g:
            raise NotFound()
        db.x("UPDATE export_grants SET sealed = NULL WHERE tenant_id = ? AND id_hash = ?", (p.tenant_id, g["id_hash"]))
        audit.append(db, p.tenant_id, p.actor, "evidence.grant_collected", approval_id, {"evidence": g["evidence_id"]}, now)
    try:
        raw = crypto.active().decrypt_field(g["sealed"], crypto.aad("export_grants.sealed", p.tenant_id, approval_id))
    except crypto.DecryptError:
        raise NotFound()
    return {"grant": raw, "evidence_id": g["evidence_id"], "expires_at": g["expires_at"]}
