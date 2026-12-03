"""Tenant administration: users (MFA provisioned at creation), edge devices, scoped API tokens, and bootstrap."""
from __future__ import annotations

import json
import secrets
import time
import uuid

from . import approvals, audit, quotas
from .auth import ENROLL_TTL_S, Principal, hash_password, new_enrollment_code, new_totp_secret, sha256_hex
from .config import Settings
from .crypto import aad
from .db import DB
from .errors import Conflict, NotFound, TooMany
from .ingest import b64u_decode
from .rbac import require
from .passwords import check_password
from .ratelimit import check
from .schemas import ApiTokenIn, DeviceIn, UserIn


PRIVILEGED_ROLES = ("supervisor", "tenant_admin")   # can request or approve two-person actions


def create_user(s: Settings, db: DB, p: Principal, body: dict, now: int | None = None) -> dict:
    """Create a tenant user. No TOTP seed is generated here: the user enrols their own authenticator at first login
    with their password and a one-time enrolment code (POST /api/v1/auth/enroll).

    Audit H1: accounts that can approve two-person actions (supervisor, tenant_admin) are themselves a two-person
    action. They are created inactive with a pending `create_user` approval; a second, independent supervisor or
    tenant_admin activates them and receives the enrolment code, so the creating admin alone can't use the account."""
    require(p, "users.manage")
    if not check("user_create_tenant", p.tenant_id or ""):
        raise TooMany()
    u = UserIn.model_validate(body)
    check_password(u.password, u.email)
    now = int(now or time.time())
    uid, email = uuid.uuid4().hex, u.email.lower()
    privileged = u.role in PRIVILEGED_ROLES
    code = None if privileged else new_enrollment_code()
    pw_hash = hash_password(u.password, s.pepper)          # scrypt runs before the write lock is taken
    taken, approval_id = False, None
    with db.tx():
        if db.one("SELECT id FROM users WHERE email = ?", (email,)):
            # audit L2: the address may belong to another tenant; say nothing about where, and keep a record
            taken = True
            audit.append(db, p.tenant_id, p.actor, "user.create_refused", "", {"role": u.role}, now)
        else:
            db.x("INSERT INTO users (id, tenant_id, email, pw_hash, role, mfa_enabled, active, created_by, enroll_code_hash, enroll_expires_at, created_at) "
                 "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                 (uid, p.tenant_id, email, pw_hash, u.role, 1, 0 if privileged else 1, p.id,
                  sha256_hex(code) if code else None, now + ENROLL_TTL_S if code else None, now))
            if privileged:
                approval_id = approvals.open_request(s, db, p, "create_user", {"user_id": uid, "email": email, "role": u.role,
                                                                              "reason": "new account"}, now)
            audit.append(db, p.tenant_id, p.actor, "user.created" if not privileged else "user.pending_approval", uid,
                         {"role": u.role, **({"approval": approval_id} if approval_id else {})}, now)
    if taken:
        raise Conflict("this user could not be created")
    res = {"id": uid, "role": u.role, "mfa_required": True, "status": "pending_approval" if privileged else "active"}
    if privileged:
        res["approval_id"] = approval_id
    else:
        # handed to the new user with their password; it can't log in by itself and works once
        res.update({"enrollment_code": code, "enrollment_expires_at": now + ENROLL_TTL_S})
    return res


def register_device(db: DB, p: Principal, body: dict, now: int | None = None) -> dict:
    require(p, "devices.manage")
    d = DeviceIn.model_validate(body)
    if len(b64u_decode(d.public_key)) != 32:
        raise NotFound()
    now = int(now or time.time())
    did = "dev_" + secrets.token_hex(8)
    with db.tx():
        if not db.one("SELECT id FROM sites WHERE tenant_id = ? AND id = ?", (p.tenant_id, d.site_id)):
            raise NotFound()
        # audit M3: a tenant can't multiply its ingest capacity by registering unlimited devices
        n = db.one("SELECT COUNT(*) AS n FROM devices WHERE tenant_id = ? AND site_id = ? AND active = 1", (p.tenant_id, d.site_id))["n"]
        if n >= int(quotas.for_tenant(db, p.tenant_id)["max_devices_per_site"]):
            raise Conflict("device limit for this site reached")
        db.x("INSERT INTO devices (id, tenant_id, site_id, public_key, created_at) VALUES (?, ?, ?, ?, ?)", (did, p.tenant_id, d.site_id, d.public_key, now))
        audit.append(db, p.tenant_id, p.actor, "device.registered", did, {"site": d.site_id}, now)
    return {"id": did, "site_id": d.site_id}


def disable_user(db: DB, p: Principal, user_id: str, now: int | None = None) -> dict:
    """Audit M2: switch an account off. Its refresh tokens are revoked here; its access tokens die on their next
    request, because every request re-reads users.active. Not yourself, and never the tenant's last tenant_admin."""
    require(p, "users.manage")
    if user_id == p.id:
        raise Conflict("you cannot disable your own account")
    now = int(now or time.time())
    with db.tx():
        u = db.one("SELECT id, role, active FROM users WHERE tenant_id = ? AND id = ?", (p.tenant_id, user_id))
        if not u:
            raise NotFound()
        if u["role"] == "tenant_admin" and u["active"]:
            others = db.one("SELECT COUNT(*) AS n FROM users WHERE tenant_id = ? AND role = 'tenant_admin' AND active = 1 AND id <> ?",
                            (p.tenant_id, user_id))["n"]
            if others == 0:
                raise Conflict("the last tenant_admin cannot be disabled")
        db.x("UPDATE users SET active = 0 WHERE tenant_id = ? AND id = ?", (p.tenant_id, user_id))
        revoked = db.x("UPDATE refresh_tokens SET revoked_at = ? WHERE user_id = ? AND revoked_at IS NULL "
                       "AND user_id IN (SELECT id FROM users WHERE tenant_id = ?)", (now, user_id, p.tenant_id))
        audit.append(db, p.tenant_id, p.actor, "user.disabled", user_id, {"role": u["role"], "refresh_tokens_revoked": revoked}, now)
    return {"id": user_id, "active": False}


def revoke_device(db: DB, p: Principal, device_id: str, now: int | None = None) -> dict:
    """Audit M2: a lost or compromised edge box stops being able to sign ingest requests immediately."""
    require(p, "devices.manage")
    now = int(now or time.time())
    with db.tx():
        if db.x("UPDATE devices SET active = 0 WHERE tenant_id = ? AND id = ? AND active = 1", (p.tenant_id, device_id)) == 0:
            raise NotFound()
        audit.append(db, p.tenant_id, p.actor, "device.revoked", device_id, {}, now)
    return {"id": device_id, "revoked": True}


def create_api_token(db: DB, p: Principal, body: dict, now: int | None = None) -> dict:
    require(p, "api_tokens.manage")
    t = ApiTokenIn.model_validate(body)
    if "acknowledge_alert" in t.allowed_tools and t.role != "operator":
        raise Conflict("acknowledge_alert needs an operator-role token")
    now = int(now or time.time())
    raw = "ast_" + secrets.token_urlsafe(32)
    tid = uuid.uuid4().hex
    with db.tx():
        db.x("INSERT INTO api_tokens (id, tenant_id, name, token_hash, role, allowed_tools, expires_at, created_by, created_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
             (tid, p.tenant_id, t.name, sha256_hex(raw), t.role, json.dumps(sorted(set(t.allowed_tools))), now + t.ttl_hours * 3600, p.actor, now))
        audit.append(db, p.tenant_id, p.actor, "api_token.created", tid, {"role": t.role, "tools": sorted(set(t.allowed_tools))}, now)
    return {"id": tid, "token": raw, "expires_at": now + t.ttl_hours * 3600}


def revoke_api_token(db: DB, p: Principal, token_id: str, now: int | None = None) -> dict:
    require(p, "api_tokens.manage")
    now = int(now or time.time())
    with db.tx():
        if db.x("UPDATE api_tokens SET revoked_at = ? WHERE tenant_id = ? AND id = ? AND revoked_at IS NULL", (now, p.tenant_id, token_id)) == 0:
            raise NotFound()
        audit.append(db, p.tenant_id, p.actor, "api_token.revoked", token_id, {}, now)
    return {"id": token_id, "revoked": True}


# ---------------- bootstrap (CLI only, never exposed over HTTP) ----------------
def bootstrap_tenant(s: Settings, db: DB, tenant_name: str, admin_email: str, admin_password: str, now: int | None = None) -> dict:
    check_password(admin_password, admin_email)
    now = int(now or time.time())
    tid, uid, secret = "tn_" + secrets.token_hex(8), uuid.uuid4().hex, new_totp_secret()
    with db.tx():
        db.x("INSERT INTO tenants (id, name, created_at) VALUES (?, ?, ?)", (tid, tenant_name, now))
        db.x("INSERT INTO users (id, tenant_id, email, pw_hash, role, totp_secret, mfa_enabled, totp_enrolled_at, created_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
             (uid, tid, admin_email.lower(), hash_password(admin_password, s.pepper), "tenant_admin",
              s.keyring().encrypt_field(secret, aad("users.totp_secret", tid, uid)), 1, now, now))
        audit.append(db, tid, "system:bootstrap", "tenant.created", tid, {"admin": uid}, now)
    return {"tenant_id": tid, "admin_user_id": uid, "totp_secret": secret}


def provision_user(s: Settings, db: DB, tenant_id: str, email: str, password: str, role: str, now: int | None = None) -> dict:
    """CLI only: add a user to a tenant out of band (for example the tenant's second, independent approver, which
    the two-person rule needs before anyone can approve the first admin's requests). Like bootstrap, the TOTP seed
    is printed to the platform operator for in-person handover; created_by is NULL (not provisioned by a tenant user)."""
    if role not in ("viewer", "operator", "supervisor", "tenant_admin"):
        raise ValueError("bad role")
    check_password(password, email)
    now = int(now or time.time())
    uid, secret = uuid.uuid4().hex, new_totp_secret()
    pw_hash = hash_password(password, s.pepper)
    with db.tx():
        if not db.one("SELECT id FROM tenants WHERE id = ?", (tenant_id,)):
            raise NotFound()
        db.x("INSERT INTO users (id, tenant_id, email, pw_hash, role, totp_secret, mfa_enabled, totp_enrolled_at, created_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
             (uid, tenant_id, email.lower(), pw_hash, role, s.keyring().encrypt_field(secret, aad("users.totp_secret", tenant_id, uid)), 1, now, now))
        audit.append(db, tenant_id, "system:cli", "user.provisioned", uid, {"role": role}, now)
    return {"user_id": uid, "role": role, "totp_secret": secret}


def create_site(db: DB, tenant_id: str, name: str, sensor_kinds: list[str], now: int | None = None) -> dict:
    now = int(now or time.time())
    sid = "site_" + secrets.token_hex(6)
    sensors = []
    with db.tx():
        db.x("INSERT INTO sites (id, tenant_id, name, created_at) VALUES (?, ?, ?, ?)", (sid, tenant_id, name, now))
        for k in sensor_kinds:
            sen = "sen_" + secrets.token_hex(6)
            db.x("INSERT INTO sensors (id, tenant_id, site_id, kind) VALUES (?, ?, ?, ?)", (sen, tenant_id, sid, k))
            sensors.append({"id": sen, "kind": k})
        audit.append(db, tenant_id, "system:cli", "site.created", sid, {"sensors": len(sensors)}, now)
    return {"site_id": sid, "sensors": sensors}


def create_platform_auditor(s: Settings, db: DB, email: str, password: str, now: int | None = None) -> dict:
    check_password(password, email)
    now = int(now or time.time())
    uid, secret = uuid.uuid4().hex, new_totp_secret()
    with db.tx():
        db.x("INSERT INTO users (id, tenant_id, email, pw_hash, role, totp_secret, mfa_enabled, totp_enrolled_at, created_at) VALUES (?, NULL, ?, ?, 'platform_auditor', ?, 1, ?, ?)",
             (uid, email.lower(), hash_password(password, s.pepper), s.keyring().encrypt_field(secret, aad("users.totp_secret", None, uid)), now, now))
        audit.append(db, None, "system:cli", "auditor.created", uid, {}, now)
    return {"user_id": uid, "totp_secret": secret}
