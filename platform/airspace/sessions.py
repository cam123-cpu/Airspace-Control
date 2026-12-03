"""Login / refresh / logout flows with MFA, lockout with exponential backoff, and generic failure responses."""
from __future__ import annotations

import hashlib
import hmac
import time

from . import audit
from .challenge import FAILURES, challenge_needed, issue_pow, record_failure, verifier_for
from .auth import (AuthError, MFA_ROLES, dummy_verify, issue_access_token, issue_refresh_token, new_totp_secret, revoke_family_of,
                   rotate_refresh_token, sha256_hex, totp_uri, verify_password, verify_totp)
from .config import Settings
from .db import DB
from .crypto import DecryptError, aad
from .errors import ChallengeRequired, EnrollmentRequired, TooMany, Unauthorized
from .ratelimit import check_shared
from .schemas import EnrollIn, LoginIn, RefreshIn


def login(s: Settings, db: DB, body: dict, client_ip: str, now: int | None = None) -> dict:
    now = int(now or time.time())
    if not check_shared(db, "login_ip", client_ip):
        raise TooMany()
    req = LoginIn.model_validate(body)
    email = req.email.lower()
    if not check_shared(db, "login_account", email):
        raise TooMany()
    _challenge_gate(s, db, req.challenge, email, client_ip, now)
    u = db.one("SELECT id, tenant_id, pw_hash, role, totp_secret, mfa_enabled, totp_last_step, failed_count, locked_until, active, "
               "totp_enrolled_at FROM users WHERE email = ?", (email,))
    if not u:
        record_failure(email, client_ip)
        dummy_verify(req.password, s.pepper)
        with db.tx():
            audit.append(db, None, "anonymous", "login.failed", "unknown-account", {"ip": client_ip}, now)
        raise Unauthorized()
    if u["locked_until"] > now or not u["active"]:
        record_failure(email, client_ip)
        dummy_verify(req.password, s.pepper)
        raise Unauthorized()          # same response as a wrong password: lockout state isn't revealed
    ok = verify_password(req.password, u["pw_hash"], s.pepper)
    step = None
    if ok and (u["mfa_enabled"] or u["role"] in MFA_ROLES) and not u["totp_secret"]:
        # correct password, authenticator not enrolled yet: no session until the user enrols their own TOTP
        raise EnrollmentRequired("enrol an authenticator first")
    if ok and (u["mfa_enabled"] or u["role"] in MFA_ROLES):
        try:
            secret = s.keyring().decrypt_field(u["totp_secret"], aad("users.totp_secret", u["tenant_id"], u["id"])) if u["totp_secret"] else None
        except DecryptError:
            secret = None                      # tampered or foreign ciphertext: fail closed
        step = verify_totp(secret, req.totp or "", u["totp_last_step"], now) if secret else None
        ok = step is not None
    # Everything above read a snapshot taken outside the write lock. Parallel requests (other workers or
    # replicas) share that snapshot, so each write below is a compare-and-set against the live row:
    #   * a TOTP step is spent only if no other request spent it first (one code, one session);
    #   * a success only lands if the account is still active and unlocked at commit time;
    #   * a failure increments the stored counter rather than writing snapshot + 1, so no guess is lost.
    with db.tx():
        if ok:
            if step is not None:
                # the first TOTP login after enrolment also confirms the enrolment
                won = db.x("UPDATE users SET failed_count = 0, locked_until = 0, totp_last_step = ?, totp_enrolled_at = COALESCE(totp_enrolled_at, ?) "
                           "WHERE id = ? AND totp_last_step < ? AND locked_until <= ? AND active = 1",
                           (step, now, u["id"], step, now))
            else:
                won = db.x("UPDATE users SET failed_count = 0, locked_until = 0 "
                           "WHERE id = ? AND locked_until <= ? AND active = 1", (u["id"], now))
            ok = won == 1
            if ok:
                refresh = issue_refresh_token(s, db, u["id"], None, now)
                audit.append(db, u["tenant_id"], f"user:{u['id']}", "login.ok", u["id"], {"ip": client_ip}, now)
        if not ok:
            _count_failure(s, db, u, client_ip, "login.failed", now)
    if not ok:
        record_failure(email, client_ip)
        raise Unauthorized()
    FAILURES.clear("acct:" + email)
    return {"access_token": issue_access_token(s, u["id"], u["tenant_id"], u["role"], now), "token_type": "Bearer",
            "expires_in": s.access_ttl_s, "refresh_token": refresh}


def _challenge_gate(s: Settings, db: DB, ch, email: str, client_ip: str, now: int) -> None:
    if challenge_needed(s, email, client_ip):
        v = verifier_for(s)
        if ch is None or ch.kind != v.kind or not v.verify(s, db, ch.model_dump(), client_ip):
            raise ChallengeRequired("solve the challenge and retry",
                                    {"challenge": issue_pow(s, client_ip, now) if v.kind == "pow" else {"kind": v.kind}})


def _count_failure(s: Settings, db: DB, u: dict, client_ip: str, action: str, now: int) -> None:
    """Inside a write transaction: increment the stored counter (never snapshot + 1) and lock out with backoff."""
    fails = db.one("UPDATE users SET failed_count = failed_count + 1 WHERE id = ? RETURNING failed_count",
                   (u["id"],))["failed_count"]
    lock = now + min(3600, 60 * 2 ** (fails - s.lockout_threshold)) if fails >= s.lockout_threshold else 0
    if lock:
        db.x("UPDATE users SET locked_until = ? WHERE id = ? AND locked_until < ?", (lock, u["id"], lock))
    audit.append(db, u["tenant_id"], f"user:{u['id']}", action, u["id"], {"ip": client_ip, "fails": fails, "locked": bool(lock)}, now)


def enroll_totp(s: Settings, db: DB, body: dict, client_ip: str, now: int | None = None) -> dict:
    """First-login TOTP enrolment (audit H1: the seed is shown only to the user, never to the admin who created
    the account). Needs the password and the one-time enrolment code; same rate limits, bot challenge and lockout
    as login. The code is spent here; the first successful TOTP login then confirms the enrolment."""
    now = int(now or time.time())
    if not check_shared(db, "login_ip", client_ip):
        raise TooMany()
    req = EnrollIn.model_validate(body)
    email = req.email.lower()
    if not check_shared(db, "login_account", email):
        raise TooMany()
    _challenge_gate(s, db, req.challenge, email, client_ip, now)
    u = db.one("SELECT id, tenant_id, pw_hash, locked_until, active, totp_enrolled_at, enroll_code_hash, enroll_expires_at "
               "FROM users WHERE email = ?", (email,))
    if not u or u["locked_until"] > now or not u["active"]:
        record_failure(email, client_ip)
        dummy_verify(req.password, s.pepper)
        raise Unauthorized()
    ok = verify_password(req.password, u["pw_hash"], s.pepper)
    code_ok = (u["totp_enrolled_at"] is None and bool(u["enroll_code_hash"]) and (u["enroll_expires_at"] or 0) > now
               and hmac.compare_digest(sha256_hex(req.enrollment_code), u["enroll_code_hash"]))
    secret = new_totp_secret()
    with db.tx():
        if ok and code_ok:
            # compare-and-set on the code: two parallel enrolments can't both get a seed
            ok = db.x("UPDATE users SET totp_secret = ?, totp_last_step = 0, enroll_code_hash = NULL, enroll_expires_at = NULL, "
                      "failed_count = 0 WHERE id = ? AND enroll_code_hash = ? AND totp_enrolled_at IS NULL AND active = 1",
                      (s.keyring().encrypt_field(secret, aad("users.totp_secret", u["tenant_id"], u["id"])), u["id"],
                       u["enroll_code_hash"])) == 1
            if ok:
                audit.append(db, u["tenant_id"], f"user:{u['id']}", "mfa.enrolment_started", u["id"], {"ip": client_ip}, now)
        else:
            ok = False
        if not ok:
            _count_failure(s, db, u, client_ip, "mfa.enrolment_failed", now)
    if not ok:
        record_failure(email, client_ip)
        raise Unauthorized()
    return {"totp_provisioning_uri": totp_uri(secret, email)}


def refresh(s: Settings, db: DB, body: dict, client_ip: str, now: int | None = None) -> dict:
    now = int(now or time.time())
    if not check_shared(db, "refresh_ip", client_ip):
        raise TooMany()
    req = RefreshIn.model_validate(body)
    try:
        with db.tx():
            new_rt, user = rotate_refresh_token(s, db, req.refresh_token, now)
            audit.append(db, user["tenant_id"], f"user:{user['id']}", "token.refreshed", user["id"], {}, now)
    except AuthError as e:
        if "reuse" in str(e):
            with db.tx():
                # rotate_refresh_token's revocation ran inside the rolled-back transaction: re-apply it durably
                revoke_family_of(db, req.refresh_token, now)
                audit.append(db, None, "anonymous", "token.reuse_detected", "refresh-family", {"ip": client_ip}, now)
        raise Unauthorized()
    return {"access_token": issue_access_token(s, user["id"], user["tenant_id"], user["role"], now), "token_type": "Bearer",
            "expires_in": s.access_ttl_s, "refresh_token": new_rt}


def csrf_token_for(s: Settings, refresh_token: str) -> str:
    """Double-submit CSRF token for cookie sessions, bound to the current refresh token (stateless, HMAC)."""
    key = hmac.new(s.pepper, b"airspace-csrf-v1", hashlib.sha256).digest()
    return hmac.new(key, hashlib.sha256(refresh_token.encode()).digest(), hashlib.sha256).hexdigest()


def logout(db: DB, body: dict, now: int | None = None) -> dict:
    req = RefreshIn.model_validate(body)
    with db.tx():
        revoke_family_of(db, req.refresh_token, now)
    return {"ok": True}
