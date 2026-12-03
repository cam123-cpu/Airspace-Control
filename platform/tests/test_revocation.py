"""Audit M2: tenant admins can switch off users and edge devices; the change is immediate, scoped and audited."""
import time

from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

from airspace import admin
from airspace.auth import Principal, totp_now
from conftest import PW, b64u, enroll_direct, telemetry


def _user(env, t, role="operator"):
    db = env.db()
    adm = Principal("user", t.users["tenant_admin"]["id"], t.id, "tenant_admin")
    email = f"rv{time.time_ns()}@{t.id}.example"
    r = admin.create_user(env.s, db, adm, {"email": email, "role": role, "password": PW})
    sec = enroll_direct(env.s, db, r["id"])
    db.close()
    return r["id"], email, sec


def test_disable_user_kills_access_and_refresh_tokens(env):
    uid, email, sec = _user(env, env.A)
    r = env.post("/api/v1/auth/login", json={"email": email, "password": PW, "totp": totp_now(sec)})
    at, rt = r.json()["access_token"], r.json()["refresh_token"]
    h = {"Authorization": "Bearer " + at}
    assert env.get("/api/v1/me", headers=h).status_code == 200
    d = env.post(f"/api/v1/users/{uid}/disable", headers=env.h(env.A, "tenant_admin"))
    assert d.status_code == 200 and d.json() == {"id": uid, "active": False}
    assert env.get("/api/v1/me", headers=h).status_code == 401                  # access token: DB re-check
    assert env.post("/api/v1/auth/refresh", json={"refresh_token": rt}).status_code == 401
    assert env.post("/api/v1/auth/login", json={"email": email, "password": PW, "totp": totp_now(sec, time.time() + 30)}).status_code == 401
    db = env.db()
    assert db.one("SELECT COUNT(*) c FROM refresh_tokens WHERE user_id = ? AND revoked_at IS NULL", (uid,))["c"] == 0
    assert db.one("SELECT actor FROM audit_log WHERE tenant_id = ? AND action = 'user.disabled' AND target = ?", (env.A.id, uid))
    db.close()
    assert env.post(f"/api/v1/users/{uid}/disable", headers=env.h(env.A, "tenant_admin")).status_code == 200   # idempotent


def test_disable_user_is_tenant_scoped_and_admin_only(env):
    uid, _, _ = _user(env, env.A)
    assert env.post(f"/api/v1/users/{uid}/disable", headers=env.h(env.B, "tenant_admin")).status_code == 404
    assert env.post(f"/api/v1/users/{uid}/disable", headers=env.h(env.A, "supervisor")).status_code == 403
    db = env.db()
    assert db.one("SELECT active FROM users WHERE id = ?", (uid,))["active"] == 1
    db.close()


def test_admin_cannot_disable_self_or_last_admin(env):
    me = env.A.users["tenant_admin"]["id"]
    assert env.post(f"/api/v1/users/{me}/disable", headers=env.h(env.A, "tenant_admin")).status_code == 409
    # a second admin (provisioned out of band) may disable the first only while another admin remains
    db = env.db()
    r = admin.provision_user(env.s, db, env.B.id, f"adm2{time.time_ns()}@b.example", PW, "tenant_admin")
    db.close()
    second = Principal("user", r["user_id"], env.B.id, "tenant_admin")
    first = env.B.users["tenant_admin"]["id"]
    db = env.db()
    from airspace.errors import Conflict
    try:
        db.x("UPDATE users SET active = 0 WHERE id = ?", (first,))     # pretend the first is already off
        try:
            admin.disable_user(db, Principal("user", first, env.B.id, "tenant_admin"), r["user_id"])
            raise AssertionError("disabled the last active tenant_admin")
        except Conflict:
            pass
    finally:
        db.x("UPDATE users SET active = 1 WHERE id = ?", (first,))
    assert admin.disable_user(db, second, first)["active"] is False
    db.x("UPDATE users SET active = 1 WHERE id = ?", (first,))
    db.x("UPDATE users SET active = 0 WHERE id = ?", (r["user_id"],))
    db.close()


def test_revoked_device_cannot_ingest(env):
    key = Ed25519PrivateKey.generate()
    pub = key.public_key().public_bytes(serialization.Encoding.Raw, serialization.PublicFormat.Raw)
    did = env.post("/api/v1/devices", headers=env.h(env.A, "tenant_admin"), json={"site_id": env.A.site, "public_key": b64u(pub)}).json()["id"]
    r, _ = env.signed(env.A, "/ingest/v1/telemetry", telemetry(alerts=0), key=key, device_id=did)
    assert r.status_code == 202
    assert env.post(f"/api/v1/devices/{did}/revoke", headers=env.h(env.B, "tenant_admin")).status_code == 404
    assert env.post(f"/api/v1/devices/{did}/revoke", headers=env.h(env.A, "operator")).status_code == 403
    rv = env.post(f"/api/v1/devices/{did}/revoke", headers=env.h(env.A, "tenant_admin"))
    assert rv.status_code == 200 and rv.json() == {"id": did, "revoked": True}
    r, _ = env.signed(env.A, "/ingest/v1/telemetry", telemetry(alerts=0), key=key, device_id=did)
    assert r.status_code == 401
    assert env.post(f"/api/v1/devices/{did}/revoke", headers=env.h(env.A, "tenant_admin")).status_code == 404
