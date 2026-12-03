"""Two-person rule independence (audit H1), first-login TOTP enrolment, generic duplicate-email answer (L2) and
approval pagination. The sock-puppet scenario is the audit's probe_authz.py section 2."""
import time
from urllib.parse import parse_qs, urlparse

from airspace.auth import totp_now
from airspace.challenge import FAILURES
from airspace.ratelimit import LIMITER
from conftest import PW


def _uniq(prefix: str) -> str:
    return f"{prefix}{time.time_ns()}@a.example"


def _login(env, email, totp=None):
    body = {"email": email, "password": PW}
    if totp:
        body["totp"] = totp
    return env.post("/api/v1/auth/login", json=body)


def _enroll(env, email, code):
    return env.post("/api/v1/auth/enroll", json={"email": email, "password": PW, "enrollment_code": code})


def _activate_supervisor(env, approver="supervisor"):
    """Admin requests a new supervisor, an independent supervisor approves. Returns (email, user_id, code)."""
    email = _uniq("sup")
    r = env.post("/api/v1/users", headers=env.h(env.A, "tenant_admin"), json={"email": email, "role": "supervisor", "password": PW})
    assert r.status_code == 202, r.text
    d = env.post(f"/api/v1/approvals/{r.json()['approval_id']}/approve", headers=env.h(env.A, approver))
    assert d.status_code == 200, d.text
    return email, r.json()["id"], d.json()["enrollment_code"]


def _bearer(env, email, secret):
    r = _login(env, email, totp_now(secret))
    assert r.status_code == 200, r.text
    return {"Authorization": "Bearer " + r.json()["access_token"]}


def test_sock_puppet_supervisor_cannot_approve_its_creators_request(env):
    adm = env.h(env.A, "tenant_admin")
    r = env.post("/api/v1/approvals", headers=adm, json={"action": "disable_sensor", "sensor_id": env.A.sensors["radar"], "reason": "solo"})
    apid = r.json()["id"]
    # creating an approver is itself a two-person action, and the creator gets no TOTP material
    email = _uniq("sock")
    r = env.post("/api/v1/users", headers=adm, json={"email": email, "role": "supervisor", "password": PW})
    assert r.status_code == 202 and r.json()["status"] == "pending_approval"
    assert "totp" not in r.text and "otpauth" not in r.text and "enrollment_code" not in r.json()
    assert _login(env, email).status_code == 401                       # inactive until approved
    # the admin can't approve the creation of their own account request either
    assert env.post(f"/api/v1/approvals/{r.json()['approval_id']}/approve", headers=adm).status_code == 403
    # even once a second person has activated it, the account the admin provisioned is not independent of the admin
    sock_email, _, code = _activate_supervisor(env)
    secret = parse_qs(urlparse(_enroll(env, sock_email, code).json()["totp_provisioning_uri"]).query)["secret"][0]
    h = _bearer(env, sock_email, secret)
    r = env.post(f"/api/v1/approvals/{apid}/approve", headers=h)
    assert r.status_code == 403 and "independent" in r.json()["message"]
    db = env.db()
    assert db.one("SELECT enabled FROM sensors WHERE id = ?", (env.A.sensors["radar"],))["enabled"] == 1
    db.close()
    env.post(f"/api/v1/approvals/{apid}/reject", headers=env.h(env.A, "supervisor"))


def test_approver_created_after_the_request_is_refused(env):
    r = env.post("/api/v1/approvals", headers=env.h(env.A, "supervisor2"),
                 json={"action": "set_retention", "retention_days": 180, "reason": "policy (default value: other tests rely on it)"})
    apid = r.json()["id"]
    email, uid, code = _activate_supervisor(env)
    db = env.db()                                                       # make "created after the request" unambiguous
    db.x("UPDATE users SET created_at = (SELECT requested_at + 5 FROM approvals WHERE id = ?) WHERE id = ?", (apid, uid))
    db.close()
    secret = parse_qs(urlparse(_enroll(env, email, code).json()["totp_provisioning_uri"]).query)["secret"][0]
    assert env.post(f"/api/v1/approvals/{apid}/approve", headers=_bearer(env, email, secret)).status_code == 403
    # an approver that predates the request and is independent still works
    assert env.post(f"/api/v1/approvals/{apid}/approve", headers=env.h(env.A, "supervisor")).status_code == 200


def test_new_user_enrols_own_totp_at_first_login(env):
    email = _uniq("view")
    r = env.post("/api/v1/users", headers=env.h(env.A, "tenant_admin"), json={"email": email, "role": "viewer", "password": PW})
    assert r.status_code == 201 and r.json()["status"] == "active"
    assert "totp_provisioning_uri" not in r.json()
    code = r.json()["enrollment_code"]
    r = _login(env, email)
    assert r.status_code == 403 and r.json()["error"] == "mfa_enrollment_required"
    assert _login(env, email, "000000").status_code == 403
    # the code alone, or the password with a wrong code, gets nothing
    assert env.post("/api/v1/auth/enroll", json={"email": email, "password": "wrong password 12345", "enrollment_code": code}).status_code == 401
    assert _enroll(env, email, "en_" + "A" * 32).status_code == 401
    LIMITER.reset()                                                    # login_account allows 5 tries per burst
    e = _enroll(env, email, code)
    assert e.status_code == 200 and e.json()["totp_provisioning_uri"].startswith("otpauth://totp/")
    assert _enroll(env, email, code).status_code == 401                 # one-time
    secret = parse_qs(urlparse(e.json()["totp_provisioning_uri"]).query)["secret"][0]
    FAILURES.reset()                                                   # the failed tries above armed the bot challenge
    assert _login(env, email, totp_now(secret)).status_code == 200
    db = env.db()
    row = db.one("SELECT totp_enrolled_at, enroll_code_hash, created_by FROM users WHERE email = ?", (email,))
    db.close()
    assert row["totp_enrolled_at"] and row["enroll_code_hash"] is None and row["created_by"] == env.A.users["tenant_admin"]["id"]


def test_privileged_account_enrolment_code_goes_to_the_approver(env):
    email, uid, code = _activate_supervisor(env)
    assert code.startswith("en_")
    e = _enroll(env, email, code)
    assert e.status_code == 200
    db = env.db()
    row = db.one("SELECT active, role, created_by FROM users WHERE id = ?", (uid,))
    db.close()
    assert row == {"active": 1, "role": "supervisor", "created_by": env.A.users["tenant_admin"]["id"]}


def test_rejected_account_request_removes_the_pending_user(env):
    email = _uniq("rej")
    r = env.post("/api/v1/users", headers=env.h(env.A, "tenant_admin"), json={"email": email, "role": "tenant_admin", "password": PW})
    assert r.status_code == 202
    assert env.post(f"/api/v1/approvals/{r.json()['approval_id']}/reject", headers=env.h(env.A, "supervisor")).status_code == 200
    db = env.db()
    assert db.one("SELECT id FROM users WHERE email = ?", (email,)) is None
    db.close()


def test_duplicate_email_answer_does_not_reveal_the_tenant(env):
    """L2: an address registered in tenant A gets the same answer from tenant B's admin as from A's own admin."""
    a = env.post("/api/v1/users", headers=env.h(env.A, "tenant_admin"), json={"email": env.A.users["viewer"]["email"], "role": "viewer", "password": PW})
    b = env.post("/api/v1/users", headers=env.h(env.B, "tenant_admin"), json={"email": env.A.users["viewer"]["email"], "role": "viewer", "password": PW})
    assert a.status_code == b.status_code == 409
    assert a.json()["message"] == b.json()["message"] == "this user could not be created"
    assert env.A.id not in b.text


def test_approval_list_is_paginated(env):
    h = env.h(env.A, "supervisor")
    ids = {env.post("/api/v1/approvals", headers=h, json={"action": "set_retention", "retention_days": 90, "reason": f"p{i}"}).json()["id"]
           for i in range(3)}
    seen, cursor = [], None
    for _ in range(50):
        r = env.get("/api/v1/approvals", headers=h, params={"limit": 2, **({"cursor": cursor} if cursor else {})})
        assert r.status_code == 200 and len(r.json()["items"]) <= 2
        seen += [i["id"] for i in r.json()["items"]]
        cursor = r.json()["next_cursor"]
        if not cursor:
            break
    assert ids <= set(seen) and len(seen) == len(set(seen))
    assert env.get("/api/v1/approvals", headers=h, params={"cursor": "1" * 40}).status_code == 422
    for aid in ids:
        env.post(f"/api/v1/approvals/{aid}/reject", headers=env.h(env.A, "supervisor2"))


def test_migration_keeps_existing_users_enrolled_and_approvals(tmp_path):
    """Migration 4 rebuilds the approvals table and adds the enrolment columns without losing data."""
    import airspace.db as dbm
    path = str(tmp_path / "old.db")
    current = dbm.MIGRATIONS
    try:
        dbm.MIGRATIONS = [m for m in current if m[0] <= 3]
        dbm.migrate(path)
    finally:
        dbm.MIGRATIONS = current
    d = dbm.DB(path)
    d.x("INSERT INTO tenants (id, name, created_at) VALUES ('tn_x', 'X', 1)")
    d.x("INSERT INTO users (id, tenant_id, email, pw_hash, role, totp_secret, mfa_enabled, created_at) VALUES ('u1', 'tn_x', 'u@x.example', 'h', 'supervisor', 'enc', 1, 7)")
    d.x("INSERT INTO approvals (id, tenant_id, action, params, requested_by, requested_at, expires_at) VALUES ('ap1', 'tn_x', 'set_retention', '{}', 'u1', 1, 2)")
    d.close()
    dbm.migrate(path)
    d = dbm.DB(path)
    assert d.one("SELECT totp_enrolled_at, created_by FROM users WHERE id = 'u1'") == {"totp_enrolled_at": 7, "created_by": None}
    assert d.one("SELECT action, requested_by FROM approvals WHERE id = 'ap1'") == {"action": "set_retention", "requested_by": "u1"}
    d.x("INSERT INTO approvals (id, tenant_id, action, params, requested_by, requested_at, expires_at) VALUES ('ap2', 'tn_x', 'create_user', '{}', 'u1', 1, 2)")
    d.close()
