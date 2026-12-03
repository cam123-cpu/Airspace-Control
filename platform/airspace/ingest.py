"""Edge-device ingest. Each site's edge box holds an Ed25519 key (in its TPM in production) and signs every request:

    signature = Ed25519( METHOD \n PATH \n TIMESTAMP \n NONCE \n sha256_hex(BODY) )

The server checks the device is registered and active, the timestamp is within ±60 s, the nonce has not been
seen (replay cache), and the signature. Tenant and site come from the device record, never from the payload.
"""
from __future__ import annotations

import base64
import binascii
import hashlib
import json
import re
import time
import uuid

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey

from . import audit, crypto, quotas
from .auth import Principal
from .config import Settings
from .db import DB
from .errors import Invalid, TooMany, Unauthorized
from .ratelimit import check, check_rate
from .schemas import TelemetryIn

_NONCE_RE = re.compile(r"^[A-Za-z0-9_-]{22,64}$")
_DEV_RE = re.compile(r"^[A-Za-z0-9_-]{6,64}$")
_IDEM_RE = re.compile(r"^[A-Za-z0-9_-]{8,64}$")
FUTURE_SKEW_S = 60


def b64u_decode(s: str) -> bytes:
    return base64.urlsafe_b64decode(s + "=" * (-len(s) % 4))


def canonical(method: str, target: str, ts: str, nonce: str, body: bytes) -> bytes:
    """Signed string. Pentest F3: `target` is the full request target, path plus raw query string ("/p?a=1"),
    so query parameters such as alert_id can't be changed without breaking the signature."""
    return "\n".join([method.upper(), target, ts, nonce, hashlib.sha256(body).hexdigest()]).encode()


def verify_device(s: Settings, db: DB, method: str, path: str, headers: dict[str, str], body: bytes, now: int | None = None) -> tuple[Principal, str]:
    now = int(now or time.time())
    dev_id, ts, nonce, sig = (headers.get("x-device-id", ""), headers.get("x-timestamp", ""), headers.get("x-nonce", ""), headers.get("x-signature", ""))
    # isascii: str.isdigit() also accepts e.g. superscript digits, which int() then rejects (audit L4: was a 500)
    if not (_DEV_RE.match(dev_id) and ts.isascii() and ts.isdigit() and len(ts) <= 12 and _NONCE_RE.match(nonce) and 40 <= len(sig) <= 120):
        raise Unauthorized()
    if abs(now - int(ts)) > s.clock_skew_s:
        raise Unauthorized()
    dev = db.one("SELECT id, tenant_id, site_id, public_key, active FROM devices WHERE id = ?", (dev_id,))
    if not dev or not dev["active"]:
        raise Unauthorized()
    try:
        Ed25519PublicKey.from_public_bytes(b64u_decode(dev["public_key"])).verify(b64u_decode(sig), canonical(method, path, ts, nonce, body))
    except (InvalidSignature, ValueError, binascii.Error):
        raise Unauthorized()
    if not check("ingest_device", dev_id):
        raise TooMany()
    # audit M3: one bucket per tenant across all its devices, so registering more devices doesn't multiply the rate
    q = quotas.for_tenant(db, dev["tenant_id"])
    if not check_rate("ingest_tenant", dev["tenant_id"], float(q["ingest_per_s"]), float(q["ingest_burst"])):
        raise TooMany("tenant ingest rate exceeded")
    # replay protection: the (device, nonce) pair may be used once; entries expire after the clock window
    db.x("DELETE FROM nonces WHERE expires_at < ?", (now,))
    try:
        db.x("INSERT INTO nonces (device_id, nonce, expires_at) VALUES (?, ?, ?)", (dev_id, nonce, now + 2 * s.clock_skew_s))
    except Exception:
        raise Unauthorized()
    return Principal("device", dev_id, dev["tenant_id"], "device"), dev["site_id"]


def ingest_telemetry(db: DB, dev: Principal, site_id: str, body: dict, idem_key: str | None, now: int | None = None) -> dict:
    now = int(now or time.time())
    payload = TelemetryIn.model_validate(body)
    if idem_key is not None:
        if not _IDEM_RE.match(idem_key):
            raise Invalid("bad idempotency key")
        prior = db.one("SELECT response FROM idempotency WHERE tenant_id = ? AND device_id = ? AND key = ?", (dev.tenant_id, dev.id, idem_key))
        if prior:
            return json.loads(prior["response"])
    # audit L3: a track stamped in the future sorts first in every view and outlives retention; allow clock skew only
    if any(t.observed_at > now + FUTURE_SKEW_S for t in payload.tracks):
        raise Invalid("observed_at is in the future")
    if payload.tracks:
        # audit M3: tracks per minute per tenant; burst is a tenth of a minute's allowance (never below one full batch)
        per_min = float(quotas.for_tenant(db, dev.tenant_id)["tracks_per_min"])
        if not check_rate("tracks_tenant", dev.tenant_id, per_min / 60.0, max(500.0, per_min / 10.0), cost=len(payload.tracks)):
            raise TooMany("tenant track quota exceeded")
    created_alerts: list[str] = []
    dropped = {"sensors": 0, "tracks": 0, "alerts": 0}
    downgraded = 0
    with db.tx():
        site = db.one("SELECT alert_threshold FROM sites WHERE tenant_id = ? AND id = ?", (dev.tenant_id, site_id))
        threshold = float(site["alert_threshold"]) if site else 1.0
        enabled = {r["id"]: bool(r["enabled"]) for r in db.q("SELECT id, enabled FROM sensors WHERE tenant_id = ? AND site_id = ?",
                                                                (dev.tenant_id, site_id))}

        def accept(sensor_id: str | None, kind: str) -> bool:
            """Audit M1: a sensor disabled through the two-person rule contributes nothing until it is re-enabled."""
            if sensor_id is None:
                return True
            if sensor_id not in enabled:
                raise Invalid("unknown sensor for this site")
            if not enabled[sensor_id]:
                dropped[kind] += 1
                return False
            return True

        for sh in payload.sensors:
            if accept(sh.sensor_id, "sensors"):
                db.x("UPDATE sensors SET status = ?, last_seen = ? WHERE tenant_id = ? AND site_id = ? AND id = ?",
                     (sh.status, now, dev.tenant_id, site_id, sh.sensor_id))
        track_conf: dict[str, float] = {}
        for t in payload.tracks:
            if not accept(t.sensor_id, "tracks"):
                continue
            track_conf[t.ext_track_id] = max(t.confidence, track_conf.get(t.ext_track_id, 0.0))
            db.x("INSERT INTO tracks (id, tenant_id, site_id, ext_track_id, cls, confidence, x, y, z, observed_at, created_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                 (uuid.uuid4().hex, dev.tenant_id, site_id, t.ext_track_id, t.cls, t.confidence, t.x, t.y, t.z, t.observed_at, now))
        for a in payload.alerts:
            if not accept(a.sensor_id, "alerts"):
                continue
            # Audit M1: the site's alert_threshold (set through the two-person rule) decides what is an "alert".
            # Below it, the alert is kept but filed as "suspect" (never silently dropped); spoof alerts are unaffected.
            conf = a.confidence if a.confidence is not None else track_conf.get(a.ext_track_id)
            severity = a.severity
            if severity == "alert" and conf is not None and conf < threshold:
                severity = "suspect"
                downgraded += 1
            aid = uuid.uuid4().hex
            db.x("INSERT INTO alerts (id, tenant_id, site_id, ext_track_id, severity, title, remote_id_text, created_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                 (aid, dev.tenant_id, site_id, a.ext_track_id, severity, a.title,
                  crypto.active().encrypt_field(a.remote_id_text, crypto.aad("alerts.remote_id_text", dev.tenant_id, aid)), now))
            created_alerts.append(aid)
            audit.append(db, dev.tenant_id, dev.actor, "alert.created", aid,
                         {"severity": severity, "site": site_id, **({"below_threshold": True} if severity != a.severity else {})}, now)
        resp = {"accepted": {"sensors": len(payload.sensors) - dropped["sensors"], "tracks": len(payload.tracks) - dropped["tracks"],
                             "alerts": len(created_alerts)},
                "alert_ids": created_alerts, "dropped_disabled_sensor": dropped, "below_threshold": downgraded}
        if idem_key is not None:
            db.x("INSERT INTO idempotency (tenant_id, device_id, key, response, created_at) VALUES (?, ?, ?, ?, ?)",
                 (dev.tenant_id, dev.id, idem_key, json.dumps(resp), now))
    return resp
