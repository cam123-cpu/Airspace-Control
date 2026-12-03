"""Per-tenant quotas (audit M3): one noisy or compromised tenant must not starve the others.

Values come from the tenant_quotas row; a missing row or NULL column means the platform default below. Lookups
are cached per process for a short time because they sit on the ingest path. Set them with the CLI:
    python -m airspace.cli set-quota --tenant tn_... --tracks-per-min 60000
"""
from __future__ import annotations

import threading
import time

from .db import DB

DEFAULTS: dict[str, float] = {
    "max_devices_per_site": 16,                     # edge boxes registered (active) per site
    "evidence_bytes_per_day": 2 * 1024 ** 3,        # evidence stored per tenant in any rolling 24 h
    "ingest_per_s": 50.0,                           # signed ingest requests per tenant (all devices together)
    "ingest_burst": 200,
    "tracks_per_min": 30_000,                       # tracks accepted per tenant
}
FIELDS = tuple(DEFAULTS)
CACHE_S = 30.0

_cache: dict[str, tuple[float, dict]] = {}
_lock = threading.Lock()


def for_tenant(db: DB, tenant_id: str) -> dict:
    now = time.monotonic()
    with _lock:
        hit = _cache.get(tenant_id)
        if hit and now - hit[0] < CACHE_S:
            return hit[1]
    row = db.one("SELECT max_devices_per_site, evidence_bytes_per_day, ingest_per_s, ingest_burst, tracks_per_min "
                 "FROM tenant_quotas WHERE tenant_id = ?", (tenant_id,)) or {}
    q = {k: (row.get(k) if row.get(k) is not None else v) for k, v in DEFAULTS.items()}
    with _lock:
        if len(_cache) > 10_000:
            _cache.clear()
        _cache[tenant_id] = (now, q)
    return q


def set_quota(db: DB, tenant_id: str, values: dict, now: int | None = None) -> dict:
    """CLI only. Unknown keys are refused; None resets a value to the default."""
    from . import audit
    bad = set(values) - set(FIELDS)
    if bad:
        raise ValueError(f"unknown quota: {sorted(bad)}")
    now = int(now or time.time())
    cur = db.one("SELECT max_devices_per_site, evidence_bytes_per_day, ingest_per_s, ingest_burst, tracks_per_min "
                 "FROM tenant_quotas WHERE tenant_id = ?", (tenant_id,)) or {k: None for k in FIELDS}
    cur.update(values)
    with db.tx():
        if not db.one("SELECT id FROM tenants WHERE id = ?", (tenant_id,)):
            raise ValueError("unknown tenant")
        db.x("INSERT INTO tenant_quotas (tenant_id, max_devices_per_site, evidence_bytes_per_day, ingest_per_s, ingest_burst, tracks_per_min, updated_at) "
             "VALUES (?, ?, ?, ?, ?, ?, ?) ON CONFLICT (tenant_id) DO UPDATE SET max_devices_per_site = excluded.max_devices_per_site, "
             "evidence_bytes_per_day = excluded.evidence_bytes_per_day, ingest_per_s = excluded.ingest_per_s, "
             "ingest_burst = excluded.ingest_burst, tracks_per_min = excluded.tracks_per_min, updated_at = excluded.updated_at",
             (tenant_id, cur["max_devices_per_site"], cur["evidence_bytes_per_day"], cur["ingest_per_s"], cur["ingest_burst"],
              cur["tracks_per_min"], now))
        audit.append(db, tenant_id, "system:cli", "quota.set", tenant_id, {k: cur[k] for k in FIELDS}, now)
    clear_cache()
    return for_tenant(db, tenant_id)


def clear_cache() -> None:
    with _lock:
        _cache.clear()
