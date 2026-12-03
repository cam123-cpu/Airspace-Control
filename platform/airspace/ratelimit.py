"""Token-bucket rate limiting.

Two backends share one interface:
  * `check()`: in-process buckets for high-volume paths (API calls, ingest). Each worker enforces its own
    copy, so the effective limit scales with the worker count. That is acceptable for throughput limits.
  * `check_shared()`: buckets stored in the database, updated inside a write transaction, so a burst split
    across workers or replicas still draws from one bucket. Used for the login and refresh limits, where
    the limit is a security control (credential stuffing, MFA guessing) and traffic is low.
Keys are hashed before storage, so the table holds no emails or IP addresses.
"""
from __future__ import annotations

import hashlib
import secrets
import threading
import time
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .db import DB


class RateLimiter:
    def __init__(self, max_keys: int = 100_000):
        self._b: dict[str, tuple[float, float, float, float]] = {}    # key -> (tokens, last, rate, burst)
        self._lock = threading.Lock()
        self._max = max_keys

    def allow(self, key: str, rate_per_s: float, burst: float, now: float | None = None, cost: float = 1.0) -> bool:
        now = time.monotonic() if now is None else now
        with self._lock:
            b = self._b.get(key)
            tokens = float(burst) if b is None else min(float(burst), b[0] + (now - b[1]) * rate_per_s)
            ok = tokens >= cost
            if b is None and len(self._b) >= self._max:
                self._evict(now)
            self._b[key] = (tokens - cost if ok else tokens, now, rate_per_s, float(burst))
            return ok

    def _evict(self, now: float) -> None:
        """Bounded memory under key flooding. The old code dropped the oldest 10% of keys, which let an attacker
        reset a limited key by flooding new ones. Now: drop every bucket that has refilled completely (forgetting
        it changes nothing), and at least 10% of keys, topped up with those closest to full, so the most-limited keys
        are kept and the sweep runs at most once per 10% of capacity."""
        level = {k: min(1.0, (t + (now - last) * rate) / burst) for k, (t, last, rate, burst) in self._b.items()}
        drop = [k for k, v in level.items() if v >= 1.0]
        want = max(1, len(level) // 10)
        if len(drop) < want:
            drop = sorted(level, key=level.__getitem__, reverse=True)[:want]
        for k in drop:
            del self._b[k]

    def reset(self) -> None:
        with self._lock:
            self._b.clear()


LIMITER = RateLimiter()

# (rate per second, burst)
LIMITS = {
    "login_ip": (0.2, 10),        # ~12/min per source IP
    "login_account": (0.05, 5),   # ~3/min per account (plus lockout)
    "refresh_ip": (0.5, 20),
    "api_user": (10.0, 60),
    "ingest_device": (20.0, 100),
    "mcp_token": (2.0, 20),
    "user_create_tenant": (0.1, 30),   # account creation per tenant (also slows cross-tenant email probing, audit L2)
    "challenge_ip": (0.5, 20),         # proof-of-work challenges issued per source IP
}


def check(bucket: str, key: str) -> bool:
    rate, burst = LIMITS[bucket]
    return LIMITER.allow(f"{bucket}:{key}", rate, burst)


def check_rate(bucket: str, key: str, rate: float, burst: float, cost: float = 1.0) -> bool:
    """A bucket whose rate comes from configuration (per-tenant quotas). `cost` lets one request take several
    tokens, e.g. one per track in a telemetry batch."""
    return LIMITER.allow(f"{bucket}:{key}", rate, burst, cost=cost)


SHARED_IDLE_S = 3600        # a bucket untouched this long is full again, so its row can go


def check_shared(db: "DB", bucket: str, key: str, now: float | None = None) -> bool:
    """Take one token from a database-backed bucket. Must not be called inside another transaction."""
    rate, burst = LIMITS[bucket]
    now = time.time() if now is None else now
    kh = hashlib.sha256(f"{bucket}:{key}".encode()).hexdigest()
    with db.tx():
        row = db.one("SELECT tokens, updated_at FROM rate_buckets WHERE key_hash = ?", (kh,))
        tokens = float(burst) if row is None else min(float(burst), row["tokens"] + max(0.0, now - row["updated_at"]) * rate)
        ok = tokens >= 1.0
        left = tokens - 1.0 if ok else tokens
        db.x("INSERT INTO rate_buckets (key_hash, tokens, updated_at) VALUES (?, ?, ?) "
             "ON CONFLICT (key_hash) DO UPDATE SET tokens = excluded.tokens, updated_at = excluded.updated_at",
             (kh, left, now))
        if secrets.randbelow(100) == 0:           # amortized cleanup keeps the table small under key flooding
            db.x("DELETE FROM rate_buckets WHERE updated_at < ?", (now - SHARED_IDLE_S,))
    return ok


def reset_shared(db: "DB") -> None:
    db.x("DELETE FROM rate_buckets")
