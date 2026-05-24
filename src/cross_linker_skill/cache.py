"""
Thread-safe single-file cache for cross-platform account links.

Combines the records + index single-file structure (easy to inspect / debug)
with asyncio-level locking plus an in-memory cache layer.

Storage structure in cache.json:
{
    "records": [
        {
            "linkedin": "...",
            "x": "...",
            "github": "...",
            "reason": { ... },
            "updated_at": "2025-01-01T00:00:00Z"
        }
    ],
    "index": {
        "https://github.com/torvalds": 0,
        "https://x.com/torvalds": 0,
        "https://linkedin.com/in/torvalds": 0
    }
}
"""

import asyncio
import fcntl
import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional, Tuple, Dict, Any

from .settings import cfg
from .log import logger
from .metrics import metrics
from .utils.normalize import normalize_url

_lock = asyncio.Lock()
_store_cache: Optional[Dict[str, Any]] = None

CACHE_TTL_SECONDS = int(os.environ.get("CACHE_TTL_SECONDS", str(7 * 24 * 3600)))
NOT_FOUND_TTL_SECONDS = int(os.environ.get("NOT_FOUND_TTL_SECONDS", str(24 * 3600)))
MAX_CACHE_RECORDS = int(os.environ.get("MAX_CACHE_RECORDS", "10000"))
COMPACT_EVERY_N_WRITES = int(os.environ.get("COMPACT_EVERY_N_WRITES", "50"))

_NOT_FOUND_SENTINEL = "__not_found__"
_write_count = 0


def _cache_file() -> Path:
    return cfg.cache_dir / "cache.json"


def _load_store_sync() -> Dict[str, Any]:
    """Load the store from disk (blocking I/O). Caller must hold _lock."""
    global _store_cache
    if _store_cache is not None:
        return _store_cache

    path = _cache_file()
    if path.exists():
        try:
            with open(path, "r", encoding="utf-8") as f:
                fcntl.flock(f, fcntl.LOCK_SH)
                try:
                    store = json.load(f)
                finally:
                    fcntl.flock(f, fcntl.LOCK_UN)
            _store_cache = store
            return store
        except Exception:
            logger.warning("corrupt cache file, starting fresh", extra={"file": str(path)})

    store: Dict[str, Any] = {"records": [], "index": {}}
    _store_cache = store
    return store


def _save_store_sync(store: Dict[str, Any]) -> None:
    """Persist the store to disk with an exclusive file lock (blocking I/O)."""
    path = _cache_file()
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    try:
        with open(tmp, "w", encoding="utf-8") as f:
            fcntl.flock(f, fcntl.LOCK_EX)
            try:
                json.dump(store, f, ensure_ascii=False)
                f.flush()
                os.fsync(f.fileno())
            finally:
                fcntl.flock(f, fcntl.LOCK_UN)
        tmp.replace(path)
        global _store_cache
        _store_cache = store
    except Exception:
        logger.exception("failed to save cache")
        if tmp.exists():
            tmp.unlink(missing_ok=True)


async def _load_store() -> Dict[str, Any]:
    """Load store, avoiding thread dispatch when in-memory cache is warm."""
    if _store_cache is not None:
        return _store_cache
    return await asyncio.to_thread(_load_store_sync)


def _is_expired(record: Dict[str, Any]) -> bool:
    """Check if a cache record has expired based on its updated_at timestamp."""
    updated_at = record.get("updated_at")
    if not updated_at:
        return False
    try:
        ts = datetime.fromisoformat(updated_at)
        age = (datetime.now(timezone.utc) - ts).total_seconds()
    except (ValueError, TypeError):
        return False

    has_any_found = any(
        record.get(p, "").startswith("http")
        for p in ("github", "linkedin", "x")
        if record.get(p)
    )
    ttl = CACHE_TTL_SECONDS if has_any_found else NOT_FOUND_TTL_SECONDS
    return age > ttl


class LinkCache:
    """In-memory representation of a single cross-platform identity record."""

    def __init__(
        self,
        github: Optional[str] = None,
        linkedin: Optional[str] = None,
        x: Optional[str] = None,
        reason: Optional[Dict] = None,
        updated_at: Optional[str] = None,
    ):
        self.github = github
        self.linkedin = linkedin
        self.x = x
        self.reason: Dict = reason or {}
        self.updated_at = updated_at or datetime.now(timezone.utc).isoformat()

    # ── helpers ──────────────────────────────────────

    def set_var(self, platform: str, value: Optional[str]) -> None:
        setattr(self, platform.lower(), value)

    def set_reason(self, key: str, value) -> None:
        self.reason[key] = value

    def is_found(self, platform: str) -> bool:
        val = getattr(self, platform.lower(), None)
        return val is not None and val != _NOT_FOUND_SENTINEL

    def is_confirmed_not_found(self, platform: str) -> bool:
        return getattr(self, platform.lower(), None) == _NOT_FOUND_SENTINEL

    def mark_not_found(self, platform: str) -> None:
        setattr(self, platform.lower(), _NOT_FOUND_SENTINEL)

    def update(self, other: "LinkCache") -> None:
        """Merge *other* into self without overwriting existing non-None values."""
        for attr in ("github", "linkedin", "x"):
            if getattr(self, attr) is None and getattr(other, attr) is not None:
                setattr(self, attr, getattr(other, attr))
        for k, v in other.reason.items():
            self.reason.setdefault(k, v)

    # ── serialization ────────────────────────────────

    def to_dict(self) -> Dict[str, Any]:
        return {
            "github": self.github,
            "linkedin": self.linkedin,
            "x": self.x,
            "reason": self.reason,
            "updated_at": self.updated_at,
        }

    def to_public_dict(self) -> Dict[str, Any]:
        """Like to_dict but replaces sentinel values with None."""
        d = self.to_dict()
        for p in ("github", "linkedin", "x"):
            if d.get(p) == _NOT_FOUND_SENTINEL:
                d[p] = None
        return d

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "LinkCache":
        return cls(
            github=d.get("github"),
            linkedin=d.get("linkedin"),
            x=d.get("x"),
            reason=d.get("reason", {}),
            updated_at=d.get("updated_at"),
        )


# ── public API ───────────────────────────────────────


async def get_cache(platform: str, identifier: str) -> Tuple[LinkCache, bool]:
    """Look up a cached record by platform + URL (async, thread-safe)."""
    async with _lock:
        store = await _load_store()
        norm = normalize_url(identifier)

        if norm in store["index"]:
            idx = store["index"][norm]
            record = store["records"][idx]
            if _is_expired(record):
                metrics.inc("cache.expired")
                # fall through to miss
            else:
                metrics.inc("cache.hit")
                return LinkCache.from_dict(record), True

    metrics.inc("cache.miss")
    cache = LinkCache()
    cache.set_var(platform.lower(), identifier)
    return cache, False


async def set_cache(cache: LinkCache) -> None:
    """Save a record and update all index entries (async, thread-safe)."""
    global _write_count

    cache.updated_at = datetime.now(timezone.utc).isoformat()

    async with _lock:
        store = await _load_store()

        idx = None
        for platform in ("github", "linkedin", "x"):
            value = getattr(cache, platform)
            if value and value != _NOT_FOUND_SENTINEL:
                norm = normalize_url(value)
                if norm in store["index"]:
                    idx = store["index"][norm]
                    break

        record = cache.to_dict()
        if idx is None:
            idx = len(store["records"])
            store["records"].append(record)
        else:
            store["records"][idx] = record

        for platform in ("github", "linkedin", "x"):
            value = getattr(cache, platform)
            if value and value != _NOT_FOUND_SENTINEL:
                store["index"][normalize_url(value)] = idx

        await asyncio.to_thread(_save_store_sync, store)
        _write_count += 1
        needs_compact = _write_count >= COMPACT_EVERY_N_WRITES

    if needs_compact:
        await compact()


async def compact() -> None:
    """Remove expired records and enforce MAX_CACHE_RECORDS limit.

    - Drops all records where ``_is_expired()`` is True.
    - If remaining records exceed ``MAX_CACHE_RECORDS``, keeps the most
      recently updated ones (LRU eviction by ``updated_at``).
    - Rebuilds the index from scratch after filtering.
    - Persists the compacted store to disk.
    """
    global _write_count

    async with _lock:
        store = await _load_store()
        original_count = len(store["records"])

        # 1. Remove expired records
        live = [r for r in store["records"] if not _is_expired(r)]

        # 2. Enforce max_records — keep most recent
        if len(live) > MAX_CACHE_RECORDS:
            live.sort(key=lambda r: r.get("updated_at", ""), reverse=True)
            live = live[:MAX_CACHE_RECORDS]

        # 3. Rebuild index
        new_index: Dict[str, int] = {}
        for idx, record in enumerate(live):
            for platform in ("github", "linkedin", "x"):
                value = record.get(platform)
                if value and value != _NOT_FOUND_SENTINEL:
                    new_index[normalize_url(value)] = idx

        compacted_store = {"records": live, "index": new_index}
        await asyncio.to_thread(_save_store_sync, compacted_store)
        _write_count = 0

        removed = original_count - len(live)
        if removed > 0:
            logger.info(
                "cache compacted",
                extra={"removed": removed, "remaining": len(live)},
            )
            metrics.inc("cache.compact.removed", removed)
        metrics.inc("cache.compact.runs")
