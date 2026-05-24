"""Tests for cache module."""
import json
import os
import sys
from datetime import datetime, timezone, timedelta
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

os.environ.setdefault("SCRAPE_DO_TOKEN", "test")
os.environ.setdefault("X_API_BEARER_TOKEN", "test")
os.environ.setdefault("SERPERAPI_KEY", "test")
os.environ.setdefault("CRAWL_API_URL", "http://localhost")
os.environ.setdefault("CRAWL_API_TOKEN", "test")
os.environ.setdefault("OPENROUTER_API_KEY", "test")

from cross_linker_skill.cache import (
    LinkCache,
    get_cache,
    set_cache,
    compact,
    _NOT_FOUND_SENTINEL,
    _lock,
    MAX_CACHE_RECORDS,
)
import cross_linker_skill.cache as cache_mod


@pytest.fixture(autouse=True)
def _reset_cache(tmp_path):
    """Reset in-memory cache and point to temp dir."""
    cache_mod._store_cache = None
    cache_mod._write_count = 0
    original_dir = cache_mod.cfg.cache_dir
    object.__setattr__(cache_mod.cfg, "cache_dir", tmp_path)
    yield
    cache_mod._store_cache = None
    cache_mod._write_count = 0


class TestLinkCache:
    def test_is_found(self):
        c = LinkCache(github="https://github.com/torvalds")
        assert c.is_found("github") is True
        assert c.is_found("linkedin") is False

    def test_mark_not_found(self):
        c = LinkCache()
        c.mark_not_found("linkedin")
        assert c.is_confirmed_not_found("linkedin") is True
        assert c.is_found("linkedin") is False

    def test_to_public_dict_hides_sentinel(self):
        c = LinkCache(github="https://github.com/torvalds")
        c.mark_not_found("linkedin")
        d = c.to_public_dict()
        assert d["github"] == "https://github.com/torvalds"
        assert d["linkedin"] is None

    def test_roundtrip(self):
        c = LinkCache(
            github="https://github.com/torvalds",
            linkedin="https://www.linkedin.com/in/linus-torvalds",
            reason={"github2linkedin": "test"},
        )
        d = c.to_dict()
        c2 = LinkCache.from_dict(d)
        assert c2.github == c.github
        assert c2.linkedin == c.linkedin
        assert c2.reason == c.reason

    def test_update_does_not_overwrite(self):
        c1 = LinkCache(github="https://github.com/a")
        c2 = LinkCache(github="https://github.com/b", linkedin="https://www.linkedin.com/in/b")
        c1.update(c2)
        assert c1.github == "https://github.com/a"
        assert c1.linkedin == "https://www.linkedin.com/in/b"


@pytest.mark.asyncio
class TestCacheStorage:
    async def test_set_and_get(self):
        c = LinkCache(github="https://github.com/torvalds")
        c.set_reason("test", "reason")
        await set_cache(c)

        loaded, found = await get_cache("github", "https://github.com/torvalds")
        assert found is True
        assert loaded.github == "https://github.com/torvalds"

    async def test_miss(self):
        _, found = await get_cache("github", "https://github.com/nonexistent")
        assert found is False

    async def test_ttl_expiration(self):
        c = LinkCache(github="https://github.com/old")
        await set_cache(c)
        # Manually backdate the record to simulate expiration
        old_ts = (datetime.now(timezone.utc) - timedelta(days=400)).isoformat()
        cache_mod._store_cache["records"][0]["updated_at"] = old_ts

        _, found = await get_cache("github", "https://github.com/old")
        assert found is False


@pytest.mark.asyncio
class TestCompact:
    async def test_compact_removes_expired(self):
        # Insert a record and backdate it
        c = LinkCache(github="https://github.com/expired-user")
        await set_cache(c)
        old_ts = (datetime.now(timezone.utc) - timedelta(days=400)).isoformat()
        cache_mod._store_cache["records"][0]["updated_at"] = old_ts

        # Insert a fresh record
        c2 = LinkCache(github="https://github.com/fresh-user")
        await set_cache(c2)

        await compact()

        assert len(cache_mod._store_cache["records"]) == 1
        assert cache_mod._store_cache["records"][0]["github"] == "https://github.com/fresh-user"

    async def test_compact_enforces_max_records(self):
        original_max = cache_mod.MAX_CACHE_RECORDS
        cache_mod.MAX_CACHE_RECORDS = 2
        try:
            for i in range(5):
                c = LinkCache(github=f"https://github.com/user{i}")
                await set_cache(c)

            await compact()

            assert len(cache_mod._store_cache["records"]) <= 2
        finally:
            cache_mod.MAX_CACHE_RECORDS = original_max

    async def test_compact_rebuilds_index(self):
        c1 = LinkCache(github="https://github.com/a", linkedin="https://www.linkedin.com/in/a")
        await set_cache(c1)
        c2 = LinkCache(github="https://github.com/b")
        await set_cache(c2)

        await compact()

        store = cache_mod._store_cache
        # All index entries should point to valid record indices
        for url, idx in store["index"].items():
            assert 0 <= idx < len(store["records"])
