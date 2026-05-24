"""Tests for the link_accounts orchestration layer (main.py)."""

from unittest.mock import AsyncMock, patch, MagicMock

import pytest

from cross_linker_skill.cache import LinkCache
from cross_linker_skill.main import link_accounts


class TestLinkAccountsCacheHit:
    """When cache already has results, workflows should not run."""

    async def test_cache_hit_returns_immediately(self):
        cached = LinkCache(
            github="https://github.com/torvalds",
            linkedin="https://www.linkedin.com/in/linus-torvalds",
            x="https://x.com/toraborvalds",
            reason={"github2linkedin": "social_accounts"},
        )

        with patch("cross_linker_skill.main.get_cache", new_callable=AsyncMock) as mock_get, \
             patch("cross_linker_skill.main.github2other", new_callable=AsyncMock) as mock_wf:
            mock_get.return_value = (cached, True)

            result = await link_accounts("torvalds", source="github", targets=["linkedin", "x"])

            assert result.linkedin == "https://www.linkedin.com/in/linus-torvalds"
            assert result.x == "https://x.com/toraborvalds"
            # Workflow should never be called — cache already has both targets
            mock_wf.assert_not_called()


class TestLinkAccountsRunsWorkflows:
    """When cache misses, workflows run and results are cached."""

    async def test_runs_workflow_and_caches(self):
        fresh_cache = LinkCache(github="https://github.com/torvalds")

        with patch("cross_linker_skill.main.get_cache", new_callable=AsyncMock) as mock_get, \
             patch("cross_linker_skill.main.set_cache", new_callable=AsyncMock) as mock_set, \
             patch("cross_linker_skill.main.github2other", new_callable=AsyncMock) as mock_wf:

            # First call: cache miss for source lookup
            # Second call: cache miss for target URL lookup (inside the found branch)
            target_cache = LinkCache()
            mock_get.side_effect = [
                (fresh_cache, False),
                (target_cache, False),
            ]

            mock_wf.return_value = {
                "status": "found",
                "target_url": "https://www.linkedin.com/in/linus-torvalds",
                "reasoning": "matched via social_accounts",
            }

            result = await link_accounts("torvalds", source="github", targets=["linkedin"])

            assert result.linkedin == "https://www.linkedin.com/in/linus-torvalds"
            assert result.reason.get("github2linkedin") == "matched via social_accounts"
            mock_set.assert_awaited_once()
            mock_wf.assert_awaited_once_with("torvalds", "linkedin")


class TestLinkAccountsWorkflowException:
    """When a workflow raises, the orchestrator should not crash."""

    async def test_workflow_exception_sets_none(self):
        fresh_cache = LinkCache(github="https://github.com/torvalds")

        with patch("cross_linker_skill.main.get_cache", new_callable=AsyncMock) as mock_get, \
             patch("cross_linker_skill.main.set_cache", new_callable=AsyncMock) as mock_set, \
             patch("cross_linker_skill.main.github2other", new_callable=AsyncMock) as mock_wf:

            mock_get.return_value = (fresh_cache, False)
            mock_wf.side_effect = RuntimeError("external API exploded")

            result = await link_accounts("torvalds", source="github", targets=["linkedin"])

            # Should not crash; linkedin should be None (not found, not sentinel)
            assert result.linkedin is None
            assert result.reason.get("github2linkedin") is None
            mock_set.assert_awaited_once()
