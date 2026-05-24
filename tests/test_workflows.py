"""Integration tests for the 6 cross-platform linking workflows.

Each workflow gets 3 tests:
  - happy path (fast path to status="found")
  - source user does not exist / invalid
  - error / not_found fallback
"""

from unittest.mock import AsyncMock, patch, MagicMock

import pytest


# ---------------------------------------------------------------------------
# Helpers — reusable mock return values
# ---------------------------------------------------------------------------

def _github_user(login="torvalds", name="Linus Torvalds"):
    return {
        "login": login,
        "name": name,
        "bio": "Linux kernel creator",
        "location": "Portland, OR",
        "blog": "",
        "html_url": f"https://github.com/{login}",
        "followers": 200000,
        "following": 0,
        "public_repos": 10,
    }


def _x_user(username="torvalds", name="Linus Torvalds"):
    """Return the dict that get_x_user() returns (the inner 'data' object)."""
    return {
        "id": "12345",
        "username": username,
        "name": name,
        "description": "Linux kernel creator",
        "location": "Portland, OR",
        "url": "",
        "public_metrics": {
            "followers_count": 1000,
            "following_count": 50,
            "tweet_count": 100,
        },
        "entities": {},
    }


def _brainstorm_hints(
    possible_usernames=None,
    identity_keywords=None,
    possible_search_queries=None,
    identity_hints=None,
):
    """Return a MagicMock matching GitHubSearchHints / XSearchHints shape."""
    return MagicMock(
        possible_usernames=possible_usernames or [],
        identity_keywords=identity_keywords or [],
        possible_search_queries=possible_search_queries or [],
        identity_hints=identity_hints or {},
    )


# ---------------------------------------------------------------------------
# github → linkedin
# ---------------------------------------------------------------------------

class TestGithub2LinkedIn:

    @pytest.mark.asyncio
    async def test_g2l_found_via_social_accounts(self):
        """social_accounts returns a LinkedIn URL → immediate found."""
        with (
            patch("cross_linker_skill.github2linkedin.g2l_enrich.get_github_user", new_callable=AsyncMock) as m_user,
            patch("cross_linker_skill.github2linkedin.g2l_enrich.get_user_repos", new_callable=AsyncMock) as m_repos,
            patch("cross_linker_skill.github2linkedin.g2l_enrich.get_user_social_accounts", new_callable=AsyncMock) as m_social,
            patch("cross_linker_skill.github2linkedin.g2l_enrich.get_user_readme", new_callable=AsyncMock) as m_readme,
        ):
            m_user.return_value = _github_user()
            m_repos.return_value = [{"name": "linux", "description": "Linux kernel", "stargazers_count": 100000}]
            m_social.return_value = [
                {"provider": "linkedin", "url": "https://www.linkedin.com/in/linustorvalds"}
            ]
            m_readme.return_value = ""

            from cross_linker_skill.github2linkedin.g2l_enrich import find_linkedin_from_github
            result = await find_linkedin_from_github("torvalds")

        assert result["status"] == "found"
        assert "linkedin.com" in result["linkedin_url"]
        assert result["confidence"] == "high"

    @pytest.mark.asyncio
    async def test_g2l_user_not_exist(self):
        """GitHub user does not exist → user_not_exist."""
        with patch("cross_linker_skill.github2linkedin.g2l_enrich.get_github_user", new_callable=AsyncMock) as m_user:
            m_user.return_value = None

            from cross_linker_skill.github2linkedin.g2l_enrich import find_linkedin_from_github
            result = await find_linkedin_from_github("nonexistent_user_xyz")

        assert result["status"] == "user_not_exist"

    @pytest.mark.asyncio
    async def test_g2l_not_found(self):
        """All steps fail → not_found."""
        with (
            patch("cross_linker_skill.github2linkedin.g2l_enrich.get_github_user", new_callable=AsyncMock) as m_user,
            patch("cross_linker_skill.github2linkedin.g2l_enrich.get_user_repos", new_callable=AsyncMock) as m_repos,
            patch("cross_linker_skill.github2linkedin.g2l_enrich.get_user_social_accounts", new_callable=AsyncMock) as m_social,
            patch("cross_linker_skill.github2linkedin.g2l_enrich.get_user_readme", new_callable=AsyncMock) as m_readme,
            patch("cross_linker_skill.github2linkedin.g2l_enrich.extract_search_hints", new_callable=AsyncMock) as m_hints,
            patch("cross_linker_skill.github2linkedin.g2l_enrich.search_google", new_callable=AsyncMock) as m_google,
            patch("cross_linker_skill.github2linkedin.g2l_enrich.filter_linkedin_profiles") as m_filter,
        ):
            m_user.return_value = _github_user()
            m_repos.return_value = []
            m_social.return_value = []  # no social accounts
            m_readme.return_value = ""
            m_hints.return_value = MagicMock(
                possible_names=["Linus Torvalds"],
                possible_search_queries=[],
            )
            m_google.return_value = []
            m_filter.return_value = []

            from cross_linker_skill.github2linkedin.g2l_enrich import find_linkedin_from_github
            result = await find_linkedin_from_github("torvalds")

        assert result["status"] == "not_found"


# ---------------------------------------------------------------------------
# github → x
# ---------------------------------------------------------------------------

class TestGithub2X:

    @pytest.mark.asyncio
    async def test_g2x_found_via_twitter_username(self):
        """GitHub REST user twitter_username → immediate found without extra social API."""
        with (
            patch("cross_linker_skill.github2x.g2x.get_github_user", new_callable=AsyncMock) as m_user,
            patch("cross_linker_skill.github2x.g2x.get_user_repos", new_callable=AsyncMock) as m_repos,
            patch("cross_linker_skill.github2x.g2x.get_user_readme", new_callable=AsyncMock) as m_readme,
        ):
            user = _github_user()
            user["twitter_username"] = "torvalds"
            m_user.return_value = user
            m_repos.return_value = []
            m_readme.return_value = ""

            from cross_linker_skill.github2x.g2x import find_x_from_github
            result = await find_x_from_github("torvalds")

        assert result["status"] == "found"
        assert result["x_url"] == "https://x.com/torvalds"
        assert "twitter_username" in result["reasoning"]
        m_repos.assert_not_called()
        m_readme.assert_not_called()

    @pytest.mark.asyncio
    async def test_g2x_user_not_exist(self):
        with patch("cross_linker_skill.github2x.g2x.get_github_user", new_callable=AsyncMock) as m_user:
            m_user.return_value = None

            from cross_linker_skill.github2x.g2x import find_x_from_github
            result = await find_x_from_github("nonexistent_user_xyz")

        assert result["status"] == "user_not_exist"

    @pytest.mark.asyncio
    async def test_g2x_not_found(self):
        with (
            patch("cross_linker_skill.github2x.g2x.get_github_user", new_callable=AsyncMock) as m_user,
            patch("cross_linker_skill.github2x.g2x.get_user_repos", new_callable=AsyncMock) as m_repos,
            patch("cross_linker_skill.github2x.g2x.get_user_readme", new_callable=AsyncMock) as m_readme,
            patch("cross_linker_skill.github2x.g2x.crawl_multiple_pages_via_scrape_do", new_callable=AsyncMock) as m_crawl,
            patch("cross_linker_skill.github2x.g2x.extract_search_hints", new_callable=AsyncMock) as m_hints,
            patch("cross_linker_skill.github2x.g2x.search_x_users", new_callable=AsyncMock) as m_search,
        ):
            m_user.return_value = _github_user()
            m_repos.return_value = []
            m_readme.return_value = ""
            m_crawl.return_value = []
            m_hints.return_value = MagicMock(
                possible_names=["Linus Torvalds"],
                possible_search_queries=[],
            )
            m_search.return_value = []

            from cross_linker_skill.github2x.g2x import find_x_from_github
            result = await find_x_from_github("torvalds")

        assert result["status"] == "not_found"

    @pytest.mark.asyncio
    async def test_g2x_found_via_scrape_do_external_url(self):
        """Step 3 uses Scrape.do page crawl and returns when a personal page contains X."""
        with (
            patch("cross_linker_skill.github2x.g2x.get_github_user", new_callable=AsyncMock) as m_user,
            patch("cross_linker_skill.github2x.g2x.get_user_repos", new_callable=AsyncMock) as m_repos,
            patch("cross_linker_skill.github2x.g2x.get_user_readme", new_callable=AsyncMock) as m_readme,
            patch("cross_linker_skill.github2x.g2x.crawl_multiple_pages_via_scrape_do", new_callable=AsyncMock) as m_crawl,
        ):
            user = _github_user()
            user["blog"] = "https://example.com"
            m_user.return_value = user
            m_repos.return_value = []
            m_readme.return_value = ""
            m_crawl.return_value = [
                {
                    "url": "https://example.com",
                    "text": "hello",
                    "x_url": "https://x.com/torvalds",
                    "external_urls": ["https://x.com/torvalds"],
                    "crawler": "scrape_do",
                }
            ]

            from cross_linker_skill.github2x.g2x import find_x_from_github
            result = await find_x_from_github("torvalds")

        assert result["status"] == "found"
        assert result["x_url"] == "https://x.com/torvalds"
        assert result["confidence"] == "high"
        m_crawl.assert_called_once()
        m_repos.assert_not_called()


# ---------------------------------------------------------------------------
# linkedin → github
# ---------------------------------------------------------------------------

class TestLinkedIn2GitHub:

    @pytest.mark.asyncio
    async def test_l2g_found_via_text_regex(self):
        """LinkedIn data text contains a GitHub URL → found via regex extraction."""
        linkedin_data = {
            "_source": "scrape_do",
            "name": "Linus Torvalds",
            "headline": "Linux kernel creator",
            "summary": "Check out my work at https://github.com/torvalds",
            "experience": [],
            "education": [],
        }
        with (
            patch("cross_linker_skill.linkedin2github.l2g.get_linkedin_user_data", new_callable=AsyncMock) as m_data,
            patch("cross_linker_skill.linkedin2github.l2g.scrape_linkedin_page", new_callable=AsyncMock) as m_scrape,
            patch("cross_linker_skill.linkedin2github.l2g.analyze_linkedin_profile", new_callable=AsyncMock) as m_analyze,
        ):
            m_data.return_value = linkedin_data
            m_scrape.return_value = None
            m_analyze.return_value = MagicMock(
                name="Linus Torvalds",
                headline="Linux kernel creator",
                possible_github_usernames=["torvalds"],
                model_dump=lambda: {"name": "Linus Torvalds"},
                build_profile_text=lambda: "Linus Torvalds - Linux kernel creator",
            )

            from cross_linker_skill.linkedin2github.l2g import find_github_from_linkedin
            result = await find_github_from_linkedin("https://www.linkedin.com/in/linustorvalds")

        assert result["status"] == "found"
        assert result["github_username"] == "torvalds"
        assert result["confidence"] == "high"

    @pytest.mark.asyncio
    async def test_l2g_linkedin_data_unavailable(self):
        """Both data sources return None, LLM + search also empty → not_found."""
        with (
            patch("cross_linker_skill.linkedin2github.l2g.get_linkedin_user_data", new_callable=AsyncMock) as m_data,
            patch("cross_linker_skill.linkedin2github.l2g.scrape_linkedin_page", new_callable=AsyncMock) as m_scrape,
            patch("cross_linker_skill.linkedin2github.l2g.brainstorm_github_candidates", new_callable=AsyncMock) as m_brain,
            patch("cross_linker_skill.linkedin2github.l2g.search_github_users", new_callable=AsyncMock) as m_search,
            patch("cross_linker_skill.linkedin2github.l2g.search_google", new_callable=AsyncMock) as m_google,
        ):
            m_data.return_value = None
            m_scrape.return_value = None
            m_brain.return_value = _brainstorm_hints()
            m_search.return_value = []
            m_google.return_value = []

            from cross_linker_skill.linkedin2github.l2g import find_github_from_linkedin
            result = await find_github_from_linkedin("https://www.linkedin.com/in/linustorvalds")

        assert result["status"] == "not_found"

    @pytest.mark.asyncio
    async def test_l2g_not_found(self):
        """LinkedIn data exists but no GitHub match found → not_found."""
        linkedin_data = {
            "_source": "scrape_do",
            "name": "John Doe",
            "headline": "Marketing Manager",
            "summary": "I work in marketing.",
            "experience": [],
            "education": [],
        }
        with (
            patch("cross_linker_skill.linkedin2github.l2g.get_linkedin_user_data", new_callable=AsyncMock) as m_data,
            patch("cross_linker_skill.linkedin2github.l2g.scrape_linkedin_page", new_callable=AsyncMock) as m_scrape,
            patch("cross_linker_skill.linkedin2github.l2g.analyze_linkedin_profile", new_callable=AsyncMock) as m_analyze,
            patch("cross_linker_skill.linkedin2github.l2g.brainstorm_github_candidates", new_callable=AsyncMock) as m_brain,
            patch("cross_linker_skill.linkedin2github.l2g.search_github_users", new_callable=AsyncMock) as m_search,
            patch("cross_linker_skill.linkedin2github.l2g.search_google", new_callable=AsyncMock) as m_google,
        ):
            m_data.return_value = linkedin_data
            m_scrape.return_value = None
            m_analyze.return_value = MagicMock(
                name="John Doe",
                headline="Marketing Manager",
                possible_github_usernames=[],
                model_dump=lambda: {"name": "John Doe"},
                build_profile_text=lambda: "John Doe - Marketing Manager",
            )
            m_brain.return_value = _brainstorm_hints()
            m_search.return_value = []
            m_google.return_value = []

            from cross_linker_skill.linkedin2github.l2g import find_github_from_linkedin
            result = await find_github_from_linkedin("https://www.linkedin.com/in/john-doe")

        assert result["status"] == "not_found"


# ---------------------------------------------------------------------------
# linkedin → x
# ---------------------------------------------------------------------------

class TestLinkedIn2X:

    @pytest.mark.asyncio
    async def test_l2x_rejects_unsupported_linkedin_url(self):
        """Unsupported URLs should stop before database or scraper calls."""
        with (
            patch("cross_linker_skill.linkedin2x.l2x.get_linkedin_user_data", new_callable=AsyncMock) as m_data,
            patch("cross_linker_skill.linkedin2x.l2x.scrape_linkedin_page", new_callable=AsyncMock) as m_scrape,
        ):
            from cross_linker_skill.linkedin2x.l2x import find_x_from_linkedin
            result = await find_x_from_linkedin("https://github.com/torvalds")

        assert result["status"] == "linkedin_not_exist"
        assert result["x_username"] is None
        assert "not a supported profile/company URL" in result["reasoning"]
        m_data.assert_not_called()
        m_scrape.assert_not_called()

    @pytest.mark.asyncio
    async def test_l2x_accepts_linkedin_company_url(self):
        """LinkedIn company URLs are valid inputs for the downstream lookup."""
        with (
            patch("cross_linker_skill.linkedin2x.l2x.get_linkedin_user_data", new_callable=AsyncMock) as m_data,
            patch("cross_linker_skill.linkedin2x.l2x.scrape_linkedin_page", new_callable=AsyncMock) as m_scrape,
            patch("cross_linker_skill.linkedin2x.l2x.brainstorm_x_candidates", new_callable=AsyncMock) as m_brain,
            patch("cross_linker_skill.linkedin2x.l2x.search_x_profiles_via_api", new_callable=AsyncMock) as m_search,
        ):
            m_data.return_value = None
            m_scrape.return_value = None
            m_brain.return_value = _brainstorm_hints()
            m_search.return_value = ([], [])

            from cross_linker_skill.linkedin2x.l2x import find_x_from_linkedin
            result = await find_x_from_linkedin("https://www.linkedin.com/company/openai/")

        assert result["status"] == "not_found"
        m_data.assert_called_once()

    @pytest.mark.asyncio
    async def test_l2x_found_via_text_handle(self):
        """LinkedIn data contains an X handle in text → found via text extraction."""
        linkedin_data = {
            "_source": "scrape_do",
            "name": "Linus Torvalds",
            "headline": "Linux kernel creator",
            "summary": "Follow me on https://x.com/torvalds",
            "experience": [],
            "education": [],
        }
        with (
            patch("cross_linker_skill.linkedin2x.l2x.get_linkedin_user_data", new_callable=AsyncMock) as m_data,
            patch("cross_linker_skill.linkedin2x.l2x.scrape_linkedin_page", new_callable=AsyncMock) as m_scrape,
            patch("cross_linker_skill.linkedin2x.l2x.analyze_linkedin_profile", new_callable=AsyncMock) as m_analyze,
            patch("cross_linker_skill.linkedin2x.l2x.verify_x_candidates", new_callable=AsyncMock) as m_verify,
        ):
            m_data.return_value = linkedin_data
            m_scrape.return_value = None
            m_analyze.return_value = MagicMock(
                name="Linus Torvalds",
                headline="Linux kernel creator",
                possible_x_handles=["torvalds"],
                model_dump=lambda: {"name": "Linus Torvalds"},
                build_profile_text=lambda: "Linus Torvalds - Linux kernel creator",
            )
            # verify_x_candidates returns a match result
            m_verify.return_value = MagicMock(
                matched_handle="torvalds",
                confidence="high",
                reasoning="Profile match",
            )

            from cross_linker_skill.linkedin2x.l2x import find_x_from_linkedin
            result = await find_x_from_linkedin("https://www.linkedin.com/in/linustorvalds")

        assert result["status"] == "found"
        assert result["x_username"] is not None

    @pytest.mark.asyncio
    async def test_l2x_linkedin_data_unavailable(self):
        """Both data sources return None, LLM + search also empty → not_found."""
        with (
            patch("cross_linker_skill.linkedin2x.l2x.get_linkedin_user_data", new_callable=AsyncMock) as m_data,
            patch("cross_linker_skill.linkedin2x.l2x.scrape_linkedin_page", new_callable=AsyncMock) as m_scrape,
            patch("cross_linker_skill.linkedin2x.l2x.brainstorm_x_candidates", new_callable=AsyncMock) as m_brain,
            patch("cross_linker_skill.linkedin2x.l2x.search_x_profiles_via_api", new_callable=AsyncMock) as m_search,
        ):
            m_data.return_value = None
            m_scrape.return_value = None
            m_brain.return_value = _brainstorm_hints()
            m_search.return_value = ([], [])  # (results, tried_usernames)

            from cross_linker_skill.linkedin2x.l2x import find_x_from_linkedin
            result = await find_x_from_linkedin("https://www.linkedin.com/in/linustorvalds")

        assert result["status"] == "not_found"

    @pytest.mark.asyncio
    async def test_l2x_not_found(self):
        """LinkedIn data exists but no X match → not_found."""
        linkedin_data = {
            "_source": "scrape_do",
            "name": "John Doe",
            "headline": "Marketing Manager",
            "summary": "I work in marketing.",
            "experience": [],
            "education": [],
        }
        with (
            patch("cross_linker_skill.linkedin2x.l2x.get_linkedin_user_data", new_callable=AsyncMock) as m_data,
            patch("cross_linker_skill.linkedin2x.l2x.scrape_linkedin_page", new_callable=AsyncMock) as m_scrape,
            patch("cross_linker_skill.linkedin2x.l2x.analyze_linkedin_profile", new_callable=AsyncMock) as m_analyze,
            patch("cross_linker_skill.linkedin2x.l2x.brainstorm_x_candidates", new_callable=AsyncMock) as m_brain,
            patch("cross_linker_skill.linkedin2x.l2x.search_x_profiles_via_api", new_callable=AsyncMock) as m_search,
        ):
            m_data.return_value = linkedin_data
            m_scrape.return_value = None
            m_analyze.return_value = MagicMock(
                name="John Doe",
                headline="Marketing Manager",
                possible_x_handles=[],
                model_dump=lambda: {"name": "John Doe"},
                build_profile_text=lambda: "John Doe - Marketing Manager",
            )
            m_brain.return_value = _brainstorm_hints()
            m_search.return_value = ([], [])  # (results, tried_usernames)

            from cross_linker_skill.linkedin2x.l2x import find_x_from_linkedin
            result = await find_x_from_linkedin("https://www.linkedin.com/in/john-doe")

        assert result["status"] == "not_found"


# ---------------------------------------------------------------------------
# x → github
# ---------------------------------------------------------------------------

class TestX2GitHub:

    @pytest.mark.asyncio
    async def test_x2g_found_via_bio_url(self):
        """X bio contains a GitHub URL → immediate found."""
        user_data = _x_user()
        user_data["description"] = "Linux kernel creator. https://github.com/torvalds"

        with (
            patch("cross_linker_skill.x2github.x2github.get_x_user", new_callable=AsyncMock) as m_user,
            patch("cross_linker_skill.x2github.x2github.get_x_user_tweets", new_callable=AsyncMock) as m_tweets,
        ):
            m_user.return_value = user_data
            m_tweets.return_value = []

            from cross_linker_skill.x2github.x2github import find_github_from_x
            result = await find_github_from_x("torvalds")

        assert result["status"] == "found"
        assert "github.com/torvalds" in result["github_url"]
        assert result["confidence"] == "high"

    @pytest.mark.asyncio
    async def test_x2g_user_not_exist(self):
        with patch("cross_linker_skill.x2github.x2github.get_x_user", new_callable=AsyncMock) as m_user:
            m_user.return_value = None

            from cross_linker_skill.x2github.x2github import find_github_from_x
            result = await find_github_from_x("nonexistent_user_xyz")

        assert result["status"] == "user_not_exist"

    @pytest.mark.asyncio
    async def test_x2g_api_error(self):
        from cross_linker_skill.utils.x_api import XApiError

        with patch("cross_linker_skill.x2github.x2github.get_x_user", new_callable=AsyncMock) as m_user:
            m_user.side_effect = XApiError(429, "rate limited")

            from cross_linker_skill.x2github.x2github import find_github_from_x
            result = await find_github_from_x("torvalds")

        assert result["status"] == "api_error"


# ---------------------------------------------------------------------------
# x → linkedin
# ---------------------------------------------------------------------------

class TestX2LinkedIn:

    @pytest.mark.asyncio
    async def test_x2l_found_via_search(self):
        """Google search finds LinkedIn profile, LLM confirms match."""
        user_data = _x_user()

        with (
            patch("cross_linker_skill.x2linkedin.x2linkedin.fetch_x_profile_via_scrape_do", new_callable=AsyncMock) as m_fetch,
            patch("cross_linker_skill.x2linkedin.x2linkedin.extract_linkedin_hints_from_x", new_callable=AsyncMock) as m_hints,
            patch("cross_linker_skill.x2linkedin.x2linkedin.search_google", new_callable=AsyncMock) as m_google,
            patch("cross_linker_skill.x2linkedin.x2linkedin.filter_linkedin_profiles") as m_filter,
            patch("cross_linker_skill.x2linkedin.x2linkedin.judge_linkedin_match_from_x", new_callable=AsyncMock) as m_judge,
            patch("cross_linker_skill.x2linkedin.x2linkedin.find_serper_item_by_url") as m_find_item,
            patch("cross_linker_skill.x2linkedin.x2linkedin.name_profile_from_serper_item") as m_name_profile,
        ):
            m_fetch.return_value = ("ok", {"user": user_data, "posts": [], "html": ""})
            m_hints.return_value = MagicMock(
                possible_names=["Linus Torvalds"],
            )
            linkedin_result = {"link": "https://www.linkedin.com/in/linustorvalds", "title": "Linus Torvalds", "snippet": "Linux kernel creator"}
            m_google.return_value = [linkedin_result]
            m_filter.return_value = [linkedin_result]
            m_judge.return_value = MagicMock(
                is_match=True,
                confidence="high",
                linkedin_url="https://www.linkedin.com/in/linustorvalds",
                reasoning="Strong match",
                name="Linus Torvalds",
                profile="Linux kernel creator",
            )
            m_find_item.return_value = linkedin_result
            m_name_profile.return_value = ("Linus Torvalds", "Linux kernel creator")

            from cross_linker_skill.x2linkedin.x2linkedin import find_linkedin_from_x
            result = await find_linkedin_from_x("torvalds")

        assert result["status"] == "found"
        assert "linkedin.com" in (result.get("linkedin_url") or "")

    @pytest.mark.asyncio
    async def test_x2l_user_not_exist(self):
        with patch("cross_linker_skill.x2linkedin.x2linkedin.fetch_x_profile_via_scrape_do", new_callable=AsyncMock) as m_fetch:
            m_fetch.return_value = ("not_exist", None)

            from cross_linker_skill.x2linkedin.x2linkedin import find_linkedin_from_x
            result = await find_linkedin_from_x("nonexistent_user_xyz")

        assert result["status"] == "user_not_exist"

    @pytest.mark.asyncio
    async def test_x2l_api_error(self):
        with patch("cross_linker_skill.x2linkedin.x2linkedin.fetch_x_profile_via_scrape_do", new_callable=AsyncMock) as m_fetch:
            m_fetch.return_value = ("api_error", None)

            from cross_linker_skill.x2linkedin.x2linkedin import find_linkedin_from_x
            result = await find_linkedin_from_x("torvalds")

        assert result["status"] == "api_error"
