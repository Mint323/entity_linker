#!/usr/bin/env python3
"""Normalize LinkedIn URLs in linkedin_profiles_summary.json to https://www.linkedin.com/..."""

from __future__ import annotations

import re
from urllib.parse import urlparse, urlunparse

# Trailing locale segment on profile URLs (e.g. /in/name/en -> /in/name)
_LOCALE_SUFFIX = frozenset(
    "en es fr de pt it nl pl ru ja ko zh tr ar hi cs da no sv fi ro uk el id vi th ms".split()
)

# GitHub URL / general HTTP URL extraction (e.g. cross_linker linkedin2github)
# ``https?://`` 后排除 ``api.`` ``gist.`` 等子域，否则 ``api.github.com/users/...`` 会误匹配主站 ``github.com`` 并抓到 ``users``
# 无 scheme 的 ``github.com/user`` 要求前有空白/引号等，且 ``github`` 前不能是 ``.``（排除子域里的 ``github.com``）
GITHUB_URL_RE = re.compile(
    r"(?:https?://(?!api\.|gist\.|raw\.|enterprise\.)(?:www\.)?github\.com/|www\.github\.com/"
    r"|(?:^|[\s\"\'\(\[\{,;:])(?<!\.)(?:github\.com/))([\w\-\.]+)(?:/[\w\-\.]*)?",
    re.IGNORECASE,
)
GENERAL_URL_RE = re.compile(r"https?://[^\s\'\"<>\)\]]+", re.IGNORECASE)
GITHUB_RESERVED = frozenset(
    {
        "features", "enterprise", "pricing", "login", "signup", "about",
        "explore", "topics", "trending", "collections", "events", "sponsors",
        "settings", "notifications", "marketplace", "new", "organizations",
        "search", "pulls", "issues", "codespaces", "orgs", "apps",
    }
)


def normalize_linkedin_url(raw: str) -> str:
    if not raw or not isinstance(raw, str):
        return raw
    s = raw.strip()
    if not s:
        return s
    if not re.match(r"^[a-zA-Z][a-zA-Z0-9+.-]*://", s):
        s = "https://" + s

    p = urlparse(s)
    host = (p.netloc or "").lower()
    if "linkedin.com" not in host:
        return raw.strip()

    path = p.path or ""
    path = path.rstrip("/")

    # Company pages: keep path, only canonicalize host + https
    if "/company/" in path or path.startswith("/company"):
        return f"https://www.linkedin.com{path}"

    # Profile: /in/{vanity...}
    if "/in/" in path:
        idx = path.index("/in/")
        tail = path[idx + len("/in/") :].strip("/")
        if not tail:
            return f"https://www.linkedin.com/in"
        parts = [x for x in tail.split("/") if x]
        if (
            len(parts) >= 2
            and len(parts[-1]) == 2
            and parts[-1].lower() in _LOCALE_SUFFIX
        ):
            parts = parts[:-1]
        vanity = "/".join(parts)
        return f"https://www.linkedin.com/in/{vanity}"

    # Fallback: same path on www
    return urlunparse(("https", "www.linkedin.com", path or "/", "", "", ""))


def normalize_twitter_url(url: str) -> str:
    """Normalize twitter.com URLs to x.com (handles http, www, mobile variants)."""
    if not url or not isinstance(url, str):
        return url
    import re as _re
    m = _re.match(
        r"https?://(?:www\.|mobile\.)?twitter\.com(/.*)?$", url, _re.IGNORECASE
    )
    if m:
        path = m.group(1) or ""
        return f"https://x.com{path}"
    return url


def normalize_url(url: str) -> str:
    """Canonical form for cache keys: normalize Twitter URLs and strip trailing slashes."""
    if not url:
        return url
    url = normalize_twitter_url(url)
    return url.rstrip("/")
