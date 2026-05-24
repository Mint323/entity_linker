"""Centralized configuration — validates all environment variables at startup.

Usage:
    from cross_linker_skill.settings import cfg
    token = cfg.scrape_do_token
"""

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Optional


def _require(name: str) -> str:
    """Return env var value or raise with a clear message."""
    val = os.environ.get(name, "").strip()
    if not val:
        raise RuntimeError(
            f"Required environment variable '{name}' is missing or empty. "
            f"Check your .env file or export it before starting the server."
        )
    return val


def _opt(name: str, default: str = "") -> str:
    return os.environ.get(name, default).strip() or default


@dataclass(frozen=True)
class Settings:
    # GitHub
    github_api_base: str
    scrape_do_token: str
    # X (Twitter) API v2
    x_api_bearer_token: str
    # SociaVault Twitter scraping API
    sociavault_api_key: str
    # Serper (Google Search)
    serperapi_key: str
    serper_max_concurrency: int
    # Crawler (Lev8)
    crawl_api_url: str
    crawl_api_token: str
    # LLM via OpenRouter
    openrouter_api_key: str
    openrouter_api_base: str
    llm_model: str
    llm_max_concurrency: int
    # LinkedIn Data API
    data_search_base: str
    # Server auth — empty means no auth (dev only)
    server_api_key: str
    # CORS — comma-separated origins; "*" for dev, restrict in production
    cors_origins: str
    # Timeouts & limits
    request_timeout: int
    tool_timeout: int
    llm_timeout: int
    max_stargazer_pages: int
    # Cache directory (outside source tree)
    cache_dir: Path


def _load() -> Settings:
    cache_env = _opt("CACHE_DIR")
    cache_dir = Path(cache_env) if cache_env else Path("/tmp/cross_linker_cache")

    return Settings(
        github_api_base=_opt("GITHUB_API_BASE", "https://api.github.com"),
        scrape_do_token=_require("SCRAPE_DO_TOKEN"),
        x_api_bearer_token=_require("X_API_BEARER_TOKEN"),
        sociavault_api_key=_opt("SOCIAVAULT_API_KEY"),
        serperapi_key=_require("SERPERAPI_KEY"),
        serper_max_concurrency=int(_opt("L2X_SERPER_MAX_CONCURRENCY", "30")),
        crawl_api_url=_require("CRAWL_API_URL"),
        crawl_api_token=_require("CRAWL_API_TOKEN"),
        openrouter_api_key=_require("OPENROUTER_API_KEY"),
        openrouter_api_base=_opt("OPENROUTER_API_BASE", "https://openrouter.ai/api/v1"),
        llm_model=_opt("LLM_MODEL", "x-ai/grok-4.3"),
        llm_max_concurrency=int(_opt("LLM_MAX_CONCURRENCY", "50")),
        data_search_base=_opt("DATA_SEARCH_BASE", "https://staging-data-search.lev8.com"),
        server_api_key=_opt("SERVER_API_KEY"),
        cors_origins=_opt("CORS_ORIGINS", ""),
        request_timeout=int(_opt("REQUEST_TIMEOUT", "30")),
        tool_timeout=int(_opt("TOOL_TIMEOUT", "120")),
        llm_timeout=int(_opt("LLM_TIMEOUT", "60")),
        max_stargazer_pages=int(_opt("MAX_STARGAZER_PAGES", "50")),
        cache_dir=cache_dir,
    )


_cfg: Optional[Settings] = None


def get_settings() -> Settings:
    """Lazily load and return the singleton Settings instance."""
    global _cfg
    if _cfg is None:
        _cfg = _load()
    return _cfg


class _SettingsProxy:
    """Module-level attribute proxy so ``cfg.xxx`` works without calling ``get_settings()``."""
    def __getattr__(self, name: str):
        return getattr(get_settings(), name)


cfg: Settings = _SettingsProxy()  # type: ignore[assignment]
