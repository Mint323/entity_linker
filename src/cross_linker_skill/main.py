"""
Package-level entry point for cross_linker.

Provides ``link_accounts`` with relative imports so the package can be used as::

    from cross_linker import link_accounts
    result = await link_accounts("torvalds", source="github", targets=["linkedin", "x"])
"""

import asyncio

from .cache import LinkCache, get_cache, set_cache
from .log import logger, workflow_target_var
from .workflows import github2other, linkedin2other, x2other, Platform

_PLATFORM_URL: dict[str, str] = {
    "github": "https://github.com/{}",
    "linkedin": "https://www.linkedin.com/in/{}",
    "x": "https://x.com/{}",
}


async def link_accounts(
    username: str,
    source: Platform,
    targets: list[Platform],
) -> LinkCache:
    """
    Cross-platform account linking entry point.

    Args:
        username: for github/x this is the username;
                  for linkedin this is the full profile URL
        source: source platform, "linkedin" / "x" / "github"
        targets: list of target platforms

    Returns:
        LinkCache with all found platform accounts and reasoning
    """
    if source == "linkedin":
        source_url = username
    else:
        source_url = _PLATFORM_URL[source].format(username)

    cache, _ = await get_cache(source, source_url)

    workflow_map = {
        "github": github2other,
        "linkedin": linkedin2other,
        "x": x2other,
    }

    targets = [target for target in targets if target != source]
    targets = [t for t in targets if not cache.is_found(t) and not cache.is_confirmed_not_found(t)]

    if not targets:
        return cache

    async def _run_target(target: Platform) -> dict | None:
        """Run a single workflow and return the raw result dict (or None on error)."""
        token = workflow_target_var.set(target)
        try:
            if source == "linkedin":
                result = await workflow_map[source](source_url, target)
            else:
                result = await workflow_map[source](username, target)
            return {"target": target, **result}
        except (asyncio.CancelledError, KeyboardInterrupt):
            raise
        except Exception as exc:
            logger.error("workflow failed", extra={"source": source, "target": target, "error": str(exc)})
            return None
        finally:
            workflow_target_var.reset(token)

    # Run workflows concurrently, then merge results sequentially to avoid
    # data races on the shared cache object.
    results = await asyncio.gather(*[_run_target(t) for t in targets])

    for target, result in zip(targets, results):
        if result is None:
            cache.set_var(target, None)
            cache.set_reason(f"{source}2{target}", None)
            continue

        if result["status"] == "found":
            new_cache, found = await get_cache(target, result["target_url"])
            if found:
                new_cache.update(cache)
                cache.update(new_cache)
            else:
                cache.set_var(target, result["target_url"])
        elif result["status"] in ("not_found", "user_not_exist"):
            cache.mark_not_found(target)
        elif result["status"] == "api_error":
            logger.warning("api_error", extra={"source": source, "target": target, "reason": result.get("reasoning")})
            cache.set_var(target, None)
        else:
            cache.set_var(target, None)

        cache.set_reason(f"{source}2{target}", result["reasoning"])

    await set_cache(cache)
    return cache
