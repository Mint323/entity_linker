"""
Workflow functions: link accounts from one platform to others.
"""

from typing import Literal, Dict

from .github2linkedin.g2l_enrich import find_linkedin_from_github
from .github2x.g2x import find_x_from_github
from .linkedin2github.l2g_pro import find_github_from_linkedin
from .linkedin2x.l2x_test import find_x_from_linkedin
from .x2linkedin.x2linkedin import find_linkedin_from_x
from .x2github.x2github import find_github_from_x

from .utils.normalize import normalize_url

Platform = Literal["github", "linkedin", "x"]


async def github2other(username: str, target: Platform) -> Dict:
    """
    Find other platform accounts starting from a GitHub username.

    Args:
        username: GitHub username (e.g. torvalds)
        target: target platform to search for

    Returns:
        search result
    """
    if target == "linkedin":
        result = await find_linkedin_from_github(username)
        return {
            "status": result["status"],
            "target_url": result.get("linkedin_url"),
            "reasoning": result["reasoning"],
        }

    elif target == "x":
        result = await find_x_from_github(username)
        return {
            "status": result["status"],
            "target_url": normalize_url(result.get("x_url")),
            "reasoning": result["reasoning"],
        }

    raise ValueError(f"Unsupported target platform for github2other: {target}")


async def linkedin2other(linkedin_url: str, target: Platform) -> Dict:
    """
    Find other platform accounts starting from a LinkedIn URL.

    Args:
        linkedin_url: LinkedIn profile URL (e.g. https://www.linkedin.com/in/john-doe)
        target: target platform to search for

    Returns:
        search result
    """
    if target == "github":
        result = await find_github_from_linkedin(linkedin_url)
        return {
            "status": result["status"],
            "target_url": result.get("github_url"),
            "reasoning": result["reasoning"],
        }

    elif target == "x":
        result = await find_x_from_linkedin(linkedin_url)
        if result["status"] == "company_url":
            return {
                "status": "found",
                "target_url": normalize_url(result.get("linkedin_company_url")),
                "reasoning": result["reasoning"],
            }
        return {
            "status": result["status"],
            "target_url": normalize_url(result.get("x_url")),
            "reasoning": result["reasoning"],
        }

    raise ValueError(f"Unsupported target platform for linkedin2other: {target}")


async def x2other(username: str, target: Platform) -> Dict:
    """
    Find other platform accounts starting from an X (Twitter) username.

    Args:
        username: X username (e.g. elonmusk)
        target: target platform to search for

    Returns:
        search result
    """
    if target == "linkedin":
        result = await find_linkedin_from_x(username)
        return {
            "status": result["status"],
            "target_url": result.get("linkedin_url"),
            "reasoning": result["reasoning"],
        }

    elif target == "github":
        result = await find_github_from_x(username)
        return {
            "status": result["status"],
            "target_url": result.get("github_url"),
            "reasoning": result["reasoning"],
        }

    raise ValueError(f"Unsupported target platform for x2other: {target}")
