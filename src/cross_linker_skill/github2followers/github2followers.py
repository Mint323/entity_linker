"""
从 GitHub 用户名获取该用户的 followers 数量
"""

from typing import Dict
from ..log import logger
from ..utils.github_api import get_github_user, extract_user_info


async def get_followers_count(github_username: str) -> Dict:
    """
    通过 GitHub API 获取用户的 followers 数量

    Args:
        github_username: GitHub 用户名

    Returns:
        结果字典：
        - status: "found" / "user_not_exist"
        - followers: followers 数量（找到时）
        - github_info: 用户基本信息（找到时）
        - reasoning: 说明
    """

    logger.info(f"Verifying GitHub user '{github_username}' 是否存在...")
    user_data = await get_github_user(github_username)

    if not user_data:
        logger.info("GitHub user does not exist")
        return {
            "status": "user_not_exist",
            "followers": None,
            "github_info": None,
            "reasoning": "GitHub user does not exist",
        }

    logger.info("GitHub user exists")
    github_info = extract_user_info(user_data)
    followers = user_data.get("followers", 0)

    logger.info(f"✓ 用户 '{github_info.get('name') or github_username}' 拥有 {followers} 个 followers")

    return {
        "status": "found",
        "followers": followers,
        "github_info": github_info,
        "reasoning": "Fetched followers count from GitHub API",
    }
