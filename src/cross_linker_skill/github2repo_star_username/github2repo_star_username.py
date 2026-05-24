"""
通过指定 GitHub 用户和仓库，获取该仓库的所有星标用户（stargazers）信息
"""

import asyncio
from typing import Dict, List
from ..log import logger
from ..settings import cfg
from ..utils.github_api import _scrape_get


async def get_repo_stargazers(
    owner: str,
    repo: str,
    max_pages: int = 0,
    per_page: int = 100,
) -> Dict:
    """
    获取指定仓库的所有星标用户信息

    Args:
        owner: 仓库所有者（GitHub 用户名或组织名）
        repo: 仓库名
        max_pages: 最大翻页数，0 表示不限制（拉取全部）
        per_page: 每页数量，最大 100

    Returns:
        {
            "status": "found" / "repo_not_exist" / "error",
            "owner": str,
            "repo": str,
            "total_stargazers": int,
            "stargazers": [
                {
                    "login": str,
                    "id": int,
                    "html_url": str,
                    "avatar_url": str,
                    "type": str,       # "User" or "Organization"
                },
                ...
            ],
            "reasoning": str,
        }
    """

    if max_pages <= 0:
        max_pages = cfg.max_stargazer_pages

    full_name = f"{owner}/{repo}"
    headers = {"Accept": "application/vnd.github+json"}

    # ──────────────────────────────────────────────
    # 步骤1：验证仓库存在性
    # ──────────────────────────────────────────────
    logger.info(f"Step 1: verify repository '{full_name}' 是否存在...")
    try:
        resp = await _scrape_get(f"{cfg.github_api_base}/repos/{full_name}", headers=headers)
        if resp.status_code == 404:
            logger.info("Repository does not exist")
            return {
                "status": "repo_not_exist",
                "owner": owner,
                "repo": repo,
                "total_stargazers": 0,
                "stargazers": [],
                "reasoning": "Repository does not exist",
            }
        resp.raise_for_status()
        repo_data = resp.json()
        stargazers_count = repo_data.get("stargazers_count", 0)
        logger.info(f"Repository exists，displayed star count: {stargazers_count}")
    except Exception as e:
        logger.info(f"Error verifying repository: {e}")
        return {
            "status": "error",
            "owner": owner,
            "repo": repo,
            "total_stargazers": 0,
            "stargazers": [],
            "reasoning": f"Error verifying repository: {e}",
        }

    if stargazers_count == 0:
        logger.info("Repository has no stargazers")
        return {
            "status": "found",
            "owner": owner,
            "repo": repo,
            "total_stargazers": 0,
            "stargazers": [],
            "reasoning": "Repository has no stargazers",
        }

    # ──────────────────────────────────────────────
    # 步骤2：分页获取所有 stargazers
    # ──────────────────────────────────────────────
    logger.info(f"Step 2: paginating stargazers...")
    stargazers: List[Dict] = []
    page = 1
    seen_ids = set()

    while True:
        if max_pages > 0 and page > max_pages:
            logger.info(f"Reached max page limit ({max_pages})，停止")
            break

        try:
            resp = await _scrape_get(
                f"{cfg.github_api_base}/repos/{full_name}/stargazers",
                headers=headers,
                params={"per_page": str(per_page), "page": str(page)},
            )

            if resp.status_code == 422:
                logger.info(f"⚠ GitHub limit：只能访问前 400 个 stargazers (page {page})")
                break

            resp.raise_for_status()
            batch = resp.json()

            if not batch:
                break

            for user in batch:
                uid = user.get("id")
                if uid in seen_ids:
                    continue
                seen_ids.add(uid)
                stargazers.append({
                    "login": user.get("login"),
                    "id": uid,
                    "html_url": user.get("html_url"),
                    "avatar_url": user.get("avatar_url"),
                    "type": user.get("type"),
                })

            logger.info(f"  第 {page} 页: 获取 {len(batch)} 个，累计 {len(stargazers)} 个")

            if len(batch) < per_page:
                break

            page += 1
            await asyncio.sleep(0.5)

        except Exception as e:
            logger.info(f"⚠ 第 {page} page request error: {e}")
            break

    logger.info(f"✓ Total fetched {len(stargazers)} stargazers（仓库显示 {stargazers_count}）")

    return {
        "status": "found",
        "owner": owner,
        "repo": repo,
        "total_stargazers": len(stargazers),
        "stargazers": stargazers,
        "reasoning": f"Paginated from GitHub API，共 {len(stargazers)} stargazers",
    }
