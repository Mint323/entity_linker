"""
主流程：从 GitHub 用户名匹配 X 账号
"""

from typing import Dict
from ..utils.github_api import (
    get_github_user,
    extract_user_info,
    get_user_repos,
    get_user_readme
)
from ..utils.crawler import crawl_page, crawl_multiple_pages_via_scrape_do, extract_x_url
from ..utils.llm_analyzer import extract_search_hints, judge_x_match, compare_profiles
from ..utils.search_engine import search_x_users
from ..log import logger

MAX_URLS_TO_CRAWL = 5


async def find_x_from_github(github_username: str) -> Dict:
    """
    从 GitHub 用户名查找 X 账号

    Args:
        github_username: GitHub 用户名

    Returns:
        结果字典，包含：
        - status: "found" / "not_found" / "user_not_exist"
        - x_url: X URL（如果找到）
        - confidence: 置信度
        - reasoning: 判断理由
    """

    # ──────────────────────────────────────────────
    # 步骤1：Verifying GitHub user存在性
    # ──────────────────────────────────────────────
    logger.info(f"Step 1: verify GitHub user '{github_username}' 是否存在...")
    user_data = await get_github_user(github_username)

    if not user_data:
        logger.info("GitHub user does not exist")
        return {
            "status": "user_not_exist",
            "x_url": None,
            "confidence": None,
            "reasoning": "GitHub user does not exist",
            "github_api_info": None,
        }

    logger.info("GitHub user exists")
    github_info = extract_user_info(user_data)

    github_api_info = {"github_info": github_info}

    # ──────────────────────────────────────────────
    # 步骤2：检查 GitHub REST 用户字段和 README
    # ──────────────────────────────────────────────
    logger.info("Step 2: check GitHub REST user fields and README for X links...")

    # GitHub REST /users/{username} already returns twitter_username; avoid
    # an extra /users/{username}/social_accounts API call in this flow.
    twitter_username = (github_info.get("twitter_username") or "").strip().lstrip("@")
    if twitter_username:
        x_url = f"https://x.com/{twitter_username}"
        logger.info(f"Found Twitter username in GitHub user API: {x_url}")
        return {
            "status": "found",
            "x_url": x_url,
            "confidence": "high",
            "reasoning": "Extracted from GitHub REST API twitter_username",
            "github_api_info": github_api_info
        }

    # 检查 README
    readme_content = await get_user_readme(github_username)
    github_api_info["readme_content"] = readme_content
    if readme_content:
        x_url = extract_x_url(readme_content)
        if x_url:
            logger.info(f"Found X in README: {x_url}")
            return {
                "status": "found",
                "x_url": x_url,
                "confidence": "high",
                "reasoning": "Extracted from GitHub README",
                "github_api_info": github_api_info
            }

    urls_to_crawl = []

    # 检查 blog 字段
    blog_url = github_info.get("blog")
    if blog_url and blog_url.startswith("http"):
        urls_to_crawl.append(blog_url)

    # 检查 github.io
    github_io_url = f"https://{github_username}.github.io"
    urls_to_crawl.append(github_io_url)

    urls_to_crawl = list(set(urls_to_crawl))

    # ──────────────────────────────────────────────
    # 步骤3：检查其他 URL Link
    # ──────────────────────────────────────────────
    logger.info(f"Step 3: check external URL links（共 {len(urls_to_crawl)} 个）...")
    if not urls_to_crawl:
        logger.info("No external URLs found，跳转到 LLM 分析")
        crawled_texts = []
    else:
        # 爬取所有 URL（Scrape.do 替代 Lev8 Crawl API）
        crawled_pages = await crawl_multiple_pages_via_scrape_do(
            urls_to_crawl,
            max_pages=MAX_URLS_TO_CRAWL,
        )

        # 检查是否有 X Link
        for page in crawled_pages:
            if page.get("x_url"):
                logger.info(f"✓ 在 {page['url']} 找到 X Link: {page['x_url']}")
                return {
                    "status": "found",
                    "x_url": page["x_url"],
                    "confidence": "high",
                    "reasoning": f"Extracted from personal page {page['url']} 提取",
                    "github_api_info": github_api_info
                }

        # 提取文本用于 LLM 分析
        crawled_texts = [page.get("text", "") for page in crawled_pages if page.get("text")]

    # ──────────────────────────────────────────────
    # 步骤4：LLM 分析文本信息
    # ──────────────────────────────────────────────
    logger.info("Step 4: LLM text analysis，提取Search提示...")
    search_hints = await extract_search_hints(
        github_info,
        crawled_texts,
        platform="x",
        social_accounts=[],
        readme_content=readme_content
    )
    logger.info(f"  - Possible names: {search_hints.possible_names}")

    # ──────────────────────────────────────────────
    # 步骤5：LLM 辅助Search与判断
    # ──────────────────────────────────────────────
    logger.info("Step 5: X API user search用户...")

    all_search_results = []
    unique_id = set()
    high_potential = []
    for name in search_hints.possible_names[:5]:
        x_profiles = await search_x_users(name)
        for i, item in enumerate(x_profiles):
            if item["link"] not in unique_id:
                unique_id.add(item["link"])
                all_search_results.append(item)
                if i == 0:
                    high_potential.append(item)

    if not all_search_results:
        logger.info("No X profiles found")
        return {
            "status": "not_found",
            "x_url": None,
            "confidence": None,
            "reasoning": "No X profiles in search results",
            "github_api_info": github_api_info
        }

    # 使用 LLM 判断是否匹配
    logger.info("  - LLM judging search results...")
    match_result = await judge_x_match(github_info, all_search_results)

    if match_result.is_match:
        logger.info(f"✓ LLM 判断匹配（置信度: {match_result.confidence}）")
        return {
            "status": "found",
            "x_url": match_result.x_url,
            "confidence": match_result.confidence,
            "reasoning": "X API:" + match_result.reasoning,
            "github_api_info": github_api_info
        }

    if not match_result.is_match:
        logger.info("LLM judgment uncertain，进入画像对比...")

        # ──────────────────────────────────────────────
        # 步骤6：X 网页内部验证
        # ──────────────────────────────────────────────
        logger.info("Step 6: crawl X pages for profile comparison...")

        # 遍历 high_potential 中的候选 X
        if not high_potential:
            logger.info("No high-potential X candidates")
            return {
                "status": "not_found",
                "x_url": None,
                "confidence": None,
                "reasoning": "Cannot determine candidate X URL",
                "github_api_info": github_api_info
            }

        logger.info(f"  - 共有 {len(high_potential)} high-potential candidates")

        best_match = None
        github_repos = await get_user_repos(github_username)

        for idx, candidate in enumerate(high_potential[:3]):  # 最多检查前3个
            candidate_url = candidate.get("link")
            if not candidate_url:
                continue

            logger.info(f"  - [{idx+1}/{min(len(high_potential), 3)}] Crawling candidate URL: {candidate_url}")
            x_page = await crawl_page(candidate_url)

            if not x_page:
                logger.info(f"    ⚠ Crawl failed, skipping")
                continue

            # LLM comparing profiles
            logger.info(f"    - LLM comparing profiles...")
            profile_match = await compare_profiles(
                github_info,
                github_repos,
                x_page.get("text", "")
            )

            if profile_match.is_match:
                return {
                    "status": "found",
                    "x_url": candidate_url,
                    "confidence": profile_match.confidence,
                    "reasoning": profile_match.reasoning,
                    "github_api_info": github_api_info
                }
            else:
                logger.info(f"    ✗ Profile mismatch")


        logger.info("All candidates failed to match")
        return {
            "status": "not_found",
            "x_url": None,
            "confidence": None,
            "reasoning": "All profile comparisons failed",
            "github_api_info": github_api_info
        }
