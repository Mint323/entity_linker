"""
主流程：从 GitHub 用户名匹配 LinkedIn 账号
"""

import asyncio
from typing import Optional, Dict, List
from ..utils.github_api import (
    get_github_user,
    extract_user_info,
    get_user_repos,
    get_user_social_accounts,
    get_user_readme
)
from ..utils.crawler import crawl_page, crawl_multiple_pages, extract_linkedin_url
from ..utils.llm_analyzer import extract_search_hints, judge_match, compare_profiles
from ..utils.search_engine import search_google, filter_linkedin_profiles, find_serper_item_by_url, name_profile_from_serper_item
from ..log import logger

MAX_URLS_TO_CRAWL = 5


async def find_linkedin_from_github(github_username: str) -> Dict:
    """
    从 GitHub 用户名查找 LinkedIn 账号

    Args:
        github_username: GitHub 用户名

    Returns:
        结果字典，包含：
        - status: "found" / "not_found" / "user_not_exist"
        - linkedin_url: LinkedIn URL（如果找到）
        - confidence: 置信度
        - reasoning: 判断理由
        - name: 普通称呼，优先 LinkedIn 展示名
        - profile: 匹配到的 LinkedIn User profile摘要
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
            "linkedin_url": None,
            "confidence": None,
            "reasoning": "GitHub user does not exist",
            "github_api_info": None,
        }

    logger.info("GitHub user exists")
    github_info = extract_user_info(user_data)
    github_repos = await get_user_repos(github_username)

    github_api_info = {"github_info": github_info}

    # ──────────────────────────────────────────────
    # 步骤2：检查 GitHub 的 social_accounts 和 README
    # ──────────────────────────────────────────────
    logger.info("Step 2: check GitHub social_accounts and README for LinkedIn links...")

    # 检查 social_accounts API
    social_accounts = await get_user_social_accounts(github_username)
    github_api_info["social_accounts"] = social_accounts
    for account in social_accounts:
        provider = account.get("provider", "").lower()
        url = account.get("url", "")
        if "linkedin" in provider and url:
            logger.info(f"Found LinkedIn in social_accounts: {url}")
            return {
                "status": "found",
                "linkedin_url": url,
                "confidence": "high",
                "reasoning": "Extracted from GitHub social_accounts API",
                "github_api_info": github_api_info
            }

    # 检查 README
    readme_content = await get_user_readme(github_username)
    github_api_info["readme_content"] = readme_content
    if readme_content:
        linkedin_url = extract_linkedin_url(readme_content)
        if linkedin_url:
            logger.info(f"Found LinkedIn in README: {linkedin_url}")
            return {
                "status": "found",
                "linkedin_url": linkedin_url,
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
        # 爬取所有 URL
        crawled_pages = await crawl_multiple_pages(urls_to_crawl, max_pages=MAX_URLS_TO_CRAWL)

        # 检查是否有 LinkedIn Link
        for page in crawled_pages:
            if page.get("linkedin_url") and "/in/" in page.get("linkedin_url"):
                logger.info(f"✓ 在 {page['url']} 找到 LinkedIn Link: {page['linkedin_url']}")
                return {
                    "status": "found",
                    "linkedin_url": page["linkedin_url"],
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
        platform="linkedin",
        social_accounts=social_accounts,
        readme_content=readme_content
    )
    logger.info(f"  - Possible names: {search_hints.possible_names}")

    # ──────────────────────────────────────────────
    # 步骤5：LLM 辅助Search与判断（并行）
    # ──────────────────────────────────────────────
    logger.info("Step 5: SerperAPI search LinkedIn（并行）...")
    search_queries = [f"{name} site:linkedin.com" for name in search_hints.possible_names]
    search_queries = search_queries[:5]
    for q in search_queries:
        logger.info(f"  - Search: {q}")

    all_search_results = []
    unique_id = set()
    high_potential = []

    async def _run_search(query: str):
        results = await search_google(query)
        return filter_linkedin_profiles(results)

    search_tasks = [_run_search(q) for q in search_queries]
    search_task_results = await asyncio.gather(*search_tasks)

    results_by_idx = {i: profiles for i, profiles in enumerate(search_task_results)}

    for i in sorted(results_by_idx):
        profiles = results_by_idx[i]
        for j, item in enumerate(profiles):
            if item["link"] not in unique_id:
                unique_id.add(item["link"])
                all_search_results.append(item)
                if j == 0:
                    high_potential.append(item)

    if not all_search_results:
        logger.info("No LinkedIn profiles found")
        return {
            "status": "not_found",
            "linkedin_url": None,
            "confidence": None,
            "reasoning": "No LinkedIn profiles in search results",
            "github_api_info": github_api_info
        }

    # 使用 LLM 判断是否匹配
    logger.info("  - LLM judging search results...")
    match_result = await judge_match(github_info, all_search_results, platform="linkedin")

    if match_result.is_match:
        logger.info(f"✓ LLM 判断匹配（置信度: {match_result.confidence}）")
        serper_item = find_serper_item_by_url(
            all_search_results, match_result.linkedin_url
        )
        fb_name, fb_profile = name_profile_from_serper_item(serper_item)
        return {
            "status": "found",
            "linkedin_url": match_result.linkedin_url,
            "confidence": match_result.confidence,
            "reasoning": "Serper:" + match_result.reasoning,
            "github_api_info": github_api_info,
            "name": match_result.name or fb_name,
            "profile": match_result.profile or fb_profile,
        }

    if not match_result.is_match:
        logger.info("LLM judgment uncertain，进入画像对比...")

        # ──────────────────────────────────────────────
        # 步骤6：LinkedIn 网页内部验证（并行）
        # ──────────────────────────────────────────────
        logger.info("Step 6: crawl LinkedIn pages for profile comparison（并行）...")

        candidates = high_potential[:3]
        if not candidates:
            logger.info("No high-potential LinkedIn candidates")
            return {
                "status": "not_found",
                "linkedin_url": None,
                "confidence": None,
                "reasoning": "Cannot determine candidate LinkedIn URL",
                "github_api_info": github_api_info
            }

        logger.info(f"  - 共有 {len(candidates)} high-potential candidates，parallel crawl + compare...")

        async def _crawl_and_compare(candidate: Dict):
            candidate_url = candidate.get("link")
            if not candidate_url:
                return candidate_url, None, candidate
            linkedin_page = await crawl_page(candidate_url)
            if not linkedin_page:
                return candidate_url, None, candidate
            profile_match = await compare_profiles(
                github_info, github_repos, linkedin_page.get("text", "")
            )
            return candidate_url, profile_match, candidate

        crawl_tasks = [_crawl_and_compare(c) for c in candidates]
        crawl_task_results = await asyncio.gather(*crawl_tasks)

        results_by_candidate = {}
        for url, match, c in crawl_task_results:
            if url:
                results_by_candidate[url] = (url, match, c)
                if match:
                    logger.info(f"  - {url}: is_match={match.is_match}, confidence={match.confidence}")
                else:
                    logger.info(f"  - {url}: Crawl failed, skipping")

        for candidate in candidates:
            candidate_url = candidate.get("link")
            if not candidate_url or candidate_url not in results_by_candidate:
                continue
            url, profile_match, c = results_by_candidate[candidate_url]
            if not profile_match or not profile_match.is_match:
                continue
            fb_name, fb_profile = name_profile_from_serper_item(c)
            return {
                "status": "found",
                "linkedin_url": candidate_url,
                "confidence": profile_match.confidence,
                "reasoning": profile_match.reasoning,
                "github_api_info": github_api_info,
                "name": profile_match.name or fb_name,
                "profile": profile_match.profile or fb_profile,
            }


        logger.info("All candidates failed to match")
        return {
            "status": "not_found",
            "linkedin_url": None,
            "confidence": None,
            "reasoning": "All profile comparisons failed",
            "github_api_info": github_api_info
        }
