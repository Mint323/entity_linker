"""
主流程：从 X（Twitter）用户名匹配 GitHub 账号
"""

import re
from typing import Dict, List

from ..utils.x_api import get_x_user, extract_x_public_info, get_x_user_tweets, XApiError, build_x_profile_text
from ..utils.normalize import GENERAL_URL_RE
from ..utils.crawler import crawl_multiple_pages, resolve_tco_url
from ..utils.llm_analyzer import extract_github_hints_from_x, judge_github_search_results, compare_profiles
from ..utils.github_api import (
    search_github_users, github_profile_url, get_github_user,
    extract_user_info, get_user_repos, extract_github_url, extract_github_username_from_text,
)
from ..log import logger


async def find_github_from_x(x_username: str) -> Dict:
    """
    从 X（Twitter）用户名查找 GitHub 账号

    Args:
        x_username: X 用户名（可带 @ 前缀）

    Returns:
        结果字典，包含：
        - status: "found" / "not_found" / "user_not_exist"
        - github_url: GitHub URL（如果找到）
        - confidence: 置信度
        - reasoning: 判断理由
        - x_api_info: X API 返回的公开信息
    """

    # ──────────────────────────────────────────────
    # 步骤1：验证 X 用户存在性
    # ──────────────────────────────────────────────
    logger.info(f"Step 1: verify X user '{x_username}' 是否存在...")
    try:
        user_data = await get_x_user(x_username, raise_on_api_error=True)
    except XApiError as e:
        logger.info(f"❌ X API request failed（HTTP {e.status_code}）: {e}")
        return {
            "status": "api_error",
            "github_url": None,
            "confidence": None,
            "reasoning": f"X API request failed（HTTP {e.status_code}）",
            "x_api_info": None,
        }

    if not user_data:
        logger.info("X user does not exist")
        return {
            "status": "user_not_exist",
            "github_url": None,
            "confidence": None,
            "reasoning": "X user does not exist",
            "x_api_info": None,
        }

    logger.info("X user exists")
    x_info = extract_x_public_info(user_data)
    x_api_info = {"x_info": x_info}

    logger.info(f"  - 用户名: {x_info.get('username')}")
    logger.info(f"  - Display name: {x_info.get('name')}")
    logger.info(f"  - Bio: {x_info.get('description', '')}")
    logger.info(f"  - Location: {x_info.get('location')}")
    logger.info(f"  - Link: {x_info.get('url')}")
    logger.info(f"  - Followers: {x_info.get('followers_count')}  Following: {x_info.get('following_count')}  Tweets: {x_info.get('tweet_count')}")

    # 拉取最近 3 条原创推文
    user_id = user_data.get("id")
    try:
        recent_tweets = await get_x_user_tweets(user_id, max_results=3, raise_on_api_error=True)
    except XApiError as e:
        logger.info(f"Failed to fetch tweets（HTTP {e.status_code}），跳过")
        recent_tweets = []

    x_api_info["recent_tweets"] = recent_tweets

    if recent_tweets:
        logger.info(f"  - Fetched {len(recent_tweets)} recent tweets:")
        for i, tweet in enumerate(recent_tweets, 1):
            text_preview = (tweet.get("text") or "")[:120]
            logger.info(f"    [{i}] {tweet.get('created_at', 'N/A')} | {text_preview}")
    else:
        logger.info("  - No original tweets from this user")

    # ──────────────────────────────────────────────
    # 步骤2：检查 X 画像信息中的 GitHub Link
    # ──────────────────────────────────────────────
    logger.info("Step 2: check X profile and tweets for GitHub links...")

    # 2a: 检查 url 字段（t.co 短链 → 解析真实 URL）
    tco_url = x_info.get("url")
    if tco_url:
        logger.info(f"  - Resolving short link: {tco_url}")
        resolved_url = await resolve_tco_url(tco_url)
        x_api_info["resolved_url"] = resolved_url
        if resolved_url:
            logger.info(f"  - Resolved URL: {resolved_url}")
            github_url = extract_github_url(resolved_url)
            if github_url:
                username = extract_github_username_from_text(resolved_url)
                logger.info(f"✓ 在 URL 字段找到 GitHub: {github_url}")
                return {
                    "status": "found",
                    "github_url": github_url,
                    "github_username": username,
                    "confidence": "high",
                    "reasoning": "Extracted from X profile URL field",
                    "x_api_info": x_api_info,
                }

    # 2b: 检查 description（Bio）
    description = x_info.get("description") or ""
    github_url = extract_github_url(description)
    if github_url:
        username = extract_github_username_from_text(description)
        logger.info(f"✓ 在Bio中找到 GitHub: {github_url}")
        return {
            "status": "found",
            "github_url": github_url,
            "github_username": username,
            "confidence": "high",
            "reasoning": "Extracted from X bio",
            "x_api_info": x_api_info,
        }

    # 2c: 检查最近推文文本
    for i, tweet in enumerate(recent_tweets, 1):
        tweet_text = tweet.get("text") or ""
        github_url = extract_github_url(tweet_text)
        if github_url:
            username = extract_github_username_from_text(tweet_text)
            logger.info(f"✓ 在第 {i} 条推文中找到 GitHub: {github_url}")
            return {
                "status": "found",
                "github_url": github_url,
                "github_username": username,
                "confidence": "high",
                "reasoning": f"Extracted from X tweet # {i} 条推文提取",
                "x_api_info": x_api_info,
            }

    logger.info("  - No links found in profile and tweets GitHub Link")

    # ──────────────────────────────────────────────
    # 步骤3：检查其他 URL Link
    # ──────────────────────────────────────────────
    urls_to_crawl: List[str] = []

    # 3a: resolved_url 不是 GitHub，但可能是个人主页（含 GitHub Link）
    resolved_url = x_api_info.get("resolved_url")
    if resolved_url and "github.com" not in resolved_url.lower():
        urls_to_crawl.append(resolved_url)

    # 3b: 从Bio中提取非 GitHub / 非 X 的 HTTP URL
    for url_match in GENERAL_URL_RE.findall(description):
        url_clean = url_match.rstrip(".,;:!?)")
        low = url_clean.lower()
        if "github.com" in low or "twitter.com" in low or "x.com" in low or "t.co" in low:
            continue
        if url_clean not in urls_to_crawl:
            urls_to_crawl.append(url_clean)

    # 3c: 从推文中提取 t.co Link并解析
    for tweet in recent_tweets:
        tweet_text = tweet.get("text") or ""
        for tco_match in re.findall(r"https?://t\.co/\w+", tweet_text):
            tweet_resolved = await resolve_tco_url(tco_match)
            if not tweet_resolved:
                continue
            low = tweet_resolved.lower()
            if "github.com" in low or "twitter.com" in low or "x.com" in low:
                continue
            if tweet_resolved not in urls_to_crawl:
                urls_to_crawl.append(tweet_resolved)

    urls_to_crawl = list(dict.fromkeys(urls_to_crawl))
    x_api_info["urls_to_crawl"] = urls_to_crawl

    logger.info(f"Step 3: check external URL links（共 {len(urls_to_crawl)} 个）...")
    if not urls_to_crawl:
        logger.info("No external URLs found，跳转到后续步骤")
        crawled_texts: List[str] = []
    else:
        for u in urls_to_crawl:
            logger.info(f"  - To crawl: {u}")

        crawled_pages = await crawl_multiple_pages(urls_to_crawl, max_pages=5)

        for page in crawled_pages:
            page_text = page.get("text") or page.get("html") or ""
            github_url = extract_github_url(page_text)
            if github_url:
                username = extract_github_username_from_text(page_text)
                logger.info(f"✓ 在 {page['url']} 找到 GitHub Link: {github_url}")
                return {
                    "status": "found",
                    "github_url": github_url,
                    "github_username": username,
                    "confidence": "high",
                    "reasoning": f"Extracted from external page {page['url']} 提取",
                    "x_api_info": x_api_info,
                }

        crawled_texts = [page.get("text", "") for page in crawled_pages if page.get("text")]

    # ──────────────────────────────────────────────
    # 步骤4：LLM 分析文本信息，提取 GitHub Search提示
    # ──────────────────────────────────────────────
    logger.info("Step 4: LLM analysis of X profile与爬取文本，提取 GitHub Search提示...")
    search_hints = await extract_github_hints_from_x(
        x_info,
        recent_tweets,
        crawled_texts,
    )
    x_api_info["search_hints"] = {
        "possible_usernames": search_hints.possible_usernames,
        "identity_keywords": search_hints.identity_keywords,
        "possible_search_queries": search_hints.possible_search_queries,
        "identity_hints": search_hints.identity_hints,
    }
    logger.info(f"  - Possible GitHub usernames: {search_hints.possible_usernames}")
    logger.info(f"  - Identity keywords: {search_hints.identity_keywords}")
    logger.info(f"  - Search queries: {search_hints.possible_search_queries}")

    x_profile_text = build_x_profile_text(x_info, recent_tweets)

    # ──────────────────────────────────────────────
    # 步骤5：GitHub 站内用户Search + LLM 判断
    # ──────────────────────────────────────────────
    logger.info("Step 5: GitHub Search API user search...")

    identity = search_hints.identity_hints
    location_q = identity.get("location") or identity.get("country") or ""

    search_queries: List[str] = []
    for q in search_hints.possible_search_queries[:3]:
        search_queries.append(q)
    display_name = x_info.get("name")
    if display_name:
        name_q = display_name
        if location_q:
            name_q += f" location:{location_q}"
        if name_q not in search_queries:
            search_queries.append(name_q)

    all_search_results: List[Dict] = []
    seen_logins: set = set()

    for query in search_queries[:5]:
        logger.info(f"  - Search: {query}")
        results = await search_github_users(query, per_page=10)
        for r in results:
            login = r.get("login", "").lower()
            if login and login not in seen_logins:
                seen_logins.add(login)
                all_search_results.append(r)

    x_api_info["github_search_queries"] = search_queries
    x_api_info["github_search_result_count"] = len(all_search_results)

    if not all_search_results:
        logger.info("GitHub user search returned no results")
        return {
            "status": "not_found",
            "github_url": None,
            "github_username": None,
            "confidence": None,
            "reasoning": "All steps failed to find a matching GitHub user",
            "x_api_info": x_api_info,
        }

    logger.info(f"  - Got {len(all_search_results)} deduplicated search results")

    top_results = all_search_results[:10]
    logger.info(f"  - Sending top {len(top_results)} user results to LLM for judgment...")
    search_match = await judge_github_search_results(x_profile_text, top_results)
    logger.info(f"  - LLM 判断: is_match={search_match.is_match}, confidence={search_match.confidence}")

    if (
        search_match.is_match
        and search_match.github_username
        and search_match.confidence in ("high", "medium")
    ):
        c = search_match.confidence
        logger.info(f"✓ LLM {c} 置信度确认匹配: {search_match.github_username}")
        return {
            "status": "found",
            "github_username": search_match.github_username,
            "github_url": github_profile_url(search_match.github_username),
            "confidence": c,
            "reasoning": f"GitHub 站内Search + LLM {c} 置信度判断: {search_match.reasoning}",
            "x_api_info": x_api_info,
        }

    # ──────────────────────────────────────────────
    # 步骤6：Search结果前 3 名深度画像对比
    # ──────────────────────────────────────────────
    logger.info("Step 6: deep profile comparison for top 3 名通过 GitHub API 拉取详情并深度画像对比...")

    top3_logins: List[str] = []
    if search_match.github_username:
        top3_logins.append(search_match.github_username)
    for r in all_search_results:
        login = r.get("login")
        if login and login not in top3_logins:
            top3_logins.append(login)
        if len(top3_logins) >= 3:
            break

    for idx, gh_username in enumerate(top3_logins):
        logger.info(f"  - [{idx+1}/{len(top3_logins)}] Verifying GitHub user: {gh_username}")
        gh_user_data = await get_github_user(gh_username)
        if not gh_user_data:
            logger.info(f"    GitHub user '{gh_username}' 不存在，跳过")
            continue

        gh_info = extract_user_info(gh_user_data)
        gh_repos = await get_user_repos(gh_username)
        x_api_info["github_verification"] = {
            "github_info": gh_info,
        }

        logger.info(f"    - LLM comparing X profile with GitHub info...")
        match = await compare_profiles(gh_info, gh_repos, x_profile_text)
        logger.info(f"    - Result: is_match={match.is_match}, confidence={match.confidence}")

        if match.is_match and match.confidence in ("high", "medium"):
            c = match.confidence
            logger.info(f"✓ LLM {c} 置信度确认匹配: {gh_username}")
            return {
                "status": "found",
                "github_username": gh_username,
                "github_url": github_profile_url(gh_username),
                "confidence": c,
                "reasoning": f"GitHub 主页深度画像对比 + LLM {c} 置信度验证: {match.reasoning}",
                "x_api_info": x_api_info,
            }
        logger.info(f"    ⚠ Not adopted ({match.confidence})，trying next candidate")

    logger.info("All steps failed to find high/medium 置信度匹配")
    return {
        "status": "not_found",
        "github_url": None,
        "github_username": None,
        "confidence": None,
        "reasoning": "All steps failed to find a matching GitHub user",
        "x_api_info": x_api_info,
    }
