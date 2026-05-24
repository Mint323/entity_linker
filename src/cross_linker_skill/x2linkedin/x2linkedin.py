"""
主流程：从 X（Twitter）用户名匹配 LinkedIn 账号
"""

import asyncio
import os
import re
import time
from typing import Dict, List, Optional, Tuple

from ..utils.x_api import fetch_x_profile_via_scrape_do, extract_x_public_info
from ..utils.normalize import GENERAL_URL_RE
from ..utils.crawler import crawl_multiple_pages, crawl_page, resolve_tco_url, extract_linkedin_url
from ..utils.llm_analyzer import (
    extract_linkedin_hints_from_x,
    judge_linkedin_match_from_x,
    compare_x_profile_to_linkedin,
)
from ..utils.search_engine import search_google, filter_linkedin_profiles, find_serper_item_by_url, name_profile_from_serper_item
from ..utils.github_api import (
    get_github_user,
    extract_user_info,
    get_user_social_accounts,
    github_username_from_profile_page_url,
)
from ..log import logger


def _is_github_com_page_url(url: str) -> bool:
    """是否为 github.com 站点下的 http(s) 网页（含 www）。"""
    u = (url or "").strip().lower()
    return u.startswith(("https://github.com/", "http://github.com/", "https://www.github.com/", "http://www.github.com/"))


class _X2LinkedInStepTimer:
    """环境变量 ``X2LINKEDIN_STEP_TIMING=1`` 开启时，记录各步骤相对耗时并写入返回字典。"""

    __slots__ = ("enabled", "t0", "t_last", "rows")

    def __init__(self) -> None:
        self.enabled = os.environ.get("X2LINKEDIN_STEP_TIMING", "").lower() in (
            "1",
            "true",
            "yes",
        )
        self.t0 = time.perf_counter()
        self.t_last = self.t0
        self.rows: List[Dict[str, float]] = []

    def mark(self, step_id: str) -> None:
        if not self.enabled:
            return
        now = time.perf_counter()
        self.rows.append(
            {"step": step_id, "ms_since_prev": round((now - self.t_last) * 1000, 2)}
        )
        self.t_last = now

    def wrap(self, payload: Dict) -> Dict:
        if not self.enabled:
            return payload
        out = dict(payload)
        out["_step_timings_ms"] = list(self.rows)
        out["_total_elapsed_ms"] = round((time.perf_counter() - self.t0) * 1000, 2)
        return out


async def _build_github_api_context(url: str) -> Tuple[str, Optional[str]]:
    """用 GitHub API 用户对象整理给 LLM 的身份上下文，并检查 API 暴露的 LinkedIn 链接。"""
    login = github_username_from_profile_page_url(url)
    if not login:
        return "", None

    user_json = await get_github_user(login)
    if not user_json:
        return "", None

    info = extract_user_info(user_json)

    for raw_value in (info.get("blog"), info.get("bio")):
        linkedin_url = extract_linkedin_url(str(raw_value or ""))
        if linkedin_url:
            return "", linkedin_url

    social_accounts = await get_user_social_accounts(login)
    for account in social_accounts:
        provider = str(account.get("provider") or "").lower()
        account_url = str(account.get("url") or "")
        linkedin_url = extract_linkedin_url(account_url)
        if linkedin_url or ("linkedin" in provider and account_url):
            return "", linkedin_url or account_url

    lines = ["[GitHub API 用户资料]", f"来源 URL: {url.strip()}"]
    field_labels = (
        ("login", "登录名"),
        ("name", "显示名"),
        ("bio", "Bio"),
        ("blog", "Blog"),
        ("company", "公司"),
        ("location", "地区"),
        ("email", "Email"),
        ("twitter_username", "Twitter"),
        ("html_url", "GitHub 主页"),
        ("public_repos", "公开仓库数"),
    )
    for key, label in field_labels:
        value = info.get(key)
        if value is None or value == "":
            continue
        if key == "twitter_username":
            value = f"@{value}"
        lines.append(f"{label}: {value}")
    non_linkedin_socials = [
        str(account.get("url") or "")
        for account in social_accounts
        if account.get("url") and "linkedin.com" not in str(account.get("url")).lower()
    ]
    if non_linkedin_socials:
        lines.append("Social accounts:")
        lines.extend(f"- {url}" for url in non_linkedin_socials)
    return "\n".join(lines), None


async def find_linkedin_from_x(x_username: str) -> Dict:
    """
    从 X（Twitter）用户名查找 LinkedIn 账号

    Args:
        x_username: X 用户名（可带 @ 前缀）

    Returns:
        结果字典，包含：
        - status: "found" / "not_found" / "user_not_exist" / "api_error"
        - linkedin_url: LinkedIn URL（如果找到）
        - confidence: 置信度
        - reasoning: 判断理由
        - name: 普通称呼，优先 LinkedIn 展示名
        - profile: 匹配到的 LinkedIn User profile摘要
        - x_api_info: X 侧信息（步骤1 经 Scrape.do 主页解析；无 X API）
        - 若设置环境变量 ``X2LINKEDIN_STEP_TIMING=1``：额外包含 ``_step_timings_ms``、``_total_elapsed_ms``
    """

    st = _X2LinkedInStepTimer()

    # ──────────────────────────────────────────────
    # 步骤1：Scrape.do 抓取 X 主页，校验存在性并解析 Profile + 可选帖子（全文仅依赖本步 HTML）
    # ──────────────────────────────────────────────
    logger.info(f"Step 1: Scrape.do 抓取 X 主页并验证 '{x_username}'...")
    scrape_status, scrape_payload = await fetch_x_profile_via_scrape_do(x_username)

    if scrape_status == "api_error":
        logger.info("❌ Scrape.do 抓取 X 主页失败")
        st.mark("1_scrape_do")
        return st.wrap(
            {
            "status": "api_error",
            "linkedin_url": None,
            "confidence": None,
            "reasoning": "Failed to fetch X profile page via Scrape.do",
            "x_api_info": None,
            }
        )

    if scrape_status == "not_exist":
        logger.info("不存在此用户（主页无法确认该 X 账号）")
        st.mark("1_scrape_do")
        return st.wrap(
            {
            "status": "user_not_exist",
            "linkedin_url": None,
            "confidence": None,
            "reasoning": "不存在此用户",
            "x_api_info": None,
            }
        )

    assert scrape_payload is not None
    user_data = scrape_payload.get("user") or {}
    scrape_posts: List[Dict] = list(scrape_payload.get("posts") or [])

    x_info = extract_x_public_info(user_data)
    x_api_info = {
        "x_info": x_info,
        "x_profile_source": "scrape_do",
        "recent_tweets": scrape_posts,
    }

    logger.info(f"  - 用户名: {x_info.get('username')}")
    logger.info(f"  - Display name: {x_info.get('name')}")
    logger.info(f"  - Bio: {x_info.get('description', '')}")
    logger.info(f"  - Location: {x_info.get('location')}")
    logger.info(f"  - Link: {x_info.get('url')}")
    logger.info(f"  - Followers: {x_info.get('followers_count')}  Following: {x_info.get('following_count')}  Tweets: {x_info.get('tweet_count')}")

    if scrape_posts:
        logger.info(f"  - 主页内解析到 {len(scrape_posts)} 条帖子（Scrape.do HTML）:")
        for i, post in enumerate(scrape_posts, 1):
            text_preview = (post.get("text") or "")[:120]
            logger.info(f"    [{i}] {post.get('created_at', 'N/A')} | {text_preview}")
    else:
        logger.info("  - 主页 HTML 中未解析到帖子文本（仅 Profile）")

    st.mark("1_scrape_do")

    # ──────────────────────────────────────────────
    # 步骤2：仅根据 Profile URL 字段与 Bio 检查 LinkedIn 链接
    # ──────────────────────────────────────────────
    logger.info("Step 2: 仅检查 Profile URL 和 Bio 中的 LinkedIn 链接...")

    # 2a：Profile 外链字段（t.co → 解析真实 URL）
    tco_url = x_info.get("url")
    if tco_url:
        logger.info(f"  - Resolving short link: {tco_url}")
        resolved_url = await resolve_tco_url(tco_url)
        x_api_info["resolved_url"] = resolved_url
        if resolved_url:
            logger.info(f"  - Resolved URL: {resolved_url}")
            linkedin_url = extract_linkedin_url(resolved_url)
            if linkedin_url:
                logger.info(f"✓ 在 Profile URL 字段找到 LinkedIn: {linkedin_url}")
                st.mark("2_linkedin_link_scan")
                return st.wrap(
                    {
                    "status": "found",
                    "linkedin_url": linkedin_url,
                    "confidence": "high",
                    "reasoning": "Extracted from X profile URL field",
                    "x_api_info": x_api_info,
                    }
                )

    # 2b：Bio（来自主页 INITIAL_STATE 解析）
    description = x_info.get("description") or ""
    linkedin_url = extract_linkedin_url(description)
    if linkedin_url:
        logger.info(f"✓ 在 Bio 中找到 LinkedIn: {linkedin_url}")
        st.mark("2_linkedin_link_scan")
        return st.wrap(
            {
            "status": "found",
            "linkedin_url": linkedin_url,
            "confidence": "high",
            "reasoning": "Extracted from X bio",
            "x_api_info": x_api_info,
            }
        )

    logger.info("  - 在 Profile URL / Bio 中未发现 LinkedIn 直链")

    st.mark("2_linkedin_link_scan")

    # ──────────────────────────────────────────────
    # 步骤3：检查 Profile URL 与 Bio 中的其他 URL Link
    # ──────────────────────────────────────────────
    urls_to_crawl: List[str] = []

    resolved_url = x_api_info.get("resolved_url")
    if resolved_url and "linkedin.com" not in resolved_url.lower():
        urls_to_crawl.append(resolved_url)

    for url_match in GENERAL_URL_RE.findall(description):
        url_clean = url_match.rstrip(".,;:!?)")
        low = url_clean.lower()
        if "linkedin.com" in low or "twitter.com" in low or "x.com" in low or "t.co" in low:
            continue
        if url_clean not in urls_to_crawl:
            urls_to_crawl.append(url_clean)

    urls_to_crawl = list(dict.fromkeys(urls_to_crawl))
    x_api_info["urls_to_crawl"] = urls_to_crawl

    logger.info(f"Step 3: collect context from Profile/Bio links（共 {len(urls_to_crawl)} 个）...")
    if not urls_to_crawl:
        logger.info("No external URLs found，跳转到后续步骤")
        crawled_texts: List[str] = []
    else:
        # GitHub 主页：只通过 Scrape.do 包裹的 GitHub API 取用户对象，整理 Profile/Bio/Blog 等上下文。
        github_snippets: List[str] = []
        other_urls: List[str] = []

        for u in urls_to_crawl:
            if _is_github_com_page_url(u):
                logger.info(f"  - GitHub API（via Scrape.do）GET user profile: {u}")
                ctx, linkedin_url = await _build_github_api_context(u)
                if linkedin_url:
                    logger.info(f"✓ 在 GitHub API profile/social_accounts 中找到 LinkedIn: {linkedin_url}")
                    st.mark("3_external_urls")
                    return st.wrap(
                        {
                            "status": "found",
                            "linkedin_url": linkedin_url,
                            "confidence": "high",
                            "reasoning": f"Extracted from GitHub API profile/social_accounts for {u}",
                            "x_api_info": x_api_info,
                        }
                    )
                if ctx.strip():
                    github_snippets.append(ctx)
                else:
                    logger.info(f"    ⚠ 未能从 GitHub URL 解析/获取用户资料: {u}")
            else:
                other_urls.append(u)
                logger.info(f"  - To crawl（Crawl API）: {u}")

        crawled_pages = await crawl_multiple_pages(other_urls, max_pages=5)

        if other_urls and not crawled_pages:
            logger.warning(
                "  - 非 GitHub 外链 Crawl 全部失败（无返回页）；"
                "请检查 CRAWL_API_URL / CRAWL_API_TOKEN（常见为 401）"
            )

        for page in crawled_pages:
            page_text = page.get("text") or page.get("html") or ""
            # crawl_page 已对 raw_html 做过 extract；markdown 可能去掉链接，故优先用 API 侧字段
            linkedin_url = page.get("linkedin_url") or extract_linkedin_url(page_text)
            if linkedin_url:
                logger.info(f"✓ 在 {page['url']} 找到 LinkedIn Link: {linkedin_url}")
                st.mark("3_external_urls")
                return st.wrap(
                    {
                    "status": "found",
                    "linkedin_url": linkedin_url,
                    "confidence": "high",
                    "reasoning": f"Extracted from external page {page['url']} 提取",
                    "x_api_info": x_api_info,
                    }
                )

        crawled_texts = github_snippets + [
            page.get("text", "") for page in crawled_pages if page.get("text")
        ]

    st.mark("3_external_urls")

    # ──────────────────────────────────────────────
    # 步骤4：LLM 分析文本信息，提取 LinkedIn Search提示
    # ──────────────────────────────────────────────
    logger.info("Step 4: LLM analysis of X profile与爬取文本，提取 LinkedIn Search提示...")
    search_hints = await extract_linkedin_hints_from_x(
        x_info,
        scrape_posts,
        crawled_texts,
    )
    x_api_info["search_hints"] = {
        "possible_names": search_hints.possible_names,
    }
    logger.info(f"  - Possible names: {search_hints.possible_names}")

    st.mark("4_llm_hints")

    # ──────────────────────────────────────────────
    # 步骤5：SerperAPI Search LinkedIn + LLM 判断
    # ──────────────────────────────────────────────
    logger.info("Step 5: SerperAPI search LinkedIn...")
    search_queries = [f"{name} site:linkedin.com" for name in search_hints.possible_names]
    search_queries = search_queries[:5]

    all_search_results: List[Dict] = []
    unique_id: set = set()
    high_potential: List[Dict] = []
    for search_query in search_queries:
        logger.info(f"  - Search: {search_query}")
        search_results = await search_google(search_query)
        linkedin_profiles = filter_linkedin_profiles(search_results)
        for i, item in enumerate(linkedin_profiles):
            if item["link"] not in unique_id:
                unique_id.add(item["link"])
                all_search_results.append(item)
                if i == 0:
                    high_potential.append(item)

    x_api_info["linkedin_search_queries"] = search_queries
    x_api_info["linkedin_search_result_count"] = len(all_search_results)

    st.mark("5a_serper_search")

    if not all_search_results:
        logger.info("No LinkedIn profiles found")
        st.mark("5b_llm_judge_skipped")
        return st.wrap(
            {
            "status": "not_found",
            "linkedin_url": None,
            "confidence": None,
            "reasoning": "No LinkedIn profiles in search results",
            "x_api_info": x_api_info,
            }
        )

    logger.info(f"  - Got {len(all_search_results)} deduplicated search results")

    logger.info("  - LLM judging search results...")
    match_result = await judge_linkedin_match_from_x(x_info, scrape_posts, all_search_results)

    st.mark("5b_llm_judge_serper")

    if match_result.is_match:
        logger.info(f"✓ LLM 判断匹配（置信度: {match_result.confidence}）")
        serper_item = find_serper_item_by_url(
            all_search_results, match_result.linkedin_url
        )
        fb_name, fb_profile = name_profile_from_serper_item(serper_item)
        st.mark("6_linkedin_page_verify_skipped")
        return st.wrap(
            {
            "status": "found",
            "linkedin_url": match_result.linkedin_url,
            "confidence": match_result.confidence,
            "reasoning": "Serper:" + match_result.reasoning,
            "x_api_info": x_api_info,
            "name": match_result.name or fb_name,
            "profile": match_result.profile or fb_profile,
            }
        )

    # ──────────────────────────────────────────────
    # 步骤6：LinkedIn 网页内部验证（画像对比）
    # ──────────────────────────────────────────────
    logger.info("Step 6: crawl LinkedIn pages for profile comparison...")

    if not high_potential:
        logger.info("No high-potential LinkedIn candidates")
        st.mark("6_linkedin_page_verify_skipped")
        return st.wrap(
            {
            "status": "not_found",
            "linkedin_url": None,
            "confidence": None,
            "reasoning": "Cannot determine candidate LinkedIn URL",
            "x_api_info": x_api_info,
            }
        )

    candidates = high_potential[:3]
    logger.info(f"  - 共有 {len(candidates)} high-potential candidates，parallel crawl + compare...")

    confidence_rank = {"low": 0, "medium": 1, "high": 2}

    async def _crawl_and_compare(idx: int, candidate: Dict):
        candidate_url = candidate.get("link")
        if not candidate_url:
            return None

        logger.info(f"  - [{idx+1}/{len(candidates)}] Crawling candidate URL: {candidate_url}")
        linkedin_page = await crawl_page(candidate_url)
        if not linkedin_page:
            logger.info(f"    ⚠ Crawl failed: {candidate_url}")
            return None

        logger.info(f"    - 使用 LLM comparing X profile with LinkedIn profile: {candidate_url}")
        profile_match = await compare_x_profile_to_linkedin(
            x_info,
            linkedin_page.get("text", ""),
        )
        logger.info(
            f"    - {candidate_url}: is_match={profile_match.is_match}, "
            f"confidence={profile_match.confidence}"
        )
        return candidate_url, profile_match, candidate

    comparison_results = await asyncio.gather(
        *[_crawl_and_compare(idx, candidate) for idx, candidate in enumerate(candidates)]
    )

    best_match = None
    best_score = -1
    for item in comparison_results:
        if not item:
            continue
        candidate_url, profile_match, candidate = item
        if not profile_match.is_match:
            continue
        score = confidence_rank.get(str(profile_match.confidence).lower(), -1)
        if score > best_score:
            best_score = score
            best_match = (candidate_url, profile_match, candidate)

    if best_match and best_score >= confidence_rank["medium"]:
        candidate_url, profile_match, candidate = best_match
        fb_name, fb_profile = name_profile_from_serper_item(candidate)
        logger.info(f"✓ Best profile match（置信度: {profile_match.confidence}）: {candidate_url}")
        st.mark("6_linkedin_page_verify")
        return st.wrap(
            {
            "status": "found",
            "linkedin_url": candidate_url,
            "confidence": profile_match.confidence,
            "reasoning": profile_match.reasoning,
            "x_api_info": x_api_info,
            "name": profile_match.name or fb_name,
            "profile": profile_match.profile or fb_profile,
            }
        )

    if best_match:
        candidate_url, profile_match, _candidate = best_match
        logger.info(f"    ⚠ Best match is low confidence，not adopted: {candidate_url}")

    logger.info("❌ All steps failed to find a matching LinkedIn user")
    st.mark("6_linkedin_page_verify")
    return st.wrap(
        {
        "status": "not_found",
        "linkedin_url": None,
        "confidence": None,
        "reasoning": "All steps failed to find a matching LinkedIn user",
        "x_api_info": x_api_info,
        }
    )
