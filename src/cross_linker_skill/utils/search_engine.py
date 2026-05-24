"""
Search引擎功能
- 使用 Serper API 进行 Google Search
- 专门用于 LinkedIn / X / GitHub 站内Search
"""

import re
import httpx
import asyncio
from typing import List, Dict, Optional, Tuple

from .crawler import X_PROFILE_RESERVED
from ..settings import cfg
from ..log import logger
from ..rate_limit import serper_limiter
from . import get_client, retry_get, retry_post
MAX_SEARCH_RESULTS = 10
L2X_SERPER_RESULTS_PER_QUERY = 5

_serper_semaphore: Optional[asyncio.Semaphore] = None
_serper_semaphore_size: Optional[int] = None


def _get_serper_semaphore() -> asyncio.Semaphore:
    """Global in-process queue limiting simultaneous Serper HTTP requests."""
    global _serper_semaphore, _serper_semaphore_size
    size = max(1, int(cfg.serper_max_concurrency))
    if _serper_semaphore is None or _serper_semaphore_size != size:
        _serper_semaphore = asyncio.Semaphore(size)
        _serper_semaphore_size = size
    return _serper_semaphore


def find_serper_item_by_url(results: List[Dict], url: Optional[str]) -> Optional[Dict]:
    """在 Serper 结果列表中按 link 字段查找单条记录。"""
    if not url:
        return None
    for r in results:
        if r.get("link") == url:
            return r
    return None


def name_profile_from_serper_item(item: Optional[Dict]) -> Tuple[Optional[str], Optional[str]]:
    """从 Serper 单条结果提取称呼（优先 LinkedIn 标题里的名字）与摘要作为画像。"""
    if not item:
        return None, None
    title = (item.get("title") or "").strip()
    name: Optional[str] = None
    if title:
        name = title.split("|")[0].strip() or None
    snippet = (item.get("snippet") or "").strip() or None
    return name, snippet


async def search_google(query: str, num_results: int = MAX_SEARCH_RESULTS) -> List[Dict]:
    """
    使用 Serper API 在 Google 中进行 LinkedIn/X/github 站内Search

    Args:
        query: Search queries（会自动添加 site:linkedin.com）
        num_results: 返回结果数量

    Returns:
        Search结果列表，每个结果包含 title, link, snippet
    """
    if not cfg.serperapi_key:
        logger.warning("[Serper] Warning: SERPERAPI_KEY not set")
        return []

    await serper_limiter.acquire()
    url = "https://google.serper.dev/search"

    import json
    payload = json.dumps({
        "q": query,
        "num": num_results
    })

    headers = {
        'X-API-KEY': cfg.serperapi_key,
        'Content-Type': 'application/json'
    }

    try:
        async with _get_serper_semaphore():
            resp = await retry_post(
                url,
                headers=headers,
                content=payload,
                timeout=cfg.request_timeout
            )
        resp.raise_for_status()
        data = resp.json()

        results = []
        for item in data.get("organic", []):
            results.append({
                "title": item.get("title", ""),
                "link": item.get("link", ""),
                "snippet": item.get("snippet", ""),
            })

        return results

    except Exception as e:
        logger.error("[Serper] Search failed: %s", e)
        return []


def filter_linkedin_profiles(search_results: List[Dict]) -> List[Dict]:
    """
    从Search结果中过滤出 LinkedIn 个人主页

    Returns:
        过滤后的结果列表
    """
    profiles = []
    for result in search_results:
        link = result.get("link", "")
        # 只保留 /in/ 或 /company/ 的Link
        if "/in/" in link or "/company/" in link:
            profiles.append(result)

    return profiles


def filter_x_profiles(search_results: List[Dict]) -> List[Dict]:
    """
    从Search结果中过滤出 X 个人主页

    Returns:
        过滤后的结果列表
    """
    profiles = []
    for result in search_results:
        link = result.get("link", "")
        if "/status/" not in link:
            profiles.append(result)

    return profiles


def _clean_x_handle_candidate(raw: str) -> Optional[str]:
    """Twitter 用户名：字母数字下划线，最长 15；不在保留集合内。"""
    if not raw or not isinstance(raw, str):
        return None
    t = re.sub(r"[^A-Za-z0-9_]", "", raw.strip().lstrip("@"))[:15]
    if not t:
        return None
    low = t.lower()
    if low in X_PROFILE_RESERVED:
        return None
    return low


def _x_username_variants_from_phrase(phrase: str) -> List[str]:
    """
    将自然语言短语拆成若干可能的用户名（与 :func:`search_x_users` 思路一致），供 ``users/by`` 查询。
    """
    phrase = (phrase or "").strip().lower()
    if not phrase:
        return []
    variants: List[str] = []
    variants.append(phrase.replace(" ", ""))
    if " " in phrase:
        parts = phrase.split()
        variants.append("".join(parts))
        variants.append("_".join(parts))
        variants.append(parts[0])
        if len(parts) > 1:
            variants.append(parts[-1])
    out: List[str] = []
    seen: set[str] = set()
    for v in variants:
        c = _clean_x_handle_candidate(v)
        if c and c not in seen:
            seen.add(c)
            out.append(c)
    return out


async def _x_api_users_by_usernames_map(usernames: List[str], user_fields: str) -> Dict[str, Dict]:
    """
    Twitter API v2 ``GET /2/users/by``，批量查询（每请求最多 100 个用户名）。
    返回 ``小写用户名 -> 用户对象``；需设置环境变量 ``X_API_BEARER_TOKEN``（与 ``1w_extractor_email_linkedin.py`` 一致）。
    """
    url = "https://api.twitter.com/2/users/by"
    headers = {"Authorization": f"Bearer {cfg.x_api_bearer_token}"}
    by_lower: Dict[str, Dict] = {}
    for i in range(0, len(usernames), 100):
        chunk = usernames[i : i + 100]
        params = {
            "usernames": ",".join(chunk),
            "user.fields": user_fields,
        }
        try:
            resp = await retry_get(url, headers=headers, params=params, timeout=cfg.request_timeout)
            resp.raise_for_status()
            data = resp.json()
            for u in data.get("data") or []:
                if not isinstance(u, dict):
                    continue
                un = (u.get("username") or "").strip()
                if un:
                    by_lower[un.lower()] = u
        except Exception as e:
            logger.warning("[X API] users/by batch lookup failed chunk=%s...: %s", chunk[:5], e)
    return by_lower


def _x_user_row_for_judge(user: Dict) -> Dict:
    """转为与 Serper 结果一致的结构，供 ``judge_x_search_results`` 使用。"""
    un = (user.get("username") or "").strip()
    name = user.get("name") or ""
    return {
        "title": f"{name} (@{un})" if un else name,
        "link": f"https://x.com/{un}" if un else "",
        "snippet": user.get("description") or "",
    }


async def search_x_profiles_via_api(
    queries: List[str],
    extra_handles: Optional[List[str]] = None,
    max_distinct_lookups: int = 50,
    user_fields: str = "description,name,username,location,url,verified,public_metrics",
) -> Tuple[List[Dict], List[str]]:
    """
    使用官方 X（Twitter）API v2 按用户名批量解析用户，供 LinkedIn2X 步骤 4 使用。

    - 凭证：环境变量 ``X_API_BEARER_TOKEN``（与 ``1w_extractor_email_linkedin.py`` / ``utils/x_api.py`` 相同）。
    - ``extra_handles``：脑暴与文本提取得到的候选用户名；``queries``：由 LLM 生成的Search句 + 姓名/地点等，会再拆成若干用户名变体。

    Returns:
        (``title``/``link``/``snippet`` 列表, 实际尝试查询的小写用户名列表（含未命中）)
    """
    candidates: List[str] = []
    seen: set[str] = set()

    for h in extra_handles or []:
        c = _clean_x_handle_candidate(h)
        if c and c not in seen:
            seen.add(c)
            candidates.append(c)

    for q in queries or []:
        for v in _x_username_variants_from_phrase(q):
            if v not in seen:
                seen.add(v)
                candidates.append(v)

    tried = list(candidates[:max_distinct_lookups])
    if not tried:
        return [], []

    user_map = await _x_api_users_by_usernames_map(tried, user_fields)
    rows: List[Dict] = []
    row_seen: set[str] = set()
    for c in tried:
        u = user_map.get(c.lower())
        if not u:
            continue
        key = (u.get("username") or "").lower()
        if not key or key in row_seen:
            continue
        row_seen.add(key)
        rows.append(_x_user_row_for_judge(u))

    return rows, tried


def filter_organic_google_items_to_x_profiles(items: List[Dict]) -> List[Dict]:
    """
    从 Google organic 条目（title/link/snippet）中筛出 X/Twitter 个人主页链接。
    Serper 返回结构一致时均可复用。
    """
    profile_re = re.compile(
        r"https?://(?:www\.)?(?:x|twitter)\.com/([A-Za-z0-9_]{1,15})(?:/|\?|#|$)",
        re.IGNORECASE,
    )
    out: List[Dict] = []
    seen: set[str] = set()
    for item in items or []:
        link = (item.get("link") or "").strip()
        low = link.lower()
        if "/status/" in low or "/intent/" in low or "/i/" in low:
            continue
        m = profile_re.match(link)
        if not m:
            continue
        handle = m.group(1).lower()
        if handle in X_PROFILE_RESERVED:
            continue
        if link not in seen:
            seen.add(link)
            out.append(item)
    return out


def _strip_embedded_site_operators(query: str) -> str:
    """去掉 query 中已有的 site:x.com / site:twitter.com，避免与外层 site:x.com 重复。"""
    q = re.sub(r"\s*site:\s*(?:x\.com|twitter\.com)\b", " ", query or "", flags=re.IGNORECASE)
    return re.sub(r"\s+", " ", q).strip()


async def search_x_profiles_via_serper_google(
    base_queries: List[str],
    extra_handles: Optional[List[str]] = None,
    max_queries: int = 3,
    num_results: int = L2X_SERPER_RESULTS_PER_QUERY,
) -> Tuple[List[Dict], List[str]]:
    """
    用 Serper（Google）做站内检索 ``site:x.com``，合并去重后供 ``judge_x_search_results``。

    凭证为 ``SERPERAPI_KEY``（与 :func:`search_google` 相同）。

    Args:
        base_queries: 脑暴/姓名等自然语言检索词（不含 site: 前缀）
        extra_handles: 候选用户名，会追加为 ``(handle) (site:...)`` 查询
        max_queries: 最多发起的 Serper 请求次数（默认 3，控制成本）
        num_results: 每次 Serper 请求保留的结果条数上限；l2x_test 默认每个 query 只保留前 5 条，
            再合并去重后送入 LLM，以降低判断 prompt 大小与耗时。

    Returns:
        (``title``/``link``/``snippet`` 列表, 实际使用的完整 Google 查询字符串列表)
    """
    site_clause = "site:x.com"
    full_queries: List[str] = []
    for q in base_queries or []:
        q = _strip_embedded_site_operators((q or "").strip())
        if not q:
            continue
        fq = f"({q}) {site_clause}"
        if fq not in full_queries:
            full_queries.append(fq)
        if len(full_queries) >= max_queries:
            break
    for h in extra_handles or []:
        if len(full_queries) >= max_queries:
            break
        c = _clean_x_handle_candidate(h)
        if not c:
            continue
        fq = f"({c}) {site_clause}"
        if fq not in full_queries:
            full_queries.append(fq)
    if not full_queries:
        return [], []

    # 并行发起 Serper 请求（full_queries 长度 ≤ max_queries，l2x_test 中 max_queries=3）
    task_results = await asyncio.gather(
        *[search_google(fq, num_results=num_results) for fq in full_queries],
        return_exceptions=True,
    )

    merged: List[Dict] = []
    seen_lower: set[str] = set()
    for i, res in enumerate(task_results):
        rows: List[Dict] = []
        if isinstance(res, Exception):
            logger.warning("[Serper] LinkedIn2X 并行 query idx=%s failed: %s", i, res)
        else:
            rows = filter_organic_google_items_to_x_profiles(res[:num_results])
        for item in rows:
            lk = (item.get("link") or "").strip().lower()
            if not lk or lk in seen_lower:
                continue
            seen_lower.add(lk)
            merged.append(item)

    return merged, full_queries


async def search_x_profiles_google(query: str, num_results: int = MAX_SEARCH_RESULTS) -> List[Dict]:
    """
    使用 Serper（Google）Search可能指向 X/Twitter 个人主页的结果，供 LinkedIn2X 等与 GitHub 站内Search对位。

    Returns:
        ``title`` / ``link`` / ``snippet`` 列表，Link尽量为 profile 页（排除推文等）。
    """
    q = f"({query}) site:x.com"
    raw = await search_google(q, num_results=num_results)
    return filter_organic_google_items_to_x_profiles(raw)


async def search_x_users(query: str, num_results: int = MAX_SEARCH_RESULTS) -> List[Dict]:
    """
    使用 SociaVault Twitter Search 搜索 X 用户

    Args:
        query: Search queries（用户名/姓名/关键词）
        num_results: 返回结果数量

    Returns:
        Search结果列表，每个结果包含 title, link, snippet
    """
    api_key = (cfg.sociavault_api_key or "").strip()
    if not api_key:
        logger.warning("[SociaVault] SOCIAVAULT_API_KEY not set")
        return []

    url = "https://api.sociavault.com/v1/scrape/twitter/search"
    headers = {
        "X-API-Key": api_key,
    }
    params = {
        "query": query,
        "type": "People",
    }

    def _iter_user_objects(node):
        if isinstance(node, dict):
            legacy = node.get("legacy")
            if isinstance(legacy, dict) and isinstance(legacy.get("screen_name"), str):
                merged = dict(legacy)
                if node.get("is_blue_verified") is not None:
                    merged["isVerified"] = node.get("is_blue_verified")
                yield merged
            if isinstance(node.get("userName"), str) or isinstance(node.get("screen_name"), str):
                yield node
            for key in (
                "users",
                "items",
                "entries",
                "results",
                "data",
                "content",
                "moduleItems",
                "itemContent",
                "result",
                "user_results",
                "legacy",
                "timeline",
                "instructions",
            ):
                value = node.get(key)
                if isinstance(value, (dict, list)):
                    yield from _iter_user_objects(value)
        elif isinstance(node, list):
            for item in node:
                yield from _iter_user_objects(item)

    def _first(*values):
        for value in values:
            if value is None:
                continue
            text = str(value).strip()
            if text:
                return text
        return ""

    def _metrics_text(user: Dict) -> str:
        followers = _first(
            user.get("followers"),
            user.get("followersCount"),
            user.get("followers_count"),
            user.get("normal_followers_count"),
        )
        verified = user.get("isVerified")
        if verified is None:
            verified = user.get("verified")
        bits = []
        if followers:
            bits.append(f"followers={followers}")
        if verified is not None:
            bits.append(f"verified={bool(verified)}")
        return "; ".join(bits)

    results: List[Dict] = []
    seen = set()
    try:
        resp = await retry_get(url, headers=headers, params=params, timeout=cfg.request_timeout)
        resp.raise_for_status()
        data = resp.json()
    except Exception as e:
        logger.warning("[SociaVault] Twitter people search failed %s: %s", query, e)
        return []

    for user in _iter_user_objects(data):
        username = _first(
            user.get("userName"),
            user.get("username"),
            user.get("screen_name"),
            user.get("screenName"),
        ).lstrip("@")
        if not username:
            continue
        username = username.split("/")[-1].strip()
        cleaned = _clean_x_handle_candidate(username)
        if not cleaned:
            continue
        key = cleaned.lower()
        if key in seen:
            continue
        seen.add(key)
        name = _first(user.get("name"), user.get("displayName"), user.get("fullName"))
        description = _first(user.get("description"), user.get("bio"), user.get("snippet"))
        metrics = _metrics_text(user)
        snippet = description
        if metrics:
            snippet = f"{snippet} ({metrics})" if snippet else metrics
        results.append(
            {
                "title": f"{name or cleaned} (@{cleaned})",
                "link": f"https://x.com/{cleaned}",
                "snippet": snippet,
            }
        )
        if len(results) >= num_results:
            break

    return results
