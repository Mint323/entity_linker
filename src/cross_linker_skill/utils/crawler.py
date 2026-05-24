"""
网页爬取功能
- 使用 Lev8 Crawl API / Scrape.do 抓取网页内容
- 检测 LinkedIn Link
- 提取所有外部Link
"""

import re
import json
import asyncio
from typing import List, Optional, Dict
from urllib.parse import urlparse, urljoin, quote
import httpx
from bs4 import BeautifulSoup

from .normalize import GITHUB_RESERVED, GITHUB_URL_RE, GENERAL_URL_RE
from ..log import logger
from ..settings import cfg
from ..rate_limit import crawl_limiter
from . import get_client, retry_get, retry_post

# X/Twitter 个人主页路径首段非常见功能页（小写比较）
X_PROFILE_RESERVED = frozenset(
    {
        "home",
        "search",
        "explore",
        "notifications",
        "messages",
        "settings",
        "i",
        "intent",
        "login",
        "logout",
        "signup",
        "compose",
        "share",
        "hashtags",
        "tos",
        "privacy",
        "account",
        "help",
        "following",
        "followers",
        "verified",
    }
)


def collect_text_from_data(data: Dict) -> str:
    """递归收集 dict 中所有字符串值（用于从结构化 JSON 拼出可Search文本）。"""
    parts: List[str] = []
    for v in data.values():
        if isinstance(v, str):
            parts.append(v)
        elif isinstance(v, list):
            for item in v:
                if isinstance(item, str):
                    parts.append(item)
                elif isinstance(item, dict):
                    parts.extend(str(val) for val in item.values() if val)
    return "\n".join(parts)


def _redact_scrape_do_token(text: str) -> str:
    return re.sub(r"token=[^&\s\"']+", "token=***", text, flags=re.IGNORECASE)


def html_to_readable_text(html: str) -> str:
    """Convert an HTML response into compact readable text for downstream LLM context."""
    if not html:
        return ""
    try:
        soup = BeautifulSoup(html, "html.parser")
    except Exception:
        return re.sub(r"\n{3,}", "\n\n", html).strip()

    for tag in soup(["script", "style", "noscript", "svg"]):
        tag.decompose()

    parts: List[str] = []
    title = soup.find("title")
    if title:
        title_text = title.get_text(" ", strip=True)
        if title_text:
            parts.append(title_text)

    for attrs in (
        {"name": "description"},
        {"property": "og:description"},
        {"name": "twitter:description"},
    ):
        meta = soup.find("meta", attrs=attrs)
        if meta:
            content = (meta.get("content") or "").strip()
            if content and content not in parts:
                parts.append(content)

    body_text = soup.get_text("\n", strip=True)
    if body_text:
        parts.append(body_text)

    text = "\n".join(parts)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _hybrid_missing_experience_and_education(data: Dict) -> bool:
    """hybrid 精简画像中工作与教育均为空时，视为信息过薄，可尝试 Scrape.do 补全。"""
    if not isinstance(data, dict) or data.get("_source") != "hybrid_response_raw":
        return False
    ex = data.get("experience")
    ed = data.get("education")
    if not isinstance(ex, list):
        ex = []
    if not isinstance(ed, list):
        ed = []
    return len(ex) == 0 and len(ed) == 0


def _normalize_text_for_github_url_scan(text: str) -> str:
    """合并被换行/空白打断的 ``github`` + ``.com``（如 ``www.gitHub\\n.com/m0nica``）。"""
    t = re.sub(r"(?i)github\s*\n+\s*\.com", "github.com", text)
    t = re.sub(r"(?i)github\s+\.com", "github.com", t)
    return t


def _normalize_text_for_github_scan(text: str) -> str:
    """JSON 里常见 ``\\/``，先还原成 ``/`` 再扫 URL。"""
    t = text.replace("\\/", "/")
    return _normalize_text_for_github_url_scan(t)


# 除 github.com/user 外：gist、raw usercontent、SSH、api、user.github.io
_GITHUB_RELATED_RES = [
    re.compile(
        r"(?:https?://)?gist\.github\.com/([\w\-\.]{1,39})(?=[/\"\'\s\?\#\]\>]|$)",
        re.IGNORECASE,
    ),
    re.compile(
        r"(?:https?://)?raw\.githubusercontent\.com/([\w\-\.]{1,39})/",
        re.IGNORECASE,
    ),
    re.compile(
        r"git@github\.com:([\w\-\.]{1,39})(?:/|\.git|\s|$)",
        re.IGNORECASE,
    ),
    re.compile(
        r"api\.github\.com/users/([\w\-\.]{1,39})(?=[/\"\'\s?#]|$)",
        re.IGNORECASE,
    ),
    re.compile(
        r"api\.github\.com/repos/([\w\-\.]{1,39})/",
        re.IGNORECASE,
    ),
    re.compile(
        r"github\.com/organizations/([\w\-\.]{1,39})(?=[/\"\'\s?#]|$)",
        re.IGNORECASE,
    ),
    re.compile(
        r"github\.com/orgs/([\w\-\.]{1,39})(?=[/\"\'\s?#]|$)",
        re.IGNORECASE,
    ),
]
_GITHUB_IO_USER_RE = re.compile(
    r"(?:https?://)?([\w\-\.]{1,39})\.github\.io(?:/|[\"\'\s\<\]\#\?]|$)",
    re.IGNORECASE,
)
# github.io 子域里不是个人主页的常见前缀
_GITHUB_IO_SUBDOMAIN_SKIP = frozenset(
    {
        "www",
        "pages",
        "api",
        "gist",
        "raw",
        "assets",
        "education",
        "classroom",
        "skills",
        "enterprise",
    }
)


def extract_github_related_usernames(text: str) -> List[str]:
    """
    宽匹配：凡文本中出现与 GitHub 相关的 URL/路径，抽出可能的 **用户或组织 login**，
    去重后全部返回（供逐步 API 验证；不存在的 login 会在验证时跳过）。
    """
    scan = _normalize_text_for_github_scan(text)
    seen: set[str] = set()
    out: List[str] = []

    def add(raw: str) -> None:
        u = raw.strip().strip("./")
        if not u or len(u) > 39:
            return
        low = u.lower()
        if low in GITHUB_RESERVED:
            return
        if low not in seen:
            seen.add(low)
            out.append(u)

    for u in GITHUB_URL_RE.findall(scan):
        add(u)
    for cre in _GITHUB_RELATED_RES:
        for u in cre.findall(scan):
            add(u)
    for m in _GITHUB_IO_USER_RE.finditer(scan):
        sub = m.group(1)
        if sub.lower() not in _GITHUB_IO_SUBDOMAIN_SKIP:
            add(sub)

    return out


def extract_github_usernames(text: str) -> List[str]:
    """从文本中提取 GitHub 相关 login（与 :func:`extract_github_related_usernames` 相同）。"""
    return extract_github_related_usernames(text)


def extract_other_urls(text: str) -> List[str]:
    """提取文本中非 GitHub / 非 LinkedIn 的 HTTP URL。"""
    urls = GENERAL_URL_RE.findall(text)
    filtered = []
    seen = set()
    for url in urls:
        url = url.rstrip(".,;:!?)")
        if url in seen:
            continue
        seen.add(url)
        lower = url.lower()
        if "github.com" in lower or "linkedin.com" in lower:
            continue
        filtered.append(url)
    return filtered


def extract_linkedin_url(text: str) -> Optional[str]:
    """
    从文本中提取 LinkedIn URL

    Returns:
        LinkedIn URL 或 None
    """
    # 匹配 LinkedIn 个人主页或公司主页
    patterns = [
        r'https?://(?:www\.)?linkedin\.com/in/[\w\-]+/?',
        r'https?://(?:www\.)?linkedin\.com/company/[\w\-]+/?',
    ]

    for pattern in patterns:
        match = re.search(pattern, text, re.IGNORECASE)
        if match:
            return match.group(0).rstrip('/')

    return None


def _normalize_text_for_x_scan(text: str) -> str:
    """JSON 里常见 ``\\/``，先还原成 ``/`` 再扫 X Link。"""
    return text.replace("\\/", "/")


_X_TW_PROFILE_RE = re.compile(
    r"(?:https?://(?:www\.|mobile\.)?(?:x|twitter)\.com/"
    r"|(?:^|[\s\"\'\(\[\{,;:])(?<!\.)(?:x|twitter)\.com/)"
    r"([A-Za-z0-9_]{1,15})(?=[/?#\"\'\s\]\}\),;]|$)",
    re.IGNORECASE,
)


def _append_x_handle_candidate(raw: str, seen: set[str], out: List[str]) -> None:
    u = raw.strip().lstrip("@").strip("./")
    if not u or len(u) > 15:
        return
    low = u.lower()
    if low in X_PROFILE_RESERVED:
        return
    if low not in seen:
        seen.add(low)
        out.append(u)


def extract_x_profile_url_handles(text: str) -> List[str]:
    """
    严格匹配明确的 x.com / twitter.com 个人主页 URL，并抽出用户名。

    不匹配裸 ``@handle``，避免把 LinkedIn 文本里的 ``Engineer @ Company``、
    ``Student @ University`` 等职位/组织写法误判为 X 账号。
    """
    scan = _normalize_text_for_x_scan(text)
    seen: set[str] = set()
    out: List[str] = []
    for m in _X_TW_PROFILE_RE.finditer(scan):
        _append_x_handle_candidate(m.group(1), seen, out)
    return out


def extract_x_related_handles(text: str) -> List[str]:
    """
    宽匹配：文本中出现的 x.com / twitter.com 个人主页路径或 @handle，抽出可能的 **X 用户名**（无 @），
    去重后全部返回（供 Twitter API + LLM 验证）。
    """
    scan = _normalize_text_for_x_scan(text)
    seen: set[str] = set()
    out: List[str] = []

    for m in _X_TW_PROFILE_RE.finditer(scan):
        _append_x_handle_candidate(m.group(1), seen, out)

    for m in re.finditer(
        r"(?<![A-Za-z0-9_])@([A-Za-z0-9_]{1,15})(?![A-Za-z0-9_])",
        scan,
    ):
        _append_x_handle_candidate(m.group(1), seen, out)

    return out


def extract_x_url(text: str) -> Optional[str]:
    """
    从文本中提取 X URL（优先完整 profile Link，否则回退到宽匹配 handle）。

    Returns:
        X URL 或 None
    """
    patterns = [
        r"https?://(?:www\.|mobile\.)?x\.com/([A-Za-z0-9_]{1,15})(?:/|\?|#|[\"\'\s]|$)",
        r"https?://(?:www\.|mobile\.)?twitter\.com/([A-Za-z0-9_]{1,15})(?:/|\?|#|[\"\'\s]|$)",
    ]
    for pattern in patterns:
        match = re.search(pattern, text, re.IGNORECASE)
        if match:
            h = match.group(1).strip().lstrip("@")
            if h and h.lower() not in X_PROFILE_RESERVED:
                return f"https://x.com/{h}"
    handles = extract_x_related_handles(text)
    if handles:
        return f"https://x.com/{handles[0].lstrip('@')}"
    return None


def extract_all_urls(html: str, base_url: str) -> List[str]:
    """
    从 HTML 中提取所有外部Link

    Args:
        html: HTML 内容
        base_url: 基础 URL（用于处理相对路径）

    Returns:
        URL 列表
    """
    soup = BeautifulSoup(html, 'html.parser')
    urls = []

    for link in soup.find_all('a', href=True):
        href = link['href']
        # 转换为绝对 URL
        absolute_url = urljoin(base_url, href)

        # 过滤掉锚点和 javascript Link
        if absolute_url.startswith('http') and '#' not in absolute_url:
            urls.append(absolute_url)

    return list(set(urls))  # 去重


async def crawl_page(url: str) -> Optional[Dict]:
    """
    使用 Lev8 Crawl API 爬取单个网页

    Returns:
        包含 url, html, text, linkedin_url, external_urls 的字典
    """
    try:
        await crawl_limiter.acquire()
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {cfg.crawl_api_token}"
        }
        payload = {
            "urls": [url],
            "raw_html": True
        }

        resp = await retry_post(
            cfg.crawl_api_url,
            headers=headers,
            json=payload,
            timeout=cfg.request_timeout,
        )

        resp.raise_for_status()
        resp_text = resp.text[2:] if resp.text.startswith("OK") else resp.text
        data = json.loads(resp_text)
        data = data["results"]

        # 提取第一个结果
        if not data or not isinstance(data, list) or len(data) == 0:
            logger.warning("[Crawler] API returned empty result: %s", url)
            return None

        result = data[0]
        html = result["raw_html"]
        markdown = result["content"]

        # 检测 LinkedIn Link
        linkedin_url = extract_linkedin_url(html)

        # 检测 X Link
        x_url = extract_x_url(html)

        # 提取所有外部Link
        external_urls = extract_all_urls(html, url)

        return {
            "url": url,
            "html": html,
            "text": markdown,
            "linkedin_url": linkedin_url,
            "x_url": x_url,
            "external_urls": external_urls,
        }

    except httpx.HTTPError as e:
        logger.error("[Crawler] Crawl failed %s: %s", url, e)
        return None
    except Exception as e:
        logger.error("[Crawler] Crawl failed %s: %s", url, e)
        return None


async def crawl_page_via_scrape_do(url: str) -> Optional[Dict]:
    """
    使用 Scrape.do 抓取单个网页，返回与 crawl_page 相同的数据结构。

    这个函数用于不需要 Lev8 Crawl API markdown 渲染、只需要页面 HTML/文本和外链的场景。
    """
    if not url or not isinstance(url, str):
        return None
    raw_url = url.strip()
    if not raw_url.startswith(("http://", "https://")):
        return None

    encoded_url = quote(raw_url, safe="")
    proxy_url = f"https://api.scrape.do?token={cfg.scrape_do_token}&url={encoded_url}"
    headers = {
        "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,text/plain;q=0.8,*/*;q=0.7",
        "User-Agent": "cross-linker-scrape-do-crawler",
    }

    try:
        await crawl_limiter.acquire()
        resp = await retry_get(proxy_url, headers=headers, timeout=cfg.request_timeout)
        if resp.status_code == 404:
            logger.info("[Scrape.do Crawler] Page not found: %s", raw_url)
            return None
        if not resp.is_success:
            logger.warning(
                "[Scrape.do Crawler] HTTP %s for %s",
                resp.status_code,
                raw_url,
            )
            return None

        html = resp.text or ""
        if not html:
            return None

        text = html_to_readable_text(html)
        linkedin_url = extract_linkedin_url(html)
        x_url = extract_x_url(html)
        external_urls = extract_all_urls(html, raw_url)

        return {
            "url": raw_url,
            "html": html,
            "text": text,
            "linkedin_url": linkedin_url,
            "x_url": x_url,
            "external_urls": external_urls,
            "crawler": "scrape_do",
        }

    except httpx.HTTPError as e:
        logger.error("[Scrape.do Crawler] Crawl failed %s: %s", raw_url, e)
        return None
    except Exception as e:
        logger.error(
            "[Scrape.do Crawler] Crawl failed %s: %s",
            raw_url,
            _redact_scrape_do_token(str(e)) or type(e).__name__,
        )
        return None


async def crawl_multiple_pages(urls: List[str], max_pages: int = 5) -> List[Dict]:
    """
    Crawl multiple pages in parallel.

    Args:
        urls: URL list
        max_pages: max pages to crawl

    Returns:
        list of crawl results
    """
    targets = urls[:max_pages]
    if not targets:
        return []

    semaphore = asyncio.Semaphore(5)

    async def _crawl_with_sem(url: str) -> Optional[Dict]:
        async with semaphore:
            return await crawl_page(url)

    tasks = [_crawl_with_sem(url) for url in targets]
    raw_results = await asyncio.gather(*tasks, return_exceptions=True)

    results = []
    for i, r in enumerate(raw_results):
        if isinstance(r, Exception):
            logger.error("[Crawler] parallel crawl failed for index %s: %s", i, r)
        elif r:
            results.append(r)

    return results


async def crawl_multiple_pages_via_scrape_do(urls: List[str], max_pages: int = 5) -> List[Dict]:
    """
    Crawl multiple pages in parallel via Scrape.do.

    Returns the same shape as crawl_multiple_pages so workflow callers can switch
    crawlers without changing downstream X/link/text extraction logic.
    """
    targets = urls[:max_pages]
    if not targets:
        return []

    semaphore = asyncio.Semaphore(5)

    async def _crawl_with_sem(url: str) -> Optional[Dict]:
        async with semaphore:
            return await crawl_page_via_scrape_do(url)

    tasks = [_crawl_with_sem(url) for url in targets]
    raw_results = await asyncio.gather(*tasks, return_exceptions=True)

    results = []
    for i, r in enumerate(raw_results):
        if isinstance(r, Exception):
            logger.error("[Scrape.do Crawler] parallel crawl failed for index %s: %s", i, r)
        elif r:
            results.append(r)

    return results


async def resolve_tco_url(tco_url: str, timeout: int = 10) -> Optional[str]:
    """HEAD 请求跟随重定向，解析 t.co 短链的最终 URL。"""
    if not tco_url:
        return None
    try:
        resp = await get_client().head(tco_url, follow_redirects=True, timeout=timeout)
        return str(resp.url)
    except Exception:
        return None
