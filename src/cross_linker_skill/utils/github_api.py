"""
GitHub API 相关功能
- 验证用户存在性
- 获取用户主页和 github.io 信息
- 提取用户基本信息
"""
import re
import asyncio
import httpx
from urllib.parse import quote, urlencode, urlparse, urljoin
from typing import Optional, Dict, List, Callable

from bs4 import BeautifulSoup

from .llm_analyzer import compare_profiles
from .normalize import GITHUB_URL_RE, GITHUB_RESERVED
from ..settings import cfg
from ..log import logger
from ..rate_limit import github_limiter
from . import get_client, retry_get


def _redact_scrape_do_token_in_text(text: str) -> str:
    return re.sub(r"token=[^&\s\"']+", "token=***", text, flags=re.IGNORECASE)


def github_profile_url(username: str) -> str:
    """GitHub 用户主页的规范 HTTPS URL。"""
    return f"https://github.com/{username}"


async def _scrape_get(url: str, headers: Optional[Dict] = None, params: Optional[Dict] = None) -> httpx.Response:
    """通过 scrape.do 代理发起 GET 请求"""
    await github_limiter.acquire()
    if params:
        url = url + "?" + urlencode(params)
    encoded_url = quote(url, safe='')
    proxy_url = f"https://api.scrape.do?token={cfg.scrape_do_token}&url={encoded_url}"
    try:
        return await retry_get(proxy_url, headers=headers or {}, timeout=cfg.request_timeout)
    except Exception as e:
        safe_proxy = _redact_scrape_do_token_in_text(proxy_url)
        logger.warning(
            "scrape.do GET failed: %s proxy=%s",
            type(e).__name__,
            safe_proxy,
        )
        raise


async def fetch_github_web_html_via_scrape_do(url: str) -> Optional[str]:
    """
    对 ``github.com`` 站点下的网页 URL 使用与 ``_scrape_get`` 相同的 Scrape.do 通道发起 GET，
    返回响应体文本（一般为 HTML），用于在静态 Crawl API 拿不到社交区时仍尝试解析页内链接。
    """
    if not url or not isinstance(url, str):
        return None
    raw = url.strip()
    low = raw.lower()
    if "github.com" not in low:
        return None
    if not low.startswith(("http://", "https://")):
        return None
    # 请求 HTML（与 GitHub REST API 的 Accept 区分开）
    headers = {
        "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
    }
    try:
        resp = await _scrape_get(raw, headers=headers)
        if resp.status_code == 404:
            return None
        if not resp.is_success:
            logger.warning(
                "[GitHub HTML Scrape] HTTP %s: %s",
                resp.status_code,
                raw,
            )
            return None
        text = resp.text or ""
        return text if text else None
    except Exception as e:
        logger.warning(
            "[GitHub HTML Scrape] Scrape.do GET 失败 %s: %s",
            raw,
            _redact_scrape_do_token_in_text(str(e)) or type(e).__name__,
        )
        return None


def github_username_from_profile_page_url(url: str) -> Optional[str]:
    """从 ``https://github.com/{login}`` 形态解析 login；非用户主页路径返回 None。"""
    try:
        p = urlparse((url or "").strip())
        host = p.netloc.lower()
        if host not in ("github.com", "www.github.com"):
            return None
        parts = [x for x in p.path.strip("/").split("/") if x]
        if len(parts) != 1:
            return None
        login = parts[0]
        if login.lower() in {x.lower() for x in GITHUB_RESERVED}:
            return None
        return login
    except Exception:
        return None


def _github_html_skip_link(url_low: str) -> bool:
    """静态资源、追踪等链接不参与 LLM 外链列表。"""
    skip = (
        "avatars.githubusercontent",
        "camo.githubusercontent",
        "collector.githubapp.com",
        "github-assets",
        "google-analytics",
        "googletagmanager",
        "sentry.io",
    )
    return any(s in url_low for s in skip)


def collect_github_page_links_for_llm(
    html: str,
    page_url: str,
    *,
    profile_login: Optional[str] = None,
    max_links: int = 40,
) -> List[str]:
    """
    从 GitHub 主页 HTML 中收集与身份相关的链接：外链优先，其次为 ``/{login}/…`` 仓库链。
    过滤全局导航（/features、/marketplace 等）以减少噪声。
    """
    out: List[str] = []
    seen: set[str] = set()
    if not html:
        return out
    try:
        soup = BeautifulSoup(html, "html.parser")
    except Exception:
        return out
    base = page_url.strip()
    login_l = (profile_login or "").strip().lower()

    def _is_signal_or_user_link(abs_url: str) -> bool:
        low = abs_url.lower()
        if _github_html_skip_link(low):
            return False
        if any(
            d in low
            for d in (
                "linkedin.com",
                "twitter.com",
                "x.com",
                "instagram.com",
                "facebook.com",
                "medium.com",
                "scholar.google",
                "kaggle.com",
                "orcid.org",
                "researchgate.net",
                "youtube.com",
                "bilibili.com",
                "huggingface.co",
            )
        ):
            return True
        try:
            pu = urlparse(abs_url)
            host = pu.netloc.lower()
            path = pu.path or ""
            pl = path.lower()
        except Exception:
            return False
        if host in ("github.io", "www.github.io"):
            return True
        noise_hosts = (
            "docs.github.com",
            "support.github.com",
            "github.blog",
            "github.community",
            "www.githubstatus.com",
            "githubstatus.com",
            "skills.github.com",
            "securitylab.github.com",
            "maintainers.github.com",
            "stars.github.com",
            "archiveprogram.github.com",
        )
        if host in noise_hosts:
            return False
        if host not in ("github.com", "www.github.com"):
            return True
        # 站内：仅保留当前用户下的仓库/项目等路径
        if login_l and (pl == f"/{login_l}" or pl.startswith(f"/{login_l}/")):
            return True
        noise_prefixes = (
            "/features",
            "/marketplace",
            "/login",
            "/signup",
            "/security",
            "/enterprise",
            "/team",
            "/solutions",
            "/resources",
            "/customer-stories",
            "/why-github",
            "/pricing",
            "/topics",
            "/collections",
            "/trending",
            "/gist",
            "/settings",
        )
        if any(pl.startswith(p) for p in noise_prefixes):
            return False
        return False

    for a in soup.find_all("a", href=True):
        href = (a.get("href") or "").strip()
        if not href or href.startswith(("#", "javascript:")):
            continue
        absolute = urljoin(base, href)
        if absolute in seen:
            continue
        if not _is_signal_or_user_link(absolute):
            continue
        seen.add(absolute)
        out.append(absolute)
        if len(out) >= max_links:
            break
    return out


async def build_github_llm_context_from_scrape(page_url: str, scraped_html: str) -> str:
    """
    将 GitHub Scrape 结果整理为供下游 LLM 使用的结构化短文本：
    REST 用户对象中的 Profile / Bio / Blog 等（经 Scrape.do 的 API 通道），
    加上页面中出现的外链列表与 og:description 补充，避免整页 HTML 一刀切截断。
    """
    from .crawler import extract_linkedin_url

    lines: List[str] = []
    lines.append("[GitHub 主页补充上下文]")
    lines.append(f"页面: {page_url.strip()}")

    scan = (scraped_html or "").replace("\\/", "/")
    login = github_username_from_profile_page_url(page_url)
    user_json: Optional[Dict] = None
    if login:
        user_json = await get_github_user(login)
    if user_json:
        info = extract_user_info(user_json)
        lines.append("\n[Profile / Bio / Blog（GitHub API，与网页同源 Scrape.do 代理）]")
        if info.get("login"):
            lines.append(f"登录名: {info['login']}")
        if info.get("name"):
            lines.append(f"显示名: {info['name']}")
        if info.get("bio"):
            lines.append(f"Bio: {info['bio']}")
        if info.get("blog"):
            lines.append(f"Blog: {info['blog']}")
        if info.get("company"):
            lines.append(f"公司: {info['company']}")
        if info.get("location"):
            lines.append(f"地区: {info['location']}")
        if info.get("twitter_username"):
            lines.append(f"Twitter: @{info['twitter_username']}")
        if info.get("html_url"):
            lines.append(f"GitHub 主页: {info['html_url']}")
    else:
        lines.append("\n[GitHub API 用户对象]")
        lines.append("（未能获取或当前 URL 非标准用户主页路径）")

    li = extract_linkedin_url(scan)
    if li:
        lines.append(f"\n[页面 HTML 中解析到的 LinkedIn]\n{li}")

    try:
        soup = BeautifulSoup(scraped_html or "", "html.parser")
        og = soup.find("meta", attrs={"property": "og:description"})
        if og and og.get("content"):
            c = (og.get("content") or "").strip()
            if c:
                lines.append(f"\n[页面 og:description]\n{c[:1200]}")
    except Exception:
        pass

    links = collect_github_page_links_for_llm(
        scraped_html, page_url, profile_login=login or "", max_links=40
    )
    if links:
        lines.append("\n[页面中出现的链接（节选，按 DOM 顺序）]")
        lines.extend(f"- {u}" for u in links)

    text = "\n".join(lines).strip()
    # 总长度兜底，避免极端页面撑爆 prompt（保留尾部外链区）
    max_chars = 12000
    if len(text) > max_chars:
        head = text[: max_chars // 2]
        tail = text[-max_chars // 2 :]
        text = head + "\n\n…（中间已省略）…\n\n" + tail
    return text


async def get_github_user(username: str) -> Optional[Dict]:
    """
    调用 GitHub API 获取用户信息

    Args:
        username: GitHub 用户名

    Returns:
        用户信息字典，若用户不存在返回 None
    """
    url = f"{cfg.github_api_base}/users/{username}"
    headers = {"Accept": "application/vnd.github+json"}

    try:
        resp = await _scrape_get(url, headers=headers)
        if resp.status_code == 404:
            return None
        resp.raise_for_status()
        return resp.json()
    except Exception as e:
        logger.error(
            "[GitHub API] Failed to get user: %s",
            _redact_scrape_do_token_in_text(str(e)) or type(e).__name__,
        )
        return None


def extract_user_info(user_data: Dict) -> Dict:
    """
    从 GitHub API 返回的用户数据中提取关键信息

    Returns:
        包含 name, bio, company, location, blog, email, twitter 等字段
    """
    return {
        "login": user_data.get("login"),
        "name": user_data.get("name"),
        "bio": user_data.get("bio"),
        "company": user_data.get("company"),
        "location": user_data.get("location"),
        "blog": user_data.get("blog"),
        "email": user_data.get("email"),
        "twitter_username": user_data.get("twitter_username"),
        "html_url": user_data.get("html_url"),
        "public_repos": user_data.get("public_repos", 0),
    }


async def get_user_repos(username: str, max_repos: int = 10) -> List[Dict]:
    """
    获取用户的公开仓库列表（用于后续画像对比）

    Returns:
        仓库列表，每个仓库包含 name, description, language, topics 等
    """
    url = f"{cfg.github_api_base}/users/{username}/repos"
    headers = {"Accept": "application/vnd.github+json"}
    params = {
        "sort": "updated",
        "per_page": max_repos,
    }

    try:
        resp = await _scrape_get(url, headers=headers, params=params)
        resp.raise_for_status()
        repos = resp.json()

        return [
            {
                "name": repo.get("name"),
                "description": repo.get("description"),
                "language": repo.get("language"),
                "topics": repo.get("topics", []),
                "html_url": repo.get("html_url"),
            }
            for repo in repos
        ]
    except Exception as e:
        logger.error(
            "[GitHub API] Failed to get repos: %s",
            _redact_scrape_do_token_in_text(str(e)) or type(e).__name__,
        )
        return []


async def verify_github_candidates(
    candidates: List[str],
    linkedin_profile_text: str,
    linkedin_api_info: Dict,
    log: Callable[[str], None],
) -> Optional[Dict]:
    """
    对一组 GitHub 用户名候选：调用 GitHub API (scrape.do) 获取信息，
    再调用 compare_profiles 做画像对比。
    返回第一个 **is_match 且置信度为 high 或 medium** 的结果 dict，否则返回 None。
    """
    sem = asyncio.Semaphore(5)

    async def _verify_one(gh_username: str) -> Optional[Dict]:
        async with sem:
            log(f"  - Verifying user via GitHub API (scrape.do): {gh_username}")
            gh_user_data = await get_github_user(gh_username)
            if not gh_user_data:
                log(f"    GitHub user '{gh_username}' 不存在，跳过")
                return None

            gh_info = extract_user_info(gh_user_data)
            gh_repos = await get_user_repos(gh_username)
            linkedin_api_info["github_verification"] = {
                "username": gh_username, "github_info": gh_info,
            }

            log(f"    - LLM comparing LinkedIn profile with GitHub info...")
            match = compare_profiles(gh_info, gh_repos, linkedin_profile_text)
            log(f"    - Result: is_match={match.is_match}, confidence={match.confidence}")

            if match.is_match and match.confidence in ("high", "medium"):
                log(f"✓ LLM {match.confidence} 置信度确认匹配: {gh_username}")
                return {
                    "status": "found",
                    "github_username": gh_username,
                    "github_url": github_profile_url(gh_username),
                    "confidence": match.confidence,
                    "reasoning": match.reasoning,
                    "linkedin_api_info": linkedin_api_info,
                }
            log(f"    ⚠ Not adopted ({match.confidence})，trying next candidate")
            return None

    results = await asyncio.gather(*[_verify_one(u) for u in candidates])
    for result in results:
        if result is not None:
            return result
    return None


async def get_user_social_accounts(username: str) -> List[Dict]:
    """
    获取用户的社交账号Link（包括 LinkedIn）

    Args:
        username: GitHub 用户名

    Returns:
        社交账号列表，每个包含 provider 和 url
    """
    url = f"{cfg.github_api_base}/users/{username}/social_accounts"
    headers = {"Accept": "application/vnd.github+json"}

    try:
        resp = await _scrape_get(url, headers=headers)
        resp.raise_for_status()
        return resp.json()
    except Exception as e:
        logger.error(
            "[GitHub API] Failed to get social accounts: %s",
            _redact_scrape_do_token_in_text(str(e)) or type(e).__name__,
        )
        return []


async def get_user_readme(username: str) -> Optional[str]:
    """
    获取用户的 README 内容（从 {username}/{username} 仓库）

    Args:
        username: GitHub 用户名

    Returns:
        README 文本内容，失败返回 None
    """
    url = f"{cfg.github_api_base}/repos/{username}/{username}/readme"
    headers = {
        "Accept": "application/vnd.github.raw"  # 获取原始内容
    }

    try:
        resp = await _scrape_get(url, headers=headers)
        if resp.status_code == 404:
            return None
        resp.raise_for_status()
        return resp.text
    except Exception as e:
        logger.error(
            "[GitHub API] Failed to get README: %s",
            _redact_scrape_do_token_in_text(str(e)) or type(e).__name__,
        )
        return None


async def search_github_users(
    query: str,
    per_page: int = 10,
) -> List[Dict]:
    """
    通过 GitHub Search Users API 进行高级用户Search

    支持 GitHub Search语法，如:
      "fullname:John Smith location:California"
      "John Smith followers:>10 location:USA"

    Args:
        query: GitHub 用户Search queries字符串
        per_page: 每页返回结果数量

    Returns:
        用户列表，每个包含 login, name, bio, location, html_url 等
    """
    url = f"{cfg.github_api_base}/search/users"
    headers = {"Accept": "application/vnd.github+json"}
    params = {
        "q": query,
        "per_page": per_page,
    }

    try:
        resp = await _scrape_get(url, headers=headers, params=params)
        resp.raise_for_status()
        data = resp.json()

        results = []
        for item in data.get("items", []):
            user_info = {
                "login": item.get("login"),
                "html_url": item.get("html_url"),
                "avatar_url": item.get("avatar_url"),
                "type": item.get("type"),
            }
            results.append(user_info)

        sem = asyncio.Semaphore(5)

        async def _enrich(user: Dict) -> Dict:
            async with sem:
                login = user.get("login")
                if not login:
                    return user
                detail = await get_github_user(login)
                if detail:
                    return {
                        "login": detail.get("login"),
                        "name": detail.get("name"),
                        "bio": detail.get("bio"),
                        "company": detail.get("company"),
                        "location": detail.get("location"),
                        "blog": detail.get("blog"),
                        "html_url": detail.get("html_url"),
                        "public_repos": detail.get("public_repos", 0),
                        "followers": detail.get("followers", 0),
                    }
                return user

        top_n = results[:5]
        rest = results[5:]
        enriched_results = await asyncio.gather(*[_enrich(u) for u in top_n])
        enriched = [e for e in enriched_results if e]

        return enriched + rest

    except Exception as e:
        logger.error(
            "[GitHub API] User search failed: %s",
            _redact_scrape_do_token_in_text(str(e)) or type(e).__name__,
        )
        return []


_GITHUB_PROFILE_RE = re.compile(
    r"https?://(?:www\.)?github\.com/([A-Za-z0-9](?:[A-Za-z0-9\-]*[A-Za-z0-9])?)(?:/|\?|#|$)",
    re.IGNORECASE,
)


def extract_github_url(text: str) -> Optional[str]:
    """从文本中提取第一个 GitHub 个人主页 URL（排除保留路径）。"""
    if not text:
        return None
    m = _GITHUB_PROFILE_RE.search(text)
    if m:
        username = m.group(1)
        if username.lower() not in GITHUB_RESERVED:
            return m.group(0).rstrip("/")
    return None


def extract_github_username_from_text(text: str) -> Optional[str]:
    """从文本中提取第一个 GitHub 用户名（排除保留路径）。"""
    if not text:
        return None
    for match in GITHUB_URL_RE.findall(text):
        username = match.strip().strip("/").split("/")[0]
        if username.lower() not in GITHUB_RESERVED:
            return username
    return None
