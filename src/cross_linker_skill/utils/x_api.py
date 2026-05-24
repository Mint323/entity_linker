"""
X（Twitter）用户查询与 LinkedIn 画像验证（Twitter API v2 + LLM）
"""

import json
import re
from typing import Any, Callable, Dict, List, Optional, Tuple
from urllib.parse import quote

import httpx

from ..log import logger
from ..metrics import metrics
from ..settings import cfg
from ..rate_limit import x_limiter
from .llm_analyzer import compare_x_profile_to_linkedin
from . import retry_get


def x_profile_url(username: str) -> str:
    """X 用户主页规范 HTTPS URL（x.com）。"""
    u = (username or "").strip().lstrip("@")
    return f"https://x.com/{u}"


_X_PROFILE_LINK_RE = re.compile(
    r"https?://(?:www\.|mobile\.)?(?:x|twitter)\.com/([A-Za-z0-9_]{1,15})(?:/|\?|#|$)",
    re.IGNORECASE,
)


def x_handle_from_profile_url(url: str) -> Optional[str]:
    """从 X/Twitter 个人主页 URL 解析 handle；非 profile 链或无效时返回 None。"""
    if not url or not isinstance(url, str):
        return None
    m = _X_PROFILE_LINK_RE.match(url.strip())
    if not m:
        return None
    return m.group(1).strip().lstrip("@")


def _users_by_username_url(username: str) -> str:
    return f"https://api.twitter.com/2/users/by/username/{quote(username, safe='')}"


class XApiError(Exception):
    """X API request failed（非 404 用户不存在），携带 HTTP 状态码。"""

    def __init__(self, status_code: int, message: str):
        self.status_code = status_code
        super().__init__(message)


async def get_x_user(
    username: str, *, raise_on_api_error: bool = False
) -> Optional[Dict]:
    """
    通过 Twitter API v2 按用户名拉取用户对象。

    - 用户不存在（404 或 API 返回空 data）→ 返回 None。
    - 其他 HTTP 错误（402/403/429 等）：
        * raise_on_api_error=False（默认）→ 返回 None（兼容已有调用方）。
        * raise_on_api_error=True → 抛出 XApiError，供调用方区分。
    """
    u = (username or "").strip().lstrip("@")
    if not u:
        return None
    await x_limiter.acquire()
    headers = {"Authorization": f"Bearer {cfg.x_api_bearer_token}"}
    params = {
        "user.fields": "description,name,username,location,url,verified,public_metrics",
    }
    try:
        resp = await retry_get(
            _users_by_username_url(u),
            headers=headers,
            params=params,
            timeout=cfg.request_timeout,
        )
        if resp.status_code == 404:
            return None
        if not resp.is_success:
            msg = f"HTTP {resp.status_code} for user '{u}': {resp.text[:200]}"
            if raise_on_api_error:
                raise XApiError(resp.status_code, msg)
            logger.warning("[X API] %s", msg)
            return None
        data = resp.json()
        row = data.get("data")
        if isinstance(row, dict):
            return row
        return None
    except XApiError:
        raise
    except httpx.HTTPError as e:
        if raise_on_api_error:
            raise XApiError(0, f"请求异常 {u}: {e}") from e
        logger.warning("[X API] 获取用户失败 %s: %s", u, e)
        return None
    except Exception as e:
        if raise_on_api_error:
            raise XApiError(0, f"请求异常 {u}: {e}") from e
        logger.warning("[X API] 获取用户失败 %s: %s", u, e)
        return None


def extract_x_public_info(user_data: Dict) -> Dict:
    """供 LLM 对比用的精简字段。"""
    pm = user_data.get("public_metrics") or {}
    return {
        "username": user_data.get("username"),
        "name": user_data.get("name"),
        "description": user_data.get("description"),
        "location": user_data.get("location"),
        "url": user_data.get("url"),
        "verified": user_data.get("verified"),
        "followers_count": pm.get("followers_count"),
        "following_count": pm.get("following_count"),
        "tweet_count": pm.get("tweet_count"),
    }


# X 已注销 / 不存在页面常见文案（直撇号与弯撇号）
_X_ACCOUNT_MISSING_MARKERS = (
    "This account doesn't exist",
    "This account doesn\u2019t exist",
)


def _redact_scrape_do_token(text: str) -> str:
    """日志中遮蔽 scrape.do token。"""
    return re.sub(r"token=[^&\s\"']+", "token=***", text, flags=re.IGNORECASE)


def _html_shows_x_account_missing(html: str) -> bool:
    """页面是否明确提示账号不存在。"""
    if not html:
        return False
    return any(m in html for m in _X_ACCOUNT_MISSING_MARKERS)


def _find_initial_state_json_start(html: str) -> Optional[int]:
    """定位内嵌 ``INITIAL_STATE`` JSON 的起始花括号下标。"""
    for marker in ("INITIAL_STATE__=", "INITIAL_STATE="):
        idx = html.find(marker)
        if idx == -1:
            continue
        brace = html.find("{", idx + len(marker))
        if brace != -1:
            return brace
    return None


def _parse_initial_state_json(html: str) -> Optional[Dict[str, Any]]:
    """从 X 主页 HTML 中解析 ``INITIAL_STATE`` 对象。"""
    pos = _find_initial_state_json_start(html)
    if pos is None:
        return None
    try:
        decoder = json.JSONDecoder()
        data, _ = decoder.raw_decode(html, pos)
        return data if isinstance(data, dict) else None
    except json.JSONDecodeError as e:
        logger.debug("[X Scrape] INITIAL_STATE 解析失败: %s", e)
        return None


def _pick_legacy_user_for_handle(initial: Dict[str, Any], handle: str) -> Optional[Dict[str, Any]]:
    """在 ``entities.users.entities`` 中选取与 handle 匹配的 legacy 用户对象。"""
    h = (handle or "").strip().lstrip("@").lower()
    users = (
        initial.get("entities", {})
        .get("users", {})
        .get("entities", {})
    )
    if not isinstance(users, dict):
        return None
    for _uid, blob in users.items():
        if not isinstance(blob, dict):
            continue
        sn = (blob.get("screen_name") or "").lower()
        if sn == h:
            return blob
    return None


def _legacy_user_to_api_user_row(legacy: Dict[str, Any]) -> Dict[str, Any]:
    """
    将页面内嵌 legacy 用户字段转为与 Twitter API v2 ``data`` 行近似的结构，
    以便 ``extract_x_public_info`` 等复用。
    """
    uid = legacy.get("id_str") or legacy.get("id")
    verified = legacy.get("verified")
    if verified is None:
        verified = bool(legacy.get("is_blue_verified"))
    return {
        "id": str(uid) if uid is not None else None,
        "username": legacy.get("screen_name"),
        "name": legacy.get("name"),
        "description": legacy.get("description"),
        "location": legacy.get("location") or "",
        "url": legacy.get("url"),
        "verified": verified,
        "public_metrics": {
            "followers_count": legacy.get("followers_count"),
            "following_count": legacy.get("friends_count"),
            "tweet_count": legacy.get("statuses_count"),
        },
    }


def _extract_posts_for_user_from_initial(
    initial: Dict[str, Any],
    user_id_str: str,
    *,
    max_posts: int = 3,
) -> List[Dict[str, Any]]:
    """
    从 INITIAL_STATE 中提取指定用户 ``user_id_str`` 的原创推文文本（最多 max_posts 条）。
    优先读 ``entities.tweets.entities``，不足时在子树中浅层回溯（有深度与条数上限）。
    """
    uid = str(user_id_str or "").strip()
    if not uid:
        return []

    out: List[Dict[str, Any]] = []
    seen: set[str] = set()

    def try_add(leg: Dict[str, Any], rest_id: str = "") -> None:
        if len(out) >= max_posts:
            return
        if str(leg.get("user_id_str") or "") != uid:
            return
        tid = str(leg.get("id_str") or rest_id or "").strip()
        text = (leg.get("full_text") or leg.get("text") or "").strip()
        if not text or not tid or tid in seen:
            return
        if text.startswith("RT @"):
            return
        if leg.get("retweeted_status_result") or leg.get("retweeted_status_id_str"):
            return
        seen.add(tid)
        out.append(
            {
                "id": tid,
                "text": text,
                "created_at": leg.get("created_at") or "",
            }
        )

    tw_entities = (
        initial.get("entities", {})
        .get("tweets", {})
        .get("entities")
    )
    if isinstance(tw_entities, dict):
        for tid, tw in tw_entities.items():
            if not isinstance(tw, dict):
                continue
            leg = tw.get("legacy")
            if isinstance(leg, dict):
                try_add(leg, str(tw.get("rest_id") or tid))

    if len(out) >= max_posts:
        return out[:max_posts]

    def walk(node: Any, depth: int = 0) -> None:
        if len(out) >= max_posts or depth > 28:
            return
        if isinstance(node, dict):
            leg = node.get("legacy")
            if isinstance(leg, dict) and ("full_text" in leg or "text" in leg):
                try_add(leg, str(node.get("rest_id") or ""))
            for v in node.values():
                walk(v, depth + 1)
        elif isinstance(node, list):
            for x in node:
                walk(x, depth + 1)

    walk(initial)

    out.sort(key=lambda d: d.get("created_at") or "", reverse=True)
    return out[:max_posts]


async def fetch_x_profile_via_scrape_do(username: str) -> Tuple[str, Optional[Dict[str, Any]]]:
    """
    通过 Scrape.do 抓取 ``x.com/<handle>`` 主页：校验账号是否存在，并解析 Profile + 可选推文。

    Returns:
        (``"ok"``, ``{"user": api形用户行, "posts": [{id,text,created_at}, ...], "html": 原始 HTML}``)，
        ``posts`` 最多 3 条；
        (``"not_exist"``, None) — 页面提示账号不存在，或 **无法从主页解析出该 handle 对应的用户实体**（含错误页、无 INITIAL_STATE 等）；
        (``"api_error"``, None)。
    """
    u = (username or "").strip().lstrip("@")
    if not u:
        return "not_exist", None

    target = x_profile_url(u)
    encoded = quote(target, safe="")
    proxy_url = f"https://api.scrape.do?token={cfg.scrape_do_token}&url={encoded}"

    try:
        metrics.inc("x.scrape_profile.calls")
        with metrics.timer("x.scrape_profile"):
            resp = await retry_get(proxy_url, timeout=cfg.request_timeout)
    except httpx.HTTPError as e:
        logger.warning(
            "[X Scrape] scrape.do 请求失败 %s: %s proxy=%s",
            u,
            e,
            _redact_scrape_do_token(proxy_url),
        )
        return "api_error", None
    except Exception as e:
        logger.warning(
            "[X Scrape] scrape.do 请求异常 %s: %s proxy=%s",
            u,
            e,
            _redact_scrape_do_token(proxy_url),
        )
        return "api_error", None

    if not resp.is_success:
        logger.warning(
            "[X Scrape] scrape.do 返回 HTTP %s",
            resp.status_code,
        )
        return "api_error", None

    html = resp.text or ""
    if _html_shows_x_account_missing(html):
        return "not_exist", None

    initial = _parse_initial_state_json(html)
    if initial is None:
        logger.info(
            "[X Scrape] INITIAL_STATE 缺失或无法解析，无法确认用户 %s，视为不存在",
            u,
        )
        return "not_exist", None

    legacy = _pick_legacy_user_for_handle(initial, u)
    if not legacy:
        logger.info(
            "[X Scrape] 内嵌状态中无与 handle 匹配的用户实体 %s，视为不存在",
            u,
        )
        return "not_exist", None

    user_row = _legacy_user_to_api_user_row(legacy)
    uid = str(legacy.get("id_str") or legacy.get("id") or user_row.get("id") or "")
    posts = _extract_posts_for_user_from_initial(initial, uid, max_posts=3)
    return "ok", {"user": user_row, "posts": posts, "html": html}


async def get_x_user_tweets(
    user_id: str,
    max_results: int = 3,
    *,
    raise_on_api_error: bool = False,
) -> List[Dict]:
    """
    通过 Twitter API v2 拉取用户最近推文（不含转推/回复）。

    Args:
        user_id: 用户数字 ID（从 get_x_user 返回的 ``id`` 字段）。
        max_results: 最多返回条数（API 最小值为 5，实际返回后截取）。
        raise_on_api_error: 同 get_x_user。

    Returns:
        推文字典列表 [{text, created_at, id}, ...]，失败返回空列表。
    """
    if not user_id:
        return []
    await x_limiter.acquire()
    headers = {"Authorization": f"Bearer {cfg.x_api_bearer_token}"}
    api_max = max(max_results, 5)
    params = {
        "max_results": api_max,
        "tweet.fields": "created_at,text,public_metrics",
        "exclude": "retweets,replies",
    }
    url = f"https://api.twitter.com/2/users/{user_id}/tweets"
    try:
        resp = await retry_get(
            url, headers=headers, params=params, timeout=cfg.request_timeout
        )
        if not resp.is_success:
            msg = f"HTTP {resp.status_code} for tweets of user '{user_id}': {resp.text[:200]}"
            if raise_on_api_error:
                raise XApiError(resp.status_code, msg)
            logger.warning("[X API] %s", msg)
            return []
        data = resp.json()
        rows = data.get("data") or []
        return [
            {
                "id": t.get("id"),
                "text": t.get("text"),
                "created_at": t.get("created_at"),
            }
            for t in rows[:max_results]
        ]
    except XApiError:
        raise
    except httpx.HTTPError as e:
        if raise_on_api_error:
            raise XApiError(0, f"请求推文异常 {user_id}: {e}") from e
        logger.warning("[X API] 获取推文失败 %s: %s", user_id, e)
        return []
    except Exception as e:
        if raise_on_api_error:
            raise XApiError(0, f"请求推文异常 {user_id}: {e}") from e
        logger.warning("[X API] 获取推文失败 %s: %s", user_id, e)
        return []


async def verify_x_candidates(
    candidates: List[str],
    linkedin_profile_text: str,
    linkedin_api_info: Dict,
    log: Callable[[str], None],
) -> Optional[Dict]:
    """
    对一组 X 用户名候选：调用 Twitter API 取公开信息，再 ``compare_x_profile_to_linkedin``。
    返回第一个 is_match 且置信度为 high/medium 的结果 dict，否则 None。
    """
    for handle in candidates:
        h = (handle or "").strip().lstrip("@")
        if not h:
            continue
        log(f"  - 通过 X API 验证用户: {h}")
        raw = await get_x_user(h)
        if not raw:
            log(f"    ⚠ X 用户 '{h}' 不存在或请求失败，跳过")
            continue

        x_info = extract_x_public_info(raw)
        linkedin_api_info["x_verification"] = {"username": h, "x_info": x_info}

        log("    - LLM 对比 LinkedIn 画像与 X 公开信息...")
        match = compare_x_profile_to_linkedin(x_info, linkedin_profile_text)
        log(f"    - Result: is_match={match.is_match}, confidence={match.confidence}")

        if match.is_match and match.confidence in ("high", "medium"):
            log(f"✓ LLM {match.confidence} 置信度确认匹配: {h}")
            return {
                "status": "found",
                "x_username": h,
                "x_url": x_profile_url(h),
                "confidence": match.confidence,
                "reasoning": match.reasoning,
                "linkedin_api_info": linkedin_api_info,
            }
        log(f"    ⚠ Not adopted ({match.confidence})，trying next candidate")
    return None


def build_x_profile_text(x_info: Dict, recent_tweets: List[Dict]) -> str:
    """将 X User profile + 推文组装为供 LLM 对比用的纯文本。"""
    parts = [
        f"X (Twitter) Username: {x_info.get('username', 'N/A')}",
        f"Display Name: {x_info.get('name', 'N/A')}",
        f"Bio: {x_info.get('description') or 'N/A'}",
        f"Location: {x_info.get('location') or 'N/A'}",
        f"URL: {x_info.get('url') or 'N/A'}",
        f"Followers: {x_info.get('followers_count', 'N/A')}  "
        f"Following: {x_info.get('following_count', 'N/A')}  "
        f"Tweets: {x_info.get('tweet_count', 'N/A')}",
    ]
    if recent_tweets:
        parts.append("\nRecent Tweets:")
        for i, t in enumerate(recent_tweets[:5], 1):
            parts.append(f"[{i}] ({t.get('created_at', 'N/A')}) {t.get('text', '')}")
    return "\n".join(parts)
