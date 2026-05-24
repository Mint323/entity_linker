"""
LinkedIn 数据Search API
- 通过 LinkedIn URL 查询用户数据
- 调用 staging-data-search hybrid 接口
- 数据库查询失败时通过 scrape.do 代理直接爬取 LinkedIn
"""

import asyncio
import copy
import json
import re
import httpx
from urllib.parse import quote, unquote, urlparse
from typing import Any, Optional, Dict, List

from bs4 import BeautifulSoup

from ..log import logger
from ..settings import cfg
from . import get_client, retry_post

# LinkedIn 页面抓取：超过此时长视为失败（秒）
SCRAPE_LINKEDIN_TIMEOUT_SEC = 6.0
SOCIAVAULT_LINKEDIN_PROFILE_URL = "https://api.sociavault.com/v1/scrape/linkedin/profile"


def _linkedin_shorthand_from_url(linkedin_url: str) -> Optional[str]:
    """从 LinkedIn profile URL 提取 /in/{shorthand}，去掉 locale/path/query。"""
    if not linkedin_url or not isinstance(linkedin_url, str):
        return None
    raw = linkedin_url.strip()
    if not re.match(r"^[a-zA-Z][a-zA-Z0-9+.-]*://", raw):
        raw = "https://" + raw
    try:
        parsed = urlparse(raw)
    except Exception:
        return None
    path = parsed.path or ""
    match = re.search(r"/in/([^/?#]+)", path, flags=re.IGNORECASE)
    if not match:
        return None
    shorthand = unquote(match.group(1)).strip().strip("/")
    return shorthand or None


def _linkedin_url_variants(linkedin_url: str) -> List[str]:
    """生成常见 URL keyword 变体，提升旧数据/新规范化 URL 的精确命中率。"""
    if not linkedin_url or not isinstance(linkedin_url, str):
        return []
    raw = linkedin_url.strip()
    if not raw:
        return []
    variants = [
        raw,
        raw.rstrip("/"),
        raw.rstrip("/") + "/",
    ]
    if raw.startswith("https://www.linkedin.com/"):
        variants.append(raw.replace("https://www.linkedin.com/", "https://linkedin.com/", 1))
    elif raw.startswith("https://linkedin.com/"):
        variants.append(raw.replace("https://linkedin.com/", "https://www.linkedin.com/", 1))
    if raw.startswith("http://"):
        variants.append("https://" + raw[len("http://"):])
    return list(dict.fromkeys(v for v in variants if v))


def _linkedin_url_query(linkedin_url: str) -> Dict:
    should_terms: List[Dict[str, Dict[str, str]]] = []
    for url_variant in _linkedin_url_variants(linkedin_url):
        should_terms.append({"term": {"linkedin_url.kw": url_variant}})
    if not should_terms:
        should_terms.append({"term": {"linkedin_url.kw": linkedin_url}})
    return {
        "bool": {
            "should": should_terms,
            "minimum_should_match": 1,
        }
    }


def _linkedin_shorthand_query(shorthand: str) -> Dict:
    return {
        "bool": {
            "should": [
                {"term": {"canonical_shorthand_name.kw": shorthand}},
                {"term": {"shorthand_names.kw": shorthand}},
            ],
            "minimum_should_match": 1,
        }
    }


async def _search_linkedin_by_query_payload(
    query_body: Dict,
    size: int = 5,
    only_id: bool = False,
) -> Optional[Dict]:
    payload = {
        "platform": "linkedin_user",
        "only_id": only_id,
        "size": size,
        "query": query_body,
    }

    headers = {"Content-Type": "application/json"}

    try:
        resp = await retry_post(
            f"{cfg.data_search_base}/api/v1/search/hybrid",
            json=payload,
            headers=headers,
            timeout=cfg.request_timeout,
        )
        resp.raise_for_status()
        return resp.json()
    except httpx.HTTPError as e:
        logger.error("[LinkedIn Data API] 查询失败: %s", e)
        return None


async def search_linkedin_by_url(
    linkedin_url: str,
    size: int = 5,
    only_id: bool = False,
) -> Optional[Dict]:
    """
    通过 LinkedIn URL 精确查询用户数据。

    Args:
        linkedin_url: LinkedIn 个人主页 URL，例如 "https://www.linkedin.com/in/pan-zhang-173633107"
        size: 返回结果数量上限
        only_id: 是否只返回 ID

    Returns:
        API 返回的完整 JSON 响应，失败返回 None
    """
    return await _search_linkedin_by_query_payload(
        _linkedin_url_query(linkedin_url),
        size=size,
        only_id=only_id,
    )


async def search_linkedin_by_shorthand(
    shorthand: str,
    size: int = 5,
    only_id: bool = False,
) -> Optional[Dict]:
    """用 LinkedIn /in/{short name} 查询当前 canonical 与历史 shorthand_names。"""
    if not shorthand or not isinstance(shorthand, str):
        return None
    return await _search_linkedin_by_query_payload(
        _linkedin_shorthand_query(shorthand.strip()),
        size=size,
        only_id=only_id,
    )


async def search_linkedin_by_query(
    query_body: Dict,
    size: int = 5,
    only_id: bool = False,
) -> Optional[Dict]:
    """
    通过自定义 query body 查询 LinkedIn 用户数据

    Args:
        query_body: Elasticsearch DSL 格式的 query，直接作为 payload 中的 "query" 字段
        size: 返回结果数量上限
        only_id: 是否只返回 ID

    Returns:
        API 返回的完整 JSON 响应，失败返回 None
    """
    payload = {
        "platform": "linkedin_user",
        "only_id": only_id,
        "size": size,
        "query": query_body,
    }

    headers = {"Content-Type": "application/json"}

    try:
        resp = await retry_post(
            f"{cfg.data_search_base}/api/v1/search/hybrid",
            json=payload,
            headers=headers,
            timeout=cfg.request_timeout,
        )
        resp.raise_for_status()
        return resp.json()
    except httpx.HTTPError as e:
        logger.error("[LinkedIn Data API] 查询失败: %s", e)
        return None


def _remove_embedding_keys_in_subtree(node: Any) -> Any:
    """在 ``full_text_embeddings`` 子树内递归去掉名为 ``embedding`` 的字段（向量体积大）。"""
    if isinstance(node, dict):
        return {
            k: _remove_embedding_keys_in_subtree(v)
            for k, v in node.items()
            if k != "embedding"
        }
    if isinstance(node, list):
        return [_remove_embedding_keys_in_subtree(x) for x in node]
    return node


def _coerce_first_profile_from_hybrid(result: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """
    从 hybrid 成功响应里取出第一条人物 profile（优先 ``data.results[0]``，否则兼容 ES 式 ``hits[0]._source``）。
    """
    data = result.get("data")
    if isinstance(data, dict):
        results = data.get("results")
        if isinstance(results, list) and results and isinstance(results[0], dict):
            return results[0]
    hits = result.get("hits", [])
    if isinstance(hits, dict):
        hits = hits.get("hits", [])
    if isinstance(hits, list) and hits:
        h0 = hits[0]
        if isinstance(h0, dict):
            src = h0.get("_source", h0)
            if isinstance(src, dict):
                return src
    return None


def _hybrid_profile_subset_for_l2g(
    sanitized_result: Dict[str, Any],
    linkedin_url: str,
) -> Dict[str, Any]:
    """
    仅保留 l2g 需要的字段：姓名、Bio（headline/summary）、工作经历、教育经历；
    工作经历保留 description / 公司站等便于检出 GitHub Link。
    """
    prof = _coerce_first_profile_from_hybrid(sanitized_result)
    if not prof:
        return {
            "linkedin_url": linkedin_url,
            "full_name": None,
            "headline": None,
            "summary": None,
            "experience": [],
            "education": [],
        }

    experience_raw = prof.get("experience") or []
    experience = []
    for exp in experience_raw:
        if not isinstance(exp, dict):
            continue
        experience.append({
            "title": exp.get("title"),
            "company": exp.get("company") or exp.get("company_name"),
            "description": exp.get("description"),
            "company_linkedin_url": exp.get("company_linkedin_url"),
            "company_website": exp.get("company_website"),
            "start_date": exp.get("start_date"),
            "end_date": exp.get("end_date"),
        })

    education_raw = prof.get("education") or []
    education = []
    for edu in education_raw:
        if not isinstance(edu, dict):
            continue
        education.append({
            "school": edu.get("school") or edu.get("school_name"),
            "degree": edu.get("degree"),
            "field_of_study": edu.get("field_of_study"),
            "start_date": edu.get("start_date"),
            "end_date": edu.get("end_date"),
        })

    return {
        "linkedin_url": linkedin_url,
        "full_name": (
            f"{prof.get('first_name', '') or ''} {prof.get('last_name', '') or ''}".strip()
            or prof.get("full_name")
        ),
        "first_name": prof.get("first_name"),
        "last_name": prof.get("last_name"),
        "headline": prof.get("headline"),
        "summary": prof.get("summary") or prof.get("about"),
        "location": prof.get("location"),
        "canonical_shorthand_name": prof.get("canonical_shorthand_name"),
        "shorthand_names": prof.get("shorthand_names") or [],
        "experience": experience,
        "education": education,
    }


def _strip_embeddings_under_full_text_embeddings(node: Any) -> Any:
    """整棵响应树上，凡出现键 ``full_text_embeddings``，对其值去掉子树中所有 ``embedding``。"""
    if isinstance(node, dict):
        out: Dict[str, Any] = {}
        for k, v in node.items():
            if k == "full_text_embeddings":
                out[k] = _remove_embedding_keys_in_subtree(v)
            else:
                out[k] = _strip_embeddings_under_full_text_embeddings(v)
        return out
    if isinstance(node, list):
        return [_strip_embeddings_under_full_text_embeddings(x) for x in node]
    return node


async def get_linkedin_user_data(linkedin_url: str) -> Optional[Dict]:
    """
    便捷方法：通过 LinkedIn URL 获取单个用户数据

    Args:
        linkedin_url: LinkedIn 个人主页 URL

    Returns:
        hybrid 请求成功且至少有一条可解析的 profile：``{linkedin_url, full_name, …}``
        + ``_source: hybrid_response_raw`` — 仅从响应中抽取姓名、个人介绍（headline/summary）、
        工作经历、教育经历（脱敏后、无整包 JSON）；不调用 Scrape.do；
        hybrid 请求失败，或请求成功但响应中无命中 profile（0 条）：``None`` —
        由调用方（如 l2x / l2g）决定是否走 fallback（如 SociaVault）。
    """
    shorthand = _linkedin_shorthand_from_url(linkedin_url)
    if shorthand:
        logger.info("[LinkedIn Data API] 使用 LinkedIn shorthand 查询数据库: %s", shorthand)
        result = await search_linkedin_by_shorthand(shorthand, size=1)
        match_source = "shorthand"
    else:
        logger.info("[LinkedIn Data API] 无法从 URL 提取 shorthand，使用 URL 精确查询数据库")
        result = await search_linkedin_by_url(linkedin_url, size=1)
        match_source = "linkedin_url"

    if result is None:
        logger.warning(
            f"[LinkedIn Data API] hybrid 请求失败（异常或 HTTP 错误），URL/shorthand: {linkedin_url}",
        )
        return None

    sanitized = _strip_embeddings_under_full_text_embeddings(copy.deepcopy(result))

    # 与 _hybrid_profile_subset_for_l2g 一致：成功响应但 data.results / hits 为空时视为无命中
    if _coerce_first_profile_from_hybrid(sanitized) is None:
        logger.info(
            "[LinkedIn Data API] hybrid 请求成功但无命中（响应中无可解析的 profile），"
            "返回 None 供调用方走 fallback。URL/shorthand: %s",
            linkedin_url,
        )
        return None

    subset = _hybrid_profile_subset_for_l2g(sanitized, linkedin_url)
    subset["_source"] = "hybrid_response_raw"
    subset["_hybrid_match_source"] = match_source
    n_exp = len(subset.get("experience") or [])
    n_edu = len(subset.get("education") or [])
    logger.info(
        f"[LinkedIn Data API] hybrid 请求成功，返回精简画像供 l2g（姓名/Bio/工作经历×{n_exp}/教育×{n_edu}）。"
        f" match_source={match_source} URL/shorthand: {linkedin_url}",
    )
    return subset


async def batch_search_linkedin(
    linkedin_urls: List[str],
    size: int = 1,
    only_id: bool = False,
) -> Dict[str, Optional[Dict]]:
    """
    批量查询多个 LinkedIn URL

    Args:
        linkedin_urls: LinkedIn URL 列表
        size: 每个 URL 返回结果数量上限
        only_id: 是否只返回 ID

    Returns:
        {linkedin_url: 查询结果} 的字典
    """
    results = {}
    for url in linkedin_urls:
        results[url] = await search_linkedin_by_url(url, size=size, only_id=only_id)
    return results


async def _scrape_get(linkedin_url: str) -> httpx.Response:
    """通过 scrape.do 代理抓取 LinkedIn；单次请求、不重试，总超时 6s。"""
    encoded_url = quote(linkedin_url, safe="")
    proxy_url = f"https://api.scrape.do?token={cfg.scrape_do_token}&url={encoded_url}"
    return await get_client().get(proxy_url, timeout=SCRAPE_LINKEDIN_TIMEOUT_SEC)


def _redact_token(text: str) -> str:
    return re.sub(r"token=[^&\s\"']+", "token=***", text, flags=re.IGNORECASE)


def _parse_linkedin_html(html: str) -> Dict:
    """从 LinkedIn HTML 页面提取用户关键信息"""
    soup = BeautifulSoup(html, "html.parser")

    data: Dict[str, Optional[str]] = {
        "name": None,
        "headline": None,
        "location": None,
        "about": None,
    }

    title_tag = soup.find("title")
    if title_tag:
        title = title_tag.get_text(strip=True)
        # LinkedIn title 格式通常为 "Name - Headline | LinkedIn"
        if " | LinkedIn" in title:
            title = title.split(" | LinkedIn")[0]
        parts = title.split(" - ", 1)
        data["name"] = parts[0].strip() if parts else None
        if len(parts) > 1:
            data["headline"] = parts[1].strip()

    for meta in soup.find_all("meta"):
        prop = meta.get("property", "") or meta.get("name", "")
        content = meta.get("content", "")
        if not content:
            continue
        if prop == "og:title" and not data["name"]:
            data["name"] = content.split(" - ")[0].strip()
        elif prop == "og:description" or prop == "description":
            if not data["about"]:
                data["about"] = content.strip()

    location_tag = soup.find("span", class_="top-card-layout__headline")
    if not location_tag:
        location_tag = soup.find("div", class_="top-card-layout__headline")
    if location_tag:
        data["headline"] = location_tag.get_text(strip=True)

    loc_tag = soup.find("span", class_="top-card__subline-item") or soup.find(
        "div", class_="top-card-layout__first-subline"
    )
    if loc_tag:
        data["location"] = loc_tag.get_text(strip=True)

    text = soup.get_text(separator="\n", strip=True)

    return {
        "name": data["name"],
        "headline": data["headline"],
        "location": data["location"],
        "about": data["about"],
        "raw_text": text[:5000],
        "_source": "scrape_do",
    }


def _first_text(*values: Any) -> Optional[str]:
    for value in values:
        if value is None:
            continue
        if isinstance(value, str):
            text = value.strip()
        else:
            text = str(value).strip()
        if text:
            return text
    return None


def _extract_sociavault_profile_payload(data: Any) -> Optional[Dict[str, Any]]:
    """兼容 SociaVault LinkedIn profile 响应外层包裹，取出真正的人物对象。"""
    if not isinstance(data, dict):
        return None
    for key in ("profile", "data", "result", "user", "person"):
        value = data.get(key)
        if isinstance(value, dict):
            return value
    return data


def _sociavault_collection_items(items: Any) -> List[Any]:
    if isinstance(items, list):
        return items
    if isinstance(items, dict):
        return list(items.values())
    return []


def _normalize_sociavault_experience(items: Any) -> List[Dict[str, Any]]:
    rows = _sociavault_collection_items(items)
    if not rows:
        return []
    out: List[Dict[str, Any]] = []
    for item in rows:
        if not isinstance(item, dict):
            continue
        company = item.get("company")
        company_name = None
        company_url = None
        company_website = None
        if isinstance(company, dict):
            company_name = _first_text(
                company.get("name"),
                company.get("companyName"),
                company.get("universalName"),
            )
            company_url = _first_text(company.get("url"), company.get("linkedinUrl"))
            company_website = _first_text(company.get("website"), company.get("websiteUrl"))
        else:
            company_name = _first_text(company)
        member = item.get("member") if isinstance(item.get("member"), dict) else {}
        out.append({
            "title": _first_text(
                item.get("title"),
                item.get("position"),
                item.get("role"),
                member.get("title"),
            ),
            "company": _first_text(item.get("companyName"), item.get("company_name"), company_name, item.get("name")),
            "description": _first_text(item.get("description"), item.get("summary"), member.get("description")),
            "company_linkedin_url": _first_text(
                item.get("companyLinkedinUrl"),
                item.get("company_linkedin_url"),
                company_url,
                item.get("url"),
            ),
            "company_website": _first_text(item.get("companyWebsite"), item.get("company_website"), company_website),
            "start_date": item.get("startDate") or item.get("start_date") or item.get("startsAt") or member.get("startDate"),
            "end_date": item.get("endDate") or item.get("end_date") or item.get("endsAt") or member.get("endDate"),
        })
    return out


def _normalize_sociavault_education(items: Any) -> List[Dict[str, Any]]:
    rows = _sociavault_collection_items(items)
    if not rows:
        return []
    out: List[Dict[str, Any]] = []
    for item in rows:
        if not isinstance(item, dict):
            continue
        school = item.get("school")
        school_name = None
        if isinstance(school, dict):
            school_name = _first_text(school.get("name"), school.get("schoolName"))
        else:
            school_name = _first_text(school)
        out.append({
            "school": _first_text(item.get("schoolName"), item.get("school_name"), school_name),
            "degree": _first_text(item.get("degree"), item.get("degreeName")),
            "field_of_study": _first_text(item.get("fieldOfStudy"), item.get("field_of_study")),
            "start_date": item.get("startDate") or item.get("start_date") or item.get("startsAt"),
            "end_date": item.get("endDate") or item.get("end_date") or item.get("endsAt"),
        })
    return out


def _sociavault_profile_to_linkedin_data(data: Dict[str, Any], linkedin_url: str) -> Dict[str, Any]:
    profile = _extract_sociavault_profile_payload(data) or {}

    full_name = _first_text(
        profile.get("fullName"),
        profile.get("full_name"),
        profile.get("name"),
        f"{profile.get('firstName', '') or profile.get('first_name', '') or ''} "
        f"{profile.get('lastName', '') or profile.get('last_name', '') or ''}",
    )
    first_name = _first_text(profile.get("firstName"), profile.get("first_name"))
    last_name = _first_text(profile.get("lastName"), profile.get("last_name"))
    headline = _first_text(profile.get("headline"), profile.get("occupation"), profile.get("title"))
    summary = _first_text(profile.get("summary"), profile.get("about"), profile.get("description"))
    location = _first_text(
        profile.get("location"),
        profile.get("geoLocationName"),
        profile.get("geo_location_name"),
        profile.get("address"),
    )
    public_id = _first_text(profile.get("publicIdentifier"), profile.get("public_identifier"), profile.get("username"))
    profile_url = _first_text(profile.get("linkedinUrl"), profile.get("linkedin_url"), profile.get("url"), linkedin_url)

    raw_text_parts = [
        full_name,
        headline,
        location,
        summary,
        json.dumps(profile, ensure_ascii=False, default=str)[:2500],
    ]

    return {
        "linkedin_url": profile_url or linkedin_url,
        "full_name": full_name,
        "name": full_name,
        "first_name": first_name,
        "last_name": last_name,
        "headline": headline,
        "summary": summary,
        "about": summary,
        "location": location,
        "public_identifier": public_id,
        "experience": _normalize_sociavault_experience(
            profile.get("experience") or profile.get("experiences")
        ),
        "education": _normalize_sociavault_education(
            profile.get("education") or profile.get("educations")
        ),
        "raw_text": "\n".join(str(x) for x in raw_text_parts if x)[:5000],
        "_source": "sociavault",
    }


async def fetch_linkedin_profile_via_sociavault(linkedin_url: str) -> Optional[Dict]:
    """
    通过 SociaVault LinkedIn Profile API 获取 LinkedIn 结构化画像。

    API: GET https://api.sociavault.com/v1/scrape/linkedin/profile
    Header: X-API-Key
    Query: url=<LinkedIn profile URL>
    """
    api_key = (cfg.sociavault_api_key or "").strip()
    if not api_key:
        logger.warning("[SociaVault LinkedIn] SOCIAVAULT_API_KEY not set")
        return None

    try:
        resp = await asyncio.wait_for(
            get_client().get(
                SOCIAVAULT_LINKEDIN_PROFILE_URL,
                headers={"X-API-Key": api_key},
                params={"url": linkedin_url},
                timeout=SCRAPE_LINKEDIN_TIMEOUT_SEC,
            ),
            timeout=SCRAPE_LINKEDIN_TIMEOUT_SEC,
        )
        if resp.status_code == 404:
            logger.warning("[SociaVault LinkedIn] profile not found: %s", linkedin_url)
            return None
        resp.raise_for_status()
        data = resp.json()
        if not isinstance(data, dict):
            logger.warning("[SociaVault LinkedIn] unexpected response type for %s", linkedin_url)
            return None
        profile_data = _sociavault_profile_to_linkedin_data(data, linkedin_url)
        if not any(profile_data.get(k) for k in ("full_name", "headline", "summary", "location")):
            logger.warning("[SociaVault LinkedIn] response has no usable profile fields: %s", linkedin_url)
            return None
        return profile_data
    except asyncio.TimeoutError:
        logger.warning(
            "[SociaVault LinkedIn] 抓取超时（>%ss），视为抓取失败: %s",
            int(SCRAPE_LINKEDIN_TIMEOUT_SEC),
            linkedin_url,
        )
        return None
    except httpx.TimeoutException:
        logger.warning(
            "[SociaVault LinkedIn] 抓取超时（>%ss），视为抓取失败: %s",
            int(SCRAPE_LINKEDIN_TIMEOUT_SEC),
            linkedin_url,
        )
        return None
    except httpx.HTTPError as e:
        logger.error("[SociaVault LinkedIn] 抓取失败 %s: %s", linkedin_url, e)
        return None
    except (ValueError, TypeError) as e:
        logger.error("[SociaVault LinkedIn] 响应解析失败 %s: %s", linkedin_url, e)
        return None


async def scrape_linkedin_page(linkedin_url: str) -> Optional[Dict]:
    """
    通过 scrape.do 代理直接爬取 LinkedIn 页面并提取用户信息

    作为数据库查询失败时的降级方案使用。整次抓取超过 6 秒视为超时失败。

    Args:
        linkedin_url: LinkedIn 个人主页 URL

    Returns:
        用户信息字典，失败或超时返回 None
    """
    try:
        resp = await asyncio.wait_for(
            _scrape_get(linkedin_url),
            timeout=SCRAPE_LINKEDIN_TIMEOUT_SEC,
        )
        if resp.status_code == 404:
            logger.warning(
                f"[LinkedIn Scraper] Scrape.do 返回 HTTP 404（页面不存在或代理未取到内容）: {linkedin_url}",
            )
            return None
        resp.raise_for_status()
        return _parse_linkedin_html(resp.text)
    except asyncio.TimeoutError:
        logger.warning(
            "[LinkedIn Scraper] Scrape.do 抓取超时（>%ss），视为抓取失败: %s",
            int(SCRAPE_LINKEDIN_TIMEOUT_SEC),
            linkedin_url,
        )
        return None
    except httpx.TimeoutException:
        logger.warning(
            "[LinkedIn Scraper] Scrape.do 抓取超时（>%ss），视为抓取失败: %s",
            int(SCRAPE_LINKEDIN_TIMEOUT_SEC),
            linkedin_url,
        )
        return None
    except httpx.HTTPError as e:
        logger.error("[LinkedIn Scraper] 爬取失败 %s: %s", linkedin_url, _redact_token(str(e)))
        return None
