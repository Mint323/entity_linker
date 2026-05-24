"""
从 LinkedIn 数据库或官网数据提取用户信息，并尝试找到对应的 X（Twitter）主页 URL。
步骤 2+3：单次 LLM 完成画像分析与 X 脑暴；步骤 4：Serper 每条 query = username + 关键身份词，最多 3 次并行 → 去重 → LLM 判（high/medium/low 均可返回，保留置信度）。
步骤 4 的 LLM 判定仍输入排序后的前 8 条候选，但只输出 ``is_match`` 与 ``confidence``。

环境变量 ``L2X_TEST_STEP_TIMING=1`` 时，返回字典附带 ``_step_timings_ms``、``_total_elapsed_ms``（各段相对耗时，毫秒）。
"""

import os
import time
from typing import Any, Dict, List
from urllib.parse import urlparse

from pydantic import BaseModel, Field

from ..utils.normalize import normalize_linkedin_url
from ..utils.linkedin_data_api import (
    get_linkedin_user_data,
    fetch_linkedin_profile_via_sociavault,
    search_linkedin_by_url,
)
from ..utils.x_api import (
    x_profile_url,
    x_handle_from_profile_url,
)
from ..utils.crawler import (
    extract_x_profile_url_handles,
    extract_x_related_handles,
    _hybrid_missing_experience_and_education,
)
from ..utils.llm_analyzer import (
    analyze_linkedin_profile_and_brainstorm_x,
    build_linkedin_profile_and_x_hints_fast,
    _call_llm,
)
from ..utils.search_engine import search_x_profiles_via_serper_google
from ..log import logger


def _is_supported_linkedin_url(url: str) -> bool:
    """Return True for supported LinkedIn person or company URLs."""
    if not url or not isinstance(url, str):
        return False
    parsed = urlparse(url.strip())
    host = (parsed.netloc or "").lower()
    if host != "linkedin.com" and not host.endswith(".linkedin.com"):
        return False
    path = (parsed.path or "").rstrip("/")
    for prefix in ("/in/", "/company/"):
        if path.startswith(prefix):
            slug = path[len(prefix) :].strip("/")
            return bool(slug)
    return False


def _is_linkedin_company_url(url: str) -> bool:
    if not url or not isinstance(url, str):
        return False
    parsed = urlparse(url.strip())
    path = (parsed.path or "").rstrip("/")
    return path.startswith("/company/") and bool(path[len("/company/") :].strip("/"))


def _clean_fact(value: Any) -> str | None:
    """Normalize one structured profile fact for hints / judge prompt text."""
    if value is None:
        return None
    if isinstance(value, bool):
        return None
    text = " ".join(str(value).strip().split())
    if not text or text.lower() in {"none", "null", "n/a", "na", "unknown", "?"}:
        return None
    return text


def _first_fact(*values: Any) -> str | None:
    for value in values:
        text = _clean_fact(value)
        if text:
            return text
    return None


def _dedupe_facts(items: List[Any], limit: int = 12) -> List[str]:
    out: List[str] = []
    seen: set[str] = set()
    for item in items:
        text = _clean_fact(item)
        if not text:
            continue
        key = text.lower()
        if key in seen:
            continue
        seen.add(key)
        out.append(text)
        if len(out) >= limit:
            break
    return out


def _coerce_first_hybrid_profile(result: Dict[str, Any]) -> Dict[str, Any] | None:
    """Local copy for l2x_test: pull the first profile from a hybrid response."""
    data = result.get("data")
    if isinstance(data, dict):
        rows = data.get("results")
        if isinstance(rows, list) and rows and isinstance(rows[0], dict):
            return rows[0]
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


def _normalize_hybrid_experience(raw_items: Any) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    if not isinstance(raw_items, list):
        return out
    for exp in raw_items:
        if not isinstance(exp, dict):
            continue
        out.append(
            {
                "title": exp.get("title"),
                "company": exp.get("company") or exp.get("company_name"),
                "description": exp.get("description"),
                "location": exp.get("location"),
                "is_current": exp.get("is_current"),
                "company_industry": exp.get("company_industry"),
                "company_hq_location": exp.get("company_hq_location"),
                "company_hq_country": exp.get("company_hq_country"),
                "company_twitter_url": exp.get("company_twitter_url"),
                "company_linkedin_url": exp.get("company_linkedin_url"),
                "company_website": exp.get("company_website"),
                "start_date": exp.get("start_date") or exp.get("date_from"),
                "end_date": exp.get("end_date") or exp.get("date_to"),
            }
        )
    return out


def _normalize_hybrid_education(raw_items: Any) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    if not isinstance(raw_items, list):
        return out
    for edu in raw_items:
        if not isinstance(edu, dict):
            continue
        out.append(
            {
                "school": (
                    edu.get("school")
                    or edu.get("school_name")
                    or edu.get("institution")
                    or edu.get("institution_name")
                ),
                "degree": edu.get("degree"),
                "field_of_study": edu.get("field_of_study"),
                "description": edu.get("description"),
                "start_date": edu.get("start_date") or edu.get("date_from_year"),
                "end_date": edu.get("end_date") or edu.get("date_to_year"),
            }
        )
    return out


def _skill_names(value: Any, limit: int = 8) -> List[str]:
    if not isinstance(value, list):
        return _dedupe_facts([value], limit=limit) if value else []
    items: List[Any] = []
    for skill in value[:limit]:
        if isinstance(skill, dict):
            items.append(skill.get("name") or skill.get("skill") or skill.get("title"))
        else:
            items.append(skill)
    return _dedupe_facts(items, limit=limit)


async def _enrich_hybrid_profile_for_l2x_test(
    normalized_url: str,
    linkedin_data: Dict,
) -> Dict:
    """
    l2x_test 本地增强：额外取一次 hybrid raw profile，把 country / industry /
    is_current / institution 等字段补回测试流程，不改公共 linkedin_data_api。
    """
    if not isinstance(linkedin_data, dict):
        return linkedin_data
    if linkedin_data.get("_source") != "hybrid_response_raw":
        return linkedin_data

    try:
        raw = await search_linkedin_by_url(normalized_url, size=1)
    except Exception as e:
        logger.info("  - Hybrid raw enrichment failed，保留精简画像: %s", e)
        return linkedin_data

    if not raw:
        return linkedin_data
    prof = _coerce_first_hybrid_profile(raw)
    if not prof:
        return linkedin_data

    enriched = dict(linkedin_data)
    for key in ("country", "industry", "skills", "regions"):
        if prof.get(key) is not None:
            enriched[key] = prof.get(key)

    experience = _normalize_hybrid_experience(prof.get("experience"))
    if experience:
        enriched["experience"] = experience
    education = _normalize_hybrid_education(prof.get("education"))
    if education:
        enriched["education"] = education

    enriched["_hybrid_raw_enriched_for_l2x_test"] = True
    logger.info(
        "  - Hybrid raw enriched l2x_test profile facts: country=%s industry=%s "
        "experience×%s education×%s",
        enriched.get("country"),
        enriched.get("industry"),
        len(enriched.get("experience") or []),
        len(enriched.get("education") or []),
    )
    return enriched


def _collect_serper_identity_keywords(x_hints, profile_baseline) -> List[str]:
    """收集 Serper 用的关键身份词：地区、职业、公司、行业等（去重保序）。"""
    out: List[str] = []
    seen: set[str] = set()

    def _add(term: str | None) -> None:
        t = (term or "").strip()
        if not t:
            return
        key = t.lower()
        if key in seen:
            return
        seen.add(key)
        out.append(t)

    for kw in x_hints.identity_keywords or []:
        _add(str(kw))

    identity = x_hints.identity_hints or {}
    for field in (
        "location",
        "country",
        "job_title",
        "current_title",
        "current_role",
        "current_company",
        "company",
        "industry",
        "company_industry",
        "current_company_industry",
        "education",
        "school",
        "degree",
        "community",
    ):
        _add(identity.get(field))

    if profile_baseline.location:
        _add(profile_baseline.location)
    if profile_baseline.current_company:
        _add(profile_baseline.current_company)

    return out


def _build_serper_step4_queries(
    x_hints,
    profile_baseline,
    candidate_x_handles: List[str],
    max_queries: int = 3,
) -> List[str]:
    """
    构建步骤 4 Serper 查询计划（最多 max_queries 次）。

    每条 query 仅由「可能 username + 一条关键身份词」组成，例如 ``m0nica Newsela``；
    search_engine 会再包成 ``(m0nica Newsela) site:x.com`` 发给 Serper API。
    username 与关键词轮询配对，尽量覆盖不同组合。
    """
    usernames: List[str] = []
    seen_user: set[str] = set()

    def _add_user(h: str) -> None:
        c = str(h).strip().lstrip("@")
        if not c:
            return
        key = c.lower()
        if key in seen_user:
            return
        seen_user.add(key)
        usernames.append(c)

    for u in x_hints.possible_usernames or []:
        _add_user(str(u))
    if not usernames:
        for h in candidate_x_handles or []:
            _add_user(str(h))

    if not usernames:
        return []

    keywords = _collect_serper_identity_keywords(x_hints, profile_baseline)

    plan: List[str] = []
    seen_plan: set[str] = set()
    idx = 0
    # 轮询 username × 关键词，去重后填满槽位
    while len(plan) < max_queries and idx < max_queries * len(usernames) * max(len(keywords), 1):
        u = usernames[idx % len(usernames)]
        if keywords:
            kw = keywords[idx % len(keywords)]
            q = f"{u} {kw}"
        else:
            q = u
        idx += 1
        qkey = q.lower()
        if qkey in seen_plan:
            continue
        seen_plan.add(qkey)
        plan.append(q)

    return plan[:max_queries]


def _rank_x_search_results_for_judge(
    rows: List[Dict],
    profile_baseline,
    x_hints,
    limit: int = 8,
) -> List[Dict]:
    """按用户名/标题/摘要与 LinkedIn 画像线索的重合度排序，减少送入 LLM 的噪音。"""
    anchors: List[str] = []

    def _add(term: str | None) -> None:
        t = "".join(ch for ch in str(term or "").lower() if ch.isalnum())
        if len(t) >= 3 and t not in anchors:
            anchors.append(t)

    identity = x_hints.identity_hints or {}
    for field in (
        "job_title",
        "current_title",
        "current_role",
        "role",
        "occupation",
        "location",
        "region",
        "city",
        "country",
        "current_company",
        "company",
        "industry",
        "company_industry",
        "current_company_industry",
        "education",
        "school",
        "degree",
    ):
        _add(identity.get(field))
    for kw in x_hints.identity_keywords or []:
        _add(kw)
    _add(profile_baseline.location)
    _add(profile_baseline.current_company)
    _add(profile_baseline.headline)
    for value in identity.values():
        _add(value)
    for h in x_hints.possible_usernames or []:
        _add(h)
    for h in getattr(profile_baseline, "possible_x_handles", []) or []:
        _add(h)
    if profile_baseline.name:
        name = str(profile_baseline.name)
        _add(name)
        _add(name.replace(" ", ""))
        parts = [p for p in name.split() if len(p) >= 3]
        for p in parts:
            _add(p)

    def _score(row: Dict) -> tuple:
        handle = x_handle_from_profile_url(row.get("link") or "") or ""
        text = " ".join(
            str(row.get(k) or "") for k in ("title", "link", "snippet")
        ).lower()
        compact = "".join(ch for ch in text if ch.isalnum())
        h_compact = "".join(ch for ch in handle.lower() if ch.isalnum())
        score = 0
        if row.get("_candidate_type") == "organization_suspect":
            score -= 100
        for idx, anchor in enumerate(anchors):
            weight = max(1, 8 - min(idx, 7))
            if anchor and anchor == h_compact:
                score += weight * 8
            elif anchor and (anchor in h_compact or h_compact in anchor):
                score += weight * 4
            elif anchor and anchor in compact:
                score += weight
        return (-score, rows.index(row))

    return sorted(rows, key=_score)[:limit]


def _linkedin_slug_from_url(value: object) -> str:
    parsed = urlparse(str(value or "").strip())
    return (parsed.path or "").rstrip("/").split("/")[-1].strip()


def _compact_identity(value: object) -> str:
    return "".join(ch for ch in str(value or "").lower() if ch.isalnum())


def _iter_text_values_with_paths(node: Any, path: str = ""):
    if isinstance(node, dict):
        for key, value in node.items():
            next_path = f"{path}.{key}" if path else str(key)
            yield from _iter_text_values_with_paths(value, next_path)
    elif isinstance(node, list):
        for idx, value in enumerate(node):
            next_path = f"{path}[{idx}]" if path else f"[{idx}]"
            yield from _iter_text_values_with_paths(value, next_path)
    elif isinstance(node, str):
        text = node.strip()
        if text:
            yield path, text


def _context_around_handle(text: str, handle: str, max_chars: int = 220) -> str:
    cleaned = " ".join(str(text or "").split())
    if len(cleaned) <= max_chars:
        return cleaned
    low = cleaned.lower()
    idx = low.find(str(handle or "").lower())
    if idx < 0:
        idx = 0
    start = max(0, idx - max_chars // 2)
    end = min(len(cleaned), start + max_chars)
    start = max(0, end - max_chars)
    prefix = "..." if start > 0 else ""
    suffix = "..." if end < len(cleaned) else ""
    return prefix + cleaned[start:end] + suffix


def _collect_linkedin_org_terms(linkedin_data: Dict) -> List[str]:
    terms: List[Any] = []
    if not isinstance(linkedin_data, dict):
        return []
    for item in (linkedin_data.get("experience") or [])[:20]:
        if not isinstance(item, dict):
            continue
        terms.extend(
            [
                item.get("company"),
                item.get("company_name"),
                item.get("organization"),
                item.get("company_industry"),
            ]
        )
    for item in (linkedin_data.get("education") or [])[:10]:
        if not isinstance(item, dict):
            continue
        terms.extend(
            [
                item.get("school"),
                item.get("school_name"),
                item.get("institution"),
                item.get("institution_name"),
            ]
        )
    terms.extend(
        [
            linkedin_data.get("company"),
            linkedin_data.get("current_company"),
            linkedin_data.get("school"),
            linkedin_data.get("institution"),
        ]
    )
    return _dedupe_facts(terms, limit=40)


def _collect_linkedin_person_terms(linkedin_data: Dict) -> List[str]:
    terms: List[Any] = []
    if not isinstance(linkedin_data, dict):
        return []
    name = (
        linkedin_data.get("full_name")
        or linkedin_data.get("name")
        or f"{linkedin_data.get('first_name', '') or ''} {linkedin_data.get('last_name', '') or ''}".strip()
    )
    terms.extend(
        [
            name,
            str(name or "").replace(" ", ""),
            linkedin_data.get("canonical_shorthand_name"),
            _linkedin_slug_from_url(linkedin_data.get("linkedin_url")),
        ]
    )
    shorthand_names = linkedin_data.get("shorthand_names") or []
    if isinstance(shorthand_names, list):
        terms.extend(shorthand_names)
    else:
        terms.append(shorthand_names)
    return _dedupe_facts(terms, limit=20)


def _classify_x_text_candidate(
    source_path: str,
    context: str,
    handle: str,
    org_terms: List[str],
    person_terms: List[str],
) -> tuple[str, List[str]]:
    path_l = (source_path or "").lower()
    context_l = (context or "").lower()
    reasons: List[str] = []

    org_path_terms = (
        "company",
        "organization",
        "employer",
        "school",
        "education",
        "institution",
        "university",
        "college",
    )
    strong_org_path_terms = (
        "company_twitter",
        "company_twitter_url",
        "company_x",
        "company_website",
        "company_linkedin",
        "school_url",
        "school_website",
    )
    if any(term in path_l for term in strong_org_path_terms):
        reasons.append("org_source_field")
    elif any(term in path_l for term in org_path_terms) and not any(
        term in path_l for term in ("summary", "about", "headline", "description")
    ):
        reasons.append("org_related_path")

    handle_norm = _compact_identity(handle)
    personal_match = False
    for term in person_terms:
        term_norm = _compact_identity(term)
        if len(term_norm) < 3 or not handle_norm:
            continue
        if handle_norm == term_norm or term_norm in handle_norm or handle_norm in term_norm:
            personal_match = True
            break

    for term in org_terms:
        term_norm = _compact_identity(term)
        if len(term_norm) < 3 or not handle_norm:
            continue
        if handle_norm == term_norm or term_norm in handle_norm or handle_norm in term_norm:
            reasons.append(f"handle_matches_org:{term}")
            break

    if any(
        phrase in context_l
        for phrase in (
            "official account",
            "official x",
            "official twitter",
            "company account",
            "organization account",
            "organisation account",
            "university account",
            "school account",
        )
    ):
        reasons.append("org_context")

    if any(
        word in context_l
        for word in (
            "official",
            "company",
            "university",
            "college",
            "school",
            "organization",
            "organisation",
            "news",
            "press",
        )
    ) and any(term in path_l for term in org_path_terms):
        reasons.append("org_context")

    if reasons and not personal_match:
        return "organization_suspect", reasons
    if any(term in path_l for term in ("summary", "about", "headline", "bio", "profile")):
        return "personal_context", []
    if personal_match:
        return "personal_context", []
    return "unknown", []


def _extract_x_profile_url_candidates_from_linkedin_data(linkedin_data: Dict) -> List[Dict]:
    """从 LinkedIn 结构化数据中提取 X URL，并带上来源 path/context 与组织账号风险标记。"""
    org_terms = _collect_linkedin_org_terms(linkedin_data)
    person_terms = _collect_linkedin_person_terms(linkedin_data)
    by_handle: Dict[str, Dict] = {}

    def priority(item: Dict) -> tuple[int, int]:
        candidate_type = item.get("candidate_type")
        type_score = {
            "personal_context": 3,
            "unknown": 2,
            "organization_suspect": 1,
        }.get(candidate_type, 0)
        raw_penalty = 0 if item.get("source_path") == "raw_text" else 1
        return type_score, raw_penalty

    for source_path, text in _iter_text_values_with_paths(linkedin_data):
        handles = extract_x_profile_url_handles(text)
        if not handles:
            continue
        for handle in handles:
            context = _context_around_handle(text, handle)
            candidate_type, reasons = _classify_x_text_candidate(
                source_path,
                context,
                handle,
                org_terms,
                person_terms,
            )
            item = {
                "handle": handle,
                "url": x_profile_url(handle),
                "source_path": source_path,
                "context": context,
                "candidate_type": candidate_type,
                "filter_reasons": reasons,
            }
            key = handle.lower()
            old = by_handle.get(key)
            if old is None or priority(item) > priority(old):
                by_handle[key] = item
    return list(by_handle.values())


def _x_profile_rows_from_text_candidates(candidates: List[Dict]) -> List[Dict]:
    """把 LinkedIn 文本中提取到的 X URL 候选转成最终 LLM 可判断的 row。"""
    rows: List[Dict] = []
    seen: set[str] = set()
    for candidate in candidates or []:
        if not isinstance(candidate, dict):
            continue
        h = str(candidate.get("handle") or "").strip().lstrip("@")
        if not h:
            continue
        url = x_profile_url(h)
        key = url.lower()
        if key in seen:
            continue
        seen.add(key)
        candidate_type = candidate.get("candidate_type") or "unknown"
        source_path = candidate.get("source_path") or "unknown"
        context = candidate.get("context") or ""
        reasons = candidate.get("filter_reasons") or []
        rows.append(
            {
                "title": f"X profile URL extracted from LinkedIn text: @{h}",
                "link": url,
                "snippet": (
                    f"candidate_type={candidate_type}; source_path={source_path}; "
                    f"context={context}; filter_reasons={', '.join(reasons) or 'none'}."
                ),
                "_source": "linkedin_text_regex",
                "_candidate_type": candidate_type,
                "_text_source_path": source_path,
                "_text_context": context,
                "_filter_reasons": reasons,
            }
        )
    return rows


def _collect_candidate_org_terms(linkedin_data: Dict, profile_baseline, x_hints) -> List[str]:
    terms: List[Any] = []
    terms.extend(_collect_linkedin_org_terms(linkedin_data))
    identity = getattr(x_hints, "identity_hints", None) or {}
    for key in (
        "current_company",
        "company",
        "school",
        "education",
        "institution",
        "university",
        "current_company_industry",
        "company_industry",
    ):
        terms.append(identity.get(key))
    terms.append(getattr(profile_baseline, "current_company", None))
    return _dedupe_facts(terms, limit=60)


def _collect_candidate_person_terms(linkedin_data: Dict, profile_baseline, x_hints) -> List[str]:
    terms: List[Any] = []
    terms.extend(_collect_linkedin_person_terms(linkedin_data))
    terms.extend(getattr(profile_baseline, "possible_x_handles", []) or [])
    terms.extend(getattr(x_hints, "possible_usernames", []) or [])
    if getattr(profile_baseline, "name", None):
        terms.append(profile_baseline.name)
        terms.append(str(profile_baseline.name).replace(" ", ""))
    return _dedupe_facts(terms, limit=60)


def _mark_search_rows_with_org_context(
    rows: List[Dict],
    linkedin_data: Dict,
    profile_baseline,
    x_hints,
) -> List[Dict]:
    """给 Serper 候选补充组织账号风险标记；不直接过滤，交给排序与最终 LLM。"""
    org_terms = _collect_candidate_org_terms(linkedin_data, profile_baseline, x_hints)
    person_terms = _collect_candidate_person_terms(linkedin_data, profile_baseline, x_hints)
    marked: List[Dict] = []
    for row in rows or []:
        if not isinstance(row, dict):
            continue
        handle = x_handle_from_profile_url(row.get("link") or "")
        if not handle:
            marked.append(row)
            continue
        context = " ".join(
            str(row.get(k) or "") for k in ("title", "snippet")
        ).strip()
        candidate_type, reasons = _classify_x_text_candidate(
            row.get("_source") or "serper_search_result",
            context,
            handle,
            org_terms,
            person_terms,
        )
        if candidate_type == "unknown" and not reasons:
            marked.append(row)
            continue
        new_row = dict(row)
        new_row["_candidate_type"] = candidate_type
        new_row["_text_source_path"] = row.get("_source") or "serper_search_result"
        new_row["_text_context"] = context
        new_row["_filter_reasons"] = reasons
        marked.append(new_row)
    return marked


def _x_profile_rows_from_raw_text(raw_text: str) -> List[Dict]:
    candidates: List[Dict] = []
    for handle in extract_x_profile_url_handles(raw_text):
        candidates.append(
            {
                "handle": handle,
                "url": x_profile_url(handle),
                "source_path": "raw_text",
                "context": _context_around_handle(raw_text, handle),
                "candidate_type": "unknown",
                "filter_reasons": [],
            }
        )
    return _x_profile_rows_from_text_candidates(candidates)


def _split_text_candidate_rows_for_llm(
    rows: List[Dict],
    profile_baseline,
    x_hints,
) -> tuple[List[Dict], List[Dict]]:
    """过滤明显公司/学校/组织候选；若它强匹配个人 handle 猜测则保留。"""
    personal_terms: List[Any] = []
    personal_terms.extend(getattr(profile_baseline, "possible_x_handles", []) or [])
    personal_terms.extend(getattr(x_hints, "possible_usernames", []) or [])
    if profile_baseline.name:
        personal_terms.append(profile_baseline.name)
        personal_terms.append(str(profile_baseline.name).replace(" ", ""))
    personal_norms = {_compact_identity(term) for term in personal_terms if _compact_identity(term)}

    kept: List[Dict] = []
    filtered: List[Dict] = []
    for row in rows or []:
        handle_norm = _compact_identity(x_handle_from_profile_url(row.get("link") or ""))
        if (
            row.get("_candidate_type") == "organization_suspect"
            and handle_norm not in personal_norms
        ):
            filtered.append(row)
        else:
            kept.append(row)
    return kept, filtered


def _merge_x_candidate_rows(*row_groups: List[Dict]) -> List[Dict]:
    """合并文本正则候选与 Serper 候选，按 profile URL 去重并保序。"""
    merged: List[Dict] = []
    seen: set[str] = set()
    for rows in row_groups:
        for row in rows or []:
            if not isinstance(row, dict):
                continue
            link = (row.get("link") or "").strip()
            handle = x_handle_from_profile_url(link)
            if not handle:
                continue
            key = x_profile_url(handle).lower()
            if key in seen:
                continue
            seen.add(key)
            if link != x_profile_url(handle):
                row = dict(row)
                row["link"] = x_profile_url(handle)
            merged.append(row)
    return merged


class _XMatchDecision(BaseModel):
    """轻量 LLM 输出：判断候选集中是否存在匹配、匹配序号以及置信度。"""

    is_match: bool = Field(description="Whether the candidate is the same person")
    confidence: str = Field(description="Confidence level: high / medium / low")
    matched_index: int | None = Field(
        default=None,
        description="1-based index of the matching candidate; null when no candidate matches",
    )


async def _judge_x_results_match_only(
    linkedin_profile_text: str,
    x_search_results: List[Dict],
) -> _XMatchDecision:
    """让 LLM 判断前 8 个候选中是否存在匹配，输出 is_match/confidence/matched_index。"""

    def _short(value: object, max_chars: int) -> str:
        text = " ".join(str(value or "").strip().split())
        if len(text) <= max_chars:
            return text
        cut = text[:max_chars]
        last_space = cut.rfind(" ")
        if last_space > max_chars * 0.75:
            cut = cut[:last_space]
        return cut + " ..."

    profile_text = _short(linkedin_profile_text, 700)
    rows = x_search_results[:8]
    results_text = "\n".join(
        [
            (
                f"{i}. handle=@{_short(x_handle_from_profile_url(r.get('link') or ''), 30)} | "
                f"type={_short(r.get('_candidate_type') or r.get('_source') or 'serper', 40)} | "
                f"source={_short(r.get('_text_source_path') or r.get('_source') or 'serper', 90)} | "
                f"title={_short(r.get('title'), 100)} | "
                f"url={_short(r.get('link'), 90)} | "
                f"context={_short(r.get('_text_context'), 220)} | "
                f"flags={_short(', '.join(r.get('_filter_reasons') or []), 100)} | "
                f"snippet={_short(r.get('snippet'), 180)}"
            )
            for i, r in enumerate(rows, 1)
        ]
    )
    prompt = f"""
Decide whether one of these X (Twitter) candidates is the same person as the LinkedIn profile.

Decision rules:
- Return false for company, school, product, community, news/media, or organization accounts, even if
  they appear in the LinkedIn profile as an employer, school, or project.
- Candidates may include a type/source/context/flags line. Treat organization_suspect,
  org_source_field, org_related_path, org_context, or handle_matches_org as strong negative evidence.
- You may return high confidence when the X handle strongly matches the LinkedIn shorthand, GitHub
  username-style identity, or person's name, especially when the title/snippet does not look like an
  organization account.
- If the username/handle is unrelated, you may still return high confidence when the candidate profile
  has strong overlap with the person's profile, such as the same full name plus company, role, location,
  school, website, community, or distinctive project.
- If there is only name similarity and no other evidence, return is_match=true with medium confidence.
- Do not match on vague role overlap alone.

LinkedIn profile:
{profile_text}

X candidates:
{results_text}

Return only structured fields: is_match, confidence, and matched_index.
matched_index must be the 1-based candidate number, or null when is_match is false.
confidence must be high, medium, or low.
"""

    try:
        content = await _call_llm(
            messages=[
                {
                    "role": "system",
                    "content": "You are a strict identity matching assistant. Output only match decision, confidence, and matched candidate index.",
                },
                {"role": "user", "content": prompt},
            ],
            response_format=_XMatchDecision,
            temperature=0.0,
            max_tokens=40,
        )
        decision = _XMatchDecision.model_validate_json(content)
        decision.confidence = (decision.confidence or "low").strip().lower()
        if decision.confidence not in {"high", "medium", "low"}:
            decision.confidence = "low"
        if not decision.is_match:
            decision.matched_index = None
        elif not isinstance(decision.matched_index, int) or not (1 <= decision.matched_index <= len(rows)):
            decision.is_match = False
            decision.confidence = "low"
            decision.matched_index = None
        return decision
    except Exception as e:
        logger.error("[LLM] Failed to judge X results: %s", e)
        return _XMatchDecision(is_match=False, confidence="low")


def _select_current_experience(linkedin_data: Dict) -> Dict:
    experience = linkedin_data.get("experience") or []
    if not isinstance(experience, list):
        return {}
    first: Dict = {}
    for item in experience:
        if not isinstance(item, dict):
            continue
        if not first:
            first = item
        if item.get("is_current") is True:
            return item
    return first


def _append_l2x_test_profile_facts(
    enriched_profile_text: str,
    linkedin_data: Dict,
    profile_baseline,
    x_hints,
) -> str:
    """
    Append structured hybrid facts to the profile text sent to final LLM judging.
    Kept local to l2x_test so the production linker behavior is untouched.
    """
    if not isinstance(linkedin_data, dict):
        return enriched_profile_text

    identity = dict(x_hints.identity_hints or {})
    current_exp = _select_current_experience(linkedin_data)
    education_rows = linkedin_data.get("education") or []
    first_edu = education_rows[0] if isinstance(education_rows, list) and education_rows else {}
    if not isinstance(first_edu, dict):
        first_edu = {}

    current_company = _first_fact(
        identity.get("current_company"),
        identity.get("company"),
        current_exp.get("company"),
        current_exp.get("company_name"),
        profile_baseline.current_company,
    )
    current_title = _first_fact(
        identity.get("current_title"),
        identity.get("job_title"),
        current_exp.get("title"),
    )
    company_industry = _first_fact(
        identity.get("current_company_industry"),
        identity.get("company_industry"),
        current_exp.get("company_industry"),
    )
    education = _first_fact(
        identity.get("education"),
        first_edu.get("school"),
        first_edu.get("school_name"),
        first_edu.get("institution"),
        first_edu.get("degree"),
    )
    school = _first_fact(
        identity.get("school"),
        first_edu.get("school"),
        first_edu.get("school_name"),
        first_edu.get("institution"),
    )
    degree = _first_fact(identity.get("degree"), first_edu.get("degree"))

    facts: List[str] = []

    def add(label: str, *values: Any) -> None:
        value = _first_fact(*values)
        if value:
            facts.append(f"{label}: {value}")

    add("Country", identity.get("country"), linkedin_data.get("country"))
    add("Industry", identity.get("industry"), linkedin_data.get("industry"))
    add("Current title", current_title)
    add("Current company", current_company)
    add("Company industry", company_industry)
    add("Company HQ", current_exp.get("company_hq_location"), current_exp.get("company_hq_country"))
    add("Education", education)
    add("School", school)
    add("Degree", degree)

    skills = _skill_names(linkedin_data.get("skills"), limit=8)
    if skills:
        facts.append(f"Skills: {', '.join(skills)}")

    experience_lines: List[str] = []
    for item in (linkedin_data.get("experience") or [])[:3]:
        if not isinstance(item, dict):
            continue
        title = _first_fact(item.get("title"))
        company = _first_fact(item.get("company"), item.get("company_name"))
        industry = _first_fact(item.get("company_industry"))
        loc = _first_fact(item.get("location"), item.get("company_hq_location"))
        if not title and not company:
            continue
        line = " @ ".join(x for x in (title, company) if x)
        extras = _dedupe_facts([industry, loc], limit=2)
        if extras:
            line = f"{line} ({', '.join(extras)})"
        experience_lines.append(line)
    if experience_lines:
        facts.append(f"Experience: {'; '.join(experience_lines)}")

    facts = _dedupe_facts(facts, limit=16)
    if not facts:
        return enriched_profile_text

    suffix = "Structured LinkedIn facts for identity verification:\n" + "\n".join(
        f"- {fact}" for fact in facts
    )
    if enriched_profile_text:
        return f"{enriched_profile_text}\n{suffix}"
    return suffix


def _store_profile_and_x_hints(
    linkedin_api_info: Dict,
    profile_baseline,
    x_hints,
    x_handles_from_linkedin: List[str],
) -> tuple:
    """写入 profile / x_hints / candidate_x_handles，返回 (enriched_profile_text, candidate_x_handles)。"""
    linkedin_data = linkedin_api_info.get("linkedin_data") or {}
    identity_hints = dict(x_hints.identity_hints or {})
    if isinstance(linkedin_data, dict):
        current_exp = _select_current_experience(linkedin_data)
        education_rows = linkedin_data.get("education") or []
        first_edu = education_rows[0] if isinstance(education_rows, list) and education_rows else {}
        if not isinstance(first_edu, dict):
            first_edu = {}
        current_company = _first_fact(
            current_exp.get("company"),
            current_exp.get("company_name"),
            profile_baseline.current_company,
        )
        current_title = _first_fact(current_exp.get("title"))
        if current_company and current_company != profile_baseline.current_company:
            profile_baseline.current_company = current_company
        current_keywords = _dedupe_facts(
            [
                current_company,
                linkedin_data.get("location"),
                current_title,
                linkedin_data.get("country"),
                current_exp.get("company_industry"),
                linkedin_data.get("industry"),
                first_edu.get("school")
                or first_edu.get("school_name")
                or first_edu.get("institution")
                or first_edu.get("degree"),
            ],
            limit=3,
        )
        if current_keywords:
            x_hints.identity_keywords = current_keywords
        extra_identity = {
            "country": linkedin_data.get("country"),
            "industry": linkedin_data.get("industry"),
            "current_company": current_company,
            "company": current_company,
            "job_title": current_title,
            "current_title": current_title,
            "company_industry": current_exp.get("company_industry"),
            "current_company_industry": current_exp.get("company_industry"),
            "company_hq_location": current_exp.get("company_hq_location"),
            "school": (
                first_edu.get("school")
                or first_edu.get("school_name")
                or first_edu.get("institution")
            ),
            "degree": first_edu.get("degree"),
        }
        for key, value in extra_identity.items():
            cleaned = _clean_fact(value)
            if not cleaned:
                continue
            if key in {
                "company",
                "job_title",
                "current_company",
                "current_title",
                "company_industry",
                "current_company_industry",
                "company_hq_location",
            }:
                identity_hints[key] = cleaned
            elif key not in identity_hints or not identity_hints.get(key):
                identity_hints[key] = cleaned
        if not identity_hints.get("education"):
            education = _first_fact(
                first_edu.get("school"),
                first_edu.get("school_name"),
                first_edu.get("institution"),
                first_edu.get("degree"),
            )
            if education:
                identity_hints["education"] = education

    linkedin_api_info["profile_baseline"] = profile_baseline.model_dump()
    linkedin_api_info["x_hints"] = {
        "possible_usernames": x_hints.possible_usernames,
        "identity_keywords": x_hints.identity_keywords,
        "identity_hints": identity_hints,
    }
    x_hints.identity_hints = identity_hints
    enriched_profile_text = _append_l2x_test_profile_facts(
        profile_baseline.build_profile_text(),
        linkedin_data,
        profile_baseline,
        x_hints,
    )
    candidate_x_handles = list(
        dict.fromkeys(
            list(x_handles_from_linkedin)
            + list(profile_baseline.possible_x_handles or [])
            + list(x_hints.possible_usernames or [])
        )
    )
    linkedin_api_info["candidate_x_handles"] = candidate_x_handles
    return enriched_profile_text, candidate_x_handles


class _L2XTestStepTimer:
    """环境变量 ``L2X_TEST_STEP_TIMING=1`` 时记录各步骤相对耗时并写入返回字典。"""

    __slots__ = ("enabled", "t0", "t_last", "rows")

    def __init__(self) -> None:
        self.enabled = os.environ.get("L2X_TEST_STEP_TIMING", "").lower() in (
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


async def find_x_from_linkedin(linkedin_url: str) -> Dict:
    """
    从 LinkedIn URL 查找 X（Twitter）账号主页。

    Args:
        linkedin_url: LinkedIn 个人主页 URL

    Returns:
        结果字典，包含：
        - status: "found" / "not_found" / "linkedin_not_exist"
        - x_username: X 用户名（无 @，找到时）
        - x_url: ``https://x.com/...``（找到时），否则 None
        - confidence: 置信度
        - reasoning: 判断理由
        - ``L2X_TEST_STEP_TIMING=1`` 时另含 ``_step_timings_ms``、``_total_elapsed_ms``（各段耗时，毫秒）。
    """

    st = _L2XTestStepTimer()
    force_llm_brainstorm = os.environ.get("L2X_FORCE_LLM_BRAINSTORM", "").lower() in (
        "1",
        "true",
        "yes",
    )

    # ──────────────────────────────────────────────
    # 步骤1：验证 LinkedIn URL 的有效性和存在性
    # ──────────────────────────────────────────────
    logger.info(f"Step 1: verify LinkedIn URL '{linkedin_url}' 的有效性和存在性...")
    normalized_url = normalize_linkedin_url(linkedin_url)
    if not normalized_url or not _is_supported_linkedin_url(normalized_url):
        logger.info("LinkedIn URL is invalid")
        st.mark("0_invalid_url")
        return st.wrap(
            {
                "status": "linkedin_not_exist",
                "x_username": None,
                "x_url": None,
                "confidence": None,
                "reasoning": "LinkedIn URL is invalid or not a supported profile/company URL",
                "linkedin_api_info": None,
            }
        )
    if _is_linkedin_company_url(normalized_url):
        logger.info("LinkedIn company URL detected，保留 company URL 直接返回")
        st.mark("0_company_url")
        return st.wrap(
            {
                "status": "company_url",
                "x_username": None,
                "x_url": None,
                "linkedin_company_url": normalized_url,
                "confidence": "high",
                "reasoning": "Input is a LinkedIn company URL; preserved normalized company URL without running person-to-X matching",
                "linkedin_api_info": {
                    "linkedin_data": {
                        "linkedin_url": normalized_url,
                        "_source": "company_url_input",
                    }
                },
            }
        )

    linkedin_data = await get_linkedin_user_data(normalized_url)
    from_hybrid_json = (
        isinstance(linkedin_data, dict)
        and linkedin_data.get("_source") == "hybrid_response_raw"
    )

    if not linkedin_data:
        logger.info(
            "Hybrid 无可用画像（请求失败、或成功但无命中），使用 SociaVault 获取 LinkedIn profile..."
        )
        linkedin_data = await fetch_linkedin_profile_via_sociavault(normalized_url)
        from_hybrid_json = False
    elif from_hybrid_json and _hybrid_missing_experience_and_education(linkedin_data):
        logger.info(
            "Hybrid profile missing experience与教育记录，使用 SociaVault 补抓 LinkedIn profile..."
        )
        scraped = await fetch_linkedin_profile_via_sociavault(normalized_url)
        if scraped:
            linkedin_data = scraped
            from_hybrid_json = False
            logger.info("✓ SociaVault fallback succeeded，后续使用结构化 profile 数据")
        else:
            logger.info("SociaVault fallback failed，丢弃 hybrid 精简画像，降级到 URL 提取")
            linkedin_data = None
            from_hybrid_json = False

    if from_hybrid_json:
        logger.info(
            "Data Search hybrid succeeded；跳过 SociaVault，进入步骤2/3（hybrid 精简画像：姓名/Bio/工作/教育）"
        )
        linkedin_data = await _enrich_hybrid_profile_for_l2x_test(
            normalized_url,
            linkedin_data,
        )
    elif isinstance(linkedin_data, dict) and linkedin_data.get("_source") == "sociavault":
        logger.info("✓ LinkedIn profile data fetched via SociaVault，进入步骤2/3")

    st.mark("1_linkedin_fetch")

    if not linkedin_data:
        logger.info("Both database and crawl failed，从 URL 提取基础信息，使用规则 fast path 画像+脑暴...")
        vanity = normalized_url.rstrip("/").split("/")[-1]
        vanity_name = vanity.replace("-", " ").title() if vanity else None
        linkedin_data = {"linkedin_url": normalized_url, "name": vanity_name, "_source": "url_only"}
        linkedin_api_info = {"linkedin_data": linkedin_data}
        logger.info(f"  - Name inferred from URL: {vanity_name}")

        if force_llm_brainstorm:
            logger.info("Step 2+3: URL-only LLM 画像分析 + X 脑暴（强制 LLM 对比测试）...")
            fast_profile_and_hints = None
        else:
            logger.info("Step 2+3: URL-only 规则画像分析 + X 脑暴（跳过 LLM）...")
            fast_profile_and_hints = build_linkedin_profile_and_x_hints_fast(linkedin_data)
        if fast_profile_and_hints and not force_llm_brainstorm:
            profile_baseline, x_hints = fast_profile_and_hints
            linkedin_api_info["profile_and_x_hints_source"] = "url_rules_fast_path"
        else:
            profile_baseline, x_hints = await analyze_linkedin_profile_and_brainstorm_x(linkedin_data)
            linkedin_api_info["profile_and_x_hints_source"] = "llm"
        enriched_profile_text, candidate_x_handles = _store_profile_and_x_hints(
            linkedin_api_info, profile_baseline, x_hints, []
        )
        logger.info(f"  - User profile: {profile_baseline.name} | {profile_baseline.headline}")
        logger.info(f"  - Inferred X handles: {profile_baseline.possible_x_handles}")
        logger.info(f"  - Brainstormed usernames: {x_hints.possible_usernames}")
        logger.info(f"  - Identity keywords: {x_hints.identity_keywords}")

        st.mark("2_profile_and_brainstorm_x")

    else:
        if (
            isinstance(linkedin_data, dict)
            and linkedin_data.get("_source") == "hybrid_response_raw"
        ):
            logger.info(
                "✓ Proceeding with hybrid profile to步骤2+3（单次 LLM 画像+X 脑暴，未调用 SociaVault）"
            )
        else:
            logger.info("LinkedIn user exists")
        linkedin_api_info = {"linkedin_data": linkedin_data}

        # ──────────────────────────────────────────────
        # 步骤2+3：文本宽匹配 X；未命中则单次 LLM 画像 + X 脑暴
        # ──────────────────────────────────────────────
        logger.info("Step 2+3: 从 LinkedIn 文本检测 X；若无命中则单次 LLM 画像分析 + X 脑暴...")

        if isinstance(linkedin_data, dict):
            x_text_candidates = _extract_x_profile_url_candidates_from_linkedin_data(
                linkedin_data
            )
            x_direct_handles_from_linkedin = [
                str(c.get("handle") or "")
                for c in x_text_candidates
                if c.get("handle")
            ]
            x_handles_from_linkedin = list(x_direct_handles_from_linkedin)
            x_rows_from_linkedin_text = _x_profile_rows_from_text_candidates(
                x_text_candidates
            )
        else:
            raw_text = str(linkedin_data)
            x_direct_handles_from_linkedin = extract_x_profile_url_handles(raw_text)
            x_handles_from_linkedin = extract_x_related_handles(raw_text)
            x_text_candidates = []
            x_rows_from_linkedin_text = _x_profile_rows_from_raw_text(raw_text)
        linkedin_api_info["x_profile_url_handles_from_text"] = list(
            x_direct_handles_from_linkedin
        )
        linkedin_api_info["x_related_handles_from_text"] = list(x_handles_from_linkedin)
        linkedin_api_info["x_profile_url_candidate_contexts_from_text"] = x_text_candidates
        linkedin_api_info["x_profile_url_candidates_from_text"] = x_rows_from_linkedin_text
        if x_direct_handles_from_linkedin:
            logger.info(
                f"✓ 文本中明确匹配到 {len(x_direct_handles_from_linkedin)} 个 X/Twitter profile URL，"
                "不直接返回，将作为候选送最终 LLM 判断；"
                f"全部: {x_direct_handles_from_linkedin}"
            )
            st.mark("2_text_x_candidates")

        if x_handles_from_linkedin:
            logger.info(
                "  - 文本中仅宽匹配到 X 候选 handle（不直接采纳，送后续 Serper/LLM 判断）: "
                f"{x_handles_from_linkedin}"
            )
        else:
            logger.info("  - No matches found in text X 相关 handle（宽匹配），继续单次 LLM 画像+X 脑暴")

        if force_llm_brainstorm:
            logger.info("  - Force LLM profile + X brainstorm enabled")
            fast_profile_and_hints = None
        else:
            fast_profile_and_hints = build_linkedin_profile_and_x_hints_fast(linkedin_data)
        if fast_profile_and_hints and not force_llm_brainstorm:
            profile_baseline, x_hints = fast_profile_and_hints
            source = linkedin_data.get("_source") if isinstance(linkedin_data, dict) else None
            linkedin_api_info["profile_and_x_hints_source"] = (
                "sociavault_rules_fast_path"
                if source == "sociavault"
                else "hybrid_rules_fast_path"
            )
            logger.info(
                "  - Rules fast path generated profile + X hints without LLM"
            )
        else:
            profile_baseline, x_hints = await analyze_linkedin_profile_and_brainstorm_x(linkedin_data)
            linkedin_api_info["profile_and_x_hints_source"] = "llm"
        st.mark("2_profile_and_brainstorm_x")
        enriched_profile_text, candidate_x_handles = _store_profile_and_x_hints(
            linkedin_api_info, profile_baseline, x_hints, x_handles_from_linkedin
        )
        logger.info(f"  - User profile: {profile_baseline.name} | {profile_baseline.headline}")
        logger.info(f"  - Inferred X handles: {profile_baseline.possible_x_handles}")
        logger.info(f"  - Brainstormed usernames: {x_hints.possible_usernames}")
        logger.info(f"  - Identity keywords: {x_hints.identity_keywords}")
        logger.info(f"  - Identity hints: {x_hints.identity_hints}")

    # ──────────────────────────────────────────────
    # 步骤4：Serper 每条 query = username + 一条关键身份词（地区/职业/公司等），最多 3 次并行。
    # ──────────────────────────────────────────────
    logger.info("Step 4: Serper 并行（≤3 次）站内 Search X 主页 → 去重 → LLM 判断...")

    serper_plan = _build_serper_step4_queries(
        x_hints,
        profile_baseline,
        candidate_x_handles,
        max_queries=3,
    )
    logger.info(
        f"  - Serper 查询计划（username + 关键身份词，共 {len(serper_plan)} 条）: {serper_plan}"
    )

    all_search_results, serper_full_queries = await search_x_profiles_via_serper_google(
        serper_plan,
        extra_handles=None,
        max_queries=3,
    )
    all_search_results = _mark_search_rows_with_org_context(
        all_search_results,
        linkedin_api_info.get("linkedin_data") or {},
        profile_baseline,
        x_hints,
    )
    st.mark("4a_serper_parallel")

    linkedin_api_info["x_search_queries"] = serper_plan
    linkedin_api_info["serper_step4_queries"] = serper_full_queries
    linkedin_api_info["x_serper_search_result_count"] = len(all_search_results)

    x_rows_from_linkedin_text = linkedin_api_info.get("x_profile_url_candidates_from_text")
    if not isinstance(x_rows_from_linkedin_text, list):
        x_rows_from_linkedin_text = []
    kept_text_rows, filtered_text_rows = _split_text_candidate_rows_for_llm(
        x_rows_from_linkedin_text,
        profile_baseline,
        x_hints,
    )
    linkedin_api_info["x_profile_url_candidates_from_text_kept"] = kept_text_rows
    linkedin_api_info["x_profile_url_candidates_from_text_filtered"] = filtered_text_rows
    linkedin_api_info["x_text_regex_candidate_count_all"] = len(x_rows_from_linkedin_text)
    linkedin_api_info["x_text_regex_candidate_count_kept"] = len(kept_text_rows)
    linkedin_api_info["x_text_regex_candidate_count_filtered"] = len(filtered_text_rows)
    if filtered_text_rows:
        logger.info(
            "  - 过滤/标记文本正则中的组织候选 %s 个，不送最终 LLM 直接匹配",
            len(filtered_text_rows),
        )
    all_candidate_rows = _merge_x_candidate_rows(
        kept_text_rows,
        all_search_results,
    )
    linkedin_api_info["x_search_result_count"] = len(all_candidate_rows)
    linkedin_api_info["x_text_regex_candidate_count"] = len(kept_text_rows)

    for fq in serper_full_queries[:3]:
        logger.info(f"  - Serper q: {fq}")
    handles_preview: List[str] = []
    for r in all_candidate_rows:
        h = x_handle_from_profile_url(r.get("link") or "")
        if h and h.lower() not in {x.lower() for x in handles_preview}:
            handles_preview.append(h)
    for u in handles_preview[:15]:
        logger.info(f"  - Serper 命中 X profile: {u}")
    if len(handles_preview) > 15:
        logger.info(f"  - ... 共 {len(handles_preview)} 个去重后的 X 主页候选")

    if not all_candidate_rows:
        logger.info("Serper 与 LinkedIn 文本正则均未返回可用的 X 个人主页候选")
        return st.wrap(
            {
                "status": "not_found",
                "x_username": None,
                "x_url": None,
                "confidence": None,
                "reasoning": "All steps failed to find a matching X user",
                "linkedin_api_info": linkedin_api_info,
            }
        )

    logger.info(
        f"  - Got {len(all_candidate_rows)} deduplicated X profile candidate rows "
        f"（文本正则保留 {len(kept_text_rows)}/全部 {len(x_rows_from_linkedin_text)}，"
        f"Serper {len(all_search_results)}）"
    )

    llm_input_rows = _rank_x_search_results_for_judge(
        all_candidate_rows,
        profile_baseline,
        x_hints,
        limit=8,
    )
    linkedin_api_info["x_search_result_count_sent_to_llm"] = len(llm_input_rows)
    linkedin_api_info["x_candidates_sent_to_lightweight_llm"] = llm_input_rows
    logger.info(
        f"  - Sending top {len(llm_input_rows)} ranked results to lightweight LLM judgment "
        "(output only is_match/confidence/matched_index)..."
    )
    search_match = await _judge_x_results_match_only(
        enriched_profile_text,
        llm_input_rows,
    )
    st.mark("4b_llm_judge_x")
    logger.info(
        f"  - LLM 判断: is_match={search_match.is_match}, "
        f"confidence={search_match.confidence}, matched_index={search_match.matched_index}"
    )

    conf_raw = (search_match.confidence or "low").strip().lower()
    matched_candidate = {}
    if search_match.matched_index:
        matched_candidate = llm_input_rows[search_match.matched_index - 1]
    matched_handle = x_handle_from_profile_url(matched_candidate.get("link") or "") or ""
    matched_url = x_profile_url(matched_handle) if matched_handle else None
    linkedin_api_info["x_llm_matched_index"] = search_match.matched_index
    linkedin_api_info["x_llm_matched_candidate"] = matched_candidate

    if search_match.is_match and matched_handle:
        confidence = conf_raw if conf_raw in {"high", "medium", "low"} else "low"
        logger.info(f"✓ LLM {confidence} 置信度，直接返回: {matched_handle}")
        return st.wrap(
            {
                "status": "found",
                "x_username": matched_handle,
                "x_url": matched_url or x_profile_url(matched_handle),
                "confidence": confidence,
                "reasoning": f"LinkedIn 文本正则候选 + Serper top8 + lightweight LLM {confidence} 置信度判断",
                "linkedin_api_info": linkedin_api_info,
            }
        )

    logger.info("LLM 未确认匹配或无有效 X URL/handle")
    return st.wrap(
        {
            "status": "not_found",
            "x_username": None,
            "x_url": None,
            "confidence": search_match.confidence,
            "reasoning": "Serper top8 + lightweight LLM 未匹配",
            "linkedin_api_info": linkedin_api_info,
        }
    )
