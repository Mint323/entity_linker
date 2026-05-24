"""
从LinkedIn数据库或LinkedIn官网中提取用户信息，并尝试在GitHub上找到对应的用户和仓库
"""

import asyncio
from typing import Dict, List
from difflib import SequenceMatcher
from ..utils.normalize import normalize_linkedin_url
from ..utils.linkedin_data_api import (
    get_linkedin_user_data,
    fetch_linkedin_profile_via_sociavault,
)
from ..utils.github_api import (
    search_github_users,
    github_profile_url,
)
from ..utils.crawler import (
    collect_text_from_data,
    extract_github_related_usernames,
    _hybrid_missing_experience_and_education,
)
from ..utils.llm_analyzer import (
    brainstorm_github_candidates,
    judge_github_search_results_lite,
    GitHubSearchHints,
    LinkedInProfileBaseline,
)
from ..utils.search_engine import search_google

import re

from ..log import logger
from ..utils.normalize import GITHUB_RESERVED

_GITHUB_PROFILE_RE = re.compile(
    r"https?://(?:www\.)?github\.com/([A-Za-z0-9](?:[A-Za-z0-9\-]*[A-Za-z0-9])?)(?:/|\?|#|$)",
    re.IGNORECASE,
)


def _filter_github_profiles(search_results: List[Dict]) -> List[Dict]:
    """从 Google Search结果中筛选 GitHub 个人主页，提取 login。"""
    out: List[Dict] = []
    seen: set = set()
    for item in search_results:
        link = (item.get("link") or "").strip()
        m = _GITHUB_PROFILE_RE.match(link)
        if not m:
            continue
        login = m.group(1)
        if login.lower() in GITHUB_RESERVED:
            continue
        if login.lower() in seen:
            continue
        seen.add(login.lower())
        out.append({**item, "_gh_login": login})
    return out


def _norm_handle(value: object) -> str:
    return re.sub(r"[^a-z0-9]", "", str(value or "").lower())


def _token_set(value: object) -> set[str]:
    return {
        t
        for t in re.findall(r"[a-z0-9]+", str(value or "").lower())
        if len(t) >= 2
    }


def _ratio(a: str, b: str) -> float:
    if not a or not b:
        return 0.0
    return SequenceMatcher(None, a, b).ratio()


def _name_handle_variants(name: object) -> List[str]:
    parts = [p for p in re.findall(r"[a-z0-9]+", str(name or "").lower()) if p]
    if not parts:
        return []
    variants = ["".join(parts), "-".join(parts)]
    if len(parts) >= 2:
        first, last = parts[0], parts[-1]
        variants.extend([
            first + last,
            first + "-" + last,
            last + first,
            first[0] + last,
            first + last[0],
        ])
    return list(dict.fromkeys(variants))


def _clean_fact(value: object) -> str | None:
    if value is None or isinstance(value, bool):
        return None
    text = " ".join(str(value).strip().split())
    if not text or text.lower() in {"none", "null", "n/a", "na", "unknown", "?"}:
        return None
    return text


def _first_fact(*values: object) -> str | None:
    for value in values:
        text = _clean_fact(value)
        if text:
            return text
    return None


def _dedupe_facts(items: List[object], limit: int = 12) -> List[str]:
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


def _first_experience(linkedin_data: Dict) -> Dict:
    experience = linkedin_data.get("experience") or []
    if isinstance(experience, list):
        for item in experience:
            if isinstance(item, dict):
                return item
    return {}


def _first_education(linkedin_data: Dict) -> Dict:
    education = linkedin_data.get("education") or []
    if isinstance(education, list):
        for item in education:
            if isinstance(item, dict):
                return item
    return {}


def _linkedin_slug_from_url(value: str | None) -> str | None:
    if not value:
        return None
    slug = str(value).rstrip("/").split("/")[-1].strip()
    return slug or None


def _github_login_candidates_from_name_and_url(name: str | None, linkedin_url: str | None) -> List[str]:
    values: List[str] = []
    slug = _linkedin_slug_from_url(linkedin_url)
    if slug:
        slug_clean = slug.lower()
        values.extend(
            [
                slug_clean,
                slug_clean.replace("-", ""),
                slug_clean.replace("-", "."),
            ]
        )
        slug_parts = [p for p in re.findall(r"[a-z0-9]+", slug_clean) if not any(ch.isdigit() for ch in p)]
        if slug_parts:
            values.extend(_name_handle_variants(" ".join(slug_parts[:3])))
    values.extend(_name_handle_variants(name))

    out: List[str] = []
    seen: set[str] = set()
    for value in values:
        login = re.sub(r"[^A-Za-z0-9-]", "", str(value or "").strip().lower())
        login = login.strip("-")[:39]
        if not login:
            continue
        if login.lower() in GITHUB_RESERVED:
            continue
        if login not in seen:
            seen.add(login)
            out.append(login)
        if len(out) >= 6:
            break
    return out


def _build_github_profile_and_hints_fast(
    linkedin_data: Dict,
) -> tuple[LinkedInProfileBaseline, GitHubSearchHints]:
    """规则版 LinkedIn→GitHub 画像和搜索线索生成；避免 Step2/Step3 LLM。"""
    name = _first_fact(
        linkedin_data.get("full_name"),
        linkedin_data.get("name"),
        f"{linkedin_data.get('first_name', '') or ''} {linkedin_data.get('last_name', '') or ''}",
    )
    headline = _first_fact(linkedin_data.get("headline"))
    location = _first_fact(linkedin_data.get("location"), linkedin_data.get("country"))
    linkedin_url = _first_fact(linkedin_data.get("linkedin_url"))
    first_exp = _first_experience(linkedin_data)
    first_edu = _first_education(linkedin_data)
    company = _first_fact(first_exp.get("company"), first_exp.get("company_name"))
    job_title = _first_fact(first_exp.get("title"))
    education = _first_fact(
        first_edu.get("school"),
        first_edu.get("school_name"),
        first_edu.get("institution"),
        first_edu.get("degree"),
    )
    summary = _first_fact(linkedin_data.get("summary"), linkedin_data.get("about"))
    if summary and len(summary) > 260:
        summary = summary[:260].rsplit(" ", 1)[0] + "..."
    if not summary:
        summary = " | ".join(x for x in (name, headline, company, location) if x) or "No summary"

    # Prefer explicit profile names from the database / SociaVault. The LinkedIn
    # URL slug is only a fallback for url-only data, because users can customize
    # it and it may be stale or unrelated to their real name.
    username_seed_url = linkedin_url if not name or linkedin_data.get("_source") == "url_only" else None
    usernames = _github_login_candidates_from_name_and_url(name, username_seed_url)
    extra_keyword_values: List[object] = []
    summary_text = " ".join(
        str(x or "")
        for x in (linkedin_data.get("summary"), linkedin_data.get("about"), headline)
    )
    for item in (linkedin_data.get("experience") or [])[:5]:
        if not isinstance(item, dict):
            continue
        extra_keyword_values.extend(
            [
                item.get("company"),
                item.get("company_name"),
                item.get("title"),
            ]
        )
    for item in (linkedin_data.get("education") or [])[:3]:
        if not isinstance(item, dict):
            continue
        extra_keyword_values.extend(
            [
                item.get("school"),
                item.get("school_name"),
                item.get("institution"),
                item.get("degree"),
            ]
        )
    for m in re.finditer(r"\b[A-Z][A-Za-z0-9]*(?:[.\- ][A-Z][A-Za-z0-9]*){0,3}\b", summary_text):
        text = m.group(0).strip()
        if len(text) >= 3 and text.lower() not in {"the", "and", "with", "from"}:
            extra_keyword_values.append(text)

    keywords = _dedupe_facts(
        [location, company, job_title, education] + extra_keyword_values,
        limit=6,
    )

    search_queries: List[str] = []
    base_name = name or _linkedin_slug_from_url(linkedin_url) or ""
    for kw in keywords[:4]:
        q = " ".join(x for x in (base_name, kw) if x).strip()
        if q and q not in search_queries:
            search_queries.append(q)
    if base_name and base_name not in search_queries:
        search_queries.append(base_name)

    hints = GitHubSearchHints(
        possible_usernames=usernames[:3],
        identity_keywords=keywords[: max(0, 6 - min(3, len(usernames)))],
        possible_search_queries=search_queries[:6],
        identity_hints={
            "location": location,
            "country": linkedin_data.get("country"),
            "company": company,
            "job_title": job_title,
            "industry": linkedin_data.get("industry"),
            "education": education,
            "school": _first_fact(
                first_edu.get("school"),
                first_edu.get("school_name"),
                first_edu.get("institution"),
            ),
            "degree": _first_fact(first_edu.get("degree")),
        },
    )
    baseline = LinkedInProfileBaseline(
        name=name,
        headline=headline,
        current_company=company,
        location=location,
        skills=[],
        summary=summary,
        possible_github_usernames=usernames[:4],
        possible_x_handles=[],
    )
    return baseline, hints


def _store_fast_github_hints(
    linkedin_api_info: Dict,
    github_hints: GitHubSearchHints,
) -> None:
    linkedin_api_info["github_hints"] = {
        "possible_usernames": github_hints.possible_usernames,
        "identity_keywords": github_hints.identity_keywords,
        "possible_search_queries": github_hints.possible_search_queries,
        "identity_hints": github_hints.identity_hints,
    }


def _dedupe_texts(items: List[object], limit: int = 12) -> List[str]:
    out: List[str] = []
    seen: set[str] = set()
    for item in items or []:
        text = " ".join(str(item or "").strip().split())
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


def _merge_github_hints(
    base: GitHubSearchHints,
    extra: GitHubSearchHints,
) -> GitHubSearchHints:
    identity = dict(base.identity_hints or {})
    for key, value in (extra.identity_hints or {}).items():
        if value and not identity.get(key):
            identity[key] = value
    return GitHubSearchHints(
        possible_usernames=_dedupe_texts(
            list(base.possible_usernames or []) + list(extra.possible_usernames or []),
            limit=10,
        ),
        identity_keywords=_dedupe_texts(
            list(base.identity_keywords or []) + list(extra.identity_keywords or []),
            limit=10,
        ),
        possible_search_queries=_dedupe_texts(
            list(base.possible_search_queries or []) + list(extra.possible_search_queries or []),
            limit=12,
        ),
        identity_hints=identity,
    )


def _build_github_and_serper_queries(
    profile_baseline: LinkedInProfileBaseline,
    github_hints: GitHubSearchHints,
    max_queries: int = 5,
) -> tuple[List[str], List[str]]:
    identity = github_hints.identity_hints or {}
    location_q = identity.get("location") or identity.get("country") or ""

    gh_search_queries: List[str] = []
    for q in github_hints.possible_search_queries[:3]:
        gh_search_queries.append(q)
    if profile_baseline.name:
        gh_name_q = profile_baseline.name
        if location_q:
            gh_name_q += f" location:{location_q}"
        if gh_name_q not in gh_search_queries:
            gh_search_queries.append(gh_name_q)

    serper_base_queries: List[str] = []
    for q in github_hints.possible_search_queries[:3]:
        serper_base_queries.append(q)
    if profile_baseline.name:
        serper_name_q = profile_baseline.name
        if location_q:
            serper_name_q += f" {location_q}"
        if serper_name_q not in serper_base_queries:
            serper_base_queries.append(serper_name_q)

    return gh_search_queries[:max_queries], [
        f"{q} site:github.com" for q in serper_base_queries[:max_queries]
    ]


def _build_llm_supplement_queries(
    github_hints: GitHubSearchHints,
    max_queries: int = 5,
) -> tuple[List[str], List[str]]:
    base_queries = _dedupe_texts(
        list(github_hints.possible_usernames or [])
        + list(github_hints.possible_search_queries or []),
        limit=max_queries,
    )
    return base_queries, [f"{q} site:github.com" for q in base_queries]


def _append_unique_github_rows(
    dest: List[Dict],
    rows: List[Dict],
    seen: set[str],
) -> None:
    for r in rows or []:
        login = (r.get("login") or "").strip()
        key = login.lower()
        if key and key not in seen:
            seen.add(key)
            dest.append(r)


def _candidate_set_has_strong_identity_signal(rows: List[Dict]) -> bool:
    for row in rows[:8]:
        signals = set(row.get("_candidate_rank_signals") or [])
        if {
            "exact_username_candidate",
            "normalized_username_candidate",
            "strong_name_overlap",
        } & signals:
            return True
        if any(str(sig).startswith("very_close_username") for sig in signals):
            return True
        if float(row.get("_candidate_rank_score") or 0.0) >= 70:
            return True
    return False


def _trusted_identity_handles(
    normalized_url: str,
    trusted_candidate_github_usernames: List[str],
    profile_baseline: LinkedInProfileBaseline | None = None,
    linkedin_data: Dict | None = None,
) -> List[str]:
    values: List[str] = []
    if profile_baseline and profile_baseline.name:
        values.extend(_name_handle_variants(profile_baseline.name))

    source_data = linkedin_data or {}
    values.append(source_data.get("canonical_shorthand_name"))
    shorthand_names = source_data.get("shorthand_names")
    if isinstance(shorthand_names, list):
        values.extend(shorthand_names)

    vanity = normalized_url.rstrip("/").split("/")[-1] if normalized_url else ""
    if vanity and vanity not in ("in", "company"):
        values.extend([vanity, vanity.replace("-", ""), vanity.replace("-", ".")])

    values.extend(trusted_candidate_github_usernames or [])

    cleaned: List[str] = []
    seen: set[str] = set()
    for value in values:
        text = str(value or "").strip().lstrip("@")
        key = text.lower()
        if text and key not in seen:
            seen.add(key)
            cleaned.append(text)
    return cleaned


def _candidate_has_strong_trusted_handle_signal(
    row: Dict,
    trusted_handles: List[str],
) -> bool:
    login = str(row.get("login") or "").strip()
    login_norm = _norm_handle(login)
    exact_handles = {str(h or "").strip().lower() for h in trusted_handles if str(h or "").strip()}
    norm_handles = {_norm_handle(h) for h in trusted_handles if _norm_handle(h)}
    if login.lower() in exact_handles:
        return True
    if login_norm and login_norm in norm_handles:
        return True
    return max((_ratio(login_norm, h) for h in norm_handles), default=0.0) >= 0.92


def _candidate_has_profile_cross_evidence(
    row: Dict,
    profile_baseline: LinkedInProfileBaseline,
    trusted_github_hints: GitHubSearchHints,
) -> bool:
    profile_name_tokens = _token_set(profile_baseline.name)
    candidate_name_tokens = _token_set(row.get("name"))
    if not profile_name_tokens or not candidate_name_tokens:
        return False
    overlap = profile_name_tokens & candidate_name_tokens
    strong_name = profile_name_tokens <= candidate_name_tokens or candidate_name_tokens <= profile_name_tokens
    if not strong_name and len(overlap) < min(2, len(profile_name_tokens)):
        return False

    text_blob = " ".join(
        str(row.get(k) or "")
        for k in ("bio", "company", "location", "blog", "name")
    ).lower()
    company = (profile_baseline.current_company or "").strip().lower()
    if company and company in text_blob:
        return True

    location = (profile_baseline.location or "").strip().lower()
    if location:
        location_tokens = _token_set(location)
        if location_tokens and len(location_tokens & _token_set(text_blob)) >= min(2, len(location_tokens)):
            return True

    identity = trusted_github_hints.identity_hints or {}
    for key in ("company", "job_title", "education", "industry", "school", "degree"):
        value = str(identity.get(key) or "").strip().lower()
        if value and value in text_blob:
            return True
    return False


def _annotate_llm_supplement_policy(
    candidates: List[Dict],
    normalized_url: str,
    linkedin_data: Dict,
    profile_baseline: LinkedInProfileBaseline,
    trusted_github_hints: GitHubSearchHints,
    trusted_candidate_github_usernames: List[str],
) -> List[Dict]:
    trusted_handles = _trusted_identity_handles(
        normalized_url,
        trusted_candidate_github_usernames,
        profile_baseline,
        linkedin_data,
    )
    annotated: List[Dict] = []
    for item in candidates:
        from_llm_supplement = bool(item.get("_from_llm_supplement"))
        if not from_llm_supplement:
            annotated.append(
                {
                    **item,
                    "_llm_supplement_match_eligible": True,
                    "_llm_supplement_match_policy": "not_llm_supplement",
                }
            )
            continue

        strong_handle = _candidate_has_strong_trusted_handle_signal(item, trusted_handles)
        profile_cross = _candidate_has_profile_cross_evidence(
            item,
            profile_baseline,
            trusted_github_hints,
        )
        eligible = strong_handle or profile_cross
        policy = (
            "eligible_strong_handle"
            if strong_handle
            else "eligible_profile_cross_evidence"
            if profile_cross
            else "reject_weak_llm_supplement_candidate"
        )
        annotated.append(
            {
                **item,
                "_llm_supplement_match_eligible": eligible,
                "_llm_supplement_match_policy": policy,
            }
        )
    return annotated


def _find_candidate_by_login(candidates: List[Dict], login: str | None) -> Dict | None:
    target = str(login or "").strip().lower()
    if not target:
        return None
    for item in candidates:
        if str(item.get("login") or "").strip().lower() == target:
            return item
    return None


def _should_trigger_llm_brainstorm(
    ranked_results: List[Dict],
    github_results_raw: List[Dict],
    google_results_raw: List[Dict],
) -> tuple[bool, str]:
    if not ranked_results:
        return True, "no_candidates"
    if len(ranked_results) < 3:
        return True, "few_candidates"
    if not _candidate_set_has_strong_identity_signal(ranked_results):
        return True, "weak_top_candidates"
    if not github_results_raw and len(google_results_raw) <= 3:
        return True, "weak_search_recall"
    return False, ""


def _build_enriched_linkedin_profile_text_for_github_judge(
    linkedin_data: Dict,
    profile_baseline: LinkedInProfileBaseline,
    github_hints: GitHubSearchHints,
) -> str:
    """给最终 GitHub judge 的 LinkedIn 画像文本，补充结构化工作/教育/URL 等事实。"""
    parts: List[str] = [profile_baseline.build_profile_text()]
    facts: List[str] = []
    identity = github_hints.identity_hints or {}

    def add(label: str, *values: object) -> None:
        value = _first_fact(*values)
        if value:
            facts.append(f"{label}: {value}")

    add("LinkedIn URL", linkedin_data.get("linkedin_url"))
    add(
        "LinkedIn shorthand",
        linkedin_data.get("canonical_shorthand_name"),
        _linkedin_slug_from_url(linkedin_data.get("linkedin_url")),
    )
    shorthand_names = linkedin_data.get("shorthand_names")
    if isinstance(shorthand_names, list):
        names = _dedupe_facts(shorthand_names, limit=5)
        if names:
            facts.append(f"LinkedIn historical shorthands: {', '.join(names)}")
    add("Country", identity.get("country"), linkedin_data.get("country"))
    add("Industry", identity.get("industry"), linkedin_data.get("industry"))
    add("Current title", identity.get("job_title"))
    add("Current company", identity.get("company"), profile_baseline.current_company)
    add("Education", identity.get("education"))
    add("School", identity.get("school"))
    add("Degree", identity.get("degree"))

    for item in (linkedin_data.get("experience") or [])[:5]:
        if not isinstance(item, dict):
            continue
        title = _first_fact(item.get("title"))
        company = _first_fact(item.get("company"), item.get("company_name"))
        description = _first_fact(item.get("description"))
        company_website = _first_fact(item.get("company_website"))
        start = _first_fact(item.get("start_date"))
        end = _first_fact(item.get("end_date"))
        if not title and not company and not description:
            continue
        line = " @ ".join(x for x in (title, company) if x)
        extras = _dedupe_facts([start, end, company_website], limit=3)
        if extras:
            line = f"{line} ({', '.join(extras)})" if line else ", ".join(extras)
        if description:
            line = f"{line}: {description[:220]}" if line else description[:220]
        facts.append(f"Experience: {line}")

    for item in (linkedin_data.get("education") or [])[:4]:
        if not isinstance(item, dict):
            continue
        school = _first_fact(item.get("school"), item.get("school_name"), item.get("institution"))
        degree = _first_fact(item.get("degree"))
        field = _first_fact(item.get("field_of_study"))
        if not school and not degree and not field:
            continue
        line = " | ".join(x for x in (school, degree, field) if x)
        facts.append(f"Education: {line}")

    keywords = _dedupe_facts(
        list(github_hints.identity_keywords or [])
        + list(github_hints.possible_usernames or [])
        + list(profile_baseline.possible_github_usernames or []),
        limit=12,
    )
    if keywords:
        facts.append(f"Search/identity hints: {', '.join(keywords)}")

    facts = _dedupe_facts(facts, limit=24)
    if facts:
        parts.append("Structured LinkedIn facts for GitHub identity matching:\n" + "\n".join(f"- {f}" for f in facts))
    return "\n".join(p for p in parts if p)


def _candidate_identity_handles(
    normalized_url: str,
    profile_baseline: LinkedInProfileBaseline,
    github_hints,
    candidate_github_usernames: List[str],
) -> List[str]:
    values: List[str] = []
    vanity = normalized_url.rstrip("/").split("/")[-1] if normalized_url else ""
    if not profile_baseline.name and vanity and vanity not in ("in", "company"):
        values.extend([vanity, vanity.replace("-", ""), vanity.replace("-", ".")])
    values.extend(candidate_github_usernames or [])
    values.extend(profile_baseline.possible_github_usernames or [])
    values.extend(getattr(github_hints, "possible_usernames", []) or [])
    values.extend(_name_handle_variants(profile_baseline.name))
    cleaned = []
    seen = set()
    for value in values:
        text = str(value or "").strip().lstrip("@")
        key = text.lower()
        if text and key not in seen:
            seen.add(key)
            cleaned.append(text)
    return cleaned


def _score_github_candidate(
    item: Dict,
    idx: int,
    identity_handles: List[str],
    profile_baseline: LinkedInProfileBaseline,
    github_hints,
) -> Dict:
    login = str(item.get("login") or "").strip()
    login_norm = _norm_handle(login)
    score = 0.0
    signals: List[str] = []

    exact_handles = {str(h or "").strip().lower() for h in identity_handles if str(h or "").strip()}
    norm_handles = {_norm_handle(h) for h in identity_handles if _norm_handle(h)}
    if login.lower() in exact_handles:
        score += 80
        signals.append("exact_username_candidate")
    elif login_norm in norm_handles:
        score += 60
        signals.append("normalized_username_candidate")
    else:
        best_ratio = max((_ratio(login_norm, h) for h in norm_handles), default=0.0)
        if best_ratio >= 0.92:
            score += 36
            signals.append(f"very_close_username:{best_ratio:.2f}")
        elif best_ratio >= 0.82:
            score += 20
            signals.append(f"close_username:{best_ratio:.2f}")

    profile_name_tokens = _token_set(profile_baseline.name)
    candidate_name_tokens = _token_set(item.get("name"))
    if profile_name_tokens and candidate_name_tokens:
        overlap = profile_name_tokens & candidate_name_tokens
        if profile_name_tokens <= candidate_name_tokens or candidate_name_tokens <= profile_name_tokens:
            score += 24
            signals.append("strong_name_overlap")
        elif overlap:
            score += min(18, 6 * len(overlap))
            signals.append("partial_name_overlap")

    text_blob = " ".join(
        str(item.get(k) or "")
        for k in ("bio", "company", "location", "blog", "name")
    ).lower()
    company = (profile_baseline.current_company or "").strip().lower()
    if company and company in text_blob:
        score += 14
        signals.append("company_match")

    location = (profile_baseline.location or "").strip().lower()
    if location:
        location_tokens = _token_set(location)
        if location_tokens and len(location_tokens & _token_set(text_blob)) >= min(2, len(location_tokens)):
            score += 8
            signals.append("location_overlap")

    for skill in (profile_baseline.skills or [])[:6]:
        skill_text = str(skill or "").strip().lower()
        if skill_text and skill_text in text_blob:
            score += 3

    identity = getattr(github_hints, "identity_hints", {}) or {}
    for key in ("company", "job_title", "education", "industry"):
        value = str(identity.get(key) or "").strip().lower()
        if value and value in text_blob:
            score += 5
            signals.append(f"{key}_hint_match")

    source = item.get("_candidate_source")
    if source == "github_search":
        score += 6
    elif source == "google_site":
        score += 3

    source_rank = item.get("_source_rank")
    if isinstance(source_rank, int):
        score += max(0, 10 - source_rank)

    ranked = {
        **item,
        "_candidate_original_index": idx,
        "_candidate_rank_score": round(score, 2),
        "_candidate_rank_signals": signals[:8],
    }
    return ranked


def _rank_github_candidates(
    candidates: List[Dict],
    normalized_url: str,
    profile_baseline: LinkedInProfileBaseline,
    github_hints,
    candidate_github_usernames: List[str],
) -> List[Dict]:
    identity_handles = _candidate_identity_handles(
        normalized_url,
        profile_baseline,
        github_hints,
        candidate_github_usernames,
    )
    ranked = [
        _score_github_candidate(item, idx, identity_handles, profile_baseline, github_hints)
        for idx, item in enumerate(candidates)
    ]
    return sorted(
        ranked,
        key=lambda r: (
            -float(r.get("_candidate_rank_score") or 0.0),
            int(r.get("_candidate_original_index") or 0),
        ),
    )


async def find_github_from_linkedin(linkedin_url: str) -> Dict:
    """
    从 LinkedIn URL 查找 GitHub 账号

    Args:
        linkedin_url: LinkedIn 个人主页 URL

    Returns:
        结果字典，包含：
        - status: "found" / "not_found" / "linkedin_not_exist"
        - github_username: GitHub 用户名（如果找到）
        - github_url: GitHub 个人主页 URL（找到时），否则 None
        - confidence: 置信度
        - reasoning: 判断理由
    """

    # ──────────────────────────────────────────────
    # 步骤1：验证 LinkedIn URL 的有效性和存在性
    # ──────────────────────────────────────────────
    logger.info(f"Step 1: verify LinkedIn URL '{linkedin_url}' 的有效性和存在性...")
    normalized_url = normalize_linkedin_url(linkedin_url)
    if not normalized_url:
        logger.info("LinkedIn URL is invalid")
        return {
            "status": "linkedin_not_exist",
            "github_username": None,
            "github_url": None,
            "confidence": None,
            "reasoning": "LinkedIn URL is invalid",
            "linkedin_api_info": None,
        }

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
    elif isinstance(linkedin_data, dict) and linkedin_data.get("_source") == "sociavault":
        logger.info("✓ LinkedIn profile data fetched via SociaVault，进入步骤2/3")

    if not linkedin_data:
        logger.info("Both database and crawl failed，从 URL 提取基础信息，使用规则 fast path 画像+脑暴...")
        vanity = normalized_url.rstrip("/").split("/")[-1]
        vanity_name = vanity.replace("-", " ").title() if vanity else None
        linkedin_data = {"linkedin_url": normalized_url, "name": vanity_name, "_source": "url_only"}
        linkedin_api_info = {"linkedin_data": linkedin_data}

        profile_baseline, github_hints = _build_github_profile_and_hints_fast(linkedin_data)
        linkedin_api_info["profile_baseline"] = profile_baseline.model_dump()
        linkedin_api_info["profile_and_github_hints_source"] = "url_rules_fast_path"
        _store_fast_github_hints(linkedin_api_info, github_hints)
        enriched_profile_text = _build_enriched_linkedin_profile_text_for_github_judge(
            linkedin_data,
            profile_baseline,
            github_hints,
        )
        linkedin_api_info["enriched_profile_text_for_github_judge"] = enriched_profile_text
        candidate_github_usernames = list(dict.fromkeys(
            list(profile_baseline.possible_github_usernames)
            + list(github_hints.possible_usernames)
        ))
        linkedin_api_info["candidate_github_usernames"] = candidate_github_usernames
        logger.info(f"  - Name inferred from URL: {vanity_name}")
        logger.info("Step 2+3 (fallback): URL-only 规则画像 + GitHub 脑暴（跳过 LLM）...")
        logger.info(f"  - Brainstormed usernames: {github_hints.possible_usernames}")
        logger.info(f"  - Identity keywords: {github_hints.identity_keywords}")
        logger.info(f"  - Search queries: {github_hints.possible_search_queries}")

    else:
        if (
            isinstance(linkedin_data, dict)
            and linkedin_data.get("_source") == "hybrid_response_raw"
        ):
            logger.info(
                "✓ Proceeding with hybrid profile to步骤2/3（规则 fast path 画像+GitHub 脑暴，未调用 SociaVault）"
            )
        else:
            logger.info("LinkedIn user exists")
        linkedin_api_info = {"linkedin_data": linkedin_data}

        # ──────────────────────────────────────────────
        # 步骤2：规则 User profile + 仅从数据文本检测 GitHub URL/用户名（不爬取外链，降低耗时）
        # ──────────────────────────────────────────────
        logger.info("Step 2: rules fast path 生成User profile基准；仅从文本检测 GitHub（不爬取其他 URL）...")

        combined_text = collect_text_from_data(linkedin_data) if isinstance(linkedin_data, dict) else str(linkedin_data)

        github_usernames_from_linkedin = extract_github_related_usernames(combined_text)
        linkedin_api_info["github_related_logins_from_text"] = list(github_usernames_from_linkedin)
        if github_usernames_from_linkedin:
            logger.info(
                f"✓ Broad text match found {len(github_usernames_from_linkedin)} 个 GitHub 相关 login，将全部送 API+LLM 验证: "
                f"{github_usernames_from_linkedin}"
            )
        else:
            logger.info("  - No matches found in text GitHub 相关 login（宽匹配）")

        logger.info("  - Rules fast path analyzing LinkedIn data，生成User profile基准...")
        profile_baseline, github_hints = _build_github_profile_and_hints_fast(linkedin_data)
        linkedin_api_info["profile_baseline"] = profile_baseline.model_dump()
        source = linkedin_data.get("_source") if isinstance(linkedin_data, dict) else None
        linkedin_api_info["profile_and_github_hints_source"] = (
            "sociavault_rules_fast_path"
            if source == "sociavault"
            else "hybrid_rules_fast_path"
        )
        _store_fast_github_hints(linkedin_api_info, github_hints)
        logger.info(f"  - User profile: {profile_baseline.name} | {profile_baseline.headline}")
        logger.info(f"  - Rule inferred GitHub usernames: {profile_baseline.possible_github_usernames}")

        linkedin_profile_text = _build_enriched_linkedin_profile_text_for_github_judge(
            linkedin_data,
            profile_baseline,
            github_hints,
        )
        linkedin_api_info["enriched_profile_text_for_github_judge"] = linkedin_profile_text

        if github_usernames_from_linkedin:
            first_login = github_usernames_from_linkedin[0]
            logger.info(f"✓ Regex direct match in text GitHub login: {first_login}，skipping LLM verification, returning directly")
            return {
                "status": "found",
                "github_username": first_login,
                "github_url": github_profile_url(first_login),
                "confidence": "high",
                "reasoning": f"LinkedIn 数据文本中正则直接提取到 GitHub login: {first_login}",
                "linkedin_api_info": linkedin_api_info,
            }

        enriched_profile_text = linkedin_profile_text
        candidate_github_usernames = list(dict.fromkeys(
            github_usernames_from_linkedin
            + list(profile_baseline.possible_github_usernames)
            + list(github_hints.possible_usernames)
        ))
        linkedin_api_info["candidate_github_usernames"] = candidate_github_usernames

        # ──────────────────────────────────────────────
        # 步骤3：规则脑暴 GitHub 候选用户名 + Identity keywords + 身份验证线索
        # ──────────────────────────────────────────────
        logger.info("Step 3: rules fast path GitHub 用户名 + Identity keywords（跳过 LLM）及Search query...")
        logger.info(f"  - Brainstormed usernames: {github_hints.possible_usernames}")
        logger.info(f"  - Identity keywords: {github_hints.identity_keywords}")
        logger.info(f"  - Search queries: {github_hints.possible_search_queries}")
        logger.info(f"  - Identity hints: {github_hints.identity_hints}")

    # ──────────────────────────────────────────────
    # 步骤4/5：GitHub Search API + Google site:github.com 并行Search，合并后交给 LLM 判断
    # ──────────────────────────────────────────────
    logger.info("Step 4/5: GitHub Search API 与 Google site:github.com 并行Search，合并top8后送 LLM 判断...")

    async def _run_github_search(search_queries: List[str]) -> List[Dict]:
        all_results: List[Dict] = []
        seen = set()
        gh_tasks = [search_github_users(q, 10) for q in search_queries]
        gh_task_results = await asyncio.gather(*gh_tasks, return_exceptions=True)
        for result in gh_task_results:
            if isinstance(result, Exception):
                continue
            for r in result:
                login = (r.get("login") or "").strip()
                key = login.lower()
                if key and key not in seen:
                    seen.add(key)
                    all_results.append({
                        **r,
                        "_candidate_source": "github_search",
                        "_source_rank": len(all_results),
                    })
        return all_results

    async def _run_google_github_search(search_queries: List[str]) -> List[Dict]:
        google_results: List[Dict] = []
        seen = set()
        serper_tasks = [search_google(q) for q in search_queries]
        serper_task_results = await asyncio.gather(*serper_tasks, return_exceptions=True)
        for result in serper_task_results:
            if isinstance(result, Exception):
                continue
            for item in _filter_github_profiles(result):
                login = item["_gh_login"]
                key = login.lower()
                if key in seen:
                    continue
                seen.add(key)
                google_results.append(
                    {
                        "login": login,
                        "name": (item.get("title") or "").split("·")[0].strip() or login,
                        "bio": item.get("snippet") or "",
                        "html_url": item.get("link") or github_profile_url(login),
                        "_candidate_source": "google_site",
                        "_source_rank": len(google_results),
                    }
                )
        return google_results

    queries_to_run, serper_queries = _build_github_and_serper_queries(
        profile_baseline,
        github_hints,
        max_queries=5,
    )
    for q in queries_to_run:
        logger.info(f"  - GitHub Search: {q}")
    for q in serper_queries:
        logger.info(f"  - Google Search: {q}")

    async def _run_search_pair(
        gh_queries: List[str],
        google_queries: List[str],
    ) -> tuple[List[Dict], List[Dict]]:
        return await asyncio.gather(
            _run_github_search(gh_queries),
            _run_google_github_search(google_queries),
        )

    trusted_github_hints = github_hints
    trusted_candidate_github_usernames = list(candidate_github_usernames)

    github_results_raw, google_results_raw = await _run_search_pair(
        queries_to_run,
        serper_queries,
    )

    linkedin_api_info["github_search_queries"] = queries_to_run
    linkedin_api_info["github_search_result_count"] = len(github_results_raw)
    linkedin_api_info["serper_github_queries"] = serper_queries
    linkedin_api_info["serper_github_result_count"] = len(google_results_raw)

    logger.info(
        "  - Search done: GitHub=%s, Google site:github.com=%s",
        len(github_results_raw),
        len(google_results_raw),
    )

    combined_results: List[Dict] = []
    seen_combined = set()
    combined_by_key: Dict[str, Dict] = {}
    for result in github_results_raw + google_results_raw:
        login = (result.get("login") or "").strip()
        key = login.lower()
        if not key or key in seen_combined:
            continue
        seen_combined.add(key)
        if not result.get("html_url"):
            result = {**result, "html_url": github_profile_url(login)}
        combined_by_key[key] = result
        combined_results.append(result)

    ranked_results = _rank_github_candidates(
        combined_results,
        normalized_url,
        profile_baseline,
        github_hints,
        candidate_github_usernames,
    )
    trigger_llm_brainstorm, trigger_reason = _should_trigger_llm_brainstorm(
        ranked_results,
        github_results_raw,
        google_results_raw,
    )
    linkedin_api_info["llm_brainstorm_triggered"] = False
    linkedin_api_info["llm_brainstorm_trigger_reason"] = trigger_reason

    if trigger_llm_brainstorm:
        logger.info(
            "Step 3b: 规则搜索候选不足/弱相关（%s），触发一次轻量 LLM GitHub 脑暴补召回...",
            trigger_reason,
        )
        llm_hints = await brainstorm_github_candidates(profile_baseline)
        linkedin_api_info["llm_supplement_github_hints"] = {
            "possible_usernames": llm_hints.possible_usernames,
            "identity_keywords": llm_hints.identity_keywords,
            "possible_search_queries": llm_hints.possible_search_queries,
            "identity_hints": llm_hints.identity_hints,
        }
        github_hints = _merge_github_hints(github_hints, llm_hints)
        _store_fast_github_hints(linkedin_api_info, github_hints)
        linkedin_api_info["profile_and_github_hints_source"] = (
            str(linkedin_api_info.get("profile_and_github_hints_source") or "rules_fast_path")
            + "+llm_supplement"
        )
        for u in llm_hints.possible_usernames or []:
            if u and u not in candidate_github_usernames:
                candidate_github_usernames.append(u)
        linkedin_api_info["candidate_github_usernames"] = candidate_github_usernames

        supplement_gh_queries, supplement_serper_queries = _build_llm_supplement_queries(
            llm_hints,
            max_queries=5,
        )
        old_gh = {q.lower() for q in queries_to_run}
        old_google = {q.lower() for q in serper_queries}
        supplement_gh_queries = [q for q in supplement_gh_queries if q.lower() not in old_gh]
        supplement_serper_queries = [
            q for q in supplement_serper_queries if q.lower() not in old_google
        ]
        linkedin_api_info["llm_supplement_github_queries"] = supplement_gh_queries
        linkedin_api_info["llm_supplement_serper_github_queries"] = supplement_serper_queries

        if supplement_gh_queries or supplement_serper_queries:
            for q in supplement_gh_queries:
                logger.info(f"  - LLM supplement GitHub Search: {q}")
            for q in supplement_serper_queries:
                logger.info(f"  - LLM supplement Google Search: {q}")
            extra_github_results, extra_google_results = await _run_search_pair(
                supplement_gh_queries,
                supplement_serper_queries,
            )
            extra_github_results = [
                {**result, "_from_llm_supplement": True}
                for result in extra_github_results
            ]
            extra_google_results = [
                {**result, "_from_llm_supplement": True}
                for result in extra_google_results
            ]
            linkedin_api_info["llm_supplement_github_result_count"] = len(extra_github_results)
            linkedin_api_info["llm_supplement_serper_github_result_count"] = len(extra_google_results)
            github_results_raw.extend(extra_github_results)
            google_results_raw.extend(extra_google_results)
            for result in extra_github_results + extra_google_results:
                login = (result.get("login") or "").strip()
                key = login.lower()
                if not key:
                    continue
                if key in seen_combined:
                    existing = combined_by_key.get(key)
                    if existing is not None:
                        existing["_from_llm_supplement"] = True
                        sources = list(existing.get("_candidate_sources") or [])
                        source = result.get("_candidate_source")
                        if source and source not in sources:
                            sources.append(source)
                        if sources:
                            existing["_candidate_sources"] = sources
                    continue
                seen_combined.add(key)
                if not result.get("html_url"):
                    result = {**result, "html_url": github_profile_url(login)}
                combined_by_key[key] = result
                combined_results.append(result)
        else:
            linkedin_api_info["llm_supplement_github_result_count"] = 0
            linkedin_api_info["llm_supplement_serper_github_result_count"] = 0

        ranked_results = _rank_github_candidates(
            combined_results,
            normalized_url,
            profile_baseline,
            github_hints,
            candidate_github_usernames,
        )
        linkedin_api_info["llm_brainstorm_triggered"] = True

    linkedin_api_info["github_search_queries"] = queries_to_run
    linkedin_api_info["github_search_result_count"] = len(github_results_raw)
    linkedin_api_info["serper_github_queries"] = serper_queries
    linkedin_api_info["serper_github_result_count"] = len(google_results_raw)
    linkedin_api_info["merged_github_candidate_count"] = len(combined_results)
    top_candidates = _annotate_llm_supplement_policy(
        ranked_results[:8],
        normalized_url,
        linkedin_data,
        profile_baseline,
        trusted_github_hints,
        trusted_candidate_github_usernames,
    )

    if not top_candidates:
        logger.info("GitHub Search 与 Google site:github.com 均无候选")
        return {
            "status": "not_found",
            "github_username": None,
            "github_url": None,
            "confidence": None,
            "reasoning": "All steps failed to find a matching GitHub user",
            "linkedin_api_info": linkedin_api_info,
        }

    top_candidate_debug = [
        {
            "login": item.get("login"),
            "html_url": item.get("html_url"),
            "name": item.get("name"),
            "bio": item.get("bio"),
            "source": item.get("_candidate_source"),
            "from_llm_supplement": item.get("_from_llm_supplement"),
            "rank_score": item.get("_candidate_rank_score"),
            "rank_signals": item.get("_candidate_rank_signals"),
            "llm_supplement_match_eligible": item.get("_llm_supplement_match_eligible"),
            "llm_supplement_match_policy": item.get("_llm_supplement_match_policy"),
        }
        for item in top_candidates
    ]
    linkedin_api_info["merged_github_top8"] = top_candidate_debug
    linkedin_api_info["merged_github_top5"] = top_candidate_debug[:5]

    logger.info(f"  - Sending merged top {len(top_candidates)} candidates to LLM for final judgment...")
    final_match = await judge_github_search_results_lite(enriched_profile_text, top_candidates)
    logger.info(
        "  - LLM 判断: is_match=%s, confidence=%s, username=%s",
        final_match.is_match,
        final_match.confidence,
        final_match.github_username,
    )

    if final_match.is_match and final_match.github_username:
        confidence = final_match.confidence
        selected_candidate = _find_candidate_by_login(top_candidates, final_match.github_username)
        if not selected_candidate:
            logger.info("LLM 返回了不在top8里的 GitHub username，按无匹配处理: %s", final_match.github_username)
            linkedin_api_info["final_judge_rejected_by_policy"] = "username_not_in_top8"
            return {
                "status": "not_found",
                "github_username": None,
                "github_url": None,
                "confidence": confidence,
                "reasoning": "LLM returned a username outside top8 candidates",
                "linkedin_api_info": linkedin_api_info,
            }
        if (
            selected_candidate.get("_from_llm_supplement")
            and not selected_candidate.get("_llm_supplement_match_eligible")
        ):
            logger.info(
                "LLM 补召回候选缺少强handle或明确画像交叉证据，按策略不返回 found: %s",
                final_match.github_username,
            )
            linkedin_api_info["final_judge_rejected_by_policy"] = (
                selected_candidate.get("_llm_supplement_match_policy")
                or "reject_weak_llm_supplement_candidate"
            )
            return {
                "status": "not_found",
                "github_username": None,
                "github_url": None,
                "confidence": confidence,
                "reasoning": "LLM supplement candidate lacks strong handle or profile cross evidence",
                "linkedin_api_info": linkedin_api_info,
            }
        github_url = final_match.github_url or github_profile_url(final_match.github_username)
        logger.info(f"✓ LLM {confidence} 置信度确认匹配: {final_match.github_username}")
        return {
            "status": "found",
            "github_username": final_match.github_username,
            "github_url": github_url,
            "confidence": confidence,
            "reasoning": f"GitHub Search + Google site:github.com 合并候选 + LLM {confidence} 置信度判断",
            "linkedin_api_info": linkedin_api_info,
        }

    logger.info("LLM 未在合并候选中确认匹配")
    return {
        "status": "not_found",
        "github_username": None,
        "github_url": None,
        "confidence": final_match.confidence,
        "reasoning": "LLM did not confirm a matching GitHub user",
        "linkedin_api_info": linkedin_api_info,
    }
