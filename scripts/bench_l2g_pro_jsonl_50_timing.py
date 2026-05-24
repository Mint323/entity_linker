#!/usr/bin/env python3
"""Run LinkedIn -> GitHub l2g_pro cases from jsonl and collect step timings."""

from __future__ import annotations

import argparse
import asyncio
import contextvars
import functools
import json
import os
import statistics
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Callable

_ROOT = Path(__file__).resolve().parents[1]
_SRC = _ROOT / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))


def _load_env(path: Path) -> None:
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip("'\"")
        if key and key not in os.environ:
            os.environ[key] = value


try:
    from dotenv import load_dotenv

    load_dotenv(_ROOT / ".env")
except ImportError:
    _load_env(_ROOT / ".env")


_CASE_ID: contextvars.ContextVar[str | None] = contextvars.ContextVar(
    "l2g_pro_timing_case_id",
    default=None,
)


STEP_LABELS = {
    "normalize_linkedin_url": "step1_normalize_linkedin_url",
    "get_linkedin_user_data": "step1_database_shorthand_search",
    "fetch_linkedin_profile_via_sociavault": "step1_sociavault_fallback",
    "collect_text_from_data": "step2_collect_linkedin_text",
    "extract_github_related_usernames": "step2_regex_github_scan",
    "analyze_linkedin_profile": "step2_llm_analyze_linkedin",
    "_build_github_profile_and_hints_fast": "step2_3_rules_profile_and_github_hints",
    "_build_enriched_linkedin_profile_text_for_github_judge": "step2_3_build_enriched_profile_text",
    "brainstorm_github_candidates": "step3_llm_brainstorm_github",
    "search_github_users": "step4_github_search_api",
    "search_google": "step5_google_site_github_search",
    "_filter_github_profiles": "step5_filter_google_github_profiles",
    "_rank_github_candidates": "step5_rank_merged_candidates",
    "judge_github_search_results_lite": "step6_llm_judge_top8",
}


def _load_cases(path: Path, limit: int) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    seen: set[str] = set()
    with path.open("r", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            if len(rows) >= limit:
                break
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                continue
            linkedin_url = str(obj.get("linkedin_url") or "").strip()
            expected = str(obj.get("username") or "").strip()
            if not linkedin_url or not expected or linkedin_url in seen:
                continue
            seen.add(linkedin_url)
            rows.append(
                {
                    "idx": len(rows),
                    "expected_github_username": expected,
                    "email": obj.get("email"),
                    "linkedin_url": linkedin_url,
                }
            )
    return rows


def _round_ms(value: float | None) -> float | None:
    return round(value, 2) if value is not None else None


def _percentile(values: list[float], pct: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, round((len(ordered) - 1) * pct)))
    return ordered[idx]


def _append_timing(
    timings_by_case: dict[str, list[dict[str, Any]]],
    raw_step: str,
    elapsed_ms: float,
    ok: bool,
    error: str | None = None,
) -> None:
    case_id = _CASE_ID.get()
    if not case_id:
        return
    row: dict[str, Any] = {
        "step": STEP_LABELS.get(raw_step, raw_step),
        "raw_step": raw_step,
        "elapsed_ms": round(elapsed_ms, 2),
        "ok": ok,
    }
    if error:
        row["error"] = error[:300]
    timings_by_case[case_id].append(row)


def _wrap_async(
    timings_by_case: dict[str, list[dict[str, Any]]],
    name: str,
    func: Callable[..., Any],
) -> Callable[..., Any]:
    @functools.wraps(func)
    async def wrapper(*args: Any, **kwargs: Any) -> Any:
        started = time.perf_counter()
        try:
            result = await func(*args, **kwargs)
        except Exception as exc:
            elapsed_ms = (time.perf_counter() - started) * 1000
            _append_timing(
                timings_by_case,
                name,
                elapsed_ms,
                False,
                f"{type(exc).__name__}: {exc}",
            )
            raise
        elapsed_ms = (time.perf_counter() - started) * 1000
        _append_timing(timings_by_case, name, elapsed_ms, True)
        return result

    return wrapper


def _wrap_sync(
    timings_by_case: dict[str, list[dict[str, Any]]],
    name: str,
    func: Callable[..., Any],
) -> Callable[..., Any]:
    @functools.wraps(func)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        started = time.perf_counter()
        try:
            result = func(*args, **kwargs)
        except Exception as exc:
            elapsed_ms = (time.perf_counter() - started) * 1000
            _append_timing(
                timings_by_case,
                name,
                elapsed_ms,
                False,
                f"{type(exc).__name__}: {exc}",
            )
            raise
        elapsed_ms = (time.perf_counter() - started) * 1000
        _append_timing(timings_by_case, name, elapsed_ms, True)
        return result

    return wrapper


def _install_timing_wrappers(timings_by_case: dict[str, list[dict[str, Any]]]) -> None:
    import cross_linker_skill.linkedin2github.l2g_pro as l2g_pro

    async_names = [
        "get_linkedin_user_data",
        "fetch_linkedin_profile_via_sociavault",
        "analyze_linkedin_profile",
        "brainstorm_github_candidates",
        "search_github_users",
        "search_google",
        "judge_github_search_results_lite",
    ]
    sync_names = [
        "normalize_linkedin_url",
        "collect_text_from_data",
        "extract_github_related_usernames",
        "_build_github_profile_and_hints_fast",
        "_build_enriched_linkedin_profile_text_for_github_judge",
        "_filter_github_profiles",
        "_rank_github_candidates",
    ]

    for name in async_names:
        func = getattr(l2g_pro, name, None)
        if func is not None:
            setattr(l2g_pro, name, _wrap_async(timings_by_case, name, func))
    for name in sync_names:
        func = getattr(l2g_pro, name, None)
        if func is not None:
            setattr(l2g_pro, name, _wrap_sync(timings_by_case, name, func))


def _group_case_timings(rows: list[dict[str, Any]]) -> dict[str, Any]:
    grouped: dict[str, dict[str, Any]] = {}
    for row in rows:
        step = str(row.get("step") or "")
        if not step:
            continue
        bucket = grouped.setdefault(step, {"count": 0, "total_ms": 0.0, "errors": 0})
        bucket["count"] += 1
        bucket["total_ms"] += float(row.get("elapsed_ms") or 0.0)
        if not row.get("ok"):
            bucket["errors"] += 1
    return {
        step: {
            "count": data["count"],
            "total_ms": round(data["total_ms"], 2),
            "errors": data["errors"],
        }
        for step, data in grouped.items()
    }


def _github_login_equal(a: Any, b: Any) -> bool:
    return str(a or "").strip().lower() == str(b or "").strip().lower()


def _extract_source_info(result: dict[str, Any]) -> dict[str, Any]:
    info = result.get("linkedin_api_info")
    if not isinstance(info, dict):
        return {}
    linkedin_data = info.get("linkedin_data")
    if not isinstance(linkedin_data, dict):
        linkedin_data = {}
    return {
        "linkedin_source": linkedin_data.get("_source"),
        "hybrid_match_source": linkedin_data.get("_hybrid_match_source"),
        "github_search_result_count": info.get("github_search_result_count"),
        "serper_github_result_count": info.get("serper_github_result_count"),
        "merged_github_candidate_count": info.get("merged_github_candidate_count"),
        "llm_brainstorm_triggered": info.get("llm_brainstorm_triggered"),
        "llm_brainstorm_trigger_reason": info.get("llm_brainstorm_trigger_reason"),
        "final_judge_rejected_by_policy": info.get("final_judge_rejected_by_policy"),
        "top8_logins": [
            item.get("login")
            for item in (info.get("merged_github_top8") or info.get("merged_github_top5") or [])
            if isinstance(item, dict)
        ],
    }


def _summarize(results: list[dict[str, Any]], total_wall_ms: float) -> dict[str, Any]:
    status_counts = Counter(str(r.get("status") or "exception") for r in results)
    found_count = sum(1 for r in results if r.get("status") == "found")
    correct_count = sum(1 for r in results if r.get("correct_match"))
    ok_count = sum(1 for r in results if r.get("ok"))
    wall_values = [float(r["wall_ms"]) for r in results if r.get("wall_ms") is not None]
    source_counts = Counter(str(r.get("linkedin_source") or "unknown") for r in results)
    hybrid_match_source_counts = Counter(
        str(r.get("hybrid_match_source") or "unknown") for r in results
    )
    llm_brainstorm_triggered = sum(1 for r in results if r.get("llm_brainstorm_triggered") is True)
    llm_brainstorm_reason_counts = Counter(
        str(r.get("llm_brainstorm_trigger_reason") or "not_triggered")
        for r in results
    )
    final_policy_reject_counts = Counter(
        str(r.get("final_judge_rejected_by_policy") or "not_rejected")
        for r in results
    )

    by_step: dict[str, list[float]] = defaultdict(list)
    by_step_counts: dict[str, int] = defaultdict(int)
    by_step_errors: dict[str, int] = defaultdict(int)
    for result in results:
        for row in result.get("timings") or []:
            step = str(row.get("step") or "")
            if not step:
                continue
            by_step[step].append(float(row.get("elapsed_ms") or 0.0))
            by_step_counts[step] += 1
            if not row.get("ok"):
                by_step_errors[step] += 1

    step_summary = {}
    for step, values in sorted(by_step.items()):
        step_summary[step] = {
            "calls": by_step_counts[step],
            "errors": by_step_errors[step],
            "total_ms": _round_ms(sum(values)),
            "avg_call_ms": _round_ms(statistics.fmean(values) if values else None),
            "p50_call_ms": _round_ms(_percentile(values, 0.50)),
            "p95_call_ms": _round_ms(_percentile(values, 0.95)),
            "max_call_ms": _round_ms(max(values) if values else None),
            "avg_per_case_ms": _round_ms(sum(values) / len(results) if results else None),
        }

    n = len(results)
    return {
        "n": n,
        "ok": ok_count,
        "status_counts": dict(status_counts),
        "found": found_count,
        "found_rate": round(found_count / n, 4) if n else None,
        "correct_matches": correct_count,
        "correct_match_rate": round(correct_count / n, 4) if n else None,
        "precision_among_found": round(correct_count / found_count, 4) if found_count else None,
        "linkedin_source_counts": dict(source_counts),
        "hybrid_match_source_counts": dict(hybrid_match_source_counts),
        "llm_brainstorm_triggered": llm_brainstorm_triggered,
        "llm_brainstorm_trigger_rate": round(llm_brainstorm_triggered / n, 4) if n else None,
        "llm_brainstorm_reason_counts": dict(llm_brainstorm_reason_counts),
        "final_policy_reject_counts": dict(final_policy_reject_counts),
        "total_benchmark_wall_ms": round(total_wall_ms, 2),
        "avg_case_wall_ms": _round_ms(statistics.fmean(wall_values) if wall_values else None),
        "p50_case_wall_ms": _round_ms(_percentile(wall_values, 0.50)),
        "p95_case_wall_ms": _round_ms(_percentile(wall_values, 0.95)),
        "step_summary": step_summary,
    }


async def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--input",
        default="/home/wx/learn/work/analysis_data/github_username_email_linkedin_email_30k.jsonl",
    )
    parser.add_argument("--limit", type=int, default=50)
    parser.add_argument("--concurrency", type=int, default=10)
    parser.add_argument("--output", default="")
    args = parser.parse_args()

    cases = _load_cases(Path(args.input), args.limit)
    if not cases:
        raise SystemExit(f"No cases found in {args.input}")

    timings_by_case: dict[str, list[dict[str, Any]]] = defaultdict(list)
    _install_timing_wrappers(timings_by_case)

    from cross_linker_skill.linkedin2github.l2g_pro import find_github_from_linkedin
    from cross_linker_skill.utils import close_client

    sem = asyncio.Semaphore(args.concurrency)

    async def run_one(case: dict[str, Any]) -> dict[str, Any]:
        case_id = str(case["idx"])
        async with sem:
            token = _CASE_ID.set(case_id)
            started = time.perf_counter()
            try:
                result = await find_github_from_linkedin(case["linkedin_url"])
                wall_ms = (time.perf_counter() - started) * 1000
                timings = list(timings_by_case.get(case_id, []))
                predicted = result.get("github_username")
                correct = (
                    result.get("status") == "found"
                    and _github_login_equal(predicted, case["expected_github_username"])
                )
                return {
                    **case,
                    "ok": True,
                    "status": result.get("status"),
                    "predicted_github_username": predicted,
                    "github_url": result.get("github_url"),
                    "confidence": result.get("confidence"),
                    "correct_match": correct,
                    "wall_ms": round(wall_ms, 2),
                    "timings": timings,
                    "timing_groups": _group_case_timings(timings),
                    **_extract_source_info(result),
                }
            except Exception as exc:
                wall_ms = (time.perf_counter() - started) * 1000
                timings = list(timings_by_case.get(case_id, []))
                return {
                    **case,
                    "ok": False,
                    "status": "exception",
                    "error": f"{type(exc).__name__}: {exc}",
                    "correct_match": False,
                    "wall_ms": round(wall_ms, 2),
                    "timings": timings,
                    "timing_groups": _group_case_timings(timings),
                }
            finally:
                _CASE_ID.reset(token)

    started_all = time.perf_counter()
    results = await asyncio.gather(*(run_one(case) for case in cases))
    total_wall_ms = (time.perf_counter() - started_all) * 1000
    await close_client()

    payload = {
        "input": str(args.input),
        "limit": args.limit,
        "concurrency": args.concurrency,
        "summary": _summarize(results, total_wall_ms),
        "results": results,
    }

    if args.output:
        out_path = Path(args.output)
    else:
        out_dir = _ROOT / "benchmark_results"
        out_dir.mkdir(exist_ok=True)
        out_path = out_dir / f"l2g_pro_50_timing_{int(time.time())}.json"
    out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    print(json.dumps(payload["summary"], ensure_ascii=False, indent=2))
    print(f"OUTPUT={out_path}")
    print("CASES:")
    for row in results:
        print(
            json.dumps(
                {
                    "idx": row.get("idx"),
                    "expected": row.get("expected_github_username"),
                    "predicted": row.get("predicted_github_username"),
                    "correct": row.get("correct_match"),
                    "status": row.get("status"),
                    "confidence": row.get("confidence"),
                    "wall_ms": row.get("wall_ms"),
                    "linkedin_source": row.get("linkedin_source"),
                    "hybrid_match_source": row.get("hybrid_match_source"),
                    "llm_brainstorm_triggered": row.get("llm_brainstorm_triggered"),
                    "llm_brainstorm_trigger_reason": row.get("llm_brainstorm_trigger_reason"),
                    "final_judge_rejected_by_policy": row.get("final_judge_rejected_by_policy"),
                    "timing_groups": row.get("timing_groups"),
                },
                ensure_ascii=False,
            )
        )


if __name__ == "__main__":
    asyncio.run(main())
