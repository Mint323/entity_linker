#!/usr/bin/env python3
"""Run 10 LinkedIn -> X cases and collect function-level step timings."""

from __future__ import annotations

import argparse
import asyncio
import contextvars
import functools
import json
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

try:
    from dotenv import load_dotenv

    load_dotenv(_ROOT / ".env")
except ImportError:
    pass

_CASE_ID: contextvars.ContextVar[str | None] = contextvars.ContextVar(
    "l2x_timing_case_id",
    default=None,
)


STEP_LABELS = {
    "normalize_linkedin_url": "step1_normalize",
    "_is_supported_linkedin_url": "step1_validate_supported_url",
    "get_linkedin_user_data": "step1_linkedin_data_search",
    "scrape_linkedin_page": "step1_scrape_do_fallback",
    "analyze_linkedin_profile": "step2_llm_analyze_linkedin",
    "brainstorm_x_candidates": "step3_llm_brainstorm_x",
    "search_x_profiles_via_api": "step4_x_api_batch_search",
    "judge_x_search_results": "step4_llm_judge_search_results",
    "get_x_user": "step5_x_api_profile_fetch",
    "compare_x_profile_to_linkedin": "step5_llm_deep_compare",
}


def _load_linkedin_cases(path: Path, limit: int) -> list[dict[str, Any]]:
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
            if not linkedin_url or linkedin_url in seen:
                continue
            seen.add(linkedin_url)
            rows.append(
                {
                    "idx": len(rows),
                    "github_username": obj.get("username"),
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
            _append_timing(timings_by_case, name, elapsed_ms, False, f"{type(exc).__name__}: {exc}")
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
            _append_timing(timings_by_case, name, elapsed_ms, False, f"{type(exc).__name__}: {exc}")
            raise
        elapsed_ms = (time.perf_counter() - started) * 1000
        _append_timing(timings_by_case, name, elapsed_ms, True)
        return result

    return wrapper


async def _stub_search_x_profiles_via_api(*_a: Any, **_k: Any) -> tuple[list, list]:
    """跳过 X API 批量查询（测试 LinkedIn / LLM 等环节耗时时使用）。"""
    return [], []


async def _stub_get_x_user(*_a: Any, **_k: Any) -> Any:
    """跳过 X API 单用户拉取（步骤 5）。"""
    return None


def _install_timing_wrappers(timings_by_case: dict[str, list[dict[str, Any]]]) -> None:
    import cross_linker_skill.linkedin2x.l2x as l2x

    async_names = [
        "get_linkedin_user_data",
        "scrape_linkedin_page",
        "analyze_linkedin_profile",
        "brainstorm_x_candidates",
        "search_x_profiles_via_api",
        "judge_x_search_results",
        "get_x_user",
        "compare_x_profile_to_linkedin",
    ]
    sync_names = ["normalize_linkedin_url", "_is_supported_linkedin_url"]

    for name in async_names:
        setattr(l2x, name, _wrap_async(timings_by_case, name, getattr(l2x, name)))
    for name in sync_names:
        if hasattr(l2x, name):
            setattr(l2x, name, _wrap_sync(timings_by_case, name, getattr(l2x, name)))


def _apply_skip_x_api_stubs(
    timings_by_case: dict[str, list[dict[str, Any]]],
) -> None:
    """用带计时的 stub 替换 X API 相关调用，避免请求 Twitter v2。"""
    import cross_linker_skill.linkedin2x.l2x as l2x

    setattr(
        l2x,
        "search_x_profiles_via_api",
        _wrap_async(
            timings_by_case,
            "search_x_profiles_via_api",
            _stub_search_x_profiles_via_api,
        ),
    )
    setattr(
        l2x,
        "get_x_user",
        _wrap_async(timings_by_case, "get_x_user", _stub_get_x_user),
    )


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


def _summarize(results: list[dict[str, Any]], total_wall_ms: float) -> dict[str, Any]:
    status_counts = Counter(str(r.get("status") or "exception") for r in results)
    found_count = sum(1 for r in results if r.get("status") == "found")
    ok_count = sum(1 for r in results if r.get("ok"))
    wall_values = [float(r["wall_ms"]) for r in results if r.get("wall_ms") is not None]

    by_step: dict[str, list[float]] = defaultdict(list)
    by_step_counts: dict[str, int] = defaultdict(int)
    for result in results:
        for row in result.get("timings") or []:
            step = str(row.get("step") or "")
            if not step:
                continue
            by_step[step].append(float(row.get("elapsed_ms") or 0.0))
            by_step_counts[step] += 1

    step_summary = {}
    for step, values in sorted(by_step.items()):
        step_summary[step] = {
            "calls": by_step_counts[step],
            "total_ms": _round_ms(sum(values)),
            "avg_call_ms": _round_ms(statistics.fmean(values) if values else None),
            "p50_call_ms": _round_ms(_percentile(values, 0.50)),
            "p95_call_ms": _round_ms(_percentile(values, 0.95)),
            "max_call_ms": _round_ms(max(values) if values else None),
            "avg_per_case_ms": _round_ms(sum(values) / len(results) if results else None),
        }

    return {
        "n": len(results),
        "ok": ok_count,
        "found": found_count,
        "status_counts": dict(status_counts),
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
    parser.add_argument("--limit", type=int, default=10)
    parser.add_argument(
        "--concurrency",
        type=int,
        default=10,
        help="并行 case 数（默认 10，与 limit 对齐便于全并行压测）",
    )
    parser.add_argument(
        "--skip-x-api",
        action="store_true",
        help="跳过步骤 4/5 中的 X API（search_x_profiles_via_api、get_x_user），仅测其余环节",
    )
    parser.add_argument("--output", default="")
    args = parser.parse_args()

    cases = _load_linkedin_cases(Path(args.input), args.limit)
    if not cases:
        raise SystemExit(f"No linkedin_url values found in {args.input}")

    timings_by_case: dict[str, list[dict[str, Any]]] = defaultdict(list)
    _install_timing_wrappers(timings_by_case)
    if args.skip_x_api:
        _apply_skip_x_api_stubs(timings_by_case)

    from cross_linker_skill.linkedin2x.l2x import find_x_from_linkedin
    from cross_linker_skill.utils import close_client

    sem = asyncio.Semaphore(args.concurrency)

    async def run_one(case: dict[str, Any]) -> dict[str, Any]:
        case_id = str(case["idx"])
        async with sem:
            token = _CASE_ID.set(case_id)
            started = time.perf_counter()
            try:
                result = await find_x_from_linkedin(case["linkedin_url"])
                wall_ms = (time.perf_counter() - started) * 1000
                timings = list(timings_by_case.get(case_id, []))
                return {
                    **case,
                    "ok": True,
                    "status": result.get("status"),
                    "x_username": result.get("x_username"),
                    "x_url": result.get("x_url"),
                    "confidence": result.get("confidence"),
                    "reasoning": result.get("reasoning"),
                    "wall_ms": round(wall_ms, 2),
                    "timings": timings,
                    "timing_groups": _group_case_timings(timings),
                }
            except Exception as exc:
                wall_ms = (time.perf_counter() - started) * 1000
                timings = list(timings_by_case.get(case_id, []))
                return {
                    **case,
                    "ok": False,
                    "status": "exception",
                    "error": f"{type(exc).__name__}: {exc}",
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
        "skip_x_api": bool(args.skip_x_api),
        "summary": _summarize(results, total_wall_ms),
        "results": results,
    }

    if args.output:
        out_path = Path(args.output)
    else:
        out_dir = _ROOT / "benchmark_results"
        out_dir.mkdir(exist_ok=True)
        out_path = out_dir / f"linkedin2x_10_timing_{int(time.time())}.json"
    out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    print(json.dumps(payload["summary"], ensure_ascii=False, indent=2))
    print(f"OUTPUT={out_path}")
    print("CASES:")
    for row in results:
        print(
            json.dumps(
                {
                    "idx": row.get("idx"),
                    "github_username": row.get("github_username"),
                    "linkedin_url": row.get("linkedin_url"),
                    "status": row.get("status"),
                    "x_username": row.get("x_username"),
                    "confidence": row.get("confidence"),
                    "wall_ms": row.get("wall_ms"),
                    "timing_groups": row.get("timing_groups"),
                },
                ensure_ascii=False,
            )
        )


if __name__ == "__main__":
    asyncio.run(main())
