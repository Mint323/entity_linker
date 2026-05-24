#!/usr/bin/env python3
"""Benchmark x2linkedin on 100 X screen names with asyncio concurrency."""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import statistics
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

_ROOT = Path(__file__).resolve().parents[1]
_SRC = _ROOT / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

try:
    from dotenv import load_dotenv

    load_dotenv(_ROOT / ".env")
except ImportError:
    pass

os.environ["X2LINKEDIN_STEP_TIMING"] = "1"


def _read_screen_names(path: Path, limit: int) -> list[str]:
    names: list[str] = []
    seen: set[str] = set()
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            if len(names) >= limit:
                break
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                continue
            name = str(obj.get("screen_name") or "").strip().lstrip("@")
            if not name or name in seen:
                continue
            seen.add(name)
            names.append(name)
    return names


def _mean(values: list[float]) -> float | None:
    return statistics.fmean(values) if values else None


def _percentile(values: list[float], pct: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, round((len(ordered) - 1) * pct)))
    return ordered[idx]


def _round_ms(value: float | None) -> float | None:
    return round(value, 2) if value is not None else None


async def _run_one(handle: str, sem: asyncio.Semaphore) -> dict[str, Any]:
    from cross_linker_skill.x2linkedin.x2linkedin import find_linkedin_from_x

    async with sem:
        started = time.perf_counter()
        try:
            result = await find_linkedin_from_x(handle)
            wall_ms = (time.perf_counter() - started) * 1000
            return {
                "handle": handle,
                "ok": True,
                "status": result.get("status"),
                "linkedin_url": result.get("linkedin_url"),
                "confidence": result.get("confidence"),
                "step_timings_ms": result.get("_step_timings_ms") or [],
                "total_elapsed_ms": result.get("_total_elapsed_ms"),
                "wall_ms": wall_ms,
            }
        except Exception as exc:
            wall_ms = (time.perf_counter() - started) * 1000
            return {
                "handle": handle,
                "ok": False,
                "error": f"{type(exc).__name__}: {exc}",
                "step_timings_ms": [],
                "total_elapsed_ms": None,
                "wall_ms": wall_ms,
            }


def _summarize(results: list[dict[str, Any]], total_wall_ms: float) -> dict[str, Any]:
    status_counts = Counter(str(r.get("status") or "exception") for r in results)
    ok_count = sum(1 for r in results if r.get("ok"))
    found_count = sum(1 for r in results if r.get("status") == "found")
    wall_values = [float(r["wall_ms"]) for r in results if r.get("wall_ms") is not None]
    total_values = [
        float(r["total_elapsed_ms"])
        for r in results
        if r.get("total_elapsed_ms") is not None
    ]

    by_step: dict[str, list[float]] = defaultdict(list)
    for result in results:
        for row in result.get("step_timings_ms") or []:
            step = row.get("step")
            ms = row.get("ms_since_prev")
            if step and ms is not None:
                by_step[str(step)].append(float(ms))

    step_summary = {
        step: {
            "count": len(values),
            "avg_ms": _round_ms(_mean(values)),
            "p50_ms": _round_ms(_percentile(values, 0.50)),
            "p95_ms": _round_ms(_percentile(values, 0.95)),
            "max_ms": _round_ms(max(values) if values else None),
        }
        for step, values in sorted(by_step.items())
    }

    return {
        "n": len(results),
        "ok": ok_count,
        "found": found_count,
        "status_counts": dict(status_counts),
        "total_benchmark_wall_ms": round(total_wall_ms, 2),
        "avg_per_user_wall_ms": _round_ms(_mean(wall_values)),
        "avg_per_user_reported_total_ms": _round_ms(_mean(total_values)),
        "p50_per_user_wall_ms": _round_ms(_percentile(wall_values, 0.50)),
        "p95_per_user_wall_ms": _round_ms(_percentile(wall_values, 0.95)),
        "step_summary": step_summary,
    }


async def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="/home/wx/data/sktelecom_1k.jsonl")
    parser.add_argument("--limit", type=int, default=100)
    parser.add_argument("--concurrency", type=int, default=50)
    parser.add_argument("--output", default="")
    args = parser.parse_args()

    handles = _read_screen_names(Path(args.input), args.limit)
    if not handles:
        raise SystemExit(f"No screen_name values found in {args.input}")

    sem = asyncio.Semaphore(args.concurrency)
    started = time.perf_counter()
    results = await asyncio.gather(*[_run_one(handle, sem) for handle in handles])
    total_wall_ms = (time.perf_counter() - started) * 1000
    summary = _summarize(results, total_wall_ms)

    payload = {"summary": summary, "results": results}
    text = json.dumps(payload, ensure_ascii=False, indent=2)
    if args.output:
        Path(args.output).write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    asyncio.run(main())
