#!/usr/bin/env python3
"""
使用 ``find_linkedin_from_x_simplified`` 对 sktelecom JSONL 中的 screen_name 跑一批基准：

- 默认取前 100 条有效 ``screen_name``
- 并发 50（asyncio.Semaphore）
- 开启 ``X2LINKEDIN_STEP_TIMING=1`` 以收集每步耗时
- 汇总：各步骤累计/平均耗时、每人平均总耗时、整批墙钟时间、状态分布

用法::

    cd /home/wx/entity_linker && uv run python scripts/bench_x2linkedin_simplified_sktelecom.py

可选环境变量::

    SKTELECOM_JSONL=/path/to.jsonl  默认 /home/wx/data/sktelecom_1k.jsonl
    BENCH_USER_LIMIT=100
    BENCH_CONCURRENCY=50
"""

from __future__ import annotations

import asyncio
import json
import os
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Tuple

_ROOT = Path(__file__).resolve().parents[1]
_SRC = _ROOT / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

try:
    from dotenv import load_dotenv

    load_dotenv(_ROOT / ".env")
except ImportError:
    pass

# 与 x2linkedin 中计时开关一致
os.environ.setdefault("X2LINKEDIN_STEP_TIMING", "1")

DEFAULT_JSONL = Path("/home/wx/data/sktelecom_1k.jsonl")


def _load_screen_names(path: Path, limit: int) -> List[str]:
    names: List[str] = []
    with path.open("r", encoding="utf-8", errors="replace") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            sn = (row.get("screen_name") or "").strip().lstrip("@")
            if not sn:
                continue
            names.append(sn)
            if len(names) >= limit:
                break
    return names


def _merge_step_timings(
    agg_ms: Dict[str, float], counts: Dict[str, int], rows: Any
) -> None:
    if not isinstance(rows, list):
        return
    for item in rows:
        if not isinstance(item, dict):
            continue
        step = str(item.get("step") or "")
        ms = float(item.get("ms_since_prev") or 0)
        if not step:
            continue
        agg_ms[step] += ms
        counts[step] += 1


async def main() -> None:
    jsonl = Path(os.environ.get("SKTELECOM_JSONL", str(DEFAULT_JSONL)))
    limit = int(os.environ.get("BENCH_USER_LIMIT", "100"))
    concurrency = int(os.environ.get("BENCH_CONCURRENCY", "50"))

    handles = _load_screen_names(jsonl, limit)
    if len(handles) < limit:
        print(f"警告: 仅读到 {len(handles)} 个有效 screen_name（需要 {limit}）", file=sys.stderr)

    from cross_linker_skill.x2linkedin.x2linkedin_simplified import find_linkedin_from_x_simplified

    sem = asyncio.Semaphore(concurrency)
    agg_ms: Dict[str, float] = defaultdict(float)
    step_counts: Dict[str, int] = defaultdict(int)
    status_counts: Dict[str, int] = defaultdict(int)
    totals: List[float] = []

    async def run_one(handle: str) -> Tuple[str, Dict[str, Any]]:
        async with sem:
            t0 = time.perf_counter()
            try:
                r = await find_linkedin_from_x_simplified(handle)
            except Exception as e:
                wall = (time.perf_counter() - t0) * 1000
                return handle, {
                    "status": "error",
                    "error": f"{type(e).__name__}: {e}",
                    "_total_elapsed_ms": wall,
                }
            wall = (time.perf_counter() - t0) * 1000
            r = dict(r)
            r["_wall_ms"] = round(wall, 2)
            return handle, r

    batch_t0 = time.perf_counter()
    results = await asyncio.gather(*(run_one(h) for h in handles))
    batch_wall_s = time.perf_counter() - batch_t0

    for _h, r in results:
        st = str(r.get("status") or "unknown")
        status_counts[st] += 1
        _merge_step_timings(agg_ms, step_counts, r.get("_step_timings_ms"))
        if r.get("_total_elapsed_ms") is not None:
            totals.append(float(r["_total_elapsed_ms"]))
        elif r.get("_wall_ms") is not None:
            totals.append(float(r["_wall_ms"]))

    n = len(results)
    avg_internal = sum(totals) / n if n and totals else 0.0
    avg_wall_per_user = (batch_wall_s * 1000) / n if n else 0.0

    print("=" * 72)
    print("基准: find_linkedin_from_x_simplified（无 Step6）")
    print(f"数据: {jsonl}  用户数: {n}  并发: {concurrency}")
    print(f"整批墙钟: {batch_wall_s:.2f}s  |  人均墙钟（批总时间/人数）: {avg_wall_per_user:.1f} ms")
    print(f"人均流程累计耗时（_total_elapsed_ms 平均）: {avg_internal:.1f} ms")
    print("状态分布:", dict(status_counts))
    print("-" * 72)
    print("各步骤累计 ms（所有用户 _step_timings_ms 中该段之和）:")
    for step in sorted(agg_ms.keys()):
        print(f"  {step}: {agg_ms[step]:.1f}  (出现次数 {step_counts[step]})")
    print("-" * 72)
    print("各步骤人均 ms（累计/用户数）:")
    for step in sorted(agg_ms.keys()):
        print(f"  {step}: {agg_ms[step] / n:.1f}")
    print("=" * 72)


if __name__ == "__main__":
    asyncio.run(main())
