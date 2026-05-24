#!/usr/bin/env python3
"""
从 JSONL 读取 ``linkedin_url``，批量调用 ``l2x_test.find_x_from_linkedin``，
记录每条返回中的 ``_step_timings_ms`` / ``_total_elapsed_ms``，并汇总各阶段耗时分布。

**并发说明**：``--concurrency`` 控制同时进行的 ``find_x_from_linkedin`` 任务数。
项目内限流（见 ``cross_linker_skill/rate_limit.py``）：
- Serper：``L2X_SERPER_MAX_CONCURRENCY`` 全局并发队列默认 30；``serper_limiter`` 约 5 req/s、burst 5；
  每条链路步骤 4 内最多 3 次并行 Serper 调用。
- LLM：``llm_analyzer`` 全局 ``asyncio.Semaphore``，默认 ``LLM_MAX_CONCURRENCY=50``。
- Scrape.do（LinkedIn 页面）：``linkedin_data_api.scrape_linkedin_page`` **未**接 ``crawl_limiter``，仅依赖
  ``retry_get`` 超时；高并发仍可能触发对方限流或失败，请谨慎调大 ``--concurrency``。

用法示例::

    cd /home/wx/entity_linker
    # 先小跑验证
    python3 scripts/bench_l2x_jsonl_batch.py --limit 3 --concurrency 2 --dry-run-summary

    # 正式 1000 条（建议并发 10～30，按你方 Scrape/Serper/LLM 配额调整）
    python3 scripts/bench_l2x_jsonl_batch.py \\
        --input /home/wx/learn/work/analysis_data/github_username_email_linkedin_email_30k.jsonl \\
        --limit 1000 --concurrency 20

输出目录默认：``/home/wx/learn/work/analysis_data/l2x_batch_runs/run_<UTC时间戳>/``
  - ``results.jsonl``：逐条 JSON，便于 grep / jq 后期查询
  - ``summary.json``：汇总与分位数
  - ``ANALYSIS_zh.md``：限流与耗时解读（静态说明 + 本次配置）
"""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import os
import statistics
import sys
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

_ROOT = Path(__file__).resolve().parents[1]
_SRC = _ROOT / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

try:
    from dotenv import load_dotenv

    load_dotenv(_ROOT / ".env")
except ImportError:
    pass

# 与 l2x_test 一致：打开逐步计时
os.environ.setdefault("L2X_TEST_STEP_TIMING", "1")

_DEFAULT_INPUT = "/home/wx/learn/work/analysis_data/github_username_email_linkedin_email_30k.jsonl"
_DEFAULT_OUT_ROOT = Path("/home/wx/learn/work/analysis_data/l2x_batch_runs")


def _read_jsonl_urls(path: Path, limit: int, offset: int) -> List[Tuple[int, Dict[str, Any], str]]:
    """返回 (行号从0计, 原始对象, linkedin_url) 列表。"""
    out: List[Tuple[int, Dict[str, Any], str]] = []
    with path.open("r", encoding="utf-8") as f:
        for i, line in enumerate(f):
            if i < offset:
                continue
            if len(out) >= limit:
                break
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                continue
            url = (obj.get("linkedin_url") or "").strip()
            if not url:
                continue
            out.append((i, obj, url))
    return out


def _linkedin_data_source(result: Dict[str, Any]) -> Optional[str]:
    info = result.get("linkedin_api_info")
    if not isinstance(info, dict):
        return None
    ld = info.get("linkedin_data")
    if isinstance(ld, dict):
        return ld.get("_source")
    return None


def _linkedin_api_info_value(result: Dict[str, Any], key: str) -> Any:
    info = result.get("linkedin_api_info")
    if not isinstance(info, dict):
        return None
    return info.get(key)


def _percentiles(values: List[float]) -> Dict[str, float]:
    if not values:
        return {}
    s = sorted(values)
    n = len(s)

    def pct(p: float) -> float:
        if n == 1:
            return float(s[0])
        k = (n - 1) * p
        f = math.floor(k)
        c = math.ceil(k)
        if f == c:
            return float(s[int(k)])
        return float(s[f] + (s[c] - s[f]) * (k - f))

    return {
        "n": float(n),
        "mean": float(statistics.mean(s)),
        "p50": pct(0.50),
        "p90": pct(0.90),
        "p95": pct(0.95),
        "max": float(s[-1]),
    }


async def _run_one(
    sem: asyncio.Semaphore,
    row_idx: int,
    raw: Dict[str, Any],
    linkedin_url: str,
    find_x,
) -> Dict[str, Any]:
    async with sem:
        wall0 = time.perf_counter()
        rec: Dict[str, Any] = {
            "row_index": row_idx,
            "github_username": raw.get("username"),
            "linkedin_url": linkedin_url,
            "started_at_utc": datetime.now(timezone.utc).isoformat(),
        }
        try:
            result = await find_x(linkedin_url)
            rec["ok"] = True
            rec["status"] = result.get("status")
            rec["x_username"] = result.get("x_username")
            rec["x_url"] = result.get("x_url")
            rec["confidence"] = result.get("confidence")
            rec["reasoning"] = result.get("reasoning")
            rec["_step_timings_ms"] = result.get("_step_timings_ms")
            rec["_total_elapsed_ms"] = result.get("_total_elapsed_ms")
            rec["linkedin_data_source"] = _linkedin_data_source(result)
            rec["profile_and_x_hints_source"] = _linkedin_api_info_value(
                result, "profile_and_x_hints_source"
            )
            rec["x_search_result_count"] = _linkedin_api_info_value(
                result, "x_search_result_count"
            )
            rec["x_search_result_count_sent_to_llm"] = _linkedin_api_info_value(
                result, "x_search_result_count_sent_to_llm"
            )
        except Exception as e:
            rec["ok"] = False
            rec["error"] = repr(e)
        rec["wall_elapsed_ms"] = round((time.perf_counter() - wall0) * 1000, 2)
        rec["finished_at_utc"] = datetime.now(timezone.utc).isoformat()
        return rec


def _aggregate_step_timings(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    """从每条记录的 _step_timings_ms 汇总各 step 的 ms_since_prev。"""
    by_step: Dict[str, List[float]] = defaultdict(list)
    totals: List[float] = []
    for r in rows:
        if not r.get("ok"):
            continue
        t = r.get("_total_elapsed_ms")
        if isinstance(t, (int, float)):
            totals.append(float(t))
        for item in r.get("_step_timings_ms") or []:
            if not isinstance(item, dict):
                continue
            sid = str(item.get("step") or "")
            ms = item.get("ms_since_prev")
            if sid and isinstance(ms, (int, float)):
                by_step[sid].append(float(ms))
    return {
        "total_elapsed_ms_per_record": _percentiles(totals),
        "per_step_ms_since_prev": {k: _percentiles(v) for k, v in sorted(by_step.items())},
    }


def _write_analysis_md(
    path: Path,
    args: argparse.Namespace,
    n_rows: int,
    summary: Dict[str, Any],
) -> None:
    body = f"""# LinkedIn→X 批跑耗时分析（自动生成）

## 本次运行配置

- **输入文件**：`{args.input}`
- **条数**：{args.limit}（offset={args.offset}）
- **并发**：{args.concurrency}（同时进行的 ``find_x_from_linkedin`` 协程数）
- **逐步计时**：``L2X_TEST_STEP_TIMING=1``（各段见 ``l2x_test`` 内 ``st.mark``）

## 项目内与外部限流（代码现状）

| 组件 | 机制 | 说明 |
|------|------|------|
| **Serper** | ``L2X_SERPER_MAX_CONCURRENCY``：默认 **30** 个同时在飞请求；``rate_limit.serper_limiter``：约 **5 req/s**，burst **5** | 每条样本步骤 4 内最多 **3** 次 ``search_google``；总 Serper 请求会先排队竞争令牌桶，再进入 30 并发队列。 |
| **LLM** | ``llm_analyzer._get_llm_semaphore()``，默认 **LLM_MAX_CONCURRENCY=50** | 单条链路多次 LLM（画像、脑暴、判搜）；并发样本多时在此排队。 |
| **Scrape.do（LinkedIn）** | ``scrape_linkedin_page`` → ``_scrape_get``，**未**使用 ``crawl_limiter`` | 高并发时无应用层统一限速，易出现 HTTP 429/5xx 或排队在对方网关；**不建议**把 ``--concurrency`` 开到数百。 |
| **Hybrid Data Search** | 未见专用 limiter | 高并发可能对 staging 造成压力。 |

## 汇总统计（本次）

```json
{json.dumps(summary, indent=2, ensure_ascii=False)}
```

## 耗时原因解读（通用）

1. **``1_linkedin_fetch`` 偏长**：多为 hybrid 往返；若大量走 Scrape.do，则与并发及 Scrape 侧限流强相关。
2. **``2_analyze_linkedin_profile`` / ``3_brainstorm_x`` 偏长**：LLM 串在单条样本内；批跑时受 **50** 并发槽位限制，整体吞吐 ≈「槽位数 / 单条平均 LLM 墙钟」量级。
3. **``4a_serper_parallel``**：单条内 3 路并行 Serper，但仍受 **Serper 令牌桶** 约束；批量大时会在 ``acquire`` 上排队。
4. **``4b_llm_judge_x``**：又一次 LLM，同样受 semaphore 约束。

## 结果文件

- ``results.jsonl``：一行一条 JSON，可用 ``jq`` 按 ``status``、``linkedin_data_source``、``_total_elapsed_ms`` 过滤。
- ``summary.json``：机器可读汇总。

---
生成时间（UTC）：{datetime.now(timezone.utc).isoformat()}
"""
    path.write_text(body, encoding="utf-8")


async def _async_main(args: argparse.Namespace) -> int:
    inp = Path(args.input)
    if not inp.is_file():
        print(f"输入文件不存在: {inp}", file=sys.stderr)
        return 1

    rows = _read_jsonl_urls(inp, args.limit, args.offset)
    if not rows:
        print("没有可处理的行（检查 linkedin_url 与 offset/limit）", file=sys.stderr)
        return 1

    out_root = Path(args.out_dir) if args.out_dir else _DEFAULT_OUT_ROOT
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run_dir = out_root / f"run_{stamp}"
    run_dir.mkdir(parents=True, exist_ok=True)

    results_path = run_dir / "results.jsonl"
    summary_path = run_dir / "summary.json"
    analysis_path = run_dir / "ANALYSIS_zh.md"
    manifest_path = run_dir / "run_manifest.json"

    manifest = {
        "output_dir": str(run_dir.resolve()),
        "input": str(inp.resolve()),
        "limit": args.limit,
        "offset": args.offset,
        "concurrency": args.concurrency,
        "n_prepared": len(rows),
        "L2X_TEST_STEP_TIMING": os.environ.get("L2X_TEST_STEP_TIMING"),
        "L2X_FORCE_LLM_BRAINSTORM": os.environ.get("L2X_FORCE_LLM_BRAINSTORM"),
        "L2X_SERPER_MAX_CONCURRENCY": os.environ.get("L2X_SERPER_MAX_CONCURRENCY", "30"),
        "LLM_MAX_CONCURRENCY": os.environ.get("LLM_MAX_CONCURRENCY"),
        "started_wall_utc": datetime.now(timezone.utc).isoformat(),
    }
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")

    from cross_linker_skill.linkedin2x.l2x_test import find_x_from_linkedin
    from cross_linker_skill.utils import close_client

    sem = asyncio.Semaphore(max(1, args.concurrency))
    batch_wall0 = time.perf_counter()

    tasks = [
        _run_one(sem, idx, raw, url, find_x_from_linkedin)
        for idx, raw, url in rows
    ]
    done = await asyncio.gather(*tasks)
    batch_wall_ms = round((time.perf_counter() - batch_wall0) * 1000, 2)

    with results_path.open("w", encoding="utf-8") as fp:
        for rec in done:
            fp.write(json.dumps(rec, ensure_ascii=False, default=str) + "\n")

    ok_n = sum(1 for r in done if r.get("ok"))
    err_n = len(done) - ok_n
    status_counts: Dict[str, int] = defaultdict(int)
    for r in done:
        if r.get("ok"):
            status_counts[str(r.get("status") or "unknown")] += 1
        else:
            status_counts["__error__"] += 1

    src_counts: Dict[str, int] = defaultdict(int)
    for r in done:
        s = r.get("linkedin_data_source")
        if s:
            src_counts[str(s)] += 1
        else:
            src_counts["__missing__"] += 1

    agg = _aggregate_step_timings(done)
    summary = {
        "batch_wall_ms": batch_wall_ms,
        "records": len(done),
        "ok": ok_n,
        "errors": err_n,
        "status_counts": dict(status_counts),
        "linkedin_data_source_counts": dict(src_counts),
        "step_timing_aggregates": agg,
    }
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    _write_analysis_md(analysis_path, args, len(done), summary)

    print(f"完成：{len(done)} 条，ok={ok_n} err={err_n}，批总墙钟 {batch_wall_ms} ms", flush=True)
    print(f"日志目录：{run_dir}", flush=True)
    await close_client()
    await asyncio.sleep(0.25)
    return 0


def main() -> None:
    p = argparse.ArgumentParser(description="JSONL 批跑 l2x_test 并写日志")
    p.add_argument("--input", default=_DEFAULT_INPUT, help="JSONL 路径")
    p.add_argument("--limit", type=int, default=1000, help="最多处理条数")
    p.add_argument("--offset", type=int, default=0, help="跳过前 offset 行")
    p.add_argument(
        "--concurrency",
        type=int,
        default=20,
        help="同时进行的 find_x_from_linkedin 数（默认 20，勿盲目开到 1000）",
    )
    p.add_argument(
        "--out-dir",
        default="",
        help="输出根目录，默认 learn/work/analysis_data/l2x_batch_runs",
    )
    p.add_argument(
        "--dry-run-summary",
        action="store_true",
        help="仅打印配置与将读取条数，不调用外部 API",
    )
    args = p.parse_args()

    if args.dry_run_summary:
        inp = Path(args.input)
        rows = _read_jsonl_urls(inp, args.limit, args.offset)
        print(
            "dry-run:",
            json.dumps({"n": len(rows), "first_url": rows[0][2] if rows else None}, indent=2),
        )
        return

    sys.exit(asyncio.run(_async_main(args)))


if __name__ == "__main__":
    main()
