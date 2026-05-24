#!/usr/bin/env python3
"""
对单个 LinkedIn URL 运行 ``l2x_test.find_x_from_linkedin``，打印步骤耗时（需 ``L2X_TEST_STEP_TIMING=1``）。

用法（在仓库根目录 entity_linker 下）::

    uv run python scripts/bench_l2x_test_one.py

或::

    L2X_TEST_STEP_TIMING=1 uv run python scripts/bench_l2x_test_one.py

依赖：``.env`` 中已配置 hybrid / Scrape.do / Serper / LLM / X 等（与 l2x_test 流程一致）。
"""

from __future__ import annotations

import asyncio
import json
import os
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
_SRC = _ROOT / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

try:
    from dotenv import load_dotenv

    load_dotenv(_ROOT / ".env")
except ImportError:
    pass

os.environ["L2X_TEST_STEP_TIMING"] = "1"

LINKEDIN_URL = os.environ.get("L2X_TEST_LINKEDIN_URL", "https://www.linkedin.com/in/monicampowell/")


async def main() -> None:
    from cross_linker_skill.linkedin2x.l2x_test import find_x_from_linkedin

    print("URL:", LINKEDIN_URL, flush=True)
    result = await find_x_from_linkedin(LINKEDIN_URL)
    timings = result.get("_step_timings_ms")
    total_ms = result.get("_total_elapsed_ms")
    print("\n=== 步骤耗时（ms_since_prev：距上一标记的毫秒）===", flush=True)
    if timings:
        for row in timings:
            print(f"  {row['step']}: +{row['ms_since_prev']} ms", flush=True)
    else:
        print("  （未开启计时或未记录；请确认 L2X_TEST_STEP_TIMING=1）", flush=True)
    if total_ms is not None:
        print(f"\n总耗时 _total_elapsed_ms: {total_ms} ms", flush=True)
    print("\n=== 结果摘要 ===", flush=True)
    print(
        json.dumps(
            {k: v for k, v in result.items() if k not in ("linkedin_api_info",)},
            indent=2,
            ensure_ascii=False,
            default=str,
        ),
        flush=True,
    )


if __name__ == "__main__":
    asyncio.run(main())
