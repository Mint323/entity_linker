#!/usr/bin/env python3
"""
对指定 X 用户名依次跑 ``find_linkedin_from_x``，打印各步骤耗时与最终结果。

用法（在仓库根目录 entity_linker 下）::

    export X2LINKEDIN_STEP_TIMING=1
    uv run python scripts/bench_x2linkedin_three.py

依赖：``.env`` 中已配置 ``SCRAPE_DO_TOKEN`` 及 Serper / LLM 等（与正常 x2linkedin 流程一致）。
"""

from __future__ import annotations

import asyncio
import json
import os
import sys
from pathlib import Path

# 将 src 加入路径，便于直接 ``uv run python scripts/...``
_ROOT = Path(__file__).resolve().parents[1]
_SRC = _ROOT / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

# 加载 .env（与主应用一致）
try:
    from dotenv import load_dotenv

    load_dotenv(_ROOT / ".env")
except ImportError:
    pass

os.environ["X2LINKEDIN_STEP_TIMING"] = "1"

URLS = [
    "https://x.com/indigitalc",
    "https://x.com/indigitalcolor",
    "https://x.com/wwxio192016",
]


def handle_from_url(url: str) -> str:
    u = url.rstrip("/").split("/")[-1]
    return u.lstrip("@")


def _summarize_result(r: dict) -> dict:
    """便于控制台阅读的精简摘要（去掉超大 x_api_info 子树）。"""
    out = {
        "status": r.get("status"),
        "linkedin_url": r.get("linkedin_url"),
        "confidence": r.get("confidence"),
        "reasoning": r.get("reasoning"),
        "name": r.get("name"),
        "profile": (r.get("profile") or "")[:400] if r.get("profile") else None,
        "_step_timings_ms": r.get("_step_timings_ms"),
        "_total_elapsed_ms": r.get("_total_elapsed_ms"),
    }
    xi = r.get("x_api_info")
    if isinstance(xi, dict):
        out["x_api_info_summary"] = {
            "x_profile_source": xi.get("x_profile_source"),
            "username": (xi.get("x_info") or {}).get("username"),
            "display_name": (xi.get("x_info") or {}).get("name"),
            "posts_parsed": len(xi.get("recent_tweets") or []),
            "search_hints": xi.get("search_hints"),
            "linkedin_search_result_count": xi.get("linkedin_search_result_count"),
        }
    else:
        out["x_api_info_summary"] = None
    return out


async def main() -> None:
    from cross_linker_skill.x2linkedin.x2linkedin import find_linkedin_from_x

    for url in URLS:
        h = handle_from_url(url)
        print("\n" + "=" * 72)
        print(f"URL: {url}  →  handle: {h}")
        print("=" * 72)
        try:
            r = await find_linkedin_from_x(h)
        except Exception as e:
            print(f"异常: {type(e).__name__}: {e}")
            continue
        summ = _summarize_result(r)
        print(json.dumps(summ, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    asyncio.run(main())
