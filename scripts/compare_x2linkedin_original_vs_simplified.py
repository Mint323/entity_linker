#!/usr/bin/env python3
"""Compare saved original x2linkedin results with a fresh simplified run."""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any
from urllib.parse import unquote, urlparse

_ROOT = Path(__file__).resolve().parents[1]
_SRC = _ROOT / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

try:
    from dotenv import load_dotenv

    load_dotenv(_ROOT / ".env")
except ImportError:
    pass

os.environ.setdefault("X2LINKEDIN_STEP_TIMING", "1")


def _clean_url(url: Any) -> str | None:
    if not url:
        return None
    text = str(url).strip()
    return text or None


def _canonical_url(url: Any) -> str | None:
    text = _clean_url(url)
    if not text:
        return None
    parsed = urlparse(text)
    scheme = (parsed.scheme or "https").lower()
    netloc = parsed.netloc.lower()
    path = parsed.path.rstrip("/")
    if not netloc and parsed.path:
        parsed = urlparse("https://" + text)
        netloc = parsed.netloc.lower()
        path = parsed.path.rstrip("/")
    if not netloc:
        return text.rstrip("/")
    return f"{scheme}://{netloc}{path}"


def _linkedin_key(url: Any) -> str | None:
    text = _clean_url(url)
    if not text:
        return None
    parsed = urlparse(text)
    path = parsed.path or ""
    parts = [unquote(p).strip().lower() for p in path.split("/") if p.strip()]
    for prefix in ("in", "company"):
        if prefix in parts:
            idx = parts.index(prefix)
            if idx + 1 < len(parts):
                return f"{prefix}/{parts[idx + 1]}"
    return _canonical_url(text)


async def _run_simplified(handles: list[str], concurrency: int) -> list[dict[str, Any]]:
    from cross_linker_skill.x2linkedin.x2linkedin_simplified import (
        find_linkedin_from_x_simplified,
    )

    sem = asyncio.Semaphore(concurrency)

    async def run_one(handle: str) -> dict[str, Any]:
        async with sem:
            started = time.perf_counter()
            try:
                result = await find_linkedin_from_x_simplified(handle)
                wall_ms = (time.perf_counter() - started) * 1000
                return {
                    "handle": handle,
                    "ok": True,
                    "status": result.get("status"),
                    "linkedin_url": result.get("linkedin_url"),
                    "confidence": result.get("confidence"),
                    "total_elapsed_ms": result.get("_total_elapsed_ms"),
                    "wall_ms": round(wall_ms, 2),
                }
            except Exception as exc:
                wall_ms = (time.perf_counter() - started) * 1000
                return {
                    "handle": handle,
                    "ok": False,
                    "status": "exception",
                    "linkedin_url": None,
                    "confidence": None,
                    "error": f"{type(exc).__name__}: {exc}",
                    "wall_ms": round(wall_ms, 2),
                }

    return await asyncio.gather(*(run_one(handle) for handle in handles))


def _compare(original: list[dict[str, Any]], simplified: list[dict[str, Any]]) -> dict[str, Any]:
    simple_by_handle = {str(r.get("handle")): r for r in simplified}
    rows: list[dict[str, Any]] = []
    counts: Counter[str] = Counter()

    for old in original:
        handle = str(old.get("handle") or "")
        new = simple_by_handle.get(handle, {})
        old_url = _clean_url(old.get("linkedin_url"))
        new_url = _clean_url(new.get("linkedin_url"))
        old_found = old.get("status") == "found" and bool(old_url)
        new_found = new.get("status") == "found" and bool(new_url)
        exact_same = old_url == new_url if old_found and new_found else False
        canonical_same = (
            _canonical_url(old_url) == _canonical_url(new_url)
            if old_found and new_found
            else False
        )
        linkedin_key_same = (
            _linkedin_key(old_url) == _linkedin_key(new_url)
            if old_found and new_found
            else False
        )

        if old_found and new_found:
            if exact_same:
                bucket = "both_found_exact_same"
            elif linkedin_key_same:
                bucket = "both_found_same_profile"
            else:
                bucket = "both_found_different"
        elif old_found and not new_found:
            bucket = "original_only_found"
        elif not old_found and new_found:
            bucket = "simplified_only_found"
        else:
            bucket = "neither_found"
        counts[bucket] += 1

        rows.append(
            {
                "handle": handle,
                "bucket": bucket,
                "original_status": old.get("status"),
                "original_url": old_url,
                "original_confidence": old.get("confidence"),
                "simplified_status": new.get("status"),
                "simplified_url": new_url,
                "simplified_confidence": new.get("confidence"),
                "exact_same": exact_same,
                "canonical_same": canonical_same,
                "linkedin_key_same": linkedin_key_same,
                "original_key": _linkedin_key(old_url),
                "simplified_key": _linkedin_key(new_url),
            }
        )

    return {
        "summary": {
            "n": len(original),
            "counts": dict(counts),
            "original_found": sum(1 for r in original if r.get("status") == "found"),
            "simplified_found": sum(
                1 for r in simplified if r.get("status") == "found"
            ),
        },
        "rows": rows,
        "simplified_results": simplified,
    }


async def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--original",
        default=str(_ROOT / "benchmark_results/x2linkedin_100_c50_net.json"),
    )
    parser.add_argument("--concurrency", type=int, default=50)
    parser.add_argument(
        "--output",
        default=str(_ROOT / "benchmark_results/x2linkedin_original_vs_simplified_compare.json"),
    )
    args = parser.parse_args()

    original_payload = json.loads(Path(args.original).read_text(encoding="utf-8"))
    original = list(original_payload.get("results") or [])
    handles = [str(r.get("handle") or "") for r in original if r.get("handle")]
    simplified = await _run_simplified(handles, args.concurrency)
    comparison = _compare(original, simplified)
    Path(args.output).write_text(
        json.dumps(comparison, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(comparison["summary"], ensure_ascii=False, indent=2))
    print(f"wrote: {args.output}")


if __name__ == "__main__":
    asyncio.run(main())
