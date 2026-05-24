"""
Lightweight in-process metrics for observability.

Thread-safe counters and timing histograms exposed via /metrics endpoint.
No external dependencies — just stdlib threading + time.
"""

import threading
import time
from collections import defaultdict
from contextlib import contextmanager
from typing import Any, Dict


class _Metrics:
    def __init__(self):
        self._lock = threading.Lock()
        self._counters: Dict[str, int] = defaultdict(int)
        self._timings: Dict[str, list] = defaultdict(list)
        self._max_timing_samples = 1000

    def inc(self, name: str, value: int = 1) -> None:
        with self._lock:
            self._counters[name] += value

    def record_timing(self, name: str, seconds: float) -> None:
        with self._lock:
            buf = self._timings[name]
            buf.append(seconds)
            if len(buf) > self._max_timing_samples:
                buf[:] = buf[-self._max_timing_samples:]

    @contextmanager
    def timer(self, name: str):
        start = time.monotonic()
        try:
            yield
        finally:
            self.record_timing(name, time.monotonic() - start)

    def snapshot(self) -> Dict[str, Any]:
        with self._lock:
            result: Dict[str, Any] = {"counters": dict(self._counters)}
            timings = {}
            for name, samples in self._timings.items():
                if not samples:
                    continue
                sorted_s = sorted(samples)
                n = len(sorted_s)
                timings[name] = {
                    "count": n,
                    "avg_ms": round(sum(sorted_s) / n * 1000, 1),
                    "p50_ms": round(sorted_s[n // 2] * 1000, 1),
                    "p95_ms": round(sorted_s[int(n * 0.95)] * 1000, 1),
                    "max_ms": round(sorted_s[-1] * 1000, 1),
                }
            result["timings"] = timings
            return result


metrics = _Metrics()
