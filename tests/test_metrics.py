"""Tests for metrics module."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from cross_linker_skill.metrics import _Metrics


class TestMetrics:
    def test_counter(self):
        m = _Metrics()
        m.inc("test.counter")
        m.inc("test.counter", 5)
        snap = m.snapshot()
        assert snap["counters"]["test.counter"] == 6

    def test_timer(self):
        m = _Metrics()
        with m.timer("test.timer"):
            pass
        snap = m.snapshot()
        assert "test.timer" in snap["timings"]
        assert snap["timings"]["test.timer"]["count"] == 1

    def test_snapshot_empty(self):
        m = _Metrics()
        snap = m.snapshot()
        assert snap == {"counters": {}, "timings": {}}
