"""Tests for cross_linker_skill.rate_limit module."""

import asyncio
import time

import pytest

from cross_linker_skill.rate_limit import RateLimiter


@pytest.mark.asyncio
async def test_burst_allows_immediate():
    """Burst tokens should be consumed without waiting."""
    limiter = RateLimiter(rate=10.0, burst=3)
    start = time.monotonic()
    for _ in range(3):
        await limiter.acquire()
    elapsed = time.monotonic() - start
    assert elapsed < 0.05


@pytest.mark.asyncio
async def test_rate_limits_after_burst():
    """After burst is exhausted, acquire should wait."""
    limiter = RateLimiter(rate=10.0, burst=1)
    await limiter.acquire()
    start = time.monotonic()
    await limiter.acquire()
    elapsed = time.monotonic() - start
    assert elapsed >= 0.08


@pytest.mark.asyncio
async def test_tokens_replenish():
    """Tokens should replenish over time."""
    limiter = RateLimiter(rate=10.0, burst=2)
    await limiter.acquire()
    await limiter.acquire()
    await asyncio.sleep(0.2)
    start = time.monotonic()
    await limiter.acquire()
    elapsed = time.monotonic() - start
    assert elapsed < 0.05
