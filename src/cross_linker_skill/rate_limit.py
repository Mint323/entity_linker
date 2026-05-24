"""Token-bucket rate limiters for external API calls."""

import asyncio
import time


class RateLimiter:
    """Async token-bucket rate limiter.

    Args:
        rate: Maximum requests per second.
        burst: Maximum burst size (tokens available at once).
    """

    def __init__(self, rate: float, burst: int = 1):
        self._rate = rate
        self._burst = burst
        self._tokens = float(burst)
        self._last = time.monotonic()
        self._lock = asyncio.Lock()

    async def acquire(self) -> None:
        """Wait until a token is available, then consume it."""
        while True:
            async with self._lock:
                now = time.monotonic()
                elapsed = now - self._last
                self._tokens = min(self._burst, self._tokens + elapsed * self._rate)
                self._last = now

                if self._tokens >= 1.0:
                    self._tokens -= 1.0
                    return

                # Calculate how long until a token is available
                wait = (1.0 - self._tokens) / self._rate

            await asyncio.sleep(wait)
            # Loop back to re-check under lock (another caller may have
            # consumed the token we were waiting for).


# Pre-configured limiters for each external API
github_limiter = RateLimiter(rate=5.0, burst=5)
x_limiter = RateLimiter(rate=1.0, burst=2)
serper_limiter = RateLimiter(rate=5.0, burst=5)
crawl_limiter = RateLimiter(rate=3.0, burst=3)
