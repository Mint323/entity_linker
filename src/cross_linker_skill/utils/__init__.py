import httpx
from tenacity import (
    retry,
    stop_after_attempt,
    wait_exponential,
    retry_if_exception_type,
    retry_if_exception,
)

_client: httpx.AsyncClient | None = None


def get_client() -> httpx.AsyncClient:
    """Return the module-level httpx.AsyncClient singleton (lazily created)."""
    global _client
    if _client is None:
        _client = httpx.AsyncClient(
            follow_redirects=True,
            timeout=httpx.Timeout(30.0),
        )
    return _client


async def close_client() -> None:
    """Gracefully close the httpx client (call on shutdown)."""
    global _client
    if _client is not None:
        await _client.aclose()
        _client = None


# ---------------------------------------------------------------------------
# Retry-aware HTTP helpers — retry on transient failures (429/502/503/timeout)
# ---------------------------------------------------------------------------

_RETRYABLE_STATUS = frozenset({429, 502, 503})


def _is_retryable_status(exc: BaseException) -> bool:
    return (
        isinstance(exc, httpx.HTTPStatusError)
        and exc.response.status_code in _RETRYABLE_STATUS
    )


_api_retry = retry(
    stop=stop_after_attempt(3),
    wait=wait_exponential(multiplier=1, min=1, max=8),
    retry=(
        retry_if_exception_type((httpx.TimeoutException, httpx.ConnectError))
        | retry_if_exception(_is_retryable_status)
    ),
    reraise=True,
)


@_api_retry
async def retry_get(url: str, **kwargs) -> httpx.Response:
    """GET with automatic retry on 429/502/503/timeout/connect errors."""
    resp = await get_client().get(url, **kwargs)
    if resp.status_code in _RETRYABLE_STATUS:
        resp.raise_for_status()
    return resp


@_api_retry
async def retry_post(url: str, **kwargs) -> httpx.Response:
    """POST with automatic retry on 429/502/503/timeout/connect errors."""
    resp = await get_client().post(url, **kwargs)
    if resp.status_code in _RETRYABLE_STATUS:
        resp.raise_for_status()
    return resp
