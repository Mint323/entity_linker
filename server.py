"""
FastMCP server entry point for cross_linker_skill (Streamable HTTP).

Run directly:
    python server.py                                     # HTTP on 0.0.0.0:1300
Production:
    uvicorn server:app --host 0.0.0.0 --port 1300 --workers 1 --timeout-keep-alive 300
"""

import asyncio
import hmac
import json
import re
import sys
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any
from uuid import uuid4

from dotenv import load_dotenv

_PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(_PROJECT_ROOT / "src"))
load_dotenv(_PROJECT_ROOT / ".env")

from cross_linker_skill.settings import get_settings
_settings = get_settings()

from fastapi import FastAPI
from fastapi.exceptions import RequestValidationError
from fastmcp import FastMCP
from pydantic import AliasChoices, BaseModel, Field, field_validator, model_validator
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.middleware.cors import CORSMiddleware
from starlette.requests import Request
from starlette.responses import FileResponse, JSONResponse, RedirectResponse, StreamingResponse

from cross_linker_skill.log import logger, progress_queue_var, request_id_var
from cross_linker_skill.metrics import metrics
from cross_linker_skill.cache import compact
from cross_linker_skill.utils import close_client
from cross_linker_skill.main import link_accounts as _link_accounts
from cross_linker_skill.validation import validate_platform_input, validate_github_username, ValidationError
from cross_linker_skill.github2followers.github2followers import (
    get_followers_count as _get_followers_count,
)
from cross_linker_skill.github2repo_star_username.github2repo_star_username import (
    get_repo_stargazers as _get_repo_stargazers,
)


mcp = FastMCP(
    "cross-linker-skill",
    instructions=(Path(__file__).resolve().parent / "SKILL.md").read_text(encoding="utf-8"),
)

from cross_linker_skill.workflows import Platform

_DEMO_FILE = _PROJECT_ROOT / "static" / "demo.html"
_AUTH_EXEMPT_PATHS = {
    "/",
    "/demo",
    "/demo/",
    "/api/demo/config",
    "/api/docs",
    "/api/openapi.json",
    "/api/redoc",
    "/health",
    "/metrics",
}
_VALID_PLATFORMS = {"github", "linkedin", "x"}
_REPO_NAME_RE = re.compile(r"^[A-Za-z0-9._-]{1,100}$")
_STREAM_HEARTBEAT_SECONDS = 2


def _check_auth(request: Request) -> bool:
    """Return True if the request carries a valid Bearer token (or auth is disabled)."""
    key = _settings.server_api_key
    if not key:
        return True
    auth = request.headers.get("authorization", "")
    expected = f"Bearer {key}"
    if len(auth) != len(expected):
        return False
    return hmac.compare_digest(auth.encode(), expected.encode())


async def _read_json(request: Request) -> tuple[dict[str, Any] | None, JSONResponse | None]:
    """Parse a JSON body and return a response object when it is invalid."""
    try:
        payload = await request.json()
    except Exception:
        return None, JSONResponse({"ok": False, "error": "请求体必须是合法 JSON。"}, status_code=400)

    if not isinstance(payload, dict):
        return None, JSONResponse({"ok": False, "error": "请求体必须是 JSON 对象。"}, status_code=400)

    return payload, None


def _json_error(message: str, status_code: int = 400, *, field: str | None = None) -> JSONResponse:
    body: dict[str, Any] = {"ok": False, "error": message}
    if field:
        body["field"] = field
    return JSONResponse(body, status_code=status_code)


def _json_ok(data: Any, **extra: Any) -> JSONResponse:
    body: dict[str, Any] = {"ok": True, "data": data}
    body.update(extra)
    return JSONResponse(body)


def _clean_platform(value: Any) -> str:
    return str(value or "").strip().lower()


def _normalize_platform(value: Any) -> Platform:
    platform = _clean_platform(value)
    if platform not in _VALID_PLATFORMS:
        raise ValueError("must be one of: github, linkedin, x")
    return platform  # type: ignore[return-value]


def _clean_targets(value: Any, source: str) -> tuple[list[Platform] | None, JSONResponse | None]:
    if isinstance(value, str):
        raw_targets = [value]
    elif isinstance(value, list):
        raw_targets = value
    else:
        return None, _json_error("请选择至少一个目标平台。", field="targets")

    targets: list[Platform] = []
    for raw_target in raw_targets:
        target = _clean_platform(raw_target)
        if target not in _VALID_PLATFORMS:
            return None, _json_error(f"不支持的目标平台：{raw_target}", field="targets")
        if target != source and target not in targets:
            targets.append(target)  # type: ignore[arg-type]

    if not targets:
        return None, _json_error("目标平台不能和来源平台完全相同。", field="targets")

    return targets, None


def _normalize_targets(value: Any, source: str) -> list[Platform]:
    if isinstance(value, str):
        raw_targets = [value]
    elif isinstance(value, list):
        raw_targets = value
    else:
        raise ValueError("targets must be a platform string or a list of platform strings")

    targets: list[Platform] = []
    for raw_target in raw_targets:
        target = _normalize_platform(raw_target)
        if target != source and target not in targets:
            targets.append(target)

    if not targets:
        raise ValueError("targets cannot only contain the source platform")

    return targets


def _clean_repo_name(value: Any) -> str:
    repo = str(value or "").strip()
    if not repo or not _REPO_NAME_RE.match(repo):
        raise ValidationError("repo", "Invalid GitHub repository name.")
    return repo


def _clean_max_pages(value: Any) -> int:
    try:
        max_pages = int(value or 0)
    except (TypeError, ValueError):
        raise ValidationError("max_pages", "max_pages must be an integer.")
    if max_pages < 0:
        raise ValidationError("max_pages", "max_pages cannot be less than 0.")
    return max_pages


class LinkAccountsRequest(BaseModel):
    username: str
    source: Platform
    targets: list[Platform] | str = Field(validation_alias=AliasChoices("targets", "target"))

    @field_validator("source", mode="before")
    @classmethod
    def validate_source(cls, value: Any) -> Platform:
        return _normalize_platform(value)

    @field_validator("targets", mode="before")
    @classmethod
    def validate_targets(cls, value: Any) -> list[Platform] | Platform:
        if isinstance(value, str):
            return _normalize_platform(value)
        if isinstance(value, list):
            return [_normalize_platform(target) for target in value]
        raise ValueError("targets must be a platform string or a list of platform strings")

    @model_validator(mode="after")
    def validate_payload(self) -> "LinkAccountsRequest":
        try:
            self.username = validate_platform_input(self.username, self.source)
        except ValidationError as exc:
            raise ValueError(exc.message) from exc
        self.targets = _normalize_targets(self.targets, self.source)
        return self


class FollowersCountRequest(BaseModel):
    github_username: str = Field(validation_alias=AliasChoices("github_username", "username"))

    @field_validator("github_username")
    @classmethod
    def validate_username(cls, value: str) -> str:
        try:
            return validate_github_username(value)
        except ValidationError as exc:
            raise ValueError(exc.message) from exc


class RepoStargazersRequest(BaseModel):
    owner: str
    repo: str
    max_pages: int = 0

    @field_validator("owner")
    @classmethod
    def validate_owner(cls, value: str) -> str:
        try:
            return validate_github_username(value)
        except ValidationError as exc:
            raise ValueError(exc.message) from exc

    @field_validator("repo")
    @classmethod
    def validate_repo(cls, value: str) -> str:
        try:
            return _clean_repo_name(value)
        except ValidationError as exc:
            raise ValueError(exc.message) from exc

    @field_validator("max_pages")
    @classmethod
    def validate_max_pages(cls, value: int) -> int:
        try:
            return _clean_max_pages(value)
        except ValidationError as exc:
            raise ValueError(exc.message) from exc


async def _run_with_timeout(coro, metric_name: str) -> Any:
    metrics.inc(f"{metric_name}.calls")
    with metrics.timer(metric_name):
        return await asyncio.wait_for(coro, timeout=_settings.tool_timeout)


async def _json_tool_response(coro, *, metric_name: str, result_mapper=lambda result: result) -> JSONResponse:
    try:
        result = await _run_with_timeout(coro, metric_name)
        return _json_ok(result_mapper(result))
    except asyncio.TimeoutError:
        metrics.inc(f"{metric_name}.timeout")
        return JSONResponse(
            {
                "ok": False,
                "error": "查询超时。请稍后重试，或缩小查询范围。",
                "timeout": _settings.tool_timeout,
            },
            status_code=504,
        )
    except Exception as exc:
        metrics.inc(f"{metric_name}.error")
        logger.exception("api request failed", extra={"metric": metric_name, "error": str(exc)})
        return JSONResponse(
            {"ok": False, "error": "服务内部错误，请稍后重试或联系技术同事查看日志。"},
            status_code=500,
        )


def _sse(event: str, data: dict[str, Any]) -> str:
    payload = json.dumps(data, ensure_ascii=False)
    return f"event: {event}\ndata: {payload}\n\n"


def _stream_response(generator) -> StreamingResponse:
    return StreamingResponse(
        generator,
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )


async def _stream_tool_result(
    coro,
    *,
    metric_name: str,
    start_message: str,
    progress_message: str,
    result_mapper=lambda result: result,
):
    task = None
    token = None
    progress_queue: asyncio.Queue[dict[str, Any]] = asyncio.Queue(maxsize=200)
    try:
        yield _sse("status", {"message": start_message})
        token = progress_queue_var.set(progress_queue)
        task = asyncio.create_task(_run_with_timeout(coro, metric_name))
        start = time.monotonic()

        while not task.done():
            try:
                progress = await asyncio.wait_for(
                    progress_queue.get(),
                    timeout=_STREAM_HEARTBEAT_SECONDS,
                )
                progress["elapsed"] = int(time.monotonic() - start)
                yield _sse("progress", progress)
            except asyncio.TimeoutError:
                if not task.done():
                    yield _sse(
                        "heartbeat",
                        {
                            "message": progress_message,
                            "elapsed": int(time.monotonic() - start),
                        },
                    )

        result = await task
        while not progress_queue.empty():
            progress = progress_queue.get_nowait()
            progress["elapsed"] = int(time.monotonic() - start)
            yield _sse("progress", progress)
        yield _sse("result", {"data": result_mapper(result)})
        yield _sse("done", {"ok": True})
    except asyncio.TimeoutError:
        metrics.inc(f"{metric_name}.timeout")
        yield _sse(
            "error",
            {
                "error": "查询超时。请稍后重试；如果是大型仓库查询，可以调小最大页数。",
                "timeout": _settings.tool_timeout,
            },
        )
    except asyncio.CancelledError:
        if task and not task.done():
            task.cancel()
        raise
    except Exception as exc:
        metrics.inc(f"{metric_name}.error")
        logger.exception("demo stream failed", extra={"metric": metric_name, "error": str(exc)})
        yield _sse("error", {"error": "服务内部错误，请稍后重试或联系技术同事查看日志。"})
    finally:
        if token is not None:
            progress_queue_var.reset(token)
        if task and not task.done():
            task.cancel()


@mcp.tool
async def link_accounts(
    username: str,
    source: Platform,
    targets: list[Platform],
) -> dict:
    """Cross-platform account linking.

    Given a person's account on one platform (GitHub / LinkedIn / X),
    find their accounts on the other platforms.

    Args:
        username: GitHub or X username. When source is "linkedin", must be a full profile URL (e.g. "https://www.linkedin.com/in/john-doe").
        source: Source platform — "github", "linkedin", or "x" (all lowercase).
        targets: Target platforms to search, e.g. ["linkedin", "x"].

    Returns a dict with platform URLs and reasoning. The "status" field per target is one of:
    - "found": successfully matched
    - "not_found": search completed but no match — suggest trying another platform or checking the username
    - "user_not_exist": source account does not exist — ask user to check spelling
    - "api_error": external API failure — retry later

    Note: involves multiple external API calls + LLM analysis, typically takes 10-60 seconds. Cached results return instantly.

    Examples:
        link_accounts("torvalds", "github", ["linkedin", "x"])
        link_accounts("elonmusk", "x", ["github"])
        link_accounts("https://www.linkedin.com/in/linus-torvalds", "linkedin", ["github"])
    """
    metrics.inc("tool.link_accounts.calls")
    try:
        username = validate_platform_input(username, source)
    except ValidationError as e:
        return {"status": "validation_error", "error": e.message}
    with metrics.timer("tool.link_accounts"):
        result = await asyncio.wait_for(
            _link_accounts(username, source=source, targets=targets),
            timeout=_settings.tool_timeout,
        )
    return result.to_public_dict()


@mcp.tool
async def get_followers_count(github_username: str) -> dict:
    """Get the number of followers for a GitHub user.

    Args:
        github_username: GitHub username to look up.

    Returns a dict with "status" ("found" / "user_not_exist" / "api_error"),
    "followers" count, and "github_info" object.
    """
    metrics.inc("tool.get_followers_count.calls")
    try:
        github_username = validate_github_username(github_username)
    except ValidationError as e:
        return {"status": "validation_error", "error": e.message}
    with metrics.timer("tool.get_followers_count"):
        return await asyncio.wait_for(
            _get_followers_count(github_username),
            timeout=_settings.tool_timeout,
        )


@mcp.tool
async def get_repo_stargazers(
    owner: str,
    repo: str,
    max_pages: int = 0,
) -> dict:
    """Get all stargazers (users who starred) a GitHub repository.

    Args:
        owner: Repository owner (GitHub username or org).
        repo: Repository name.
        max_pages: Max pages to fetch (0 = use server default limit, each page = 100 users). Set a limit for large repos.

    Returns a dict with "status" ("found" / "repo_not_exist" / "api_error"),
    "total_stargazers" count, and "stargazers" list.
    """
    metrics.inc("tool.get_repo_stargazers.calls")
    try:
        owner = validate_github_username(owner)
    except ValidationError as e:
        return {"status": "validation_error", "error": e.message}
    with metrics.timer("tool.get_repo_stargazers"):
        return await asyncio.wait_for(
            _get_repo_stargazers(owner, repo, max_pages=max_pages),
            timeout=_settings.tool_timeout,
        )


@mcp.custom_route("/", methods=["GET"])
async def demo_redirect(_request: Request):
    """Redirect browser users to the internal web demo."""
    return RedirectResponse(url="/demo")


@mcp.custom_route("/demo", methods=["GET"])
@mcp.custom_route("/demo/", methods=["GET"])
async def demo_page(_request: Request):
    """Serve the browser-based internal demo."""
    return FileResponse(_DEMO_FILE)


@mcp.custom_route("/api/demo/config", methods=["GET"])
async def demo_config(_request: Request):
    """Expose non-sensitive demo settings for the browser UI."""
    return JSONResponse(
        {
            "ok": True,
            "auth_required": bool(_settings.server_api_key),
            "tool_timeout": _settings.tool_timeout,
            "max_stargazer_pages": _settings.max_stargazer_pages,
        }
    )


@mcp.custom_route("/api/demo/link-accounts", methods=["POST"])
async def demo_link_accounts(request: Request):
    """JSON API used by the demo page for cross-platform account linking."""
    payload, error = await _read_json(request)
    if error:
        return error

    source = _clean_platform(payload.get("source"))
    if source not in _VALID_PLATFORMS:
        return _json_error("请选择有效的来源平台。", field="source")

    targets, target_error = _clean_targets(payload.get("targets"), source)
    if target_error:
        return target_error

    try:
        username = validate_platform_input(str(payload.get("username", "")), source)
        return _stream_response(
            _stream_tool_result(
                _link_accounts(username, source=source, targets=targets or []),
                metric_name="demo.link_accounts",
                start_message="已开始跨平台账号查找。",
                progress_message="仍在查询和比对公开信息。",
                result_mapper=lambda result: result.to_public_dict(),
            )
        )
    except ValidationError as exc:
        return _json_error(exc.message, field=exc.field)


@mcp.custom_route("/api/demo/followers-count", methods=["POST"])
async def demo_followers_count(request: Request):
    """JSON API used by the demo page for GitHub followers lookup."""
    payload, error = await _read_json(request)
    if error:
        return error

    try:
        github_username = validate_github_username(str(payload.get("github_username", "")))
        return _stream_response(
            _stream_tool_result(
                _get_followers_count(github_username),
                metric_name="demo.get_followers_count",
                start_message="已开始查询 GitHub followers。",
                progress_message="仍在等待 GitHub 数据返回。",
            )
        )
    except ValidationError as exc:
        return _json_error(exc.message, field=exc.field)


@mcp.custom_route("/api/demo/repo-stargazers", methods=["POST"])
async def demo_repo_stargazers(request: Request):
    """JSON API used by the demo page for GitHub repository stargazers lookup."""
    payload, error = await _read_json(request)
    if error:
        return error

    try:
        owner = validate_github_username(str(payload.get("owner", "")))
        repo = _clean_repo_name(payload.get("repo", ""))
        max_pages = int(payload.get("max_pages") or 0)
        if max_pages < 0:
            return _json_error("最大页数不能小于 0。", field="max_pages")

        return _stream_response(
            _stream_tool_result(
                _get_repo_stargazers(owner, repo, max_pages=max_pages),
                metric_name="demo.get_repo_stargazers",
                start_message="已开始获取仓库 stargazers。",
                progress_message="仍在分页获取 star 用户列表。",
            )
        )
    except ValueError:
        return _json_error("最大页数必须是数字。", field="max_pages")
    except ValidationError as exc:
        return _json_error(exc.message, field=exc.field)


@mcp.custom_route("/health", methods=["GET"])
async def health_check(_request: Request):
    """Liveness + basic readiness check."""
    checks: dict[str, Any] = {"settings": True}
    try:
        get_settings()
    except Exception as exc:
        checks["settings"] = False
        checks["settings_error"] = str(exc)

    ok = all(v is True for v in checks.values() if isinstance(v, bool))
    status = 200 if ok else 503
    return JSONResponse(
        {"status": "healthy" if ok else "degraded", "service": "cross-linker-skill", "checks": checks},
        status_code=status,
    )


@mcp.custom_route("/metrics", methods=["GET"])
async def metrics_endpoint(_request: Request):
    """Return in-process metrics snapshot."""
    return JSONResponse(metrics.snapshot())


_mcp_app = mcp.http_app()

_cors_origins = [o.strip() for o in _settings.cors_origins.split(",") if o.strip()]
if "*" in _cors_origins:
    logger.warning("CORS is set to wildcard '*'. Restrict CORS_ORIGINS in production.")


class _RequestMiddleware(BaseHTTPMiddleware):
    async def dispatch(self, request: Request, call_next):
        # Assign request_id: prefer client-supplied header, else generate one
        rid = request.headers.get("x-request-id") or uuid4().hex[:12]
        request_id_var.set(rid)

        if request.url.path not in _AUTH_EXEMPT_PATHS:
            if not _check_auth(request):
                metrics.inc("auth.rejected")
                logger.warning("unauthorized request", extra={"path": str(request.url.path)})
                return JSONResponse({"ok": False, "error": "unauthorized"}, status_code=401)

        response = await call_next(request)
        response.headers["x-request-id"] = rid
        return response


_original_lifespan = _mcp_app.router.lifespan_context


@asynccontextmanager
async def _fastapi_lifespan(app: FastAPI):
    logger.info("running startup cache compact")
    await compact()

    async with _original_lifespan(_mcp_app):
        yield

    await close_client()


app = FastAPI(
    title="Entity Linker API",
    description="HTTP JSON API for cross-platform account linking. The original MCP interface remains available at /mcp.",
    version="1.0.0",
    docs_url="/api/docs",
    redoc_url="/api/redoc",
    openapi_url="/api/openapi.json",
    lifespan=_fastapi_lifespan,
)

if _cors_origins:
    app.add_middleware(
        CORSMiddleware,
        allow_origins=_cors_origins,
        allow_methods=["*"],
        allow_headers=["*"],
    )


app.add_middleware(_RequestMiddleware)


@app.exception_handler(RequestValidationError)
async def api_validation_exception_handler(_request: Request, exc: RequestValidationError):
    error = exc.errors()[0] if exc.errors() else {}
    loc = error.get("loc", [])
    field = str(loc[-1]) if loc else None
    message = str(error.get("msg") or "Invalid request body.")
    return _json_error(message, field=field)


@app.get("/api/v1", tags=["meta"])
@app.get("/api/v1/", tags=["meta"], include_in_schema=False)
async def api_v1_index():
    """Return the public HTTP API index."""
    return {
        "ok": True,
        "service": "cross-linker-skill",
        "version": "v1",
        "auth_required": bool(_settings.server_api_key),
        "tool_timeout": _settings.tool_timeout,
        "endpoints": [
            {
                "method": "POST",
                "path": "/api/v1/link-accounts",
                "description": "Find accounts on target platforms from a GitHub, LinkedIn, or X account.",
            },
            {
                "method": "POST",
                "path": "/api/v1/github/followers-count",
                "description": "Get a GitHub user's follower count.",
            },
            {
                "method": "POST",
                "path": "/api/v1/github/repo-stargazers",
                "description": "Get users who starred a GitHub repository.",
            },
        ],
    }


@app.post("/api/v1/link-accounts", tags=["entity-linking"])
async def api_link_accounts(payload: LinkAccountsRequest):
    """Find accounts on target platforms from a GitHub, LinkedIn, or X account."""
    return await _json_tool_response(
        _link_accounts(payload.username, source=payload.source, targets=payload.targets),
        metric_name="api.link_accounts",
        result_mapper=lambda result: result.to_public_dict(),
    )


@app.post("/api/v1/github/followers-count", tags=["github"])
async def api_followers_count(payload: FollowersCountRequest):
    """Get a GitHub user's follower count."""
    return await _json_tool_response(
        _get_followers_count(payload.github_username),
        metric_name="api.get_followers_count",
    )


@app.post("/api/v1/github/repo-stargazers", tags=["github"])
async def api_repo_stargazers(payload: RepoStargazersRequest):
    """Get users who starred a GitHub repository."""
    return await _json_tool_response(
        _get_repo_stargazers(payload.owner, payload.repo, max_pages=payload.max_pages),
        metric_name="api.get_repo_stargazers",
    )


app.mount("/", _mcp_app)

if __name__ == "__main__":
    import uvicorn

    uvicorn.run("server:app", host="0.0.0.0", port=1300)
