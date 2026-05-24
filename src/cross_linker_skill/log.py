"""Structured logging for cross_linker_skill.

Usage:
    from cross_linker_skill.log import logger

    logger.info("step completed", extra={"step": 2, "username": "torvalds"})

The ``request_id_var`` context variable is automatically injected into every
log record by a filter, so callers never need to pass it manually.
"""

import contextvars
import logging
import json
import re
import sys
from datetime import datetime, timezone

request_id_var: contextvars.ContextVar[str | None] = contextvars.ContextVar(
    "request_id", default=None
)
progress_queue_var: contextvars.ContextVar[object | None] = contextvars.ContextVar(
    "progress_queue", default=None
)
workflow_target_var: contextvars.ContextVar[str | None] = contextvars.ContextVar(
    "workflow_target", default=None
)

_SECRET_RE = re.compile(
    r"(token|key|bearer|authorization|password|secret)=[^\s&\"']+",
    re.IGNORECASE,
)


def _redact(text: str) -> str:
    """Mask tokens, keys, and secrets in log output."""
    return _SECRET_RE.sub(lambda m: m.group().split("=", 1)[0] + "=***", text)


class _RequestIdFilter(logging.Filter):
    """Inject request_id from contextvar into every log record."""

    def filter(self, record: logging.LogRecord) -> bool:
        if not getattr(record, "request_id", None):
            record.request_id = request_id_var.get()  # type: ignore[attr-defined]
        return True


class _ProgressQueueHandler(logging.Handler):
    """Forward per-request INFO+ log messages to an optional progress queue."""

    def emit(self, record: logging.LogRecord) -> None:
        queue = progress_queue_var.get()
        if queue is None or record.levelno < logging.INFO:
            return

        msg = _redact(record.getMessage()).strip()
        if not msg:
            return

        target = workflow_target_var.get()
        display_msg = f"[{target}] {msg}" if target else msg

        try:
            queue.put_nowait(
                {
                    "message": display_msg[:500],
                    "level": record.levelname.lower(),
                    "target": target,
                }
            )
        except Exception:
            pass


class _JSONFormatter(logging.Formatter):
    """Single-line JSON log formatter for production use."""

    def format(self, record: logging.LogRecord) -> str:
        payload = {
            "ts": datetime.now(timezone.utc).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "msg": record.getMessage(),
        }
        if record.exc_info and record.exc_info[0] is not None:
            payload["exc"] = self.formatException(record.exc_info)
        for key in ("step", "username", "platform", "tool", "source", "target", "request_id"):
            val = getattr(record, key, None)
            if val is not None:
                payload[key] = val
        workflow_target = workflow_target_var.get()
        if workflow_target is not None and "target" not in payload:
            payload["target"] = workflow_target
        return _redact(json.dumps(payload, ensure_ascii=False))


def _setup_logger() -> logging.Logger:
    log = logging.getLogger("cross_linker")
    if log.handlers:
        return log
    log.setLevel(logging.DEBUG)
    handler = logging.StreamHandler(sys.stderr)
    handler.setFormatter(_JSONFormatter())
    handler.addFilter(_RequestIdFilter())
    log.addHandler(handler)
    log.addHandler(_ProgressQueueHandler())
    log.propagate = False
    return log


logger = _setup_logger()
