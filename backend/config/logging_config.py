"""Structured logging setup with JSON output, request IDs, and Code_Aster log tailing."""

from __future__ import annotations

import json
import logging
import sys
import uuid
from contextvars import ContextVar
from pathlib import Path
from typing import Any

from config.settings import settings

_request_id_ctx: ContextVar[str | None] = ContextVar("request_id", default=None)


def get_request_id() -> str | None:
    """Return the current async request correlation id, if any."""
    return _request_id_ctx.get()


def set_request_id(value: str | None) -> Any:
    """Bind *value* as the current request id; returns token for :func:`reset_request_id`."""
    return _request_id_ctx.set(value)


def reset_request_id(token: Any) -> None:
    """Restore previous request id."""
    _request_id_ctx.reset(token)


def new_request_id() -> str:
    """Generate a new UUID4 string for a request."""
    return str(uuid.uuid4())


class JsonFormatter(logging.Formatter):
    """Minimal JSON log formatter for production aggregation."""

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "ts": self.formatTime(record, self.datefmt),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
            "module": record.module,
            "lineno": record.lineno,
        }
        rid = get_request_id()
        if rid:
            payload["request_id"] = rid
        if record.exc_info:
            payload["exc_info"] = self.formatException(record.exc_info)
        return json.dumps(payload, default=str)


class CodeAsterLogHandler(logging.Handler):
    """Forward Code_Aster subprocess output into the application logger."""

    def __init__(self, target_logger: logging.Logger | None = None) -> None:
        super().__init__(level=logging.INFO)
        self._target = target_logger or logging.getLogger("codeaster.process")

    def emit(self, record: logging.LogRecord) -> None:
        try:
            msg = self.format(record)
            self._target.log(logging.INFO, "codeaster: %s", msg)
        except Exception:
            self.handleError(record)


def _module_levels() -> dict[str, str]:
    return {
        "uvicorn": "INFO",
        "uvicorn.error": "INFO",
        "uvicorn.access": "WARNING",
        "sqlalchemy.engine": "WARNING",
        "celery": "INFO",
        "httpx": "WARNING",
    }


def configure_logging(
    *,
    debug: bool | None = None,
    json_logs: bool | None = None,
    log_file: Path | None = None,
) -> None:
    """Configure root logging for API and worker processes.

    Parameters
    ----------
    debug:
        When ``True``, set root level to DEBUG. Defaults to :attr:`settings.debug`.
    json_logs:
        When ``True``, use :class:`JsonFormatter` on stdout. Defaults to ``not debug``.
    log_file:
        Optional rotating file target (plain text, not JSON, for operators).
    """
    dbg = settings.debug if debug is None else debug
    use_json = (not dbg) if json_logs is None else json_logs
    root = logging.getLogger()
    root.handlers.clear()
    root.setLevel(logging.DEBUG if dbg else logging.INFO)

    handler: logging.Handler = logging.StreamHandler(sys.stdout)
    if use_json:
        handler.setFormatter(JsonFormatter())
    else:
        handler.setFormatter(
            logging.Formatter(
                "%(asctime)s %(levelname)s [%(name)s] %(message)s",
                datefmt="%Y-%m-%dT%H:%M:%S",
            )
        )
    root.addHandler(handler)

    if log_file:
        log_file.parent.mkdir(parents=True, exist_ok=True)
        fh = logging.FileHandler(log_file, encoding="utf-8")
        fh.setFormatter(
            logging.Formatter(
                "%(asctime)s %(levelname)s [%(name)s] %(message)s",
                datefmt="%Y-%m-%dT%H:%M:%S",
            )
        )
        root.addHandler(fh)

    for name, level in _module_levels().items():
        logging.getLogger(name).setLevel(getattr(logging, level, logging.INFO))


def bind_request_logging_middleware_logger() -> logging.Logger:
    """Logger used by request middleware for access-style lines."""
    return logging.getLogger("http.request")


__all__ = [
    "configure_logging",
    "JsonFormatter",
    "CodeAsterLogHandler",
    "get_request_id",
    "set_request_id",
    "reset_request_id",
    "new_request_id",
    "bind_request_logging_middleware_logger",
]
