"""FastAPI / Starlette middleware stack for production APIs."""

from __future__ import annotations

import logging
import time
import traceback
from collections import defaultdict
from collections.abc import Awaitable, Callable
from typing import Any

from starlette.middleware.base import BaseHTTPMiddleware
from starlette.middleware.gzip import GZipMiddleware
from starlette.requests import Request
from starlette.responses import JSONResponse, Response
from starlette.types import ASGIApp

from config.logging_config import bind_request_logging_middleware_logger, new_request_id, reset_request_id, set_request_id

logger = logging.getLogger(__name__)
_access = bind_request_logging_middleware_logger()


class RequestTimingMiddleware(BaseHTTPMiddleware):
    """Attach ``X-Process-Time`` header and log request duration."""

    async def dispatch(self, request: Request, call_next: Callable[[Request], Awaitable[Response]]) -> Response:
        t0 = time.perf_counter()
        response = await call_next(request)
        dt = (time.perf_counter() - t0) * 1000.0
        response.headers["X-Process-Time-ms"] = f"{dt:.3f}"
        return response


class RequestLoggingMiddleware(BaseHTTPMiddleware):
    """Structured access log with method, path, status, duration."""

    async def dispatch(self, request: Request, call_next: Callable[[Request], Awaitable[Response]]) -> Response:
        t0 = time.perf_counter()
        rid = request.headers.get("X-Request-ID") or new_request_id()
        token = set_request_id(rid)
        try:
            response = await call_next(request)
        except Exception:
            reset_request_id(token)
            raise
        reset_request_id(token)
        dt = (time.perf_counter() - t0) * 1000.0
        response.headers.setdefault("X-Request-ID", rid)
        _access.info(
            "%s %s -> %s in %.2fms",
            request.method,
            request.url.path,
            getattr(response, "status_code", "?"),
            dt,
        )
        return response


class ErrorHandlerMiddleware(BaseHTTPMiddleware):
    """Catch unhandled exceptions and emit JSON error responses."""

    async def dispatch(self, request: Request, call_next: Callable[[Request], Awaitable[Response]]) -> Response:
        try:
            return await call_next(request)
        except Exception as exc:  # noqa: BLE001
            logger.exception("Unhandled error: %s", exc)
            return JSONResponse(
                status_code=500,
                content={
                    "error": "internal_server_error",
                    "message": str(exc),
                    "path": request.url.path,
                    "trace": traceback.format_exc(),
                },
            )


class RateLimitMiddleware(BaseHTTPMiddleware):
    """Very simple sliding-window rate limiter keyed by client IP."""

    def __init__(self, app: ASGIApp, *, max_requests: int = 120, window_seconds: float = 60.0) -> None:
        super().__init__(app)
        self.max_requests = max_requests
        self.window = window_seconds
        self._hits: dict[str, list[float]] = defaultdict(list)

    def _client_ip(self, request: Request) -> str:
        if request.client:
            return request.client.host
        return "unknown"

    def _prune(self, ip: str, now: float) -> None:
        cutoff = now - self.window
        arr = self._hits[ip]
        while arr and arr[0] < cutoff:
            arr.pop(0)

    async def dispatch(self, request: Request, call_next: Callable[[Request], Awaitable[Response]]) -> Response:
        now = time.time()
        ip = self._client_ip(request)
        self._prune(ip, now)
        if len(self._hits[ip]) >= self.max_requests:
            return JSONResponse(
                status_code=429,
                content={"error": "rate_limited", "retry_after_seconds": int(self.window)},
            )
        self._hits[ip].append(now)
        return await call_next(request)


def build_compression_middleware(app: ASGIApp, *, minimum_size: int = 512) -> ASGIApp:
    """Return *app* wrapped with gzip compression for responses above *minimum_size* bytes."""
    return GZipMiddleware(app, minimum_size=minimum_size)


def register_default_middleware(app: Any, *, rate_limit: bool = False) -> None:
    """Attach middleware in safe order (last added runs first on request)."""
    # Starlette executes in reverse order of addition for incoming requests.
    # Error handler should be outermost.
    app.add_middleware(ErrorHandlerMiddleware)
    if rate_limit:
        app.add_middleware(RateLimitMiddleware)
    app.add_middleware(RequestTimingMiddleware)
    app.add_middleware(RequestLoggingMiddleware)
    app.add_middleware(GZipMiddleware, minimum_size=512)


__all__ = [
    "RequestTimingMiddleware",
    "RequestLoggingMiddleware",
    "ErrorHandlerMiddleware",
    "RateLimitMiddleware",
    "build_compression_middleware",
    "register_default_middleware",
]
