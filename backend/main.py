"""FastAPI application entry point for Web Code_Aster API."""

from __future__ import annotations

import logging
import platform
import sys
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from starlette.middleware.gzip import GZipMiddleware

from api.admin import router as admin_router
from api.analysis import router as analysis_router
from api.catalog import router as catalog_router
from api.files import router as files_router
from api.gpu import router as gpu_router
from api.jobs import router as jobs_router
from api.materials import router as materials_router
from api.meshes import router as meshes_router
from api.projects import router as projects_router
from api.results import router as results_router
from api.websocket import router as websocket_router
from api.demo import router as demo_router
from config.database import close_db, init_db
from config.middleware import ErrorHandlerMiddleware, RequestLoggingMiddleware, RequestTimingMiddleware
from config.redis_client import close_redis_pool, redis_ping
from config.settings import settings
from gpu.gpu_manager import GPUManager
from models.schemas import HealthCheck

logging.basicConfig(
    level=logging.INFO if not settings.debug else logging.DEBUG,
    format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
    stream=sys.stdout,
)
logger = logging.getLogger("main")


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Startup: DB, Redis, GPU probe, logging. Shutdown: cleanup."""
    settings.ensure_directories()
    logger.info(
        "Starting %s v%s python=%s platform=%s",
        settings.app_name,
        settings.app_version,
        sys.version.split()[0],
        platform.platform(),
    )
    try:
        await init_db()
    except Exception as exc:
        logger.exception("Database init failed: %s", exc)
        raise
    gpu = GPUManager()
    app.state.gpu_manager = gpu
    app.state.gpu_available = gpu.is_available()
    logger.info("GPU available=%s", app.state.gpu_available)
    redis_ok = await redis_ping()
    if not redis_ok:
        logger.warning("Redis not available — job queue and caching disabled. App will still serve requests.")
    yield
    try:
        await close_redis_pool()
    except Exception:
        pass
    await close_db()
    logger.info("Shutdown complete.")


app = FastAPI(
    title="Web Code_Aster API",
    version=settings.app_version,
    description="REST and WebSocket API for Code_Aster FEA workflows, meshes, materials, and results.",
    lifespan=lifespan,
    docs_url="/docs",
    redoc_url="/redoc",
    openapi_url="/openapi.json",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
app.add_middleware(RequestLoggingMiddleware)
app.add_middleware(RequestTimingMiddleware)
app.add_middleware(GZipMiddleware, minimum_size=512)
app.add_middleware(ErrorHandlerMiddleware)

app.include_router(catalog_router)
app.include_router(gpu_router)
app.include_router(admin_router)
app.include_router(projects_router)
app.include_router(meshes_router)
app.include_router(materials_router)
app.include_router(analysis_router)
app.include_router(jobs_router)
app.include_router(results_router)
app.include_router(files_router)
app.include_router(websocket_router)
app.include_router(demo_router)


@app.get("/health", response_model=HealthCheck)
async def health() -> HealthCheck:
    """Liveness: DB connectivity, Redis, GPU flag."""
    from sqlalchemy import text

    from config.database import get_engine
    from config.redis_client import redis_ping as ping_redis

    db_ok = True
    try:
        engine = get_engine()
        async with engine.connect() as conn:
            await conn.execute(text("SELECT 1"))
    except Exception as exc:
        logger.warning("Health DB check failed: %s", exc)
        db_ok = False
    redis_ok = await ping_redis()
    gpu = getattr(app.state, "gpu_available", False)
    status = "ok" if db_ok and redis_ok else "degraded"
    if not db_ok and not redis_ok:
        status = "error"
    return HealthCheck(
        status=status,
        database=db_ok,
        redis=redis_ok,
        gpu_available=gpu,
        version=settings.app_version,
        detail=None if status == "ok" else "One or more dependencies unhealthy",
    )


@app.get("/")
async def root() -> dict[str, str]:
    return {"service": settings.app_name, "docs": "/docs"}
