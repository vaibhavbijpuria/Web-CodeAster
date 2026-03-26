"""Administrative diagnostics, housekeeping, and configuration introspection."""

from __future__ import annotations

import logging
import os
import platform
import shutil
from datetime import datetime, timedelta, timezone
from typing import Any

import redis
from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel, Field
from sqlalchemy import func, select

from config.database import get_engine
from config.redis_client import redis_ping
from config.settings import settings
from models.database import Job, JobStatus
from models.schemas import HealthCheck

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/admin", tags=["admin"])


def _sync_redis() -> redis.Redis:
    return redis.Redis.from_url(settings.redis_url, decode_responses=True)


class CleanupRequest(BaseModel):
    max_age_hours: float = Field(168, ge=1.0, le=24 * 180, description="Purge jobs older than this age")
    dry_run: bool = Field(False, description="Report counts without deleting")


@router.get("/system")
async def admin_system(request: Request) -> dict[str, Any]:
    """Host-level CPU, memory, disk, and GPU summary."""
    try:
        import psutil  # type: ignore[import-not-found]

        vm = psutil.virtual_memory()
        du = shutil.disk_usage(str(settings.project_dir.resolve()))
        cpu_percent = psutil.cpu_percent(interval=0.1)
        proc = {
            "cpu_count_logical": psutil.cpu_count(logical=True),
            "cpu_count_physical": psutil.cpu_count(logical=False),
            "cpu_percent": cpu_percent,
            "memory_total_mb": vm.total / (1024**2),
            "memory_available_mb": vm.available / (1024**2),
            "disk_total_gb": du.total / (1024**3),
            "disk_free_gb": du.free / (1024**3),
        }
    except Exception as exc:  # noqa: BLE001
        logger.warning("psutil unavailable (%s); returning limited system info", exc)
        du = shutil.disk_usage(str(settings.project_dir.resolve()))
        proc = {
            "cpu_count_logical": os.cpu_count() or 0,
            "memory_total_mb": None,
            "memory_available_mb": None,
            "disk_total_gb": du.total / (1024**3),
            "disk_free_gb": du.free / (1024**3),
        }
    gpu_mgr = getattr(request.app.state, "gpu_manager", None)
    gpu = {"available": bool(getattr(request.app.state, "gpu_available", False))}
    if gpu_mgr is not None:
        try:
            gpu["memory"] = gpu_mgr.memory_status()  # type: ignore[union-attr]
        except Exception:
            gpu["memory"] = {}
    return {
        "platform": platform.platform(),
        "python": platform.python_version(),
        "hostname": platform.node(),
        "process": proc,
        "gpu": gpu,
        "paths": {
            "project_dir": str(settings.project_dir),
            "temp_dir": str(settings.temp_dir),
            "upload_dir": str(settings.upload_dir),
        },
    }


@router.get("/jobs/statistics")
async def job_statistics() -> dict[str, Any]:
    """Aggregate job counts by status with average runtime where available."""
    from sqlalchemy.ext.asyncio import AsyncSession

    engine = get_engine()
    async with AsyncSession(engine) as session:
        rows = (
            await session.execute(select(Job.status, func.count()).group_by(Job.status))
        ).all()
        avg_row = await session.execute(
            select(
                func.avg(
                    func.extract("epoch", Job.completed_at) - func.extract("epoch", Job.started_at)
                )
            ).where(Job.started_at.isnot(None), Job.completed_at.isnot(None))
        )
        avg_runtime = avg_row.scalar()
    counts = {str(status): int(cnt) for status, cnt in rows}
    return {
        "counts_by_status": counts,
        "average_runtime_seconds": float(avg_runtime) if avg_runtime is not None else None,
    }


@router.post("/cleanup")
async def admin_cleanup(body: CleanupRequest) -> dict[str, Any]:
    """Remove stale temp files and optionally prune old job log directories."""
    from pathlib import Path

    from sqlalchemy.ext.asyncio import AsyncSession

    cutoff = datetime.now(timezone.utc) - timedelta(hours=body.max_age_hours)
    engine = get_engine()
    tmp_cleaned = 0
    try:
        from utils import file_utils

        tmp_cleaned = file_utils.cleanup_temp_files(settings.temp_dir, max_age_hours=body.max_age_hours)
    except Exception as exc:  # noqa: BLE001
        logger.warning("temp cleanup failed: %s", exc)
    pruned_dirs = 0
    if body.dry_run:
        async with AsyncSession(engine) as session:
            q = await session.execute(
                select(func.count()).select_from(Job).where(Job.created_at < cutoff)
            )
            pruned_dirs = int(q.scalar() or 0)
    else:
        async with AsyncSession(engine) as session:
            q = await session.execute(
                select(Job).where(Job.created_at < cutoff, Job.status != JobStatus.RUNNING.value)
            )
            jobs = q.scalars().all()
            for j in jobs:
                if j.log_path:
                    p = Path(j.log_path)
                    if p.parent.is_dir():
                        shutil.rmtree(p.parent, ignore_errors=True)
                        pruned_dirs += 1
    return {
        "dry_run": body.dry_run,
        "cutoff_iso": cutoff.isoformat(),
        "removed_temp_files": tmp_cleaned,
        "pruned_job_log_directories": pruned_dirs,
    }


@router.get("/health/detailed")
async def detailed_health(request: Request) -> dict[str, Any]:
    """Deep health probe across database, Redis, GPU, and disk space."""
    from sqlalchemy import text

    db_ok = True
    db_detail = "ok"
    try:
        engine = get_engine()
        async with engine.connect() as conn:
            await conn.execute(text("SELECT 1"))
    except Exception as exc:  # noqa: BLE001
        db_ok = False
        db_detail = str(exc)
    redis_ok = await redis_ping()
    du = shutil.disk_usage(str(settings.temp_dir.resolve()))
    free_gb = du.free / (1024**3)
    disk_ok = free_gb > 0.5
    gpu_ok = bool(getattr(request.app.state, "gpu_available", False))
    status = "ok"
    if not db_ok or not redis_ok:
        status = "error"
    elif not disk_ok:
        status = "degraded"
    return {
        "status": status,
        "services": {
            "database": {"ok": db_ok, "detail": db_detail},
            "redis": {"ok": redis_ok},
            "disk": {"ok": disk_ok, "free_gb": free_gb, "path": str(settings.temp_dir)},
            "gpu": {"ok": gpu_ok},
        },
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }


@router.get("/config")
async def admin_config() -> dict[str, Any]:
    """Non-secret configuration snapshot."""
    return {
        "app_name": settings.app_name,
        "app_version": settings.app_version,
        "debug": settings.debug,
        "database_pool_size": settings.database_pool_size,
        "redis_url_host": settings.redis_url.split("@")[-1],
        "paths": {
            "aster_root": str(settings.aster_root),
            "upload_dir": str(settings.upload_dir),
            "project_dir": str(settings.project_dir),
            "temp_dir": str(settings.temp_dir),
            "log_dir": str(settings.log_dir),
        },
        "cors_origins": settings.cors_origins,
        "gpu": {
            "enabled": settings.gpu_enabled,
            "device_index": settings.gpu_device_index,
            "memory_fraction": settings.gpu_memory_fraction,
        },
        "celery": {
            "queue": settings.celery_task_default_queue,
            "worker_concurrency": settings.celery_worker_concurrency,
        },
    }


__all__ = ["router"]
