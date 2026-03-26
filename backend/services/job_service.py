"""Job orchestration: Celery submission, phased execution, Redis progress, status, logs."""

from __future__ import annotations

import asyncio
import json
import logging
import os
import signal
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import redis
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine

from aster.analysis_types import estimate_runtime_heuristic
from aster.mesh_converter import convert_to_med, detect_format as mesh_detect_format
from aster.process_manager import CodeAsterProcessManager
from config.settings import settings
from gpu.gpu_solver import GPUSolver
from models.database import Analysis, Job, JobStatus, Mesh, Project, Result
from models.schemas import JobSubmit

logger = logging.getLogger(__name__)

_LOG_TAIL_BYTES = 256_000
_REDIS_CHANNEL_PREFIX = "job:events:"
_JOB_PID_KEY = "job:{job_id}:pid"
_JOB_PHASE_KEY = "job:{job_id}:phase"


def _sync_redis() -> redis.Redis:
    return redis.Redis.from_url(settings.redis_url, decode_responses=True)


def _publish_job_event(
    job_id: uuid.UUID,
    *,
    phase: int,
    progress: float,
    message: str,
    detail: dict[str, Any] | None = None,
) -> None:
    """Publish a progress envelope to Redis pub/sub (sync; safe inside Celery worker)."""
    payload = {
        "job_id": str(job_id),
        "phase": phase,
        "progress": progress,
        "message": message,
        "ts": datetime.now(timezone.utc).isoformat(),
        "detail": detail or {},
    }
    try:
        r = _sync_redis()
        r.publish(_REDIS_CHANNEL_PREFIX + str(job_id), json.dumps(payload))
        r.set(f"job:{job_id}:progress", str(progress))
        r.set(_JOB_PHASE_KEY.format(job_id=job_id), str(phase))
        r.expire(f"job:{job_id}:progress", 86400 * 7)
        r.expire(_JOB_PHASE_KEY.format(job_id=job_id), 86400 * 7)
    except redis.RedisError as exc:
        logger.warning("Redis publish failed for job %s: %s", job_id, exc)


def _store_pid(job_id: uuid.UUID, pid: int) -> None:
    try:
        r = _sync_redis()
        r.set(_JOB_PID_KEY.format(job_id=job_id), str(pid), ex=86400 * 7)
    except redis.RedisError:
        pass


def _read_pid(job_id: uuid.UUID) -> int | None:
    try:
        r = _sync_redis()
        raw = r.get(_JOB_PID_KEY.format(job_id=job_id))
        if raw is None:
            return None
        return int(raw)
    except (redis.RedisError, ValueError):
        return None


def _clear_pid(job_id: uuid.UUID) -> None:
    try:
        _sync_redis().delete(_JOB_PID_KEY.format(job_id=job_id))
    except redis.RedisError:
        pass


async def get_job(session: AsyncSession, job_id: uuid.UUID) -> Job | None:
    return await session.get(Job, job_id)


async def submit_job(session: AsyncSession, body: JobSubmit) -> Job:
    """Create job row, materialize ``.comm`` path, enqueue Celery ``run_analysis_task``."""
    analysis = await session.get(Analysis, body.analysis_id)
    if analysis is None:
        raise ValueError("Analysis not found")
    job = Job(analysis_id=body.analysis_id, status=JobStatus.QUEUED.value, progress=0.0)
    session.add(job)
    await session.flush()
    log_dir = settings.log_dir / str(job.id)
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / "codeaster.log"
    job.log_path = str(log_path)
    await session.commit()
    await session.refresh(job)

    from services.celery_tasks import run_analysis_task

    async_result = run_analysis_task.delay(str(job.id))
    job.celery_task_id = async_result.id
    await session.commit()
    await session.refresh(job)
    logger.info("Submitted job %s celery=%s", job.id, async_result.id)
    return job


async def cancel_job(session: AsyncSession, job_id: uuid.UUID) -> Job | None:
    from config.celery_app import celery_app

    job = await get_job(session, job_id)
    if job is None:
        return None
    if job.celery_task_id:
        celery_app.control.revoke(job.celery_task_id, terminate=True)
    pid = _read_pid(job_id)
    if pid is not None and pid > 0:
        try:
            os.kill(pid, signal.SIGTERM)
        except OSError as exc:
            logger.warning("SIGTERM pid=%s failed: %s", pid, exc)
    _clear_pid(job_id)
    job.status = JobStatus.CANCELLED.value
    job.completed_at = datetime.now(timezone.utc)
    await session.commit()
    await session.refresh(job)
    return job


async def read_job_logs(job: Job, *, max_bytes: int = _LOG_TAIL_BYTES) -> tuple[str, bool]:
    if not job.log_path:
        return "", False
    path = Path(job.log_path)
    if not path.exists():
        return "", False
    data = path.read_bytes()
    truncated = len(data) > max_bytes
    chunk = data[-max_bytes:] if truncated else data
    return chunk.decode("utf-8", errors="replace"), truncated


async def get_job_logs(job: Job, *, offset: int = 0, max_lines: int = 500) -> tuple[list[str], int, bool]:
    """Return log lines starting at *offset* line index, total lines, and whether more exist."""
    if not job.log_path:
        return [], 0, False
    path = Path(job.log_path)
    if not path.exists():
        return [], 0, False
    text = path.read_text(encoding="utf-8", errors="replace")
    lines = text.splitlines()
    total = len(lines)
    chunk = lines[offset : offset + max_lines]
    more = offset + len(chunk) < total
    return chunk, total, more


async def get_job_status(session: AsyncSession, job_id: uuid.UUID) -> dict[str, Any] | None:
    """Return status dict including DB row and best-effort Redis phase/progress."""
    job = await get_job(session, job_id)
    if job is None:
        return None
    phase: int | None = None
    try:
        raw = _sync_redis().get(_JOB_PHASE_KEY.format(job_id=job_id))
        if raw is not None:
            phase = int(raw)
    except (redis.RedisError, ValueError):
        phase = None
    return {
        "id": str(job.id),
        "analysis_id": str(job.analysis_id),
        "status": job.status,
        "progress": float(job.progress),
        "phase": phase,
        "started_at": job.started_at.isoformat() if job.started_at else None,
        "completed_at": job.completed_at.isoformat() if job.completed_at else None,
        "error_message": job.error_message,
        "celery_task_id": job.celery_task_id,
    }


async def list_jobs(
    session: AsyncSession,
    *,
    project_id: uuid.UUID | None,
    status: str | None,
    page: int,
    page_size: int,
) -> tuple[list[Job], int]:
    stmt = select(Job).join(Analysis, Job.analysis_id == Analysis.id)
    if project_id is not None:
        stmt = stmt.where(Analysis.project_id == project_id)
    if status:
        stmt = stmt.where(Job.status == status)
    count_stmt = select(func.count()).select_from(stmt.subquery())
    total = (await session.execute(count_stmt)).scalar_one()
    stmt = stmt.order_by(Job.created_at.desc()).offset((page - 1) * page_size).limit(page_size)
    rows = (await session.execute(stmt)).scalars().all()
    return list(rows), int(total)


def estimate_runtime(analysis_config: dict[str, Any], *, node_count: int = 10_000) -> float:
    """Rough wall-clock estimate (seconds) from mesh size and analysis class."""
    return estimate_runtime_heuristic(analysis_config, node_count=node_count)


async def cleanup_old_jobs(session: AsyncSession, *, days: int = 30) -> int:
    """Delete job rows older than *days* and remove their log directories."""
    cutoff = datetime.now(timezone.utc) - timedelta(days=days)
    q = await session.execute(select(Job).where(Job.created_at < cutoff))
    rows = list(q.scalars().all())
    removed = 0
    for job in rows:
        if job.log_path:
            p = Path(job.log_path)
            if p.exists():
                try:
                    if p.is_file():
                        p.unlink()
                    else:
                        for child in p.rglob("*"):
                            if child.is_file():
                                child.unlink()
                except OSError as exc:
                    logger.warning("Cleanup log %s: %s", p, exc)
        await session.delete(job)
        removed += 1
    await session.commit()
    return removed


def _resolve_mesh_med_path(mesh: Mesh, work_dir: Path) -> Path:
    """Ensure ``mesh.med`` exists in *work_dir*; convert if needed."""
    src = Path(mesh.file_path)
    if not src.exists():
        raise FileNotFoundError(f"Mesh file missing: {src}")
    dest = work_dir / "mesh.med"
    fmt = mesh_detect_format(src)
    if fmt == "med" or src.suffix.lower() == ".med":
        if src.resolve() != dest.resolve():
            dest.write_bytes(src.read_bytes())
        return dest
    convert_to_med(src, dest)
    return dest


def _detect_use_gpu(analysis_config: dict[str, Any], analysis_type: str) -> bool:
    sol = analysis_config.get("solver") or {}
    if isinstance(sol, dict) and sol.get("use_gpu") is True:
        return True
    if analysis_config.get("use_gpu") is True:
        return True
    # GPU path currently tuned for linear / thermal-like dense solves
    at = analysis_type.upper()
    return at in ("MECA_STATIQUE", "THER_LINEAIRE", "LINEAR_STATIC", "THERMAL_STEADY")


async def execute_job_async(job_id: uuid.UUID) -> dict[str, Any]:
    """Worker entry: phased pipeline — comm, mesh, solver selection, run, extract, finalize."""
    from aster.comm_generator import build_comm_file

    engine = create_async_engine(settings.database_url, pool_pre_ping=True)
    factory = async_sessionmaker(engine, expire_on_commit=False, autoflush=False)
    gpu_solver = GPUSolver()

    try:
        async with factory() as session:
            job = await session.get(Job, job_id)
            if job is None:
                return {"ok": False, "error": "job missing"}
            analysis = await session.get(Analysis, job.analysis_id)
            if analysis is None:
                job.status = JobStatus.FAILED.value
                job.error_message = "analysis missing"
                await session.commit()
                return {"ok": False, "error": "analysis missing"}
            project = await session.get(Project, analysis.project_id)
            if project is None:
                job.status = JobStatus.FAILED.value
                job.error_message = "project missing"
                await session.commit()
                return {"ok": False, "error": "project missing"}

            cfg = analysis.config if isinstance(analysis.config, dict) else {}
            mesh_id_raw = cfg.get("mesh_id")
            if not mesh_id_raw:
                job.status = JobStatus.FAILED.value
                job.error_message = "config.mesh_id missing"
                await session.commit()
                return {"ok": False, "error": "mesh_id missing"}
            try:
                mesh_uuid = uuid.UUID(str(mesh_id_raw))
            except (TypeError, ValueError):
                job.status = JobStatus.FAILED.value
                job.error_message = "invalid mesh_id"
                await session.commit()
                return {"ok": False, "error": "invalid mesh_id"}

            mesh = await session.get(Mesh, mesh_uuid)
            if mesh is None:
                job.status = JobStatus.FAILED.value
                job.error_message = "mesh not found"
                await session.commit()
                return {"ok": False, "error": "mesh not found"}

            job.status = JobStatus.RUNNING.value
            job.started_at = datetime.now(timezone.utc)
            job.progress = 0.05
            await session.commit()
            _publish_job_event(
                job_id, phase=1, progress=0.05, message="Phase 1: generating .comm"
            )

            work_dir = settings.project_dir / str(project.id) / "analyses" / str(analysis.id)
            work_dir.mkdir(parents=True, exist_ok=True)
            comm_path = work_dir / "case.comm"
            build_comm_file(analysis.type, cfg, comm_path)
            job.progress = 0.15
            await session.commit()
            _publish_job_event(
                job_id, phase=2, progress=0.15, message="Phase 2: preparing MED mesh"
            )

            try:
                med_path = _resolve_mesh_med_path(mesh, work_dir)
            except OSError as exc:
                job.status = JobStatus.FAILED.value
                job.error_message = f"mesh conversion: {exc}"
                job.completed_at = datetime.now(timezone.utc)
                await session.commit()
                return {"ok": False, "error": str(exc)}

            job.progress = 0.25
            await session.commit()
            _publish_job_event(job_id, phase=3, progress=0.25, message="Phase 3: solver selection")

            use_gpu = _detect_use_gpu(cfg, analysis.type) and settings.gpu_enabled
            _publish_job_event(
                job_id,
                phase=3,
                progress=0.3,
                message="Phase 3: solver",
                detail={"mode": "gpu" if use_gpu else "code_aster"},
            )

            log_path = Path(job.log_path) if job.log_path else work_dir / "run.log"
            log_path.parent.mkdir(parents=True, exist_ok=True)

            rc = 1
            if use_gpu:
                job.progress = 0.45
                await session.commit()
                _publish_job_event(job_id, phase=4, progress=0.45, message="Phase 4: GPU engine")
                try:
                    gres = await gpu_solver.solve(
                        work_dir=work_dir, mesh_path=med_path, config=cfg
                    )
                    rc = 0 if gres.get("ok", True) else 1
                    log_path.write_text(json.dumps(gres, indent=2, default=str), encoding="utf-8")
                except Exception as exc:
                    logger.exception("GPU solve failed")
                    log_path.write_text(f"GPU error: {exc}\n", encoding="utf-8")
                    rc = 1
            else:
                job.progress = 0.45
                await session.commit()
                _publish_job_event(
                    job_id, phase=4, progress=0.45, message="Phase 4: Code_Aster (as_run)"
                )
                mgr = CodeAsterProcessManager(
                    aster_root=settings.aster_root,
                    work_dir=work_dir,
                    log_file=log_path,
                )
                pid_holder: list[int] = []
                rc = await mgr.run_comm(comm_path, out_pid=pid_holder)
                if pid_holder:
                    _store_pid(job_id, pid_holder[0])

            job.progress = 0.75
            await session.commit()
            _clear_pid(job_id)
            _publish_job_event(job_id, phase=5, progress=0.75, message="Phase 5: extracting results")

            med_out = work_dir / "result.med"
            fields_catalog: dict[str, Any] = {"nodes": "mesh", "fields": ["DEPL", "SIGM_NOEU"]}
            if med_out.exists():
                try:
                    from aster.med_reader import summarize_med

                    fields_catalog = summarize_med(med_out)
                except Exception as exc:
                    logger.debug("summarize_med: %s", exc)

            result = Result(
                job_id=job.id,
                name="primary",
                file_path=str(med_out) if med_out.exists() else None,
                fields=fields_catalog if isinstance(fields_catalog, dict) else {"raw": fields_catalog},
                result_metadata={"return_code": rc, "mesh_med": str(med_path)},
            )
            session.add(result)

            _publish_job_event(job_id, phase=6, progress=0.95, message="Phase 6: finalizing")

            if rc == 0:
                job.status = JobStatus.COMPLETED.value
                job.error_message = None
            else:
                job.status = JobStatus.FAILED.value
                job.error_message = f"Solver exited with {rc}"
            job.progress = 1.0
            job.completed_at = datetime.now(timezone.utc)
            await session.commit()
            _publish_job_event(job_id, phase=6, progress=1.0, message="completed")
            return {"ok": rc == 0, "return_code": rc}
    finally:
        await engine.dispose()


def execute_job_sync(job_id: str) -> dict[str, Any]:
    """Celery worker sync wrapper around :func:`execute_job_async`."""
    return asyncio.run(execute_job_async(uuid.UUID(job_id)))


def estimate_runtime(analysis_config: dict[str, Any], *, node_count: int = 10_000) -> float:
    return estimate_runtime_heuristic(analysis_config, node_count=node_count)


__all__ = [
    "cleanup_old_jobs",
    "cancel_job",
    "estimate_runtime",
    "execute_job_async",
    "execute_job_sync",
    "get_job",
    "get_job_logs",
    "get_job_status",
    "list_jobs",
    "read_job_logs",
    "submit_job",
]
