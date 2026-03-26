"""Job submission, status, cancellation, logs, listing."""

from __future__ import annotations

import uuid

from fastapi import APIRouter, HTTPException, Query, Response

from config.database import DbSession
from models.schemas import JobStatusResponse, JobSubmit, LogResponse, PaginatedResponse
from services import job_service

router = APIRouter(prefix="/api/jobs", tags=["jobs"])


@router.post("", response_model=JobStatusResponse, status_code=202)
async def submit_job(session: DbSession, body: JobSubmit) -> JobStatusResponse:
    try:
        job = await job_service.submit_job(session, body)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return JobStatusResponse.model_validate(job)


@router.get("/{job_id}", response_model=JobStatusResponse)
async def job_status(session: DbSession, job_id: uuid.UUID) -> JobStatusResponse:
    job = await job_service.get_job(session, job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Job not found")
    return JobStatusResponse.model_validate(job)


@router.post("/{job_id}/cancel", response_model=JobStatusResponse)
async def cancel_job(session: DbSession, job_id: uuid.UUID) -> JobStatusResponse:
    job = await job_service.cancel_job(session, job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Job not found")
    return JobStatusResponse.model_validate(job)


@router.get("/{job_id}/logs", response_model=LogResponse)
async def job_logs(job_id: uuid.UUID, session: DbSession) -> LogResponse:
    job = await job_service.get_job(session, job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Job not found")
    content, truncated = await job_service.read_job_logs(job)
    return LogResponse(job_id=job_id, content=content, truncated=truncated)


@router.get("", response_model=PaginatedResponse[JobStatusResponse])
async def list_jobs(
    session: DbSession,
    project_id: uuid.UUID | None = Query(None),
    status: str | None = Query(None),
    page: int = Query(1, ge=1),
    page_size: int = Query(20, ge=1, le=200),
) -> PaginatedResponse[JobStatusResponse]:
    rows, total = await job_service.list_jobs(
        session, project_id=project_id, status=status, page=page, page_size=page_size
    )
    items = [JobStatusResponse.model_validate(r) for r in rows]
    return PaginatedResponse(items=items, total=total, page=page, page_size=page_size)
