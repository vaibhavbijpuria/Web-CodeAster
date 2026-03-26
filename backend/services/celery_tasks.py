"""Celery task definitions (kept separate to avoid import cycles)."""

from __future__ import annotations

import logging

from config.celery_app import celery_app

logger = logging.getLogger(__name__)


@celery_app.task(bind=True, name="codeaster.run_analysis")
def run_analysis_task(self, job_id: str) -> dict:
    """Execute a Code_Aster (or GPU) analysis for the given job UUID string."""
    from services.job_service import execute_job_sync

    logger.info("Celery run_analysis_task %s for job %s", self.request.id, job_id)
    return execute_job_sync(job_id)


@celery_app.task(bind=True, name="codeaster.run_job")
def run_codeaster_job(self, job_id: str) -> dict:
    """Backward-compatible alias for older workers."""
    from services.job_service import execute_job_sync

    logger.info("Celery run_codeaster_job %s for job %s", self.request.id, job_id)
    return execute_job_sync(job_id)


__all__ = ["run_analysis_task", "run_codeaster_job"]
