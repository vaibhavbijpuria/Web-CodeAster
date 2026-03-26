"""WebSocket endpoint for job progress and log streaming."""

from __future__ import annotations

import asyncio
import logging
import uuid

from fastapi import APIRouter, WebSocket, WebSocketDisconnect

from config.database import get_session_factory
from models.schemas import WebSocketMessage
from services.job_service import get_job, read_job_logs

logger = logging.getLogger(__name__)

router = APIRouter(tags=["websocket"])


class ConnectionManager:
    """Track active WebSocket connections per job."""

    def __init__(self) -> None:
        self._rooms: dict[uuid.UUID, set[WebSocket]] = {}

    async def connect(self, job_id: uuid.UUID, websocket: WebSocket) -> None:
        await websocket.accept()
        self._rooms.setdefault(job_id, set()).add(websocket)

    def disconnect(self, job_id: uuid.UUID, websocket: WebSocket) -> None:
        if job_id in self._rooms:
            self._rooms[job_id].discard(websocket)
            if not self._rooms[job_id]:
                del self._rooms[job_id]


manager = ConnectionManager()


@router.websocket("/ws/jobs/{job_id}")
async def job_updates(websocket: WebSocket, job_id: uuid.UUID) -> None:
    """Poll job row and log tail periodically for lightweight real-time UI updates."""
    await manager.connect(job_id, websocket)
    factory = get_session_factory()
    try:
        await websocket.send_json(
            WebSocketMessage(
                event="job_update", job_id=job_id, payload={"status": "subscribed"}
            ).model_dump(mode="json")
        )
        while True:
            async with factory() as session:
                job = await get_job(session, job_id)
            if job is None:
                await websocket.send_json(
                    WebSocketMessage(
                        event="error", job_id=job_id, payload={"detail": "job not found"}
                    ).model_dump(mode="json")
                )
                break
            payload: dict = {"status": job.status, "progress": float(job.progress)}
            await websocket.send_json(
                WebSocketMessage(event="job_update", job_id=job_id, payload=payload).model_dump(
                    mode="json"
                )
            )
            if job.log_path:
                content, truncated = await read_job_logs(job)
                tail = content.splitlines()[-10:]
                await websocket.send_json(
                    WebSocketMessage(
                        event="log_line",
                        job_id=job_id,
                        payload={"lines": tail, "truncated": truncated},
                    ).model_dump(mode="json")
                )
            await asyncio.sleep(2.0)
    except WebSocketDisconnect:
        logger.debug("websocket disconnected job=%s", job_id)
    finally:
        manager.disconnect(job_id, websocket)
