"""Result fields, binary arrays, and tabular summaries."""

from __future__ import annotations

import uuid

import numpy as np
from fastapi import APIRouter, HTTPException, Query, Response
from fastapi.responses import StreamingResponse
import io

from config.database import DbSession
from models.schemas import ResultFieldRequest, ResultFieldResponse, TableDataResponse
from services import result_service

router = APIRouter(prefix="/api/results", tags=["results"])


@router.get("/jobs/{job_id}/fields")
async def list_fields(job_id: uuid.UUID, session: DbSession) -> dict:
    fields = await result_service.list_fields(session, job_id)
    if not fields:
        return {}
    return fields


@router.post("/field", response_model=ResultFieldResponse)
async def get_field(
    session: DbSession,
    body: ResultFieldRequest,
    binary: bool = Query(False),
) -> ResultFieldResponse | Response:
    try:
        arr, meta = await result_service.load_field_array_session(
            session,
            body.job_id,
            body.field,
            component=body.component,
            time_index=body.time_index,
        )
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    if binary:
        buf = io.BytesIO()
        buf.write(np.asarray(arr, dtype=np.float64).tobytes())
        buf.seek(0)
        return StreamingResponse(buf, media_type="application/octet-stream")
    return ResultFieldResponse(
        job_id=body.job_id,
        field=body.field,
        shape=tuple(int(x) for x in arr.shape),
        dtype=str(arr.dtype),
        data=arr.ravel().tolist()[:10_000],
    )


@router.get("/jobs/{job_id}/table", response_model=TableDataResponse)
async def table_data(job_id: uuid.UUID, session: DbSession) -> TableDataResponse:
    data = await result_service.table_data_for_job(session, job_id)
    return TableDataResponse.model_validate(data)
