"""Analysis configuration CRUD, type catalog, validation."""

from __future__ import annotations

import uuid

from fastapi import APIRouter, HTTPException, Query, Response

from config.database import DbSession
from models.database import Analysis
from models.schemas import (
    AnalysisCreate,
    AnalysisResponse,
    AnalysisTypeInfo,
    AnalysisUpdate,
    AnalysisValidateRequest,
    AnalysisValidateResponse,
)
from services import analysis_service
from sqlalchemy import select

router = APIRouter(prefix="/api/analyses", tags=["analyses"])


@router.post("", response_model=AnalysisResponse, status_code=201)
async def create_analysis(session: DbSession, body: AnalysisCreate) -> Analysis:
    issues = await analysis_service.check_mesh_dependencies(session, body.config)
    if issues:
        raise HTTPException(status_code=400, detail=issues)
    a = Analysis(
        project_id=body.project_id,
        name=body.name,
        type=body.type,
        config=body.config,
    )
    session.add(a)
    await session.commit()
    await session.refresh(a)
    return a


@router.get("/types", response_model=list[AnalysisTypeInfo])
async def list_types() -> list[AnalysisTypeInfo]:
    out: list[AnalysisTypeInfo] = []
    for t in analysis_service.available_analysis_types():
        at = t["type"]
        out.append(
            AnalysisTypeInfo(
                type=at,
                description=t["description"],
                json_schema=analysis_service.schema_for_type(at),
            )
        )
    return out


@router.get("/types/{analysis_type}/schema")
async def type_schema(analysis_type: str) -> dict:
    return analysis_service.schema_for_type(analysis_type)


@router.post("/validate", response_model=AnalysisValidateResponse)
async def validate_analysis(body: AnalysisValidateRequest) -> AnalysisValidateResponse:
    ok, errs = analysis_service.validate_config_for_type(body.type, body.config)
    return AnalysisValidateResponse(valid=ok, errors=errs)


@router.get("", response_model=list[AnalysisResponse])
async def list_analyses(
    session: DbSession,
    project_id: uuid.UUID = Query(...),
) -> list[AnalysisResponse]:
    q = await session.execute(select(Analysis).where(Analysis.project_id == project_id))
    rows = list(q.scalars().all())
    return [AnalysisResponse.model_validate(a) for a in rows]


@router.get("/{analysis_id}", response_model=AnalysisResponse)
async def get_analysis(session: DbSession, analysis_id: uuid.UUID) -> Analysis:
    a = await session.get(Analysis, analysis_id)
    if a is None:
        raise HTTPException(status_code=404, detail="Analysis not found")
    return a


@router.patch("/{analysis_id}", response_model=AnalysisResponse)
async def update_analysis(
    session: DbSession, analysis_id: uuid.UUID, body: AnalysisUpdate
) -> Analysis:
    a = await session.get(Analysis, analysis_id)
    if a is None:
        raise HTTPException(status_code=404, detail="Analysis not found")
    if body.name is not None:
        a.name = body.name
    if body.type is not None:
        a.type = body.type
    if body.config is not None:
        a.config = body.config
    if body.status is not None:
        a.status = body.status
    await session.commit()
    await session.refresh(a)
    return a


@router.delete("/{analysis_id}", status_code=204)
async def delete_analysis(session: DbSession, analysis_id: uuid.UUID) -> Response:
    a = await session.get(Analysis, analysis_id)
    if a is None:
        raise HTTPException(status_code=404, detail="Analysis not found")
    await session.delete(a)
    await session.commit()
    return Response(status_code=204)
