"""Project CRUD, pagination, search, clone, import/export."""

from __future__ import annotations

import uuid
from typing import Annotated

from fastapi import APIRouter, HTTPException, Query, Response

from config.database import DbSession
from models.schemas import (
    PaginatedResponse,
    ProjectCreate,
    ProjectExport,
    ProjectImportRequest,
    ProjectListItem,
    ProjectResponse,
    ProjectUpdate,
)
from services import project_service

router = APIRouter(prefix="/api/projects", tags=["projects"])


@router.post("", response_model=ProjectResponse, status_code=201)
async def create_project(
    body: ProjectCreate,
    session: DbSession,
    user_id: Annotated[uuid.UUID | None, Query()] = None,
) -> Project:
    return await project_service.create_project(session, body, user_id)


@router.get("", response_model=PaginatedResponse[ProjectListItem])
async def list_projects(
    session: DbSession,
    page: int = Query(1, ge=1),
    page_size: int = Query(20, ge=1, le=200),
    q: str | None = Query(None),
) -> PaginatedResponse[ProjectListItem]:
    rows, total = await project_service.list_projects(session, page=page, page_size=page_size, q=q)
    items = [ProjectListItem.model_validate(r) for r in rows]
    return PaginatedResponse(items=items, total=total, page=page, page_size=page_size)


@router.get("/{project_id}", response_model=ProjectResponse)
async def get_project(session: DbSession, project_id: uuid.UUID) -> Project:
    p = await project_service.get_project(session, project_id)
    if p is None:
        raise HTTPException(status_code=404, detail="Project not found")
    return p


@router.patch("/{project_id}", response_model=ProjectResponse)
async def update_project(
    session: DbSession, project_id: uuid.UUID, body: ProjectUpdate
) -> Project:
    p = await project_service.update_project(session, project_id, body)
    if p is None:
        raise HTTPException(status_code=404, detail="Project not found")
    return p


@router.delete("/{project_id}", status_code=204)
async def delete_project(session: DbSession, project_id: uuid.UUID) -> Response:
    ok = await project_service.delete_project(session, project_id)
    if not ok:
        raise HTTPException(status_code=404, detail="Project not found")
    return Response(status_code=204)


@router.post("/{project_id}/clone", response_model=ProjectResponse, status_code=201)
async def clone_project(
    session: DbSession,
    project_id: uuid.UUID,
    name: str = Query(..., min_length=1),
) -> Project:
    p = await project_service.clone_project(session, project_id, name)
    if p is None:
        raise HTTPException(status_code=404, detail="Project not found")
    return p


@router.get("/{project_id}/export")
async def export_project(session: DbSession, project_id: uuid.UUID) -> dict:
    bundle = await project_service.export_project_bundle(session, project_id)
    if bundle is None:
        raise HTTPException(status_code=404, detail="Project not found")
    path = project_service.write_export_file(project_id, bundle.model_dump())
    return {"download": str(path), "bundle": bundle.model_dump()}


@router.post("/import", response_model=ProjectResponse, status_code=201)
async def import_project(session: DbSession, body: ProjectImportRequest) -> Project:
    p = await project_service.import_project_bundle(session, body.data, overwrite=body.overwrite)
    if p is None:
        raise HTTPException(status_code=400, detail="Import failed")
    return p
