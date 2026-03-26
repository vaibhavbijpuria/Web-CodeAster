"""Material CRUD and library search."""

from __future__ import annotations

import uuid

from fastapi import APIRouter, HTTPException, Query, Response

from config.database import DbSession
from models.schemas import MaterialCreate, MaterialResponse, MaterialUpdate, PaginatedResponse, StandardMaterialItem
from services import material_service

router = APIRouter(prefix="/api/materials", tags=["materials"])


@router.post("", response_model=MaterialResponse, status_code=201)
async def create_material(session: DbSession, body: MaterialCreate) -> MaterialResponse:
    m = await material_service.create_material(session, body)
    return MaterialResponse.model_validate(m)


@router.get("", response_model=PaginatedResponse[MaterialResponse])
async def list_materials(
    session: DbSession,
    project_id: uuid.UUID | None = Query(None),
    page: int = Query(1, ge=1),
    page_size: int = Query(50, ge=1, le=500),
    q: str | None = Query(None),
) -> PaginatedResponse[MaterialResponse]:
    rows, total = await material_service.list_materials(
        session, project_id, page=page, page_size=page_size, q=q
    )
    items = [MaterialResponse.model_validate(r) for r in rows]
    return PaginatedResponse(items=items, total=total, page=page, page_size=page_size)


@router.get("/library/standard", response_model=list[StandardMaterialItem])
async def standard_library() -> list[StandardMaterialItem]:
    return [StandardMaterialItem(**x) for x in material_service.list_standard_materials()]


@router.get("/search", response_model=PaginatedResponse[MaterialResponse])
async def search_materials(
    session: DbSession,
    name: str | None = Query(None),
    material_type: str | None = Query(None, alias="type"),
    page: int = Query(1, ge=1),
    page_size: int = Query(50, ge=1, le=500),
) -> PaginatedResponse[MaterialResponse]:
    rows, total = await material_service.search_materials(
        session, name=name, mtype=material_type, page=page, page_size=page_size
    )
    items = [MaterialResponse.model_validate(r) for r in rows]
    return PaginatedResponse(items=items, total=total, page=page, page_size=page_size)


@router.get("/{material_id}", response_model=MaterialResponse)
async def get_material(session: DbSession, material_id: uuid.UUID) -> MaterialResponse:
    m = await material_service.get_material(session, material_id)
    if m is None:
        raise HTTPException(status_code=404, detail="Material not found")
    return MaterialResponse.model_validate(m)


@router.patch("/{material_id}", response_model=MaterialResponse)
async def update_material(
    session: DbSession, material_id: uuid.UUID, body: MaterialUpdate
) -> MaterialResponse:
    m = await material_service.update_material(session, material_id, body)
    if m is None:
        raise HTTPException(status_code=404, detail="Material not found")
    return MaterialResponse.model_validate(m)


@router.delete("/{material_id}", status_code=204)
async def delete_material(session: DbSession, material_id: uuid.UUID) -> Response:
    ok = await material_service.delete_material(session, material_id)
    if not ok:
        raise HTTPException(status_code=404, detail="Material not found")
    return Response(status_code=204)
