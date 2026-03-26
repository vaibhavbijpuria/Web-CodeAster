"""Mesh upload, listing, binary data, delete, format conversion."""

from __future__ import annotations

import uuid
from typing import Annotated

from fastapi import APIRouter, File, Form, HTTPException, Query, Response, UploadFile
from fastapi.responses import StreamingResponse
import io

from config.database import DbSession
from models.schemas import MeshDataResponse, MeshInfo, MeshUploadResponse
from services import mesh_service

router = APIRouter(prefix="/api/meshes", tags=["meshes"])


@router.post("/upload", response_model=MeshUploadResponse, status_code=201)
async def upload_mesh(
    session: DbSession,
    project_id: Annotated[uuid.UUID, Form()],
    file: Annotated[UploadFile, File()],
) -> MeshUploadResponse:
    data = await file.read()
    try:
        mesh = await mesh_service.save_uploaded_mesh(session, project_id, file.filename or "mesh", data)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return MeshUploadResponse(
        id=mesh.id,
        project_id=mesh.project_id,
        name=mesh.name,
        format=mesh.format,
        file_path=mesh.file_path,
        node_count=mesh.node_count,
        element_count=mesh.element_count,
        mesh_metadata=mesh.mesh_metadata,
    )


@router.get("", response_model=list[MeshInfo])
async def list_meshes(
    session: DbSession,
    project_id: uuid.UUID = Query(...),
) -> list[MeshInfo]:
    rows = await mesh_service.list_meshes(session, project_id)
    return [MeshInfo.model_validate(m) for m in rows]


@router.get("/{mesh_id}", response_model=MeshInfo)
async def get_mesh(session: DbSession, mesh_id: uuid.UUID) -> MeshInfo:
    m = await mesh_service.get_mesh(session, mesh_id)
    if m is None:
        raise HTTPException(status_code=404, detail="Mesh not found")
    return MeshInfo.model_validate(m)


@router.get("/{mesh_id}/data", response_model=MeshDataResponse)
async def mesh_data(
    session: DbSession,
    mesh_id: uuid.UUID,
    binary: bool = Query(False),
) -> MeshDataResponse | Response:
    m = await mesh_service.get_mesh(session, mesh_id)
    if m is None:
        raise HTTPException(status_code=404, detail="Mesh not found")
    nodes, conn, ctype = mesh_service.read_mesh_binary(m)
    if binary:
        buf = io.BytesIO()
        buf.write(nodes.tobytes())
        if conn is not None:
            buf.write(conn.tobytes())
        buf.seek(0)
        return StreamingResponse(buf, media_type="application/octet-stream")
    return MeshDataResponse(
        mesh_id=m.id,
        format=m.format,
        nodes_shape=nodes.shape,
        elements_shape=conn.shape if conn is not None else (0,),
        node_coordinates_bytes=None,
        connectivity_bytes=None,
    )


@router.delete("/{mesh_id}", status_code=204)
async def delete_mesh(session: DbSession, mesh_id: uuid.UUID) -> Response:
    m = await mesh_service.get_mesh(session, mesh_id)
    if m is None:
        raise HTTPException(status_code=404, detail="Mesh not found")
    await mesh_service.delete_mesh(session, m)
    return Response(status_code=204)


@router.post("/{mesh_id}/convert")
async def convert_mesh(
    session: DbSession,
    mesh_id: uuid.UUID,
    target_format: str = Query(..., description="meshio format / extension"),
) -> dict:
    m = await mesh_service.get_mesh(session, mesh_id)
    if m is None:
        raise HTTPException(status_code=404, detail="Mesh not found")
    out = await mesh_service.convert_mesh(m, target_format)
    return {"path": str(out), "format": target_format}
