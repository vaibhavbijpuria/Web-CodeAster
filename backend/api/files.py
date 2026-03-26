"""Project-scoped file upload, download, and simple listing."""

from __future__ import annotations

import uuid
from pathlib import Path

import aiofiles
from fastapi import APIRouter, File, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse, PlainTextResponse

from config.database import DbSession
from services.project_service import get_project, project_root

router = APIRouter(prefix="/api/files", tags=["files"])


@router.post("/upload")
async def upload_file(
    session: DbSession,
    project_id: uuid.UUID = Query(...),
    subpath: str = Query("", description="Relative path under project files/"),
    file: UploadFile = File(...),
) -> dict:
    proj = await get_project(session, project_id)
    if proj is None:
        raise HTTPException(status_code=404, detail="Project not found")
    base = project_root(project_id) / "files"
    dest = (base / subpath).resolve() if subpath else base
    if not str(dest).startswith(str(base.resolve())):
        raise HTTPException(status_code=400, detail="Invalid path")
    dest.mkdir(parents=True, exist_ok=True)
    target = dest / (file.filename or "upload.bin")
    data = await file.read()
    async with aiofiles.open(target, "wb") as f:
        await f.write(data)
    return {"path": str(target)}


@router.get("/download")
async def download_file(
    session: DbSession,
    project_id: uuid.UUID = Query(...),
    path: str = Query(..., description="Relative path under project root"),
) -> FileResponse:
    proj = await get_project(session, project_id)
    if proj is None:
        raise HTTPException(status_code=404, detail="Project not found")
    root = project_root(project_id)
    full = (root / path).resolve()
    if not str(full).startswith(str(root.resolve())) or not full.is_file():
        raise HTTPException(status_code=404, detail="File not found")
    return FileResponse(full)


@router.get("/browse", response_class=PlainTextResponse)
async def browse(
    session: DbSession,
    project_id: uuid.UUID = Query(...),
    subpath: str = Query(""),
) -> str:
    proj = await get_project(session, project_id)
    if proj is None:
        raise HTTPException(status_code=404, detail="Project not found")
    root = project_root(project_id)
    cur = (root / subpath).resolve() if subpath else root
    if not str(cur).startswith(str(root.resolve())) or not cur.exists():
        raise HTTPException(status_code=404, detail="Path not found")
    lines: list[str] = []
    for p in sorted(cur.iterdir()):
        lines.append(f"{'d' if p.is_dir() else 'f'} {p.name}")
    return "\n".join(lines) if lines else "(empty)"
