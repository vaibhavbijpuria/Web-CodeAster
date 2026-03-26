"""Project lifecycle: directories, import/export, clone."""

from __future__ import annotations

import json
import logging
import shutil
import uuid
from pathlib import Path
from typing import Any

from sqlalchemy import func, or_, select
from sqlalchemy.ext.asyncio import AsyncSession

from config.settings import settings
from models.database import Analysis, Material, Mesh, Project
from models.schemas import ProjectCreate, ProjectExport, ProjectUpdate

logger = logging.getLogger(__name__)


def project_root(project_id: uuid.UUID) -> Path:
    """Filesystem root for a project."""
    return settings.project_dir / str(project_id)


def ensure_project_layout(project_id: uuid.UUID) -> Path:
    """Create project directory tree and return root path."""
    root = project_root(project_id)
    for sub in ("meshes", "materials", "analyses", "exports", "imports", "files"):
        (root / sub).mkdir(parents=True, exist_ok=True)
    return root


async def create_project(
    session: AsyncSession, data: ProjectCreate, user_id: uuid.UUID | None
) -> Project:
    """Persist a project and prepare on-disk storage."""
    proj = Project(
        name=data.name,
        description=data.description,
        status=data.status or "draft",
        user_id=user_id,
    )
    session.add(proj)
    await session.flush()
    ensure_project_layout(proj.id)
    await session.commit()
    await session.refresh(proj)
    logger.info("Created project %s at %s", proj.id, project_root(proj.id))
    return proj


async def get_project(session: AsyncSession, project_id: uuid.UUID) -> Project | None:
    result = await session.execute(select(Project).where(Project.id == project_id))
    return result.scalar_one_or_none()


async def update_project(
    session: AsyncSession, project_id: uuid.UUID, data: ProjectUpdate
) -> Project | None:
    proj = await get_project(session, project_id)
    if proj is None:
        return None
    if data.name is not None:
        proj.name = data.name
    if data.description is not None:
        proj.description = data.description
    if data.status is not None:
        proj.status = data.status
    await session.commit()
    await session.refresh(proj)
    return proj


async def delete_project(session: AsyncSession, project_id: uuid.UUID) -> bool:
    proj = await get_project(session, project_id)
    if proj is None:
        return False
    root = project_root(project_id)
    await session.delete(proj)
    await session.commit()
    if root.exists():
        shutil.rmtree(root, ignore_errors=True)
    logger.info("Deleted project %s", project_id)
    return True


async def list_projects(
    session: AsyncSession,
    *,
    page: int,
    page_size: int,
    q: str | None,
) -> tuple[list[Project], int]:
    stmt = select(Project)
    if q:
        like = f"%{q}%"
        stmt = stmt.where(or_(Project.name.ilike(like), Project.description.ilike(like)))
    count_stmt = select(func.count()).select_from(stmt.subquery())
    total = (await session.execute(count_stmt)).scalar_one()
    stmt = stmt.order_by(Project.updated_at.desc()).offset((page - 1) * page_size).limit(page_size)
    rows = (await session.execute(stmt)).scalars().all()
    return list(rows), int(total)


async def clone_project(session: AsyncSession, project_id: uuid.UUID, new_name: str) -> Project | None:
    src = await get_project(session, project_id)
    if src is None:
        return None
    clone = Project(
        name=new_name,
        description=src.description,
        status="draft",
        user_id=src.user_id,
    )
    session.add(clone)
    await session.flush()
    ensure_project_layout(clone.id)
    src_root = project_root(src.id)
    dst_root = project_root(clone.id)
    if src_root.exists():
        if (src_root / "meshes").exists():
            shutil.copytree(src_root / "meshes", dst_root / "meshes", dirs_exist_ok=True)
        if (src_root / "files").exists():
            shutil.copytree(src_root / "files", dst_root / "files", dirs_exist_ok=True)
    await session.commit()
    await session.refresh(clone)
    return clone


async def export_project_bundle(session: AsyncSession, project_id: uuid.UUID) -> ProjectExport | None:
    from models.schemas import ProjectResponse

    proj = await get_project(session, project_id)
    if proj is None:
        return None
    meshes = (await session.execute(select(Mesh).where(Mesh.project_id == project_id))).scalars().all()
    materials = (
        (await session.execute(select(Material).where(Material.project_id == project_id)))
        .scalars()
        .all()
    )
    analyses = (
        (await session.execute(select(Analysis).where(Analysis.project_id == project_id)))
        .scalars()
        .all()
    )

    def mesh_dict(m: Mesh) -> dict[str, Any]:
        return {
            "id": str(m.id),
            "name": m.name,
            "format": m.format,
            "file_path": m.file_path,
            "node_count": m.node_count,
            "element_count": m.element_count,
            "mesh_metadata": m.mesh_metadata,
        }

    def mat_dict(m: Material) -> dict[str, Any]:
        return {
            "id": str(m.id),
            "name": m.name,
            "type": m.type,
            "properties": m.properties,
            "is_library": m.is_library,
        }

    def ana_dict(a: Analysis) -> dict[str, Any]:
        return {
            "id": str(a.id),
            "name": a.name,
            "type": a.type,
            "config": a.config,
            "status": a.status,
        }

    return ProjectExport(
        project=ProjectResponse.model_validate(proj),
        meshes=[mesh_dict(m) for m in meshes],
        materials=[mat_dict(m) for m in materials],
        analyses=[ana_dict(a) for a in analyses],
    )


async def import_project_bundle(
    session: AsyncSession, payload: dict[str, Any], *, overwrite: bool
) -> Project | None:
    """Import project JSON; expects keys compatible with ProjectExport."""
    pdata = payload.get("project") or payload
    name = pdata.get("name") or "imported-project"
    proj = Project(
        name=name,
        description=pdata.get("description"),
        status=pdata.get("status") or "draft",
    )
    session.add(proj)
    await session.flush()
    ensure_project_layout(proj.id)
    export_path = project_root(proj.id) / "imports" / "bundle.json"
    export_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    await session.commit()
    await session.refresh(proj)
    logger.info("Imported project skeleton %s (overwrite=%s)", proj.id, overwrite)
    return proj


def write_export_file(project_id: uuid.UUID, data: dict[str, Any]) -> Path:
    """Write export JSON to project exports folder."""
    root = project_root(project_id)
    (root / "exports").mkdir(parents=True, exist_ok=True)
    path = root / "exports" / f"export-{project_id}.json"
    path.write_text(json.dumps(data, indent=2, default=str), encoding="utf-8")
    return path
