"""Mesh import, validation, statistics, surface extraction, and format handling."""

from __future__ import annotations

import asyncio
import logging
import subprocess
import uuid
from pathlib import Path
from typing import Any

import aiofiles
import meshio
import numpy as np
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from aster.mesh_converter import (
    convert_to_med,
    detect_format as detect_format_mc,
    merge_meshes as merge_meshes_files,
    mesh_statistics,
    read_mesh_any,
    validate_mesh as validate_meshio_mesh,
)
from aster.med_reader import MedReader, MedReaderError
from models.database import Mesh, Project
from services.project_service import project_root
from utils.mesh_quality import bounding_box, overall_quality_grade, summarize_quality_metrics

logger = logging.getLogger(__name__)

MESH_EXTENSIONS: dict[str, str] = {
    ".med": "med",
    ".msh": "gmsh",
    ".vtk": "vtk",
    ".vtu": "vtu-xml",
    ".inp": "abaqus",
    ".bdf": "nastran",
    ".nas": "nastran",
    ".mesh": "medit",
    ".unv": "ansys",
    ".stl": "stl",
}


def detect_format(filename: str) -> str:
    """Infer mesh format from extension."""
    ext = Path(filename).suffix.lower()
    return MESH_EXTENSIONS.get(ext, ext.lstrip(".") or "unknown")


async def validate_mesh_file(path: Path) -> dict[str, Any]:
    """Load with meshio and return basic statistics and validation."""
    mesh = meshio.read(path)
    points = np.asarray(mesh.points, dtype=np.float64)
    cell_blocks = [np.asarray(c.data, dtype=np.int64) for c in mesh.cells if c.data.size]
    node_count = int(points.shape[0])
    element_count = int(sum(c.shape[0] for c in cell_blocks))
    v = validate_meshio_mesh(mesh)
    meta: dict[str, Any] = {
        "point_sets": list(mesh.point_sets.keys()),
        "cell_sets": list(mesh.cell_sets.keys()),
        "field_data_keys": list(mesh.field_data.keys()),
        "cell_types": [c.type for c in mesh.cells],
        "validation": v,
    }
    return {
        "node_count": node_count,
        "element_count": element_count,
        "bounds": {
            "min": points.min(axis=0).tolist() if node_count else [],
            "max": points.max(axis=0).tolist() if node_count else [],
        },
        "mesh_metadata": meta,
    }


async def import_mesh(
    session: AsyncSession,
    project_id: uuid.UUID,
    filename: str,
    data: bytes,
) -> Mesh:
    """Upload mesh: detect format, convert to MED if needed, persist metadata."""
    return await save_uploaded_mesh(session, project_id, filename, data)


async def save_uploaded_mesh(
    session: AsyncSession,
    project_id: uuid.UUID,
    filename: str,
    data: bytes,
) -> Mesh:
    """Store uploaded bytes under the project and create DB row."""
    proj = await session.get(Project, project_id)
    if proj is None:
        raise ValueError("Project not found")
    fmt_hint = detect_format(filename)
    dest_dir = project_root(project_id) / "meshes"
    dest_dir.mkdir(parents=True, exist_ok=True)
    safe_name = Path(filename).name
    dest = dest_dir / f"{uuid.uuid4().hex}_{safe_name}"
    async with aiofiles.open(dest, "wb") as f:
        await f.write(data)

    detected = detect_format_mc(dest)
    final_path = dest
    stored_format = fmt_hint

    if detected != "med" and detected != "unknown":
        try:
            med_path = dest.with_suffix(".med")
            convert_to_med(dest, med_path, scale=1.0, validate=True)
            final_path = med_path
            stored_format = "med"
        except Exception as exc:
            logger.warning("MED conversion skipped for %s: %s", dest, exc)

    stats = await validate_mesh_file(final_path)
    mesh = Mesh(
        project_id=project_id,
        name=safe_name,
        format=stored_format,
        file_path=str(final_path.resolve()),
        node_count=stats["node_count"],
        element_count=stats["element_count"],
        mesh_metadata={
            **stats.get("mesh_metadata", {}),
            "detected_format": detected,
            "original_suffix": Path(safe_name).suffix.lower(),
        },
    )
    session.add(mesh)
    await session.commit()
    await session.refresh(mesh)
    return mesh


async def get_mesh(session: AsyncSession, mesh_id: uuid.UUID) -> Mesh | None:
    return await session.get(Mesh, mesh_id)


async def list_meshes(session: AsyncSession, project_id: uuid.UUID) -> list[Mesh]:
    q = await session.execute(select(Mesh).where(Mesh.project_id == project_id))
    return list(q.scalars().all())


async def delete_mesh(session: AsyncSession, mesh: Mesh) -> None:
    path = Path(mesh.file_path)
    if path.exists():
        try:
            path.unlink()
        except OSError as exc:
            logger.warning("Could not delete mesh file %s: %s", path, exc)
    await session.delete(mesh)
    await session.commit()


def read_mesh_binary(mesh: Mesh) -> tuple[np.ndarray, np.ndarray | None, str]:
    """Load nodes and connectivity as numpy arrays for API binary responses."""
    m = meshio.read(mesh.file_path)
    nodes = np.asarray(m.points, dtype=np.float64)
    if m.cells:
        conn = np.asarray(m.cells[0].data, dtype=np.int64)
        ctype = m.cells[0].type
    else:
        conn = None
        ctype = ""
    return nodes, conn, ctype


async def convert_mesh(mesh: Mesh, target_format: str, out_dir: Path | None = None) -> Path:
    """Convert mesh file to another format using meshio."""
    m = meshio.read(mesh.file_path)
    out_dir = out_dir or Path(mesh.file_path).parent
    out_dir.mkdir(parents=True, exist_ok=True)
    ext = f".{target_format.lower().lstrip('.')}"
    out_path = out_dir / f"{Path(mesh.file_path).stem}_converted{ext}"
    meshio.write(out_path, m)
    return out_path


def validate_mesh_sync(mesh: Mesh) -> dict[str, Any]:
    """Full validation: meshio degenerates + MED checks when applicable."""
    path = Path(mesh.file_path)
    m = read_mesh_any(path)
    v = validate_meshio_mesh(m)
    out: dict[str, Any] = {"meshio": v, "med": None}
    if path.suffix.lower() == ".med":
        try:
            med = MedReader(path).read_mesh()
            out["med"] = {
                "mesh_name": med.mesh_name,
                "n_nodes": int(med.nodes.shape[0]),
                "element_types": list(med.elements.keys()),
            }
        except MedReaderError as exc:
            out["med"] = {"error": str(exc)}
    return out


async def validate_mesh(session: AsyncSession, mesh_id: uuid.UUID) -> dict[str, Any]:
    """Async wrapper: validate mesh by id."""
    m = await session.get(Mesh, mesh_id)
    if m is None:
        raise ValueError("Mesh not found")
    return validate_mesh_sync(m)


def get_mesh_statistics_sync(mesh: Mesh) -> dict[str, Any]:
    """Node/element counts, bbox, type distribution, quality rollup."""
    m = read_mesh_any(path=mesh.file_path)
    stats = mesh_statistics(m)
    pts = np.asarray(m.points, dtype=np.float64)
    bb = bounding_box(pts)
    v = validate_meshio_mesh(m)
    q = summarize_quality_metrics(pts, m)
    q["duplicate_node_count"] = int(v.get("duplicate_node_count", 0))
    q["degenerate_element_count"] = len(v.get("degenerate_elements", []))
    q["orphan_node_count"] = int(v.get("orphan_node_count", 0))
    grade = overall_quality_grade(q)
    return {
        "node_count": stats.node_count,
        "element_count": stats.element_count,
        "cell_types": stats.cell_types,
        "bounds": {"min": stats.bounds_min, "max": stats.bounds_max},
        "bounding_box": bb,
        "validation": v,
        "quality": q,
        "quality_grade": grade,
    }


async def get_mesh_statistics(session: AsyncSession, mesh_id: uuid.UUID) -> dict[str, Any]:
    """Async: statistics for a stored mesh."""
    m = await session.get(Mesh, mesh_id)
    if m is None:
        raise ValueError("Mesh not found")
    return get_mesh_statistics_sync(m)


def get_mesh_data_sync(mesh: Mesh) -> dict[str, Any]:
    """Return nodes and per-cell-block connectivity as numpy arrays."""
    m = read_mesh_any(mesh.file_path)
    nodes = np.asarray(m.points, dtype=np.float64)
    blocks: dict[str, np.ndarray] = {}
    for c in m.cells:
        blocks[c.type] = np.asarray(c.data, dtype=np.int64)
    return {"nodes": nodes, "elements": blocks, "path": mesh.file_path}


async def get_mesh_data(session: AsyncSession, mesh_id: uuid.UUID) -> dict[str, Any]:
    m = await session.get(Mesh, mesh_id)
    if m is None:
        raise ValueError("Mesh not found")
    return get_mesh_data_sync(m)


def get_mesh_groups_sync(mesh: Mesh) -> dict[str, Any]:
    """Return node and cell sets from meshio; MED groups via MedReader when applicable."""
    m = read_mesh_any(mesh.file_path)
    out: dict[str, Any] = {
        "point_sets": dict(m.point_sets),
        "cell_sets": {k: list(v.keys()) for k, v in m.cell_sets.items()},
    }
    if Path(mesh.file_path).suffix.lower() == ".med":
        try:
            out["med_groups"] = MedReader(mesh.file_path).read_groups()
        except MedReaderError as exc:
            out["med_groups"] = {"error": str(exc)}
    return out


async def get_mesh_groups(session: AsyncSession, mesh_id: uuid.UUID) -> dict[str, Any]:
    m = await session.get(Mesh, mesh_id)
    if m is None:
        raise ValueError("Mesh not found")
    return get_mesh_groups_sync(m)


def get_mesh_surface_sync(mesh: Mesh) -> dict[str, Any]:
    """Boundary triangles/quads for 3D visualization (meshio surface extraction)."""
    m = read_mesh_any(mesh.file_path)
    try:
        surf = meshio.Mesh(
            m.points,
            [c for c in m.cells if c.type in ("triangle", "quad")],
        )
        # If no surface cells, try boundary extraction via meshio (not always available)
        if not surf.cells:
            return {"vertices": m.points.tolist(), "faces": [], "note": "no surface cells"}
        faces = np.vstack([np.asarray(c.data, dtype=np.int64) for c in surf.cells])
        return {
            "vertices": np.asarray(m.points, dtype=np.float64).tolist(),
            "faces": faces.tolist(),
            "face_type": surf.cells[0].type if surf.cells else "",
        }
    except Exception as exc:
        logger.warning("Surface extraction failed: %s", exc)
        return {"error": str(exc)}


async def get_mesh_surface(session: AsyncSession, mesh_id: uuid.UUID) -> dict[str, Any]:
    m = await session.get(Mesh, mesh_id)
    if m is None:
        raise ValueError("Mesh not found")
    return get_mesh_surface_sync(m)


async def refine_mesh(
    session: AsyncSession,
    mesh_id: uuid.UUID,
    options: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Invoke ``gmsh`` CLI for mesh refinement when available."""
    opts = options or {}
    m = await session.get(Mesh, mesh_id)
    if m is None:
        raise ValueError("Mesh not found")
    path = Path(m.file_path)
    if path.suffix.lower() not in (".msh", ".geo"):
        return {
            "status": "skipped",
            "reason": "refine_mesh expects gmsh .msh or .geo input",
        }
    out_path = path.with_name(path.stem + "_refined.msh")
    algo = int(opts.get("algorithm", 6))
    try:
        proc = await asyncio.create_subprocess_exec(
            "gmsh",
            str(path),
            "-refine",
            "-o",
            str(out_path),
            "-algo",
            str(algo),
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        stdout, stderr = await proc.communicate()
        if proc.returncode != 0:
            return {
                "status": "error",
                "returncode": proc.returncode,
                "stderr": stderr.decode(errors="replace"),
            }
        return {"status": "ok", "output_path": str(out_path), "stdout": stdout.decode(errors="replace")}
    except FileNotFoundError:
        return {"status": "error", "reason": "gmsh executable not found on PATH"}
    except Exception as exc:
        return {"status": "error", "reason": str(exc)}


async def merge_meshes(
    session: AsyncSession,
    mesh_ids: list[uuid.UUID],
    project_id: uuid.UUID,
    filename: str = "merged.med",
) -> Mesh:
    """Combine multiple meshes into one MED file and register a new :class:`Mesh`."""
    paths: list[Path] = []
    for mid in mesh_ids:
        m = await session.get(Mesh, mid)
        if m is None or m.project_id != project_id:
            raise ValueError(f"Mesh {mid} not found in project")
        paths.append(Path(m.file_path))
    dest_dir = project_root(project_id) / "meshes"
    dest_dir.mkdir(parents=True, exist_ok=True)
    out = dest_dir / f"{uuid.uuid4().hex}_{filename}"
    merge_meshes_files(paths, out)
    stats = await validate_mesh_file(out)
    mesh = Mesh(
        project_id=project_id,
        name=filename,
        format="med",
        file_path=str(out.resolve()),
        node_count=stats["node_count"],
        element_count=stats["element_count"],
        mesh_metadata=stats.get("mesh_metadata", {}),
    )
    session.add(mesh)
    await session.commit()
    await session.refresh(mesh)
    return mesh


__all__ = [
    "convert_mesh",
    "delete_mesh",
    "detect_format",
    "get_mesh",
    "get_mesh_data",
    "get_mesh_groups",
    "get_mesh_statistics",
    "get_mesh_surface",
    "import_mesh",
    "list_meshes",
    "merge_meshes",
    "read_mesh_binary",
    "refine_mesh",
    "save_uploaded_mesh",
    "validate_mesh",
    "validate_mesh_file",
]
