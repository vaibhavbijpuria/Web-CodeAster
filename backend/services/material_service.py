"""Material CRUD, standard library (JSON), validation, and interpolation."""

from __future__ import annotations

import json
import logging
import uuid
from pathlib import Path
from typing import Any

from sqlalchemy import func, or_, select
from sqlalchemy.ext.asyncio import AsyncSession

from models.database import Material
from models.schemas import MaterialCreate, MaterialUpdate

logger = logging.getLogger(__name__)

_LIBRARY_PATH = Path(__file__).resolve().parent.parent / "config" / "material_library.json"
_LIBRARY_CACHE: dict[str, Any] | None = None


def _load_library_file() -> dict[str, Any]:
    global _LIBRARY_CACHE
    if _LIBRARY_CACHE is not None:
        return _LIBRARY_CACHE
    if not _LIBRARY_PATH.exists():
        logger.warning("Material library JSON missing: %s", _LIBRARY_PATH)
        _LIBRARY_CACHE = {"version": 0, "materials": [], "categories": {}}
        return _LIBRARY_CACHE
    try:
        with _LIBRARY_PATH.open(encoding="utf-8") as fh:
            _LIBRARY_CACHE = json.load(fh)
    except (OSError, json.JSONDecodeError) as exc:
        logger.error("Failed to load material library: %s", exc)
        _LIBRARY_CACHE = {"version": 0, "materials": [], "categories": {}}
    return _LIBRARY_CACHE


def reload_material_library() -> dict[str, Any]:
    """Force reload of ``material_library.json`` (tests / hot reload)."""
    global _LIBRARY_CACHE
    _LIBRARY_CACHE = None
    return _load_library_file()


_STANDARD_FALLBACK: list[dict[str, Any]] = [
    {
        "name": "Steel S355",
        "type": "elastic",
        "category": "metals",
        "properties": {"E": 210e9, "nu": 0.3, "rho": 7850.0},
    },
    {
        "name": "Aluminum 6061-T6",
        "type": "elastic",
        "category": "metals",
        "properties": {"E": 68.9e9, "nu": 0.33, "rho": 2700.0},
    },
    {
        "name": "Concrete C30",
        "type": "elastic",
        "category": "concrete",
        "properties": {"E": 30e9, "nu": 0.2, "rho": 2400.0},
    },
    {
        "name": "Air (thermal)",
        "type": "thermal",
        "category": "thermal",
        "properties": {"lambda": 0.026, "rho_cp": 1005 * 1.225},
    },
]


def list_standard_materials() -> list[dict[str, Any]]:
    """Return curated library entries from JSON (falls back to built-in list)."""
    data = _load_library_file()
    mats = data.get("materials")
    if isinstance(mats, list) and mats:
        return list(mats)
    return list(_STANDARD_FALLBACK)


def get_library_materials(
    category: str | None = None,
    search: str | None = None,
) -> list[dict[str, Any]]:
    """Query standard library by category substring and free-text search."""
    rows = list_standard_materials()
    if category:
        cat = category.lower()
        rows = [
            m
            for m in rows
            if str(m.get("category", "")).lower() == cat
            or cat in str(m.get("category", "")).lower()
        ]
    if search:
        q = search.lower()
        rows = [
            m
            for m in rows
            if q in str(m.get("name", "")).lower()
            or q in str(m.get("type", "")).lower()
        ]
    return rows


async def get_material_properties(
    session: AsyncSession, material_id: uuid.UUID
) -> dict[str, Any] | None:
    """Return full property set for a DB material (merged with library defaults by name)."""
    mat = await session.get(Material, material_id)
    if mat is None:
        return None
    props = dict(mat.properties or {})
    for lib in list_standard_materials():
        if lib.get("name") == mat.name:
            merged = dict(lib.get("properties", {}))
            merged.update(props)
            return {
                "id": str(mat.id),
                "name": mat.name,
                "type": mat.type,
                "properties": merged,
                "is_library": mat.is_library,
                "library_defaults": lib.get("properties", {}),
            }
    return {
        "id": str(mat.id),
        "name": mat.name,
        "type": mat.type,
        "properties": props,
        "is_library": mat.is_library,
    }


def validate_material(data: dict[str, Any]) -> tuple[bool, list[str]]:
    """Check physical consistency of elastic / thermal parameters."""
    errs: list[str] = []
    mtype = str(data.get("type", "elastic")).lower()
    props = data.get("properties")
    if not isinstance(props, dict):
        errs.append("properties must be an object")
        return False, errs
    if mtype in ("elastic", "elas", "elastique"):
        e = props.get("E")
        nu = props.get("nu")
        if e is not None and float(e) <= 0:
            errs.append("Young's modulus E must be positive")
        if nu is not None:
            nv = float(nu)
            if not 0.0 < nv < 0.5:
                errs.append("Poisson's ratio nu should be in (0, 0.5) for stable isotropic elastic")
    if mtype in ("thermal", "ther"):
        lam = props.get("lambda", props.get("lambda_"))
        if lam is not None and float(lam) < 0:
            errs.append("Thermal conductivity lambda must be non-negative")
    return len(errs) == 0, errs


def interpolate_material_properties(
    material_name: str,
    temperature_k: float,
) -> dict[str, float]:
    """Linear interpolation of temperature-dependent properties from library rows."""
    for m in list_standard_materials():
        if m.get("name") != material_name:
            continue
        series = m.get("temperature_dependent")
        if not isinstance(series, list) or len(series) < 2:
            return dict(m.get("properties") or {})
        pts = sorted(series, key=lambda x: float(x.get("T", 0.0)))
        t = float(temperature_k)
        if t <= float(pts[0].get("T", 0.0)):
            return {k: float(v) for k, v in pts[0].items() if k != "T"}
        if t >= float(pts[-1].get("T", 0.0)):
            return {k: float(v) for k, v in pts[-1].items() if k != "T"}
        for i in range(len(pts) - 1):
            t0 = float(pts[i]["T"])
            t1 = float(pts[i + 1]["T"])
            if t0 <= t <= t1:
                alpha = (t - t0) / (t1 - t0 + 1e-30)
                keys = set(pts[i].keys()) | set(pts[i + 1].keys())
                out: dict[str, float] = {}
                for k in keys:
                    if k == "T":
                        continue
                    v0 = float(pts[i].get(k, pts[i + 1].get(k, 0.0)))
                    v1 = float(pts[i + 1].get(k, v0))
                    out[k] = (1.0 - alpha) * v0 + alpha * v1
                return out
    return {}


async def create_material(session: AsyncSession, data: MaterialCreate) -> Material:
    raw = data.properties
    if raw is None:
        props: dict[str, Any] = {}
    elif isinstance(raw, dict):
        props = raw
    elif hasattr(raw, "model_dump"):
        props = raw.model_dump(exclude_none=True)
    else:
        props = dict(raw)
    ok, issues = validate_material({"type": data.type, "properties": props})
    if not ok:
        logger.warning("Material validation warnings: %s", issues)
    mat = Material(
        project_id=data.project_id,
        name=data.name,
        type=data.type,
        properties=props,
        is_library=data.is_library,
    )
    session.add(mat)
    await session.commit()
    await session.refresh(mat)
    return mat


async def get_material(session: AsyncSession, material_id: uuid.UUID) -> Material | None:
    return await session.get(Material, material_id)


async def update_material(
    session: AsyncSession, material_id: uuid.UUID, data: MaterialUpdate
) -> Material | None:
    mat = await get_material(session, material_id)
    if mat is None:
        return None
    if data.name is not None:
        mat.name = data.name
    if data.type is not None:
        mat.type = data.type
    if data.properties is not None:
        ok, issues = validate_material({"type": mat.type, "properties": data.properties})
        if not ok:
            logger.warning("Material validation warnings on update: %s", issues)
        mat.properties = data.properties
    if data.is_library is not None:
        mat.is_library = data.is_library
    await session.commit()
    await session.refresh(mat)
    return mat


async def delete_material(session: AsyncSession, material_id: uuid.UUID) -> bool:
    mat = await get_material(session, material_id)
    if mat is None:
        return False
    await session.delete(mat)
    await session.commit()
    return True


async def list_materials(
    session: AsyncSession,
    project_id: uuid.UUID | None,
    *,
    page: int,
    page_size: int,
    q: str | None,
) -> tuple[list[Material], int]:
    stmt = select(Material)
    if project_id is not None:
        stmt = stmt.where(
            or_(Material.project_id == project_id, Material.is_library.is_(True))
        )
    if q:
        like = f"%{q}%"
        stmt = stmt.where(or_(Material.name.ilike(like), Material.type.ilike(like)))
    count_stmt = select(func.count()).select_from(stmt.subquery())
    total = (await session.execute(count_stmt)).scalar_one()
    stmt = stmt.order_by(Material.name).offset((page - 1) * page_size).limit(page_size)
    rows = (await session.execute(stmt)).scalars().all()
    return list(rows), int(total)


async def search_materials(
    session: AsyncSession,
    *,
    name: str | None,
    mtype: str | None,
    page: int,
    page_size: int,
) -> tuple[list[Material], int]:
    stmt = select(Material)
    if name:
        stmt = stmt.where(Material.name.ilike(f"%{name}%"))
    if mtype:
        stmt = stmt.where(Material.type == mtype)
    count_stmt = select(func.count()).select_from(stmt.subquery())
    total = (await session.execute(count_stmt)).scalar_one()
    stmt = stmt.order_by(Material.name).offset((page - 1) * page_size).limit(page_size)
    rows = (await session.execute(stmt)).scalars().all()
    return list(rows), int(total)


__all__ = [
    "create_material",
    "delete_material",
    "get_library_materials",
    "get_material",
    "get_material_properties",
    "interpolate_material_properties",
    "list_materials",
    "list_standard_materials",
    "reload_material_library",
    "search_materials",
    "update_material",
    "validate_material",
]
