"""Analysis configuration validation, schema helpers, and ``.comm`` generation."""

from __future__ import annotations

import logging
import uuid
from pathlib import Path
from typing import Any

from pydantic import ValidationError
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from aster.comm_generator import build_comm_file
from models.database import Analysis, Mesh
from models.schemas import (
    AnalysisCreate,
    CalcModesConfig,
    DynaNonLineConfig,
    MecaStatiqueConfig,
    StatNonLineConfig,
    TherLineaireConfig,
)

logger = logging.getLogger(__name__)

_TYPE_TO_MODEL: dict[str, type] = {
    "MECA_STATIQUE": MecaStatiqueConfig,
    "THER_LINEAIRE": TherLineaireConfig,
    "CALC_MODES": CalcModesConfig,
    "STAT_NON_LINE": StatNonLineConfig,
    "DYNA_NON_LINE": DynaNonLineConfig,
}

_GPU_COMPATIBLE_TYPES: frozenset[str] = frozenset(
    {
        "MECA_STATIQUE",
        "THER_LINEAIRE",
    }
)


def available_analysis_types() -> list[dict[str, Any]]:
    """Human-readable catalog for API."""
    return [
        {"type": "MECA_STATIQUE", "description": "Linear static mechanical"},
        {"type": "THER_LINEAIRE", "description": "Linear thermal steady-state / transient"},
        {"type": "CALC_MODES", "description": "Modal analysis"},
        {"type": "STAT_NON_LINE", "description": "Nonlinear static"},
        {"type": "DYNA_NON_LINE", "description": "Nonlinear dynamics"},
    ]


def list_analysis_types() -> list[dict[str, Any]]:
    """Alias for :func:`available_analysis_types` (service API)."""
    return available_analysis_types()


def schema_for_type(analysis_type: str) -> dict[str, Any]:
    """JSON Schema for the typed config model, if registered."""
    model = _TYPE_TO_MODEL.get(analysis_type.upper())
    if model is None:
        return {}
    return model.model_json_schema()


def get_analysis_schema(analysis_type: str) -> dict[str, Any]:
    """Alias for :func:`schema_for_type`."""
    return schema_for_type(analysis_type)


def validate_config_for_type(analysis_type: str, config: dict[str, Any]) -> tuple[bool, list[str]]:
    """Validate config dict against the Pydantic model for the analysis type."""
    key = analysis_type.upper()
    model = _TYPE_TO_MODEL.get(key)
    if model is None:
        return True, []
    try:
        model.model_validate(config)
        return True, []
    except ValidationError as exc:
        errors = [f"{e['loc']}: {e['msg']}" for e in exc.errors()]
        return False, errors


async def get_analysis(session: AsyncSession, analysis_id: uuid.UUID) -> Analysis | None:
    return await session.get(Analysis, analysis_id)


async def list_for_project(session: AsyncSession, project_id: uuid.UUID) -> list[Analysis]:
    q = await session.execute(select(Analysis).where(Analysis.project_id == project_id))
    return list(q.scalars().all())


async def check_mesh_dependencies(
    session: AsyncSession, config: dict[str, Any]
) -> list[str]:
    """Return list of issue strings if mesh_id references are inconsistent."""
    issues: list[str] = []
    mid = config.get("mesh_id")
    if mid is None:
        issues.append("mesh_id is required")
        return issues
    try:
        uid = uuid.UUID(str(mid))
    except ValueError:
        issues.append("mesh_id must be a UUID")
        return issues
    mesh = await session.get(Mesh, uid)
    if mesh is None:
        issues.append(f"mesh {uid} not found")
    return issues


def validate_analysis_config(analysis_type: str, config: dict[str, Any]) -> tuple[bool, list[str]]:
    """Combine schema validation with logical checks."""
    ok, errs = validate_config_for_type(analysis_type, config)
    if not ok:
        return False, errs
    mats = config.get("materials")
    if not mats:
        return False, ["materials: at least one entry is recommended"]
    at = analysis_type.upper()
    bcs = (
        config.get("boundary_conditions")
        or config.get("boundary_temperatures")
        or []
    )
    if not bcs:
        return False, ["boundary conditions (or prescribed temperatures) should be defined"]
    loads = config.get("loads") or config.get("heat_sources")
    if at in ("MECA_STATIQUE", "STAT_NON_LINE", "DYNA_NON_LINE") and not loads:
        return False, ["loads should be defined for mechanical analyses"]
    return True, []


async def validate_analysis(session: AsyncSession, analysis_id: uuid.UUID) -> tuple[bool, list[str]]:
    """Check completeness for a persisted analysis (mesh, materials, BCs, loads)."""
    a = await session.get(Analysis, analysis_id)
    if a is None:
        return False, ["analysis not found"]
    cfg = dict(a.config or {})
    issues = await check_mesh_dependencies(session, cfg)
    if issues:
        return False, issues
    ok, errs = validate_analysis_config(a.type, cfg)
    if not ok:
        return False, errs
    loads = cfg.get("loads") or cfg.get("heat_sources")
    if a.type.upper() in ("MECA_STATIQUE", "STAT_NON_LINE", "DYNA_NON_LINE") and not loads:
        return False, ["loads should be defined for mechanical analyses"]
    return True, []


async def generate_comm_file(session: AsyncSession, analysis_id: uuid.UUID) -> Path:
    """Write ``case.comm`` under the project ``analyses`` folder from stored config."""
    from services.project_service import ensure_project_layout, project_root

    a = await session.get(Analysis, analysis_id)
    if a is None:
        raise ValueError("Analysis not found")
    ensure_project_layout(a.project_id)
    out_dir = project_root(a.project_id) / "analyses"
    out_dir.mkdir(parents=True, exist_ok=True)
    dest = out_dir / f"{a.id}_case.comm"
    build_comm_file(a.type, dict(a.config or {}), dest)
    return dest


async def create_analysis_record(
    session: AsyncSession,
    *,
    project_id: uuid.UUID,
    name: str,
    analysis_type: str,
    config: dict[str, Any],
) -> Analysis:
    """Create and persist an analysis row (optional helper for services)."""
    a = Analysis(
        project_id=project_id,
        name=name,
        type=analysis_type,
        config=config,
    )
    session.add(a)
    await session.commit()
    await session.refresh(a)
    return a


async def create_analysis(session: AsyncSession, data: dict[str, Any] | AnalysisCreate) -> Analysis:
    """
    Create an analysis from a dict (must include ``project_id``) or :class:`AnalysisCreate``
    plus explicit ``project_id`` passed alongside via dict only.

    Performs mesh dependency checks consistent with the HTTP API layer.
    """
    if isinstance(data, dict):
        raw = dict(data)
        pid = raw.pop("project_id", None)
        if pid is None:
            raise ValueError("project_id is required")
        project_id = uuid.UUID(str(pid))
        body = AnalysisCreate.model_validate(raw)
    else:
        raise TypeError(
            "create_analysis(dict) requires a dict with project_id, name, type, and config; "
            "use create_analysis_record for programmatic creation with a UUID.",
        )
    issues = await check_mesh_dependencies(session, body.config)
    if issues:
        raise ValueError("; ".join(issues))
    return await create_analysis_record(
        session,
        project_id=project_id,
        name=body.name,
        analysis_type=body.type,
        config=dict(body.config or {}),
    )


def check_gpu_compatibility(analysis_type: str, config: dict[str, Any] | None = None) -> dict[str, Any]:
    """Return whether the study is a candidate for GPU offload (heuristic)."""
    at = analysis_type.upper()
    solver = (config or {}).get("solver") or {}
    method = str(solver.get("method", "MUMPS")).upper()
    compatible = at in _GPU_COMPATIBLE_TYPES and method in ("PETSC", "MUMPS", "GCPC")
    return {
        "gpu_compatible": compatible,
        "analysis_type": at,
        "solver_method": method,
        "note": "Nonlinear dynamics and modal analyses typically remain CPU-bound in Code_Aster",
    }


async def check_gpu_compatibility_for_analysis(
    session: AsyncSession, analysis_id: uuid.UUID
) -> dict[str, Any]:
    """Load analysis and run :func:`check_gpu_compatibility`."""
    a = await session.get(Analysis, analysis_id)
    if a is None:
        return {"gpu_compatible": False, "error": "analysis not found"}
    return check_gpu_compatibility(a.type, dict(a.config or {}))


__all__ = [
    "available_analysis_types",
    "check_gpu_compatibility",
    "check_gpu_compatibility_for_analysis",
    "check_mesh_dependencies",
    "create_analysis",
    "create_analysis_record",
    "generate_comm_file",
    "get_analysis",
    "get_analysis_schema",
    "list_analysis_types",
    "list_for_project",
    "schema_for_type",
    "validate_analysis",
    "validate_analysis_config",
    "validate_config_for_type",
]
