"""Project/analysis validation with structured errors and warnings."""

from __future__ import annotations

import logging
import uuid
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from models.database import Analysis, Material, Mesh, Project

logger = logging.getLogger(__name__)


class Severity(str, Enum):
    ERROR = "error"
    WARNING = "warning"
    INFO = "info"


@dataclass
class ValidationIssue:
    """Single validation finding."""

    code: str
    message: str
    severity: Severity = Severity.ERROR
    context: dict[str, Any] = field(default_factory=dict)


@dataclass
class ValidationResult:
    """Aggregate validation outcome."""

    ok: bool
    errors: list[ValidationIssue] = field(default_factory=list)
    warnings: list[ValidationIssue] = field(default_factory=list)

    def add_error(self, code: str, message: str, **ctx: Any) -> None:
        self.errors.append(ValidationIssue(code, message, Severity.ERROR, dict(ctx)))
        self.ok = False

    def add_warning(self, code: str, message: str, **ctx: Any) -> None:
        self.warnings.append(ValidationIssue(code, message, Severity.WARNING, dict(ctx)))


async def validate_project_completeness(session: AsyncSession, project_id: uuid.UUID) -> ValidationResult:
    """Ensure project has at least one mesh and one material when analyses exist."""
    res = ValidationResult(ok=True)
    proj = await session.get(Project, project_id)
    if proj is None:
        res.add_error("project_missing", "Project not found", project_id=str(project_id))
        return res
    meshes = (await session.execute(select(Mesh).where(Mesh.project_id == project_id))).scalars().all()
    materials = (
        await session.execute(select(Material).where(Material.project_id == project_id))
    ).scalars().all()
    analyses = (
        await session.execute(select(Analysis).where(Analysis.project_id == project_id))
    ).scalars().all()
    if analyses and not meshes:
        res.add_error("mesh_missing", "Analyses exist but no mesh uploaded for project")
    if analyses and not materials:
        res.add_warning("material_missing", "Analyses exist but no project materials defined")
    if not analyses:
        res.add_warning("no_analyses", "Project has no analyses yet")
    return res


def validate_mesh_material_compatibility(mesh_id: uuid.UUID, materials: list[dict[str, Any]]) -> ValidationResult:
    """Check coarse compatibility between element technology and material models."""
    res = ValidationResult(ok=True)
    if not materials:
        res.add_warning("no_materials", "No materials supplied for compatibility check", mesh_id=str(mesh_id))
        return res
    for m in materials:
        mtype = str(m.get("type", "")).lower()
        if mtype in ("elastic", "elastique", "linear_elastic"):
            continue
        if mtype in ("plastic", "von_mises", "creep"):
            res.add_warning(
                "advanced_material",
                f"Material '{m.get('name')}' may require specific element formulations",
                material=str(m.get("name")),
            )
    return res


def validate_bc_groups(bcs: list[dict[str, Any]], mesh_id: uuid.UUID, mesh_groups: set[str]) -> ValidationResult:
    """Verify boundary condition groups exist on mesh."""
    res = ValidationResult(ok=True)
    for bc in bcs:
        groups = bc.get("groups") or []
        for g in groups:
            if str(g) not in mesh_groups:
                res.add_error(
                    "bc_group_missing",
                    f"Boundary condition references unknown group '{g}'",
                    mesh_id=str(mesh_id),
                    group=str(g),
                )
    return res


def validate_load_groups(loads: list[dict[str, Any]], mesh_id: uuid.UUID, mesh_groups: set[str]) -> ValidationResult:
    """Verify load definitions reference existing groups."""
    res = ValidationResult(ok=True)
    for ld in loads:
        g = ld.get("values", {}).get("group") or ld.get("group")
        if g and str(g) not in mesh_groups:
            res.add_error(
                "load_group_missing",
                f"Load references unknown group '{g}'",
                mesh_id=str(mesh_id),
                group=str(g),
            )
    return res


async def validate_analysis_prerequisites(session: AsyncSession, analysis_id: uuid.UUID) -> ValidationResult:
    """Full readiness check for an analysis definition."""
    res = ValidationResult(ok=True)
    a = await session.get(Analysis, analysis_id)
    if a is None:
        res.add_error("analysis_missing", "Analysis not found", analysis_id=str(analysis_id))
        return res
    cfg = dict(a.config or {})
    mesh_id_raw = cfg.get("mesh_id")
    if not mesh_id_raw:
        res.add_error("mesh_id_missing", "Analysis config missing mesh_id")
        return res
    try:
        mid = uuid.UUID(str(mesh_id_raw))
    except ValueError:
        res.add_error("mesh_id_invalid", "mesh_id is not a valid UUID")
        return res
    mesh = await session.get(Mesh, mid)
    if mesh is None:
        res.add_error("mesh_not_found", "Referenced mesh does not exist", mesh_id=str(mid))
        return res
    if mesh.project_id != a.project_id:
        res.add_error("mesh_project_mismatch", "Mesh does not belong to analysis project")
    meta = dict(mesh.mesh_metadata or {})
    groups = set(str(x) for x in meta.get("groups", []))
    bcs = list(cfg.get("boundary_conditions", []))
    loads = list(cfg.get("loads", []))
    bc_res = validate_bc_groups(bcs, mid, groups)
    ld_res = validate_load_groups(loads, mid, groups)
    res.errors.extend(bc_res.errors + ld_res.errors)
    if bc_res.errors or ld_res.errors:
        res.ok = False
    proj_check = await validate_project_completeness(session, a.project_id)
    res.warnings.extend(proj_check.warnings)
    if not proj_check.ok:
        res.errors.extend(proj_check.errors)
        res.ok = False
    return res


def validate_solver_compatibility(solver_type: str, analysis_type: str) -> ValidationResult:
    """Check solver family vs analysis family (heuristic)."""
    res = ValidationResult(ok=True)
    st = solver_type.upper()
    at = analysis_type.upper()
    if at in ("THER_LINEAIRE", "THERMIQUE") and st in ("MUMPS", "PETSC", "MULT_FRONT"):
        return res
    if at in ("MECA_STATIQUE", "STAT_NON_LINE", "DYNA_NON_LINE") and st in ("MUMPS", "PETSC", "LDLT"):
        return res
    if at.startswith("CALC") and st in ("MUMPS", "PETSC"):
        return res
    res.add_warning(
        "solver_may_be_suboptimal",
        f"Solver {solver_type} may not be ideal for {analysis_type}",
        solver=st,
        analysis=at,
    )
    return res


def summarize_for_api(result: ValidationResult) -> dict[str, Any]:
    """Serialize :class:`ValidationResult` for JSON responses."""
    return {
        "ok": result.ok,
        "errors": [
            {"code": e.code, "message": e.message, "severity": e.severity.value, "context": e.context}
            for e in result.errors
        ],
        "warnings": [
            {"code": w.code, "message": w.message, "severity": w.severity.value, "context": w.context}
            for w in result.warnings
        ],
    }


__all__ = [
    "Severity",
    "ValidationIssue",
    "ValidationResult",
    "validate_project_completeness",
    "validate_mesh_material_compatibility",
    "validate_bc_groups",
    "validate_load_groups",
    "validate_analysis_prerequisites",
    "validate_solver_compatibility",
    "summarize_for_api",
]
