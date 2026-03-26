"""Code_Aster catalog API: commands, element types, phenomenology, and templates."""

from __future__ import annotations

import logging
from typing import Any

from fastapi import APIRouter, HTTPException, Query

from aster.catalog_parser import CatalogParser, CommandSpec, KeywordSpec, get_global_catalog_parser

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/catalog", tags=["catalog"])

_ELEMENT_TYPES: list[dict[str, Any]] = [
    {"name": "SEG2", "dimension": 1, "dofs": ["DX", "DY", "DZ"], "notes": "2-node bar / truss"},
    {"name": "SEG3", "dimension": 1, "dofs": ["DX", "DY", "DZ"], "notes": "3-node bar"},
    {"name": "TRIA3", "dimension": 2, "dofs": ["DX", "DY", "DZ"], "notes": "3-node membrane / shell"},
    {"name": "TRIA6", "dimension": 2, "dofs": ["DX", "DY", "DZ"], "notes": "6-node membrane / shell"},
    {"name": "QUAD4", "dimension": 2, "dofs": ["DX", "DY", "DZ"], "notes": "4-node shell"},
    {"name": "QUAD8", "dimension": 2, "dofs": ["DX", "DY", "DZ"], "notes": "8-node shell"},
    {"name": "QUAD9", "dimension": 2, "dofs": ["DX", "DY", "DZ"], "notes": "9-node shell"},
    {"name": "TET4", "dimension": 3, "dofs": ["DX", "DY", "DZ"], "notes": "4-node tetrahedron"},
    {"name": "TET10", "dimension": 3, "dofs": ["DX", "DY", "DZ"], "notes": "10-node tetrahedron"},
    {"name": "HEX8", "dimension": 3, "dofs": ["DX", "DY", "DZ"], "notes": "8-node hexahedron"},
    {"name": "HEX20", "dimension": 3, "dofs": ["DX", "DY", "DZ"], "notes": "20-node hexahedron"},
    {"name": "HEX27", "dimension": 3, "dofs": ["DX", "DY", "DZ"], "notes": "27-node hexahedron"},
    {"name": "PENTA6", "dimension": 3, "dofs": ["DX", "DY", "DZ"], "notes": "6-node wedge"},
    {"name": "PENTA15", "dimension": 3, "dofs": ["DX", "DY", "DZ"], "notes": "15-node wedge"},
    {"name": "PYRAM5", "dimension": 3, "dofs": ["DX", "DY", "DZ"], "notes": "5-node pyramid"},
    {"name": "POU_D_T", "dimension": 1, "dofs": ["DX", "DY", "DZ", "DRX", "DRY", "DRZ"], "notes": "Euler–Bernoulli beam"},
    {"name": "POU_D_TGM", "dimension": 1, "dofs": ["DX", "DY", "DZ", "DRX", "DRY", "DRZ"], "notes": "Timoshenko beam"},
    {"name": "DKT", "dimension": 2, "dofs": ["DX", "DY", "DZ", "DRX", "DRY", "DRZ"], "notes": "Discrete Kirchhoff triangle shell"},
    {"name": "COQUE_3D", "dimension": 2, "dofs": ["DX", "DY", "DZ", "DRX", "DRY", "DRZ"], "notes": "Thick shell"},
]

_MATERIAL_BEHAVIORS: list[dict[str, Any]] = [
    {"name": "ELAS", "family": "elastic", "description": "Isotropic linear elasticity"},
    {"name": "ELAS_ORTH", "family": "elastic", "description": "Orthotropic elasticity"},
    {"name": "ELAS_FO", "family": "elastic", "description": "Elasticity defined on fibers"},
    {"name": "ECRO_LINE", "family": "plastic", "description": "1D linear isotropic hardening"},
    {"name": "ECRO_PUIS", "family": "plastic", "description": "Power-law isotropic hardening"},
    {"name": "RUPT_FRAG", "family": "damage", "description": "Fragile rupture"},
    {"name": "LEMAITRE", "family": "damage", "description": "Lemaitre ductile damage"},
    {"name": "CIN2_CHML", "family": "visco", "description": "Generalized Maxwell chains"},
    {"name": "THER", "family": "thermal", "description": "Isotropic thermal conductivity"},
    {"name": "THER_ORTH", "family": "thermal", "description": "Orthotropic thermal conductivity"},
    {"name": "THER_NL", "family": "thermal", "description": "Nonlinear thermal properties"},
    {"name": "HYPER", "family": "hyperelastic", "description": "Hyperelastic potentials"},
    {"name": "ENDO_SCALAIRE", "family": "damage", "description": "Scalar isotropic damage"},
]

_PHENOMENA: list[dict[str, Any]] = [
    {
        "code": "MECANIQUE",
        "label": "Mechanics",
        "description": "Displacement-based mechanical equilibrium and dynamics.",
    },
    {
        "code": "THERMIQUE",
        "label": "Thermal",
        "description": "Heat conduction and enthalpy-based thermal problems.",
    },
    {
        "code": "ACOUSTIQUE",
        "label": "Acoustics",
        "description": "Helmholtz / transient acoustic pressure fields.",
    },
    {
        "code": "ELECTRO_MAGNETIQUE",
        "label": "Electromagnetics",
        "description": "Low-frequency electromagnetics (subset of operators).",
    },
]


def _parser() -> CatalogParser:
    return get_global_catalog_parser()


def _keyword_to_dict(k: KeywordSpec) -> dict[str, Any]:
    return {
        "name": k.name,
        "kind": k.kind,
        "value_type": k.value_type,
        "required": k.required,
        "default": k.default,
        "validators": list(k.validators),
        "doc": k.doc,
    }


def _command_summary(spec: CommandSpec) -> dict[str, Any]:
    return {
        "name": spec.name,
        "category": spec.category,
        "keyword_count": len(spec.keywords),
        "source_file": spec.source_file,
        "raw_doc": spec.raw_doc,
    }


@router.get("/commands")
async def list_commands() -> dict[str, Any]:
    """List all parsed commands with brief descriptions."""
    p = _parser()
    cmds = p.parse_all()
    items = []
    for spec in sorted(cmds.values(), key=lambda s: s.name):
        desc = (spec.raw_doc or "").strip().splitlines()[0] if spec.raw_doc else ""
        items.append(
            {
                "name": spec.name,
                "category": spec.category,
                "description": desc or f"Code_Aster operator {spec.name}",
                "source_file": spec.source_file,
            }
        )
    return {"count": len(items), "commands": items}


@router.get("/commands/{name}")
async def get_command_schema(name: str) -> dict[str, Any]:
    """Return keyword schema for a command."""
    p = _parser()
    spec = p.parse_all().get(name) or p.parse_command(name)
    if spec is None:
        raise HTTPException(status_code=404, detail=f"Command '{name}' not found in catalog")
    schema = p.get_schema(name)
    return {
        "name": spec.name,
        "category": spec.category,
        "keywords": [_keyword_to_dict(k) for k in spec.keywords],
        "json_schema": schema,
        "source_file": spec.source_file,
        "raw_doc": spec.raw_doc,
    }


@router.get("/search")
async def search_commands(q: str = Query(..., min_length=1), limit: int = 50) -> dict[str, Any]:
    """Search commands by substring in name or raw documentation."""
    p = _parser()
    p.parse_all()
    ql = q.strip().lower()
    hits: list[CommandSpec] = []
    for spec in sorted(p.parse_all().values(), key=lambda s: s.name):
        if ql in spec.name.lower():
            hits.append(spec)
            continue
        doc = (spec.raw_doc or "").lower()
        if doc and ql in doc:
            hits.append(spec)
        if len(hits) >= limit:
            break
    return {
        "query": q,
        "count": len(hits),
        "results": [_command_summary(s) for s in hits],
    }


@router.get("/commands/{name}/template")
async def get_command_template(name: str) -> dict[str, Any]:
    """Return a minimal ``.comm`` template invoking the command."""
    p = _parser()
    spec = p.parse_all().get(name) or p.parse_command(name)
    if spec is None:
        raise HTTPException(status_code=404, detail=f"Command '{name}' not found")
    lines = [
        "DEBUT(LANG='EN')",
        f"# Template skeleton for {spec.name}",
        f"# Category: {spec.category}",
        f"cmd = {spec.name}(",
    ]
    for kw in spec.keywords[:12]:
        if kw.required:
            lines.append(f"    {kw.name}=<value>,  # {kw.value_type}")
        else:
            lines.append(f"    # {kw.name}={kw.default!r},  # optional ({kw.value_type})")
    lines.append(")")
    lines.append("FIN()")
    comm = "\n".join(lines)
    return {"name": name, "comm": comm}


@router.get("/element-types")
async def list_element_types() -> dict[str, Any]:
    """Supported finite element technologies with primary DOFs."""
    return {"count": len(_ELEMENT_TYPES), "element_types": _ELEMENT_TYPES}


@router.get("/material-behaviors")
async def list_material_behaviors() -> dict[str, Any]:
    """Available constitutive behavior keywords (subset)."""
    return {"count": len(_MATERIAL_BEHAVIORS), "behaviors": _MATERIAL_BEHAVIORS}


@router.get("/phenomena")
async def list_phenomena() -> dict[str, Any]:
    """Phenomena codes for ``AFFE_MODELE`` / catalog browsing."""
    return {"count": len(_PHENOMENA), "phenomena": _PHENOMENA}


__all__ = ["router"]
