"""Predefined Code_Aster analysis templates for the Web Code_Aster platform.

Each template bundles metadata, default configuration fragments, and optional
``.comm`` skeleton strings. Use :func:`list_templates`, :func:`get_template`,
and :func:`filter_templates` for discovery.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from typing import Any, Callable

import numpy as np

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class AnalysisTemplate:
    """A named analysis recipe with defaults and an optional comm builder."""

    name: str
    slug: str
    description: str
    analysis_type: str
    required_inputs: tuple[str, ...]
    default_values: dict[str, Any]
    tags: tuple[str, ...] = ()
    comm_builder: Callable[[dict[str, Any]], str] | None = None

    def build_comm(self, overrides: dict[str, Any] | None = None) -> str:
        """Merge *overrides* into defaults and render a ``.comm`` via :class:`CommGenerator`."""
        from aster import comm_generator as cg

        cfg = dict(self.default_values)
        if overrides:
            cfg.update(overrides)
        gen = cg.CommGenerator(self.analysis_type, cfg)
        if self.comm_builder is not None:
            return self.comm_builder(cfg)
        return gen.build()


def _cantilever_comm(cfg: dict[str, Any]) -> str:
    from aster import comm_generator as cg

    base = dict(cfg)
    base.setdefault(
        "boundary_conditions",
        [{"name": "fix", "groups": ["FIX"], "dof": ["DX", "DY", "DZ"]}],
    )
    base.setdefault(
        "loads",
        [{"name": "tip", "type": "force", "values": {"group": "TIP", "fz": -1000.0}}],
    )
    return cg.CommGenerator("MECA_STATIQUE", base).build()


def _plate_hole_comm(cfg: dict[str, Any]) -> str:
    from aster import comm_generator as cg

    base = dict(cfg)
    base.setdefault(
        "boundary_conditions",
        [
            {"name": "sym_x", "groups": ["SYM_X"], "dof": ["DX"]},
            {"name": "sym_y", "groups": ["SYM_Y"], "dof": ["DY"]},
        ],
    )
    base.setdefault(
        "loads",
        [{"name": "pull", "type": "pressure", "values": {"group": "LOAD", "p": 10e6}}],
    )
    return cg.CommGenerator("MECA_STATIQUE", base).build()


def _thermal_cond_comm(cfg: dict[str, Any]) -> str:
    from aster import comm_generator as cg

    base = dict(cfg)
    base.setdefault(
        "boundary_temperatures",
        [{"name": "hot", "groups": ["HOT"], "values": {"TEMP": 400.0}}],
    )
    base.setdefault("heat_sources", [])
    return cg.CommGenerator("THER_LINEAIRE", base).build()


def _modal_beam_comm(cfg: dict[str, Any]) -> str:
    from aster import comm_generator as cg

    base = dict(cfg)
    base.setdefault("num_modes", 10)
    base.setdefault(
        "boundary_conditions",
        [{"name": "fix", "groups": ["FIX"], "dof": ["DX", "DY", "DZ"]}],
    )
    return cg.CommGenerator("CALC_MODES", base).build()


def _contact_blocks_comm(cfg: dict[str, Any]) -> str:
    from aster import comm_generator as cg

    # Contact requires DEFI_CONTACT / advanced comm — emit nonlinear static scaffold
    base = dict(cfg)
    base.setdefault(
        "boundary_conditions",
        [{"name": "fix_lower", "groups": ["LOWER"], "dof": ["DX", "DY", "DZ"]}],
    )
    base.setdefault(
        "loads",
        [{"name": "press", "type": "pressure", "values": {"group": "TOP", "p": 1e6}}],
    )
    return cg.CommGenerator("STAT_NON_LINE", base).build()


def _pressure_vessel_comm(cfg: dict[str, Any]) -> str:
    from aster import comm_generator as cg

    base = dict(cfg)
    base.setdefault("model", {"phenomenon": "MECANIQUE", "modelisation": "AXIS"})
    base.setdefault(
        "loads",
        [{"name": "p_int", "type": "pressure", "values": {"group": "INNER", "p": 2e6}}],
    )
    return cg.CommGenerator("MECA_STATIQUE", base).build()


def _thermo_mech_comm(cfg: dict[str, Any]) -> str:
    from aster import comm_generator as cg

    # Illustrative: thermal solve then mechanical (sequential comm not fully coupled here)
    th = dict(cfg)
    th.setdefault("materials", [{"type": "thermal", "properties": {"lambda": 50.0, "rho_cp": 1e6}}])
    part_a = cg.CommGenerator("THER_LINEAIRE", th).build()
    mech = dict(cfg)
    mech.setdefault(
        "materials",
        [{"type": "elastic", "properties": {"E": 200e9, "nu": 0.3, "rho": 7800.0}}],
    )
    part_b = cg.CommGenerator("MECA_STATIQUE", mech).build()
    return part_a + "\n\n# --- sequential mechanical pass ---\n\n" + part_b


def _bolt_pretension_comm(cfg: dict[str, Any]) -> str:
    from aster import comm_generator as cg

    base = dict(cfg)
    base.setdefault(
        "loads",
        [{"name": "bolt", "type": "force", "values": {"group": "BOLT", "fz": -5000.0}}],
    )
    return cg.CommGenerator("STAT_NON_LINE", base).build()


def _fatigue_comm(cfg: dict[str, Any]) -> str:
    from aster import comm_generator as cg

    base = dict(cfg)
    base.setdefault("time_steps", [0.0, 0.5, 1.0])
    return cg.CommGenerator("STAT_NON_LINE", base).build()


def _buckling_comm(cfg: dict[str, Any]) -> str:
    from aster import comm_generator as cg

    # Linear buckling often uses MACRO_ELAS / MODE_FLAMB — scaffold with modal-like comm
    base = dict(cfg)
    base.setdefault("num_modes", 6)
    return cg.CommGenerator("CALC_MODES", base).build()


TEMPLATES: list[AnalysisTemplate] = [
    AnalysisTemplate(
        name="Cantilever beam (linear static)",
        slug="cantilever_beam",
        description="Fixed root, transverse point load at tip; 3D solid modelization.",
        analysis_type="MECA_STATIQUE",
        required_inputs=("mesh_id",),
        default_values={
            "mesh_id": "00000000-0000-0000-0000-000000000001",
            "model": {"phenomenon": "MECANIQUE", "modelisation": "3D"},
            "materials": [
                {"type": "elastic", "properties": {"E": 210e9, "nu": 0.3, "rho": 7850.0}}
            ],
            "solver": {"method": "MUMPS", "rtol": 1e-8},
        },
        tags=("linear", "static", "beam", "structural"),
        comm_builder=_cantilever_comm,
    ),
    AnalysisTemplate(
        name="Plate with hole (quarter symmetry)",
        slug="plate_hole",
        description="Symmetry BCs on x/y, tension on outer edge.",
        analysis_type="MECA_STATIQUE",
        required_inputs=("mesh_id",),
        default_values={
            "mesh_id": "00000000-0000-0000-0000-000000000002",
            "model": {"phenomenon": "MECANIQUE", "modelisation": "3D"},
            "materials": [
                {"type": "elastic", "properties": {"E": 200e9, "nu": 0.3, "rho": 7800.0}}
            ],
            "solver": {"method": "MUMPS"},
        },
        tags=("linear", "static", "plate", "stress_concentration"),
        comm_builder=_plate_hole_comm,
    ),
    AnalysisTemplate(
        name="Thermal conduction (steady)",
        slug="thermal_steady",
        description="Prescribed temperature on a surface; steady linear thermal.",
        analysis_type="THER_LINEAIRE",
        required_inputs=("mesh_id",),
        default_values={
            "mesh_id": "00000000-0000-0000-0000-000000000003",
            "thermal_model": {"modelisation": "3D"},
            "materials": [{"type": "thermal", "properties": {"lambda": 45.0, "rho_cp": 3.5e6}}],
            "solver": {"method": "MUMPS"},
        },
        tags=("thermal", "steady", "diffusion"),
        comm_builder=_thermal_cond_comm,
    ),
    AnalysisTemplate(
        name="Modal analysis (beam, 10 modes)",
        slug="modal_beam",
        description="Fixed supports; extract first modes.",
        analysis_type="CALC_MODES",
        required_inputs=("mesh_id",),
        default_values={
            "mesh_id": "00000000-0000-0000-0000-000000000004",
            "num_modes": 10,
            "modal_option": "PLUS_PETITE",
            "materials": [
                {"type": "elastic", "properties": {"E": 70e9, "nu": 0.33, "rho": 2700.0}}
            ],
            "solver": {"method": "MUMPS"},
        },
        tags=("modal", "dynamics", "eigen"),
        comm_builder=_modal_beam_comm,
    ),
    AnalysisTemplate(
        name="Contact (two blocks, nonlinear static scaffold)",
        slug="contact_blocks",
        description="Nonlinear static scaffold for frictional contact (extend with DEFI_CONTACT).",
        analysis_type="STAT_NON_LINE",
        required_inputs=("mesh_id",),
        default_values={
            "mesh_id": "00000000-0000-0000-0000-000000000005",
            "time_steps": [0.0, 1.0],
            "materials": [
                {"type": "elastic", "properties": {"E": 200e9, "nu": 0.3, "rho": 7800.0}}
            ],
            "solver": {"method": "MUMPS"},
        },
        tags=("contact", "nonlinear", "static"),
        comm_builder=_contact_blocks_comm,
    ),
    AnalysisTemplate(
        name="Pressure vessel (axisymmetric scaffold)",
        slug="pressure_vessel",
        description="Internal pressure on axisymmetric segment.",
        analysis_type="MECA_STATIQUE",
        required_inputs=("mesh_id",),
        default_values={
            "mesh_id": "00000000-0000-0000-0000-000000000006",
            "materials": [
                {"type": "elastic", "properties": {"E": 200e9, "nu": 0.3, "rho": 7800.0}}
            ],
            "solver": {"method": "MUMPS"},
        },
        tags=("pressure", "axisymmetric", "static"),
        comm_builder=_pressure_vessel_comm,
    ),
    AnalysisTemplate(
        name="Thermo-mechanical (sequential scaffold)",
        slug="thermo_mechanical",
        description="Sequential thermal then mechanical strings (full coupling needs CALC_THERME).",
        analysis_type="THER_LINEAIRE",
        required_inputs=("mesh_id",),
        default_values={
            "mesh_id": "00000000-0000-0000-0000-000000000007",
            "materials": [{"type": "thermal", "properties": {"lambda": 50.0, "rho_cp": 1e6}}],
        },
        tags=("thermal", "mechanical", "multiphysics"),
        comm_builder=_thermo_mech_comm,
    ),
    AnalysisTemplate(
        name="Bolt pretension",
        slug="bolt_pretension",
        description="Nonlinear static with bolt preload approximation.",
        analysis_type="STAT_NON_LINE",
        required_inputs=("mesh_id",),
        default_values={
            "mesh_id": "00000000-0000-0000-0000-000000000008",
            "materials": [
                {"type": "elastic", "properties": {"E": 210e9, "nu": 0.3, "rho": 7850.0}}
            ],
            "time_steps": [0.0, 1.0],
            "solver": {"method": "MUMPS"},
        },
        tags=("bolt", "pretension", "nonlinear"),
        comm_builder=_bolt_pretension_comm,
    ),
    AnalysisTemplate(
        name="Fatigue (cyclic load path)",
        slug="fatigue_cycle",
        description="Nonlinear static with multiple increments for stress history.",
        analysis_type="STAT_NON_LINE",
        required_inputs=("mesh_id",),
        default_values={
            "mesh_id": "00000000-0000-0000-0000-000000000009",
            "materials": [
                {"type": "ecro_line", "properties": {"E": 210e9, "nu": 0.3, "Sy": 355e6, "H": 2e9}}
            ],
            "solver": {"method": "MUMPS"},
        },
        tags=("fatigue", "nonlinear", "plasticity"),
        comm_builder=_fatigue_comm,
    ),
    AnalysisTemplate(
        name="Buckling (eigenvalue scaffold)",
        slug="buckling",
        description="Eigenmode extraction as stand-in for linearized buckling workflow.",
        analysis_type="CALC_MODES",
        required_inputs=("mesh_id",),
        default_values={
            "mesh_id": "00000000-0000-0000-0000-00000000000a",
            "num_modes": 6,
            "materials": [
                {"type": "elastic", "properties": {"E": 210e9, "nu": 0.3, "rho": 7850.0}}
            ],
            "solver": {"method": "MUMPS"},
        },
        tags=("buckling", "stability", "eigen"),
        comm_builder=_buckling_comm,
    ),
]

_REGISTRY: dict[str, AnalysisTemplate] = {t.slug: t for t in TEMPLATES}


def list_templates() -> list[AnalysisTemplate]:
    """Return all registered templates."""
    return list(TEMPLATES)


def get_template(slug: str) -> AnalysisTemplate | None:
    """Lookup template by slug."""
    return _REGISTRY.get(slug)


def filter_templates(
    *,
    tag: str | None = None,
    analysis_type: str | None = None,
    query: str | None = None,
) -> list[AnalysisTemplate]:
    """Filter templates by tag, analysis type, or free-text query (name/description)."""
    out = list(TEMPLATES)
    if analysis_type:
        at = analysis_type.upper()
        out = [t for t in out if t.analysis_type.upper() == at]
    if tag:
        tg = tag.lower()
        out = [t for t in out if tg in {x.lower() for x in t.tags}]
    if query:
        q = query.lower()
        out = [t for t in out if q in t.name.lower() or q in t.description.lower()]
    return out


# String templates for render_from_template in comm_generator (optional extensions)
MECA_STATIQUE_TEMPLATE = """
DEBUT(LANG='EN')
mesh = LIRE_MAILLAGE(FORMAT='MED', UNITE=20)
# template: {mesh_id}
FIN()
""".strip()

THER_LINEAIRE_TEMPLATE = """
DEBUT(LANG='EN')
mesh = LIRE_MAILLAGE(FORMAT='MED', UNITE=20)
# thermal template {mesh_id}
FIN()
""".strip()

CALC_MODES_TEMPLATE = """
DEBUT(LANG='EN')
mesh = LIRE_MAILLAGE(FORMAT='MED', UNITE=20)
# modal template {mesh_id} n={num_modes}
FIN()
""".strip()


def template_defaults_numpy() -> dict[str, np.ndarray]:
    """Example numpy defaults for API tests."""
    return {"load_vector": np.array([0.0, 0.0, -1000.0], dtype=np.float64)}


__all__ = [
    "AnalysisTemplate",
    "CALC_MODES_TEMPLATE",
    "MECA_STATIQUE_TEMPLATE",
    "THER_LINEAIRE_TEMPLATE",
    "TEMPLATES",
    "filter_templates",
    "get_template",
    "list_templates",
    "template_defaults_numpy",
]
