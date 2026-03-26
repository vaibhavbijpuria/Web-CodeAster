"""Extended Code_Aster analysis type catalog, validation, and default configurations.

This module defines a high-level taxonomy aligned with common Code_Aster study families
(MECA_STATIQUE, THER_LINEAIRE, CALC_MODES, …) and maps them to required model inputs,
solver families, typical output fields, GPU suitability, and illustrative ``.comm`` snippets.

The registry is intentionally decoupled from HTTP layers so it can be reused by the API,
job runner, and documentation generators.
"""

from __future__ import annotations

import logging
import uuid
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable, Final

logger = logging.getLogger(__name__)


class AnalysisType(str, Enum):
    """Primary analysis families supported by the Web Code_Aster stack."""

    LINEAR_STATIC = "LINEAR_STATIC"
    THERMAL_STEADY = "THERMAL_STEADY"
    THERMAL_TRANSIENT = "THERMAL_TRANSIENT"
    MODAL = "MODAL"
    NONLINEAR_STATIC = "NONLINEAR_STATIC"
    NONLINEAR_DYNAMIC = "NONLINEAR_DYNAMIC"
    BUCKLING = "BUCKLING"
    HARMONIC_RESPONSE = "HARMONIC_RESPONSE"
    FATIGUE = "FATIGUE"
    THERMO_MECHANICAL = "THERMO_MECHANICAL"


# Maps extended enum values to Code_Aster ``CommGenerator`` analysis_type strings.
ASTER_COMM_TYPE: dict[AnalysisType, str] = {
    AnalysisType.LINEAR_STATIC: "MECA_STATIQUE",
    AnalysisType.THERMAL_STEADY: "THER_LINEAIRE",
    AnalysisType.THERMAL_TRANSIENT: "THER_LINEAIRE",
    AnalysisType.MODAL: "CALC_MODES",
    AnalysisType.NONLINEAR_STATIC: "STAT_NON_LINE",
    AnalysisType.NONLINEAR_DYNAMIC: "DYNA_NON_LINE",
    AnalysisType.BUCKLING: "MECA_STATIQUE",
    AnalysisType.HARMONIC_RESPONSE: "MECA_STATIQUE",
    AnalysisType.FATIGUE: "STAT_NON_LINE",
    AnalysisType.THERMO_MECHANICAL: "MECA_STATIQUE",
}


@dataclass(frozen=True, slots=True)
class AnalysisTypeSpec:
    """Rich metadata for one analysis family."""

    type: AnalysisType
    name: str
    description: str
    required_inputs: dict[str, bool]
    solver_options: list[str]
    output_fields: list[str]
    gpu_compatible: bool
    comm_sequence: str
    aster_comm_alias: str | None = None

    def resolved_comm_type(self) -> str:
        return self.aster_comm_alias or ASTER_COMM_TYPE.get(self.type, "MECA_STATIQUE")


def _seq_linear_static() -> str:
    return "\n".join(
        [
            "DEBUT(LANG='EN')",
            "mesh = LIRE_MAILLAGE(FORMAT='MED', UNITE=20)",
            "mod = AFFE_MODELE(MAILLAGE=mesh, AFFE=_F(TOUT='OUI', PHENOMENE='MECANIQUE', MODELISATION='3D'))",
            "mater = DEFI_MATERIAU(ELAS=_F(E=2.1e11, NU=0.3, RHO=7800))",
            "chmat = AFFE_MATERIAU(MAILLAGE=mesh, AFFE=_F(TOUT='OUI', MATER=mater))",
            "encast = AFFE_CHAR_MECA(MODELE=mod, DDL_IMPO=_F(GROUP_NO='FIX', DX=0, DY=0, DZ=0))",
            "charge = AFFE_CHAR_MECA(MODELE=mod, FORCE_NODALE=_F(GROUP_NO='LOAD', FZ=-1000))",
            "res = MECA_STATIQUE(MODELE=mod, CHAM_MATER=chmat, EXCIT=(_F(CHARGE=encast), _F(CHARGE=charge)), SOLVEUR=_F(METHODE='MUMPS'))",
            "res = CALC_CHAMP(reuse={res: res}, MODELE=mod, CHAM_MATER=chmat, CONTRAINTE=('SIGM',), DEFORMATION=('EPSI',))",
            "IMPR_RESU(FORMAT='MED', UNITE=80, RESU=_F(RESULTAT=res, NOM_CHAM='DEPL'))",
            "FIN()",
        ]
    )


def _seq_thermal_steady() -> str:
    return "\n".join(
        [
            "DEBUT(LANG='EN')",
            "mesh = LIRE_MAILLAGE(FORMAT='MED', UNITE=20)",
            "mod_t = AFFE_MODELE(MAILLAGE=mesh, AFFE=_F(TOUT='OUI', PHENOMENE='THERMIQUE', MODELISATION='3D'))",
            "mater_t = DEFI_MATERIAU(THER=_F(LAMBDA=50, RHO_CP=1e6))",
            "chmat_t = AFFE_MATERIAU(MAILLAGE=mesh, AFFE=_F(TOUT='OUI', MATER=mater_t))",
            "char_ther = AFFE_CHAR_THER(MODELE=mod_t, TEMP_IMPO=_F(GROUP_NO='WALL', TEMP=300), FLUX_REP=_F(GROUP_MA='SURF', FLUN=1000))",
            "res_t = THER_LINEAIRE(MODELE=mod_t, CHAM_MATER=chmat_t, EXCIT=(_F(CHARGE=char_ther),), SOLVEUR=_F(METHODE='MUMPS'))",
            "IMPR_RESU(FORMAT='MED', UNITE=80, RESU=_F(RESULTAT=res_t, NOM_CHAM='TEMP'))",
            "FIN()",
        ]
    )


def _seq_modal() -> str:
    return "\n".join(
        [
            "DEBUT(LANG='EN')",
            "mesh = LIRE_MAILLAGE(FORMAT='MED', UNITE=20)",
            "mod = AFFE_MODELE(MAILLAGE=mesh, AFFE=_F(TOUT='OUI', PHENOMENE='MECANIQUE', MODELISATION='3D'))",
            "mater = DEFI_MATERIAU(ELAS=_F(E=2.1e11, NU=0.3, RHO=7800))",
            "chmat = AFFE_MATERIAU(MAILLAGE=mesh, AFFE=_F(TOUT='OUI', MATER=mater))",
            "encast = AFFE_CHAR_MECA(MODELE=mod, DDL_IMPO=_F(GROUP_NO='FIX', DX=0, DY=0, DZ=0))",
            "modes = CALC_MODES(OPTION='PLUS_PETITE', CALC_FREQ=_F(NMAX_MODE=10), SOLVEUR=_F(METHODE='MUMPS'))",
            "IMPR_RESU(FORMAT='MED', UNITE=80, RESU=_F(RESULTAT=modes, NOM_CHAM='DEPL'))",
            "FIN()",
        ]
    )


def _seq_nonlinear_static() -> str:
    return "\n".join(
        [
            "DEBUT(LANG='EN')",
            "mesh = LIRE_MAILLAGE(FORMAT='MED', UNITE=20)",
            "mod = AFFE_MODELE(MAILLAGE=mesh, AFFE=_F(TOUT='OUI', PHENOMENE='MECANIQUE', MODELISATION='3D'))",
            "mater = DEFI_MATERIAU(ELAS=_F(E=2.1e11, NU=0.3), ECRO_LINE=_F(SY=250e6, H=1e9))",
            "chmat = AFFE_MATERIAU(MAILLAGE=mesh, AFFE=_F(TOUT='OUI', MATER=mater))",
            "encast = AFFE_CHAR_MECA(MODELE=mod, DDL_IMPO=_F(GROUP_NO='FIX', DX=0, DY=0, DZ=0))",
            "charge = AFFE_CHAR_MECA(MODELE=mod, FORCE_NODALE=_F(GROUP_NO='LOAD', FZ=-5000))",
            "list_inst = DEFI_LIST_REEL(DEBUT=0.0, INTERVALLE=_F(JUSQU_A=1.0, PAS=0.1))",
            "res_nl = STAT_NON_LINE(MODELE=mod, CHAM_MATER=chmat, INCREMENT=_F(LIST_INST=list_inst), EXCIT=(_F(CHARGE=encast), _F(CHARGE=charge)), COMPORTEMENT=_F(RELATION='VMIS_ISOT_LINE', TOUT='OUI'), SOLVEUR=_F(METHODE='MUMPS'))",
            "IMPR_RESU(FORMAT='MED', UNITE=80, RESU=_F(RESULTAT=res_nl, NOM_CHAM='DEPL'))",
            "FIN()",
        ]
    )


def _seq_dynamic() -> str:
    return "\n".join(
        [
            "DEBUT(LANG='EN')",
            "mesh = LIRE_MAILLAGE(FORMAT='MED', UNITE=20)",
            "mod = AFFE_MODELE(MAILLAGE=mesh, AFFE=_F(TOUT='OUI', PHENOMENE='MECANIQUE', MODELISATION='3D'))",
            "mater = DEFI_MATERIAU(ELAS=_F(E=2.1e11, NU=0.3, RHO=7800))",
            "chmat = AFFE_MATERIAU(MAILLAGE=mesh, AFFE=_F(TOUT='OUI', MATER=mater))",
            "encast = AFFE_CHAR_MECA(MODELE=mod, DDL_IMPO=_F(GROUP_NO='FIX', DX=0, DY=0, DZ=0))",
            "charge = AFFE_CHAR_MECA(MODELE=mod, FORCE_NODALE=_F(GROUP_NO='LOAD', FZ=-1000))",
            "list_inst = DEFI_LIST_REEL(DEBUT=0.0, INTERVALLE=_F(JUSQU_A=0.5, PAS=0.001))",
            "res_dn = DYNA_NON_LINE(MODELE=mod, CHAM_MATER=chmat, EXCIT=(_F(CHARGE=encast), _F(CHARGE=charge)), INCREMENT=_F(LIST_INST=list_inst), SCHEMA_TEMPS=_F(SCHEMA='NEWMARK'), SOLVEUR=_F(METHODE='MUMPS'))",
            "IMPR_RESU(FORMAT='MED', UNITE=80, RESU=_F(RESULTAT=res_dn, NOM_CHAM='DEPL'))",
            "FIN()",
        ]
    )


def _seq_buckling() -> str:
    return "\n".join(
        [
            "DEBUT(LANG='EN')",
            "# Linear pre-stress + stability (MACR_ELEM / MODE_FLAMB illustrative)",
            "mesh = LIRE_MAILLAGE(FORMAT='MED', UNITE=20)",
            "mod = AFFE_MODELE(MAILLAGE=mesh, AFFE=_F(TOUT='OUI', PHENOMENE='MECANIQUE', MODELISATION='3D'))",
            "mater = DEFI_MATERIAU(ELAS=_F(E=2.1e11, NU=0.3))",
            "chmat = AFFE_MATERIAU(MAILLAGE=mesh, AFFE=_F(TOUT='OUI', MATER=mater))",
            "charge = AFFE_CHAR_MECA(MODELE=mod, FORCE_NODALE=_F(GROUP_NO='TOP', FZ=-1))",
            "res_lin = MECA_STATIQUE(MODELE=mod, CHAM_MATER=chmat, EXCIT=(_F(CHARGE=charge),), SOLVEUR=_F(METHODE='MUMPS'))",
            "# Follow with stability / buckling operator appropriate to your model (MODE_FLAMB, …)",
            "FIN()",
        ]
    )


def _seq_harmonic() -> str:
    return "\n".join(
        [
            "DEBUT(LANG='EN')",
            "# Harmonic / dynamic response — DYNA_VIBRA / COMB_SISM depending on study",
            "mesh = LIRE_MAILLAGE(FORMAT='MED', UNITE=20)",
            "mod = AFFE_MODELE(MAILLAGE=mesh, AFFE=_F(TOUT='OUI', PHENOMENE='MECANIQUE', MODELISATION='3D'))",
            "mater = DEFI_MATERIAU(ELAS=_F(E=2.1e11, NU=0.3, RHO=7800))",
            "chmat = AFFE_MATERIAU(MAILLAGE=mesh, AFFE=_F(TOUT='OUI', MATER=mater))",
            "# EXCIT harmonique, listes de fréquences, amortissement …",
            "FIN()",
        ]
    )


def _seq_fatigue() -> str:
    return "\n".join(
        [
            "DEBUT(LANG='EN')",
            "# Fatigue post-processing typically chains multiple STAT_NON_LINE / cycles",
            "mesh = LIRE_MAILLAGE(FORMAT='MED', UNITE=20)",
            "mod = AFFE_MODELE(MAILLAGE=mesh, AFFE=_F(TOUT='OUI', PHENOMENE='MECANIQUE', MODELISATION='3D'))",
            "mater = DEFI_MATERIAU(ELAS=_F(E=2.1e11, NU=0.3), ECRO_LINE=_F(SY=250e6, H=1e9))",
            "chmat = AFFE_MATERIAU(MAILLAGE=mesh, AFFE=_F(TOUT='OUI', MATER=mater))",
            "# … load cycles, CALC_FATIGUE / POST_ELEM depending on material law …",
            "FIN()",
        ]
    )


def _seq_thermo_mech() -> str:
    return "\n".join(
        [
            "DEBUT(LANG='EN')",
            "# Coupled THERMIQUE + MECANIQUE — PROJ_CHAMP / fields exchange",
            "mesh = LIRE_MAILLAGE(FORMAT='MED', UNITE=20)",
            "mod_m = AFFE_MODELE(MAILLAGE=mesh, AFFE=_F(TOUT='OUI', PHENOMENE='MECANIQUE', MODELISATION='3D'))",
            "mod_t = AFFE_MODELE(MAILLAGE=mesh, AFFE=_F(TOUT='OUI', PHENOMENE='THERMIQUE', MODELISATION='3D'))",
            "# Thermal solve then mechanical with thermal strain …",
            "FIN()",
        ]
    )


def _seq_thermal_transient() -> str:
    return "\n".join(
        [
            "DEBUT(LANG='EN')",
            "mesh = LIRE_MAILLAGE(FORMAT='MED', UNITE=20)",
            "mod_t = AFFE_MODELE(MAILLAGE=mesh, AFFE=_F(TOUT='OUI', PHENOMENE='THERMIQUE', MODELISATION='3D'))",
            "mater_t = DEFI_MATERIAU(THER=_F(LAMBDA=50, RHO_CP=1e6))",
            "chmat_t = AFFE_MATERIAU(MAILLAGE=mesh, AFFE=_F(TOUT='OUI', MATER=mater_t))",
            "list_inst = DEFI_LIST_REEL(DEBUT=0.0, INTERVALLE=_F(JUSQU_A=100, PAS=1.0))",
            "char_ther = AFFE_CHAR_THER(MODELE=mod_t, TEMP_IMPO=_F(GROUP_NO='WALL', TEMP=300))",
            "res_t = THER_NON_LINE(MODELE=mod_t, CHAM_MATER=chmat_t, INCREMENT=_F(LIST_INST=list_inst), EXCIT=(_F(CHARGE=char_ther),), SOLVEUR=_F(METHODE='MUMPS'))",
            "IMPR_RESU(FORMAT='MED', UNITE=80, RESU=_F(RESULTAT=res_t, NOM_CHAM='TEMP'))",
            "FIN()",
        ]
    )


_SPECS: dict[AnalysisType, AnalysisTypeSpec] = {
    AnalysisType.LINEAR_STATIC: AnalysisTypeSpec(
        type=AnalysisType.LINEAR_STATIC,
        name="Linear static (MECA_STATIQUE)",
        description="Small-displacement linear elasticity with prescribed loads and constraints.",
        required_inputs={
            "mesh": True,
            "materials": True,
            "boundary_conditions": True,
            "loads": True,
        },
        solver_options=["MUMPS", "LDLT", "GCPC", "PETSC"],
        output_fields=["DEPL", "SIGM_NOEU", "EPSI", "REAC_NODA"],
        gpu_compatible=True,
        comm_sequence=_seq_linear_static(),
    ),
    AnalysisType.THERMAL_STEADY: AnalysisTypeSpec(
        type=AnalysisType.THERMAL_STEADY,
        name="Steady-state thermal (THER_LINEAIRE)",
        description="Linear Fourier conduction with temperature / flux / convection BCs.",
        required_inputs={
            "mesh": True,
            "materials": True,
            "boundary_conditions": False,
            "loads": False,
        },
        solver_options=["MUMPS", "LDLT", "GCPC"],
        output_fields=["TEMP", "FLUX_NOEU", "FLUX_ELGA"],
        gpu_compatible=True,
        comm_sequence=_seq_thermal_steady(),
    ),
    AnalysisType.THERMAL_TRANSIENT: AnalysisTypeSpec(
        type=AnalysisType.THERMAL_TRANSIENT,
        name="Transient thermal",
        description="Time-dependent thermal diffusion with capacity term.",
        required_inputs={
            "mesh": True,
            "materials": True,
            "boundary_conditions": True,
            "loads": False,
        },
        solver_options=["MUMPS", "GCPC"],
        output_fields=["TEMP", "FLUX_NOEU"],
        gpu_compatible=False,
        comm_sequence=_seq_thermal_transient(),
    ),
    AnalysisType.MODAL: AnalysisTypeSpec(
        type=AnalysisType.MODAL,
        name="Modal analysis (CALC_MODES)",
        description="Natural frequencies and mode shapes.",
        required_inputs={
            "mesh": True,
            "materials": True,
            "boundary_conditions": True,
            "loads": False,
        },
        solver_options=["MUMPS", "LDLT"],
        output_fields=["DEPL", "FREQ", "MASS_GENE"],
        gpu_compatible=True,
        comm_sequence=_seq_modal(),
    ),
    AnalysisType.NONLINEAR_STATIC: AnalysisTypeSpec(
        type=AnalysisType.NONLINEAR_STATIC,
        name="Nonlinear static (STAT_NON_LINE)",
        description="Material and/or geometric nonlinearities with load increments.",
        required_inputs={
            "mesh": True,
            "materials": True,
            "boundary_conditions": True,
            "loads": True,
        },
        solver_options=["MUMPS", "NEWTON_KRYLOV"],
        output_fields=["DEPL", "VARI_NOEU", "SIGM_NOEU"],
        gpu_compatible=False,
        comm_sequence=_seq_nonlinear_static(),
    ),
    AnalysisType.NONLINEAR_DYNAMIC: AnalysisTypeSpec(
        type=AnalysisType.NONLINEAR_DYNAMIC,
        name="Nonlinear dynamics (DYNA_NON_LINE)",
        description="Transient implicit dynamics with time integration.",
        required_inputs={
            "mesh": True,
            "materials": True,
            "boundary_conditions": True,
            "loads": True,
        },
        solver_options=["MUMPS", "PETSC"],
        output_fields=["DEPL", "VITE", "ACCE", "SIGM_NOEU"],
        gpu_compatible=False,
        comm_sequence=_seq_dynamic(),
    ),
    AnalysisType.BUCKLING: AnalysisTypeSpec(
        type=AnalysisType.BUCKLING,
        name="Linear buckling / stability",
        description="Stability under compressive loading (eigenvalue buckling).",
        required_inputs={
            "mesh": True,
            "materials": True,
            "boundary_conditions": True,
            "loads": True,
        },
        solver_options=["MUMPS", "LDLT"],
        output_fields=["DEPL", "MODE_FLAMB"],
        gpu_compatible=False,
        comm_sequence=_seq_buckling(),
    ),
    AnalysisType.HARMONIC_RESPONSE: AnalysisTypeSpec(
        type=AnalysisType.HARMONIC_RESPONSE,
        name="Harmonic response",
        description="Frequency-domain or steady-state harmonic structural response.",
        required_inputs={
            "mesh": True,
            "materials": True,
            "boundary_conditions": True,
            "loads": True,
        },
        solver_options=["MUMPS", "MUMPS_COMPLEX"],
        output_fields=["DEPL", "SIGM_NOEU"],
        gpu_compatible=False,
        comm_sequence=_seq_harmonic(),
    ),
    AnalysisType.FATIGUE: AnalysisTypeSpec(
        type=AnalysisType.FATIGUE,
        name="Fatigue (cycle-based)",
        description="Stress/strain histories for damage or fatigue post-processing.",
        required_inputs={
            "mesh": True,
            "materials": True,
            "boundary_conditions": True,
            "loads": True,
        },
        solver_options=["MUMPS"],
        output_fields=["SIGM_NOEU", "EPSI", "VARI_NOEU"],
        gpu_compatible=False,
        comm_sequence=_seq_fatigue(),
    ),
    AnalysisType.THERMO_MECHANICAL: AnalysisTypeSpec(
        type=AnalysisType.THERMO_MECHANICAL,
        name="Thermo-mechanical coupling",
        description="Sequential or weakly coupled thermal and mechanical fields.",
        required_inputs={
            "mesh": True,
            "materials": True,
            "boundary_conditions": True,
            "loads": True,
        },
        solver_options=["MUMPS", "GCPC"],
        output_fields=["TEMP", "DEPL", "SIGM_NOEU"],
        gpu_compatible=False,
        comm_sequence=_seq_thermo_mech(),
    ),
}


class AnalysisTypeRegistry:
    """Central registry for :class:`AnalysisTypeSpec` records."""

    def __init__(self, specs: dict[AnalysisType, AnalysisTypeSpec] | None = None) -> None:
        self._specs: dict[AnalysisType, AnalysisTypeSpec] = dict(specs or _SPECS)

    def register(self, spec: AnalysisTypeSpec, *, overwrite: bool = False) -> None:
        if spec.type in self._specs and not overwrite:
            raise ValueError(f"Analysis type {spec.type!r} already registered")
        self._specs[spec.type] = spec
        logger.debug("Registered analysis type %s", spec.type.value)

    def get(self, analysis_type: AnalysisType | str) -> AnalysisTypeSpec:
        key = AnalysisType(analysis_type) if isinstance(analysis_type, str) else analysis_type
        try:
            return self._specs[key]
        except KeyError as exc:
            raise KeyError(f"Unknown analysis type: {analysis_type!r}") from exc

    def list_types(self) -> list[AnalysisTypeSpec]:
        return list(self._specs.values())

    def has(self, analysis_type: AnalysisType | str) -> bool:
        try:
            AnalysisType(analysis_type) if isinstance(analysis_type, str) else analysis_type
        except ValueError:
            return False
        key = AnalysisType(analysis_type) if isinstance(analysis_type, str) else analysis_type
        return key in self._specs


_DEFAULT_CONFIG_BUILDERS: dict[AnalysisType, Callable[[], dict[str, Any]]] = {}


def _register_default_configs() -> None:
    def _base_meca() -> dict[str, Any]:
        return {
            "mesh_id": str(uuid.uuid4()),
            "model": {"phenomenon": "MECANIQUE", "modelisation": "3D"},
            "materials": [{"type": "elastic", "properties": {"E": 210e9, "nu": 0.3, "rho": 7800}}],
            "boundary_conditions": [
                {"name": "fix", "dof": ["DX", "DY", "DZ"], "groups": ["FIX"], "values": {}}
            ],
            "loads": [
                {
                    "name": "load1",
                    "type": "force",
                    "values": {"group": "LOAD", "fx": 0, "fy": 0, "fz": -1000},
                }
            ],
            "solver": {"method": "MUMPS", "rtol": 1e-8},
        }

    def _base_therm() -> dict[str, Any]:
        return {
            "mesh_id": str(uuid.uuid4()),
            "thermal_model": {"modelisation": "3D"},
            "materials": [{"type": "thermal", "properties": {"lambda": 50, "rho_cp": 1e6}}],
            "boundary_temperatures": [
                {"name": "wall", "dof": [], "groups": ["WALL"], "values": {"TEMP": 300}}
            ],
            "heat_sources": [],
            "solver": {"method": "MUMPS"},
        }

    _DEFAULT_CONFIG_BUILDERS[AnalysisType.LINEAR_STATIC] = _base_meca
    _DEFAULT_CONFIG_BUILDERS[AnalysisType.NONLINEAR_STATIC] = lambda: {
        **_base_meca(),
        "time_steps": [0.0, 0.25, 0.5, 1.0],
    }
    _DEFAULT_CONFIG_BUILDERS[AnalysisType.NONLINEAR_DYNAMIC] = lambda: {
        **_base_meca(),
        "time_range": [0.0, 0.1],
        "dt": 0.001,
    }
    _DEFAULT_CONFIG_BUILDERS[AnalysisType.MODAL] = lambda: {
        **_base_meca(),
        "num_modes": 12,
    }
    _DEFAULT_CONFIG_BUILDERS[AnalysisType.THERMAL_STEADY] = _base_therm
    _DEFAULT_CONFIG_BUILDERS[AnalysisType.THERMAL_TRANSIENT] = lambda: {
        **_base_therm(),
        "transient": {"t_end": 100.0, "dt": 1.0},
    }
    for t in (
        AnalysisType.BUCKLING,
        AnalysisType.HARMONIC_RESPONSE,
        AnalysisType.FATIGUE,
        AnalysisType.THERMO_MECHANICAL,
    ):
        _DEFAULT_CONFIG_BUILDERS[t] = _base_meca


_register_default_configs()


def default_configuration(analysis_type: AnalysisType | str) -> dict[str, Any]:
    """Return a deep-ish default JSON configuration for UI wizards and tests."""
    at = AnalysisType(analysis_type) if isinstance(analysis_type, str) else analysis_type
    fn = _DEFAULT_CONFIG_BUILDERS.get(at)
    if fn is None:
        return {"mesh_id": str(uuid.uuid4()), "materials": [], "solver": {"method": "MUMPS"}}
    return fn()


def validate_mesh_id(config: dict[str, Any]) -> list[str]:
    errs: list[str] = []
    mid = config.get("mesh_id")
    if not mid:
        errs.append("mesh_id is required")
        return errs
    try:
        uuid.UUID(str(mid))
    except (TypeError, ValueError):
        errs.append("mesh_id must be a UUID string")
    return errs


def validate_materials_nonempty(config: dict[str, Any]) -> list[str]:
    mats = config.get("materials")
    if not mats:
        return ["materials: at least one material is required"]
    return []


def validate_linear_static(config: dict[str, Any]) -> list[str]:
    errs = validate_mesh_id(config) + validate_materials_nonempty(config)
    if not config.get("boundary_conditions"):
        errs.append("boundary_conditions: at least one set recommended")
    if not config.get("loads"):
        errs.append("loads: at least one load case recommended")
    return errs


def validate_thermal_steady(config: dict[str, Any]) -> list[str]:
    errs = validate_mesh_id(config) + validate_materials_nonempty(config)
    if not config.get("boundary_temperatures") and not config.get("heat_sources"):
        errs.append("prescribe boundary temperatures and/or heat sources")
    return errs


def validate_modal(config: dict[str, Any]) -> list[str]:
    errs = validate_mesh_id(config) + validate_materials_nonempty(config)
    if not config.get("boundary_conditions"):
        errs.append("boundary_conditions: required for well-posed eigenproblem")
    nm = config.get("num_modes", 10)
    if not isinstance(nm, int) or nm < 1:
        errs.append("num_modes must be a positive integer")
    return errs


def validate_nonlinear_static(config: dict[str, Any]) -> list[str]:
    errs = validate_mesh_id(config) + validate_materials_nonempty(config)
    steps = config.get("time_steps") or []
    if len(steps) < 2:
        errs.append("time_steps: provide at least [start, end] for load increments")
    return errs


def validate_nonlinear_dynamic(config: dict[str, Any]) -> list[str]:
    errs = validate_mesh_id(config) + validate_materials_nonempty(config)
    tr = config.get("time_range") or (0.0, 0.0)
    if not isinstance(tr, (list, tuple)) or len(tr) < 2:
        errs.append("time_range: (t0, t1) required")
    dt = float(config.get("dt", 0.0) or 0.0)
    if dt <= 0:
        errs.append("dt must be positive")
    return errs


def validate_generic(config: dict[str, Any]) -> list[str]:
    return validate_mesh_id(config) + validate_materials_nonempty(config)


_VALIDATORS: dict[AnalysisType, Callable[[dict[str, Any]], list[str]]] = {
    AnalysisType.LINEAR_STATIC: validate_linear_static,
    AnalysisType.THERMAL_STEADY: validate_thermal_steady,
    AnalysisType.THERMAL_TRANSIENT: validate_thermal_steady,
    AnalysisType.MODAL: validate_modal,
    AnalysisType.NONLINEAR_STATIC: validate_nonlinear_static,
    AnalysisType.NONLINEAR_DYNAMIC: validate_nonlinear_dynamic,
    AnalysisType.BUCKLING: validate_linear_static,
    AnalysisType.HARMONIC_RESPONSE: validate_linear_static,
    AnalysisType.FATIGUE: validate_nonlinear_static,
    AnalysisType.THERMO_MECHANICAL: validate_generic,
}


def validate_configuration(analysis_type: AnalysisType | str, config: dict[str, Any]) -> list[str]:
    """Return a list of human-readable validation errors (empty if acceptable)."""
    try:
        at = AnalysisType(analysis_type) if isinstance(analysis_type, str) else analysis_type
    except ValueError:
        return [f"unknown analysis type: {analysis_type!r}"]
    fn = _VALIDATORS.get(at, validate_generic)
    return fn(config)


def estimate_runtime_heuristic(
    analysis_config: dict[str, Any],
    *,
    node_count: int | None = None,
) -> float:
    """Order-of-magnitude runtime estimate in seconds (UI / scheduling)."""
    n = int(node_count or 0) or 10_000
    steps = len(analysis_config.get("time_steps") or []) or 1
    base = max(1.0, float(n) / 50_000.0)
    return min(86400.0, base * steps * 120.0)


GLOBAL_REGISTRY: Final[AnalysisTypeRegistry] = AnalysisTypeRegistry()


__all__ = [
    "ASTER_COMM_TYPE",
    "AnalysisType",
    "AnalysisTypeRegistry",
    "AnalysisTypeSpec",
    "GLOBAL_REGISTRY",
    "default_configuration",
    "validate_configuration",
    "validate_generic",
    "validate_linear_static",
    "validate_modal",
    "validate_nonlinear_dynamic",
    "validate_nonlinear_static",
    "validate_thermal_steady",
    "estimate_runtime_heuristic",
]
