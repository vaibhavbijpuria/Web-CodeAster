"""Generate complete Code_Aster ``.comm`` command files from JSON configuration.

Provides :class:`CommGenerator` with one builder per analysis family and
:func:`build_comm_file` for job runners. Emits ``DEBUT(LANG='EN')``, mesh I/O,
``AFFE_MODELE``, ``DEFI_MATERIAU``, loads/BCs, solvers, ``CALC_CHAMP`` /
``IMPR_RESU``, and ``FIN()``.
"""

from __future__ import annotations

import logging
import textwrap
import uuid
from pathlib import Path
from typing import Any

from aster import template_library as tpl

logger = logging.getLogger(__name__)


def _esc(s: str) -> str:
    return str(s).replace("'", "''")


def _solver_block(solver: dict[str, Any] | None) -> str:
    s = solver or {}
    method = str(s.get("method", "MUMPS")).upper()
    pc = s.get("pc_type")
    rtol = s.get("rtol")
    parts = [f"METHODE='{method}'"]
    if pc:
        parts.append(f"PRE_CONDNE='{_esc(str(pc))}'")
    if rtol is not None:
        parts.append(f"RESI_RELA={float(rtol)}")
    return "SOLVEUR=_F(" + ", ".join(parts) + ")"


def _header() -> str:
    return "DEBUT(LANG='EN', PAR_LOT='NON')"


def _footer() -> str:
    return "FIN()"


def _mesh_read(mesh_hint: str = "mesh.med") -> str:
    return textwrap.dedent(
        f"""
        mesh = LIRE_MAILLAGE(FORMAT='MED', UNITE=20, )
        # mesh file expected on FORTRAN unit 20 — project mesh: {_esc(mesh_hint)}
        """
    ).strip()


def _affe_modele_meca(model: dict[str, Any] | None) -> str:
    m = model or {}
    phen = str(m.get("phenomenon", "MECANIQUE")).upper()
    mod = str(m.get("modelisation", "3D")).upper()
    return textwrap.dedent(
        f"""
        mod = AFFE_MODELE(
            MAILLAGE=mesh,
            AFFE=_F(TOUT='OUI', PHENOMENE='{phen}', MODELISATION='{mod}',),
        )
        """
    ).strip()


def _affe_modele_therm(model: dict[str, Any] | None) -> str:
    m = model or {}
    mod = str(m.get("modelisation", "3D")).upper()
    return textwrap.dedent(
        f"""
        mod_t = AFFE_MODELE(
            MAILLAGE=mesh,
            AFFE=_F(TOUT='OUI', PHENOMENE='THERMIQUE', MODELISATION='{mod}',),
        )
        """
    ).strip()


def _defi_materiau_elas(props: dict[str, Any]) -> str:
    E = float(props.get("E", 210e9))
    nu = float(props.get("nu", 0.3))
    rho = float(props.get("rho", 7800.0))
    return textwrap.dedent(
        f"""
        mater = DEFI_MATERIAU(
            ELAS=_F(E={E}, NU={nu}, RHO={rho},),
        )
        """
    ).strip()


def _defi_materiau_ortho(props: dict[str, Any]) -> str:
    def _f(name: str, default: float) -> float:
        for k, v in props.items():
            if k.lower() == name.lower():
                return float(v)
        return default

    ex = _f("EX", 1e11)
    ey = _f("EY", 1e10)
    ez = _f("EZ", 1e10)
    nuxy = _f("NUXY", 0.3)
    nuyz = _f("NUYZ", 0.3)
    nuxz = _f("NUXZ", 0.3)
    gxy = _f("GXY", 1e9)
    gyz = _f("GYZ", 1e9)
    gxz = _f("GXZ", 1e9)
    rho = _f("RHO", 1600.0)
    return textwrap.dedent(
        f"""
        mater = DEFI_MATERIAU(
            ELAS_ORTH=_F(
                EX={ex}, EY={ey}, EZ={ez},
                NUXY={nuxy}, NUYZ={nuyz}, NUXZ={nuxz},
                GXY={gxy}, GYZ={gyz}, GXZ={gxz},
                RHO={rho},
            ),
        )
        """
    ).strip()


def _defi_materiau_ecro_line(props: dict[str, Any]) -> str:
    E = float(props.get("E", 210e9))
    nu = float(props.get("nu", 0.3))
    sy = float(props.get("Sy", props.get("yield", 250e6)))
    h = float(props.get("H", 1e9))
    return textwrap.dedent(
        f"""
        mater = DEFI_MATERIAU(
            ELAS=_F(E={E}, NU={nu},),
            ECRO_LINE=_F(SY={sy}, H={h},),
        )
        """
    ).strip()


def _defi_materiau_ecro_nl(props: dict[str, Any]) -> str:
    E = float(props.get("E", 210e9))
    nu = float(props.get("nu", 0.3))
    sy = float(props.get("Sy", 250e6))
    return textwrap.dedent(
        f"""
        mater = DEFI_MATERIAU(
            ELAS=_F(E={E}, NU={nu},),
            ECRO_NL=_F(SY={sy},),
        )
        """
    ).strip()


def _defi_materiau_ther(props: dict[str, Any]) -> str:
    lam = float(props.get("lambda", props.get("lambda_", 50.0)))
    rho_cp = float(props.get("rho_cp", 1e6))
    return textwrap.dedent(
        f"""
        mater_t = DEFI_MATERIAU(
            THER=_F(LAMBDA={lam}, RHO_CP={rho_cp},),
        )
        """
    ).strip()


def _defi_materiau_ther_nl(props: dict[str, Any]) -> str:
    lam = float(props.get("lambda", 50.0))
    return textwrap.dedent(
        f"""
        mater_t = DEFI_MATERIAU(
            THER_NL=_F(LAMBDA={lam},),
        )
        """
    ).strip()


def _pick_material_block(mat: dict[str, Any]) -> str:
    mtype = str(mat.get("type", "elastic")).lower()
    props = mat.get("properties") if isinstance(mat.get("properties"), dict) else {}
    if not isinstance(props, dict):
        props = {}
    if mtype in ("elastic", "elas", "elastique"):
        return _defi_materiau_elas(props)
    if mtype in ("elastic_orthotropic", "elas_orth", "orthotropic", "elaso_orth"):
        return _defi_materiau_ortho(props)
    if mtype in ("ecro_line", "plastic_linear"):
        return _defi_materiau_ecro_line(props)
    if mtype in ("ecro_nl", "plastic_nl"):
        return _defi_materiau_ecro_nl(props)
    if mtype in ("thermal", "ther", "ther_lineaire"):
        return _defi_materiau_ther(props)
    if mtype in ("thermal_nl", "ther_nl"):
        return _defi_materiau_ther_nl(props)
    return _defi_materiau_elas(props)


def _affe_materiau_meca() -> str:
    return textwrap.dedent(
        """
        chmat = AFFE_MATERIAU(
            MAILLAGE=mesh,
            AFFE=_F(TOUT='OUI', MATER=mater,),
        )
        """
    ).strip()


def _affe_materiau_therm() -> str:
    return textwrap.dedent(
        """
        chmat_t = AFFE_MATERIAU(
            MAILLAGE=mesh,
            AFFE=_F(TOUT='OUI', MATER=mater_t,),
        )
        """
    ).strip()


def _affe_cara_elem(cara: dict[str, Any] | None) -> str:
    if not cara:
        return "# AFFE_CARA_ELEM: no beam/shell characteristics supplied"
    return textwrap.dedent(
        """
        cara = AFFE_CARA_ELEM(
            MODELE=mod,
            POUTRE=_F(GROUP_MA='POUT', SECTION='GENERALE', CARA=('A', 'IY', 'IZ', 'JX',), VALE=(1e-4, 1e-6, 1e-6, 1e-6,),),
        )
        """
    ).strip()


def _bc_meca_line(bc: dict[str, Any]) -> str:
    groups = bc.get("groups") or ["ENCAST"]
    g = _esc(str(groups[0]))
    dof = bc.get("dof") or ["DX", "DY", "DZ"]
    vals = bc.get("values") or {}
    parts: list[str] = []
    for d in dof:
        du = str(d).upper()
        if du in {k.upper() for k in vals}:
            key = next(k for k in vals if k.upper() == du)
            parts.append(f"{du}={float(vals[key])}")
        else:
            parts.append(f"{du}=0.0")
    inner = ", ".join(parts)
    return f"DDL_IMPO=_F(GROUP_NO='{g}', {inner},)"


def _bc_therm_line(bc: dict[str, Any]) -> str:
    groups = bc.get("groups") or ["ENCAST"]
    g = _esc(str(groups[0]))
    temp = float(bc.get("values", {}).get("TEMP", 300.0))
    return f"TEMP_IMPO=_F(GROUP_NO='{g}', TEMP={temp},)"


def _load_meca_line(ld: dict[str, Any]) -> str:
    t = str(ld.get("type", "force")).lower()
    vals = ld.get("values") if isinstance(ld.get("values"), dict) else {}
    if t == "force":
        g = _esc(str(vals.get("group", "LOAD")))
        fx = float(vals.get("fx", 0.0))
        fy = float(vals.get("fy", 0.0))
        fz = float(vals.get("fz", -1000.0))
        return f"FORCE_NODALE=_F(GROUP_NO='{g}', FX={fx}, FY={fy}, FZ={fz},)"
    if t == "pressure":
        g = _esc(str(vals.get("group", "PRESS")))
        p = float(vals.get("p", 1e5))
        return f"PRES_REP=_F(GROUP_MA='{g}', PRES={p},)"
    if t == "gravity":
        gv = float(vals.get("g", 9.81))
        return f"PESANTEUR=_F(GRAVITE={gv}, DIRECTION=(0.0, 0.0, -1.0),)"
    if t == "rotation":
        o = float(vals.get("omega", 100.0))
        return f"ROTATION=_F(VITESSE={o}, AXE=(0.0, 0.0, 1.0), CENTRE=(0.0, 0.0, 0.0),)"
    if t == "face":
        g = _esc(str(vals.get("group", "FACE")))
        fx = float(vals.get("fx", 0.0))
        fy = float(vals.get("fy", 0.0))
        fz = float(vals.get("fz", 0.0))
        return f"FORCE_FACE=_F(GROUP_MA='{g}', FX={fx}, FY={fy}, FZ={fz},)"
    return "FORCE_NODALE=_F(GROUP_NO='LOAD', FX=0.0, FY=0.0, FZ=0.0,)"


def _load_therm_line(ld: dict[str, Any]) -> str:
    t = str(ld.get("type", "flux")).lower()
    vals = ld.get("values") if isinstance(ld.get("values"), dict) else {}
    if t == "flux":
        g = _esc(str(vals.get("group", "SURF")))
        q = float(vals.get("q", 0.0))
        return f"FLUX_REP=_F(GROUP_MA='{g}', FLUN={q},)"
    if t == "exchange":
        g = _esc(str(vals.get("group", "SURF")))
        h = float(vals.get("h", 10.0))
        t_ext = float(vals.get("T_EXT", 300.0))
        return f"ECHANGE=_F(GROUP_MA='{g}', COEF_H={h}, TEMP_EXT={t_ext},)"
    if t == "temperature":
        return _bc_therm_line(ld)
    return "SOURCE=_F(TOUT='OUI', SOUR=0.0,)"


class CommGenerator:
    """Build Code_Aster command text from validated configuration dictionaries."""

    def __init__(self, analysis_type: str, config: dict[str, Any]) -> None:
        self.analysis_type = analysis_type.upper().strip()
        self.config = config

    def validate(self) -> list[str]:
        issues: list[str] = []
        mid = self.config.get("mesh_id")
        if not mid:
            issues.append("mesh_id is required")
        else:
            try:
                uuid.UUID(str(mid))
            except (TypeError, ValueError):
                issues.append("mesh_id must be a UUID string")
        if not self.config.get("materials"):
            issues.append("materials: at least one entry is recommended")
        at = self.analysis_type
        if at in ("MECA_STATIQUE", "STAT_NON_LINE", "DYNA_NON_LINE", "CALC_MODES"):
            bcs = self.config.get("boundary_conditions") or []
            if not bcs:
                issues.append("boundary_conditions: at least one mechanical BC recommended")
        if at == "THER_LINEAIRE":
            bt = self.config.get("boundary_temperatures") or []
            if not bt:
                issues.append("boundary_temperatures: at least one prescribed temperature recommended")
        if at in ("MECA_STATIQUE", "STAT_NON_LINE", "DYNA_NON_LINE"):
            loads = self.config.get("loads") or []
            if not loads:
                issues.append("loads: at least one mechanical load recommended for structural analyses")
        sol = self.config.get("solver") or {}
        method = str(sol.get("method", "MUMPS")).upper()
        if method not in ("MUMPS", "LDLT", "GCPC", "PETSC"):
            issues.append(f"solver.method {method} is not in the supported list (MUMPS/LDLT/GCPC/PETSC)")
        return issues

    def build_meca_statique(self) -> str:
        c = self.config
        solver = _solver_block(c.get("solver"))
        mesh_hint = str(c.get("mesh_id", ""))
        parts = [
            _header(),
            _mesh_read(mesh_hint),
            _affe_modele_meca(c.get("model")),
        ]
        mats = c.get("materials") or [{"type": "elastic", "properties": {}}]
        parts.append(_pick_material_block(mats[0] if isinstance(mats[0], dict) else {}))
        parts.append(_affe_materiau_meca())
        parts.append(_affe_cara_elem(c.get("cara_elem")))
        bcs = c.get("boundary_conditions") or []
        bc_lines = ", ".join(_bc_meca_line(bc) for bc in bcs) if bcs else _bc_meca_line({})
        loads = c.get("loads") or []
        load_lines = ", ".join(_load_meca_line(ld) for ld in loads) if loads else _load_meca_line({})
        parts.append(
            textwrap.dedent(
                f"""
                encast = AFFE_CHAR_MECA(MODELE=mod, {bc_lines})
                charge = AFFE_CHAR_MECA(MODELE=mod, {load_lines})
                """
            ).strip()
        )
        parts.append(
            textwrap.dedent(
                f"""
                res = MECA_STATIQUE(
                    MODELE=mod,
                    CHAM_MATER=chmat,
                    EXCIT=(
                        _F(CHARGE=encast,),
                        _F(CHARGE=charge,),
                    ),
                    {solver},
                )
                """
            ).strip()
        )
        parts.append(
            textwrap.dedent(
                """
                res = CALC_CHAMP(
                    reuse={res: res},
                    MODELE=mod,
                    CHAM_MATER=chmat,
                    CONTRAINTE=('SIGM', 'EPSI',),
                    DEFORMATION=('EPSI',),
                )
                # POST_ELEM: optional global scalars (uncomment & align with your Code_Aster version)
                # post = POST_ELEM(
                #     MODELE=mod,
                #     CHAM_MATER=chmat,
                #     ENER_ELAS=_F(TOUT='OUI',),
                # )
                IMPR_RESU(FORMAT='MED', UNITE=80, RESU=_F(RESULTAT=res, NOM_CHAM='DEPL',),)
                IMPR_RESU(FORMAT='MED', UNITE=80, RESU=_F(RESULTAT=res, NOM_CHAM='SIGM_NOEU',),)
                """
            ).strip()
        )
        parts.append(_footer())
        return "\n\n".join(parts)

    def build_ther_lineaire(self) -> str:
        c = self.config
        solver = _solver_block(c.get("solver"))
        mesh_hint = str(c.get("mesh_id", ""))
        parts = [
            _header(),
            _mesh_read(mesh_hint),
            _affe_modele_therm(c.get("thermal_model")),
        ]
        mats = c.get("materials") or [{"type": "thermal", "properties": {}}]
        parts.append(_pick_material_block(mats[0] if isinstance(mats[0], dict) else {}))
        parts.append(_affe_materiau_therm())
        bcs = c.get("boundary_temperatures") or []
        loads = c.get("heat_sources") or []
        bc_part = ", ".join(_bc_therm_line(bc) for bc in bcs) if bcs else _bc_therm_line({})
        ld_part = ", ".join(_load_therm_line(ld) for ld in loads) if loads else ""
        inner = bc_part if not ld_part else f"{bc_part}, {ld_part}"
        parts.append(
            textwrap.dedent(
                f"""
                char_ther = AFFE_CHAR_THER(MODELE=mod_t, {inner})
                res_t = THER_LINEAIRE(
                    MODELE=mod_t,
                    CHAM_MATER=chmat_t,
                    EXCIT=(_F(CHARGE=char_ther,),),
                    {solver},
                )
                IMPR_RESU(FORMAT='MED', UNITE=80, RESU=_F(RESULTAT=res_t, NOM_CHAM='TEMP',),)
                """
            ).strip()
        )
        parts.append(_footer())
        return "\n\n".join(parts)

    def build_calc_modes(self) -> str:
        c = self.config
        solver = _solver_block(c.get("solver"))
        mesh_hint = str(c.get("mesh_id", ""))
        nm = int(c.get("num_modes", 10))
        option = str(c.get("modal_option", "PLUS_PETITE")).upper()
        method = str((c.get("solver") or {}).get("method", "MUMPS"))
        parts = [
            _header(),
            _mesh_read(mesh_hint),
            _affe_modele_meca(c.get("model")),
        ]
        mats = c.get("materials") or [{"type": "elastic", "properties": {}}]
        parts.append(_pick_material_block(mats[0] if isinstance(mats[0], dict) else {}))
        parts.append(_affe_materiau_meca())
        bcs = c.get("boundary_conditions") or []
        bc_lines = ", ".join(_bc_meca_line(bc) for bc in bcs) if bcs else _bc_meca_line({})
        parts.append(
            textwrap.dedent(
                f"""
                encast = AFFE_CHAR_MECA(MODELE=mod, {bc_lines})
                modes = CALC_MODES(
                    OPTION='{option}',
                    CALC_FREQ=_F(NMAX_MODE={nm},),
                    SOLVEUR=_F(METHODE='{method}',),
                )
                IMPR_RESU(FORMAT='MED', UNITE=80, RESU=_F(RESULTAT=modes, NOM_CHAM='DEPL',),)
                """
            ).strip()
        )
        parts.append(_footer())
        return "\n\n".join(parts)

    def build_stat_non_line(self) -> str:
        c = self.config
        solver = _solver_block(c.get("solver"))
        mesh_hint = str(c.get("mesh_id", ""))
        steps = c.get("time_steps") or [0.0, 1.0]
        t1 = float(steps[-1]) if steps else 1.0
        parts = [
            _header(),
            _mesh_read(mesh_hint),
            _affe_modele_meca(c.get("model")),
        ]
        mats = c.get("materials") or [{"type": "elastic", "properties": {}}]
        parts.append(_pick_material_block(mats[0] if isinstance(mats[0], dict) else {}))
        parts.append(_affe_materiau_meca())
        bcs = c.get("boundary_conditions") or []
        loads = c.get("loads") or []
        bc_lines = ", ".join(_bc_meca_line(bc) for bc in bcs) if bcs else _bc_meca_line({})
        load_lines = ", ".join(_load_meca_line(ld) for ld in loads) if loads else _load_meca_line({})
        parts.append(
            textwrap.dedent(
                f"""
                encast = AFFE_CHAR_MECA(MODELE=mod, {bc_lines})
                charge = AFFE_CHAR_MECA(MODELE=mod, {load_lines})
                list_inst = DEFI_LIST_REEL(DEBUT=0.0, INTERVALLE=_F(JUSQU_A={t1}, PAS={max(t1/10.0, 0.01)}),)
                res_nl = STAT_NON_LINE(
                    MODELE=mod,
                    CHAM_MATER=chmat,
                    INCREMENT=_F(LIST_INST=list_inst,),
                    EXCIT=(_F(CHARGE=encast,), _F(CHARGE=charge,),),
                    COMPORTEMENT=_F(RELATION='ELAS', TOUT='OUI',),
                    CONVERGENCE=_F(RESI_GLOB_MAXI=1e-6, ITER_GLOB_MAXI=20,),
                    NEWTON=_F(MATRICE='TANGENTE', REAC_ITER=1,),
                    {solver},
                )
                IMPR_RESU(FORMAT='MED', UNITE=80, RESU=_F(RESULTAT=res_nl, NOM_CHAM='DEPL',),)
                """
            ).strip()
        )
        parts.append(_footer())
        return "\n\n".join(parts)

    def build_dyna_non_line(self) -> str:
        c = self.config
        solver = _solver_block(c.get("solver"))
        mesh_hint = str(c.get("mesh_id", ""))
        tr = c.get("time_range") or (0.0, 1.0)
        t0, t1 = float(tr[0]), float(tr[1])
        dt = float(c.get("dt", 0.01))
        parts = [
            _header(),
            _mesh_read(mesh_hint),
            _affe_modele_meca(c.get("model")),
        ]
        mats = c.get("materials") or [{"type": "elastic", "properties": {}}]
        parts.append(_pick_material_block(mats[0] if isinstance(mats[0], dict) else {}))
        parts.append(_affe_materiau_meca())
        bcs = c.get("boundary_conditions") or []
        loads = c.get("loads") or []
        bc_lines = ", ".join(_bc_meca_line(bc) for bc in bcs) if bcs else _bc_meca_line({})
        load_lines = ", ".join(_load_meca_line(ld) for ld in loads) if loads else _load_meca_line({})
        parts.append(
            textwrap.dedent(
                f"""
                encast = AFFE_CHAR_MECA(MODELE=mod, {bc_lines})
                charge = AFFE_CHAR_MECA(MODELE=mod, {load_lines})
                list_inst = DEFI_LIST_REEL(DEBUT={t0}, INTERVALLE=_F(JUSQU_A={t1}, PAS={dt}),)
                res_dn = DYNA_NON_LINE(
                    MODELE=mod,
                    CHAM_MATER=chmat,
                    EXCIT=(_F(CHARGE=encast,), _F(CHARGE=charge,),),
                    INCREMENT=_F(LIST_INST=list_inst,),
                    SCHEMA_TEMPS=_F(SCHEMA='NEWMARK',),
                    COMPORTEMENT=_F(RELATION='ELAS', TOUT='OUI',),
                    {solver},
                )
                IMPR_RESU(FORMAT='MED', UNITE=80, RESU=_F(RESULTAT=res_dn, NOM_CHAM='DEPL',),)
                """
            ).strip()
        )
        parts.append(_footer())
        return "\n\n".join(parts)

    def build(self) -> str:
        at = self.analysis_type
        if at == "MECA_STATIQUE":
            return self.build_meca_statique()
        if at == "THER_LINEAIRE":
            return self.build_ther_lineaire()
        if at == "CALC_MODES":
            return self.build_calc_modes()
        if at == "STAT_NON_LINE":
            return self.build_stat_non_line()
        if at == "DYNA_NON_LINE":
            return self.build_dyna_non_line()
        logger.warning("Unknown analysis type %s, emitting minimal comm", at)
        return "\n\n".join([_header(), _mesh_read(str(self.config.get("mesh_id", ""))), _footer()])


def build_comm_file(analysis_type: str, config: dict[str, Any], dest: Path) -> Path:
    """
    Build a complete ``.comm`` for supported analysis types and write to *dest*.

    Writes ``DEBUT``, ``LIRE_MAILLAGE``, model/material blocks, BC/load lines,
    solver selection, ``IMPR_RESU(FORMAT='MED')``, and ``FIN``.
    """
    gen = CommGenerator(analysis_type, config)
    issues = gen.validate()
    if issues:
        logger.warning("Comm config validation: %s", issues)
    text = gen.build()
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(text, encoding="utf-8")
    logger.info("Wrote comm file %s (%s)", dest, analysis_type.upper())
    return dest


def render_from_template(analysis_type: str, mapping: dict[str, str]) -> str:
    """Render a template string from ``template_library`` (extensions/tests)."""
    name = f"{analysis_type.upper()}_TEMPLATE"
    raw = getattr(tpl, name, None)
    if raw is None:
        return ""
    try:
        return raw.format(**mapping)
    except KeyError:
        return str(raw)


__all__ = [
    "CommGenerator",
    "build_comm_file",
    "render_from_template",
]
