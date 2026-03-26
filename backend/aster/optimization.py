"""Structural optimization scaffolding: SIMP topology, shape/size, Code_Aster hooks.

Implements density-based topology optimization helpers (SIMP penalization,
sensitivity for compliance, optimality-criteria update, density filter), lightweight
shape/size sensitivity placeholders, convergence history tracking, and template
generation for Code_Aster optimization command files.

The FE matrices ``K0`` (unit-density stiffness) and ``u`` must be supplied by the
caller from an external solver; this module focuses on the update rules and filters.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable, Sequence

import numpy as np
from numpy.typing import NDArray

logger = logging.getLogger(__name__)

FloatArray = NDArray[np.floating[Any]]


class OptimizationObjective(str, Enum):
    MIN_COMPLIANCE = "min_compliance"
    MIN_VOLUME = "min_volume"
    MIN_STRESS = "min_stress"


class OptimizationAlgorithm(str, Enum):
    OC = "optimality_criteria"
    MMA = "mma_stub"
    CODE_ASTER_BUILTIN = "code_aster"


@dataclass
class OptimizationConfig:
    """Top-level optimization job configuration (serializable)."""

    objective: OptimizationObjective
    constraints: dict[str, float]
    algorithm: OptimizationAlgorithm = OptimizationAlgorithm.OC
    parameters: dict[str, Any] = field(default_factory=dict)
    design_variable_bounds: tuple[float, float] = (1e-3, 1.0)
    meta: dict[str, Any] = field(default_factory=dict)


@dataclass
class ConvergenceHistory:
    """Track objective, constraint violation, and change norms per iteration."""

    objective: list[float] = field(default_factory=list)
    constraint_violation: list[float] = field(default_factory=list)
    max_density_change: list[float] = field(default_factory=list)
    mean_density: list[float] = field(default_factory=list)

    def append(
        self,
        *,
        objective: float,
        violation: float,
        max_drho: float,
        mean_rho: float,
    ) -> None:
        self.objective.append(float(objective))
        self.constraint_violation.append(float(violation))
        self.max_density_change.append(float(max_drho))
        self.mean_density.append(float(mean_rho))

    def as_dict(self) -> dict[str, list[float]]:
        return {
            "objective": list(self.objective),
            "constraint_violation": list(self.constraint_violation),
            "max_density_change": list(self.max_density_change),
            "mean_density": list(self.mean_density),
        }


def simp_stiffness_interpolation(rho: FloatArray, p: float, k0_scale: float = 1.0) -> NDArray[np.float64]:
    """SIMP: ``K_e = k0_scale * rho^p`` element-wise (diagonal proxy per element)."""
    r = np.clip(np.asarray(rho, dtype=np.float64), 1e-9, 1.0)
    return k0_scale * (r**float(p))


def simp_compliance_sensitivity(
    rho: FloatArray,
    u: FloatArray,
    k0_energy_per_element: FloatArray,
    *,
    p: float = 3.0,
) -> NDArray[np.float64]:
    """``dJ/drho_e = -p * rho_e^(p-1) * u_e^T K0_e u_e`` with scalar energy proxy per element.

    ``k0_energy_per_element`` holds ``u_e^T K0_e u_e`` (or trace proxy) per element.
    """
    r = np.clip(np.asarray(rho, dtype=np.float64), 1e-9, 1.0)
    e0 = np.asarray(k0_energy_per_element, dtype=np.float64).ravel()
    if e0.size != r.size:
        raise ValueError("k0_energy_per_element must match rho length")
    return -float(p) * (r ** (float(p) - 1.0)) * e0


def density_filter(
    rho: FloatArray,
    neighbor_map: Sequence[Sequence[int]],
    weights: Sequence[Sequence[float]] | None = None,
) -> NDArray[np.float64]:
    """Weighted nodal/element filter: ``tilde_rho_i = sum_j w_ij rho_j / sum_j w_ij``."""
    r = np.asarray(rho, dtype=np.float64).ravel()
    if len(neighbor_map) != r.size:
        raise ValueError("neighbor_map length must match rho")
    out = np.zeros_like(r)
    for i, neigh in enumerate(neighbor_map):
        idx = list(neigh)
        if not idx:
            out[i] = r[i]
            continue
        if weights is None:
            w = np.ones(len(idx), dtype=np.float64)
        else:
            w = np.asarray(weights[i], dtype=np.float64).ravel()
            if w.size != len(idx):
                raise ValueError("weights[i] must match neighbor_map[i]")
        vals = r[np.asarray(idx, dtype=np.int64)]
        out[i] = float(np.sum(w * vals) / (np.sum(w) + 1e-30))
    return out


def optimality_criteria_update(
    rho: FloatArray,
    sensitivity: FloatArray,
    *,
    volume_fraction: float,
    damping: float = 0.5,
    move_limit: float = 0.2,
    rho_min: float = 1e-3,
    rho_max: float = 1.0,
) -> NDArray[np.float64]:
    """OC update for compliance minimization with volume constraint (heuristic)."""
    r = np.asarray(rho, dtype=np.float64).ravel()
    dc = np.asarray(sensitivity, dtype=np.float64).ravel()
    if dc.size != r.size:
        raise ValueError("sensitivity must match rho")
    # Bisection on Lagrange multiplier for volume (simplified scalar LM)
    def new_rho(lam: float) -> NDArray[np.float64]:
        step = -dc / (lam * np.maximum(np.abs(dc), 1e-12))
        rn = r * (1.0 + damping * step)
        rn = np.clip(rn, rho_min, rho_max)
        rn = np.minimum(r + move_limit, np.maximum(r - move_limit, rn))
        return rn

    lo, hi = 1e-9, 1e9
    vf = float(volume_fraction)
    for _ in range(40):
        mid = 0.5 * (lo + hi)
        trial = new_rho(mid)
        err = float(np.mean(trial)) - vf
        if err > 0:
            lo = mid
        else:
            hi = mid
    return new_rho(0.5 * (lo + hi))


def topology_optimization_setup(
    mesh: dict[str, Any],
    loads: dict[str, Any],
    bcs: dict[str, Any],
    volume_fraction: float,
    *,
    p: float = 3.0,
    filter_radius: float | None = None,
) -> dict[str, Any]:
    """Package SIMP topology optimization configuration for a subsequent solve loop.

    Returns a dict with penalization ``p``, target ``volume_fraction``, placeholders
    for filtered neighbor graph, and echoed load/BC identifiers for traceability.
    """
    if not (0.0 < volume_fraction <= 1.0):
        raise ValueError("volume_fraction must be in (0, 1]")
    logger.info(
        "Topology setup: vf=%s p=%s filter_radius=%s mesh_keys=%s",
        volume_fraction,
        p,
        filter_radius,
        list(mesh.keys()),
    )
    n_elem = int(mesh.get("n_elements", mesh.get("num_elements", 0)) or 0)
    return {
        "type": "simp_topology",
        "volume_fraction": float(volume_fraction),
        "penalization_p": float(p),
        "filter_radius": filter_radius,
        "n_elements": n_elem,
        "loads_ref": dict(loads),
        "bcs_ref": dict(bcs),
        "notes": "Caller must assemble K0, solve K(rho) u = f, then call simp_compliance_sensitivity.",
    }


def shape_optimization_setup(
    mesh: dict[str, Any],
    loads: dict[str, Any],
    bcs: dict[str, Any],
    design_variables: Sequence[str],
) -> dict[str, Any]:
    """Shape optimization: design velocity field and compliance derivative placeholders."""
    dv = np.zeros((int(mesh.get("n_nodes", 0) or 0), 3), dtype=np.float64)
    return {
        "type": "shape",
        "design_variables": list(design_variables),
        "design_velocity": dv,
        "loads_ref": dict(loads),
        "bcs_ref": dict(bcs),
        "shape_derivative_compliance_note": "Provide adjoint field from external solver.",
    }


def size_optimization_setup(
    mesh: dict[str, Any],
    loads: dict[str, Any],
    bcs: dict[str, Any],
    design_vars: dict[str, FloatArray],
) -> dict[str, Any]:
    """Size optimization (thickness / section properties) bookkeeping."""
    return {
        "type": "size",
        "design_vars": {k: np.asarray(v, dtype=np.float64).tolist() for k, v in design_vars.items()},
        "mesh_summary": {k: mesh.get(k) for k in ("n_elements", "n_nodes", "element_types")},
        "loads_ref": dict(loads),
        "bcs_ref": dict(bcs),
        "sensitivity_note": "d sigma / d h via thickness derivatives on plate/shell formulation.",
    }


def generate_optimization_comm(opt_config: OptimizationConfig) -> str:
    """Emit illustrative Code_Aster optimization macro lines (template)."""
    lines = [
        "# --- Optimization (template) ---",
        f"# Objective: {opt_config.objective.value}",
        f"# Algorithm: {opt_config.algorithm.value}",
        "# CALC_CHAMP / POST_ELEM or dedicated optimization operators go here.",
        "DEFI_FONCTION(",
        "    NOM_PARA='ITER',",
        "    VALE=(0.0, 0.0, 1.0, 1.0),",
        ")",
        "",
    ]
    for k, v in opt_config.constraints.items():
        lines.append(f"# constraint {k} = {v}")
    lines.append("# END optimization template")
    return "\n".join(lines)


def run_simp_iteration(
    rho: FloatArray,
    k0_energy_per_element: FloatArray,
    *,
    volume_fraction: float,
    p: float = 3.0,
    neighbor_map: Sequence[Sequence[int]] | None = None,
    history: ConvergenceHistory | None = None,
    compliance_value: float | None = None,
) -> tuple[NDArray[np.float64], dict[str, float]]:
    """One SIMP+OC iteration with optional density filtering."""
    r = np.asarray(rho, dtype=np.float64).ravel()
    e0 = np.asarray(k0_energy_per_element, dtype=np.float64).ravel()
    if r.shape != e0.shape:
        raise ValueError("rho and k0_energy_per_element same shape")
    if neighbor_map is not None:
        r_f = density_filter(r, neighbor_map)
    else:
        r_f = r.copy()
    dc = simp_compliance_sensitivity(r_f, np.zeros_like(r_f), e0, p=p)
    r_new = optimality_criteria_update(r_f, dc, volume_fraction=volume_fraction)
    max_chg = float(np.max(np.abs(r_new - r)))
    mean_r = float(np.mean(r_new))
    J = float(compliance_value) if compliance_value is not None else float(np.sum((r_f**p) * e0))
    viol = float(np.mean(r_new)) - float(volume_fraction)
    if history is not None:
        history.append(objective=J, violation=viol, max_drho=max_chg, mean_rho=mean_r)
    return r_new, {"objective": J, "violation": viol, "max_change": max_chg, "mean_rho": mean_r}


def chain_callbacks(
    rho: FloatArray,
    solve_fn: Callable[[NDArray[np.float64]], tuple[NDArray[np.float64], NDArray[np.float64]]],
    *,
    iterations: int,
    volume_fraction: float,
    p: float = 3.0,
) -> tuple[NDArray[np.float64], ConvergenceHistory]:
    """Driver: ``solve_fn(rho) -> (u, element_energy_k0)`` for ``iterations`` steps."""
    hist = ConvergenceHistory()
    r = np.asarray(rho, dtype=np.float64).ravel()
    for it in range(int(iterations)):
        u, ek = solve_fn(r)
        _ = u
        r, info = run_simp_iteration(
            r,
            ek,
            volume_fraction=volume_fraction,
            p=p,
            history=hist,
            compliance_value=float(np.sum((np.clip(r, 1e-9, 1.0) ** p) * ek)),
        )
        logger.debug("SIMP iter %s info=%s", it, info)
    return r, hist


def element_ring_filter_map(n_elements: int, ring_width: int = 1) -> list[list[int]]:
    """Toy 1-D ring neighbor map for filtering demos (each element i connects ±ring_width)."""
    n = int(n_elements)
    w = max(1, int(ring_width))
    adj: list[list[int]] = []
    for i in range(n):
        neigh = [i]
        for k in range(1, w + 1):
            neigh.append((i - k) % n)
            neigh.append((i + k) % n)
        adj.append(neigh)
    return adj


def compliance_from_displacement(
    f: FloatArray,
    u: FloatArray,
) -> float:
    """Scalar compliance ``f^T u`` (global vectors)."""
    fv = np.asarray(f, dtype=np.float64).ravel()
    uv = np.asarray(u, dtype=np.float64).ravel()
    if fv.size != uv.size:
        raise ValueError("f and u same length")
    return float(np.dot(fv, uv))


def volume_constraint_violation(rho: FloatArray, target_vf: float) -> float:
    """Mean density minus target (positive means too heavy)."""
    r = np.asarray(rho, dtype=np.float64).ravel()
    return float(np.mean(r) - float(target_vf))


def validate_optimization_config(cfg: OptimizationConfig) -> list[str]:
    """Human-readable validation messages."""
    msgs: list[str] = []
    if cfg.design_variable_bounds[0] <= 0:
        msgs.append("Lower density bound should be > 0 for SIMP stability.")
    if cfg.design_variable_bounds[1] > 1.0:
        msgs.append("Upper density bound > 1 is unusual for SIMP.")
    vf = cfg.constraints.get("volume_fraction")
    if vf is not None and not (0.0 < float(vf) <= 1.0):
        msgs.append("volume_fraction constraint should lie in (0, 1].")
    return msgs


def export_history_csv(history: ConvergenceHistory) -> str:
    """CSV text for iteration diagnostics."""
    rows = ["iter,objective,violation,max_density_change,mean_density"]
    for i in range(len(history.objective)):
        rows.append(
            f"{i},{history.objective[i]:.8g},{history.constraint_violation[i]:.8g},"
            f"{history.max_density_change[i]:.8g},{history.mean_density[i]:.8g}"
        )
    return "\n".join(rows)


__all__ = [
    "ConvergenceHistory",
    "OptimizationAlgorithm",
    "OptimizationConfig",
    "OptimizationObjective",
    "chain_callbacks",
    "compliance_from_displacement",
    "density_filter",
    "element_ring_filter_map",
    "export_history_csv",
    "generate_optimization_comm",
    "optimality_criteria_update",
    "run_simp_iteration",
    "shape_optimization_setup",
    "simp_compliance_sensitivity",
    "simp_stiffness_interpolation",
    "size_optimization_setup",
    "topology_optimization_setup",
    "validate_optimization_config",
    "volume_constraint_violation",
]
