"""Finite-element post-processing: stress recovery, energy norms, fatigue, dynamics.

Provides utilities for mapping element results to nodes, strain-energy bookkeeping,
reaction extraction from ``K u``, Zienkiewicz–Zhu recovery-based error indicators,
fatigue (rainflow + Palmgren–Miner), linear buckling eigenpairs, modal effective
mass, frequency response, and ASME-style stress linearization (membrane, bending,
nonlinear peak).

Voigt order for stress and strain is ``[11, 22, 33, 12, 13, 23]``. Functions
validate array shapes and raise ``ValueError`` on inconsistent inputs; numerical
issues log at ``DEBUG`` where relevant.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np
from numpy.typing import NDArray
from scipy import linalg as scipy_linalg

from utils.stress_utils import von_mises_from_voigt

logger = logging.getLogger(__name__)

FloatArray = NDArray[np.floating[Any]]


def compute_stress_at_nodes(
    element_stress: FloatArray,
    connectivity: NDArray[np.integer[Any]],
    n_nodes: int,
    *,
    method: str = "average",
) -> NDArray[np.float64]:
    """Average element Voigt stress to nodes (patch count normalization)."""
    es = np.asarray(element_stress, dtype=np.float64)
    conn = np.asarray(connectivity, dtype=np.int64)
    if es.ndim != 2 or es.shape[-1] != 6:
        raise ValueError("element_stress must have shape (n_elem, 6)")
    if conn.ndim != 2:
        raise ValueError("connectivity must be 2-D")
    n_elem = conn.shape[0]
    if es.shape[0] == 1 and n_elem > 1:
        es = np.broadcast_to(es, (n_elem, 6))
    elif es.shape[0] != n_elem:
        raise ValueError("element_stress rows must match connectivity")
    nodal = np.zeros((n_nodes, 6), dtype=np.float64)
    counts = np.zeros(n_nodes, dtype=np.float64)
    for e in range(n_elem):
        row = conn[e]
        valid = row[(row >= 0) & (row < n_nodes)]
        if valid.size == 0:
            continue
        nodal[valid] += es[e]
        counts[valid] += 1.0
    if method == "sum":
        return nodal
    if method != "average":
        raise ValueError("method must be 'average' or 'sum'")
    nz = counts > 0
    nodal[nz] /= counts[nz, np.newaxis]
    return nodal


def compute_strain_energy(
    stress: FloatArray,
    strain: FloatArray,
    volumes: FloatArray,
) -> tuple[NDArray[np.float64], float]:
    """``0.5 * sum(s_i * e_i) * V`` per element."""
    s = np.asarray(stress, dtype=np.float64)
    e = np.asarray(strain, dtype=np.float64)
    v = np.asarray(volumes, dtype=np.float64).reshape(-1)
    if s.shape != e.shape or s.ndim != 2 or s.shape[1] != 6:
        raise ValueError("stress and strain must be (n_elem, 6)")
    if v.size != s.shape[0]:
        raise ValueError("volumes must match element count")
    elem_e = 0.5 * np.sum(s * e, axis=1) * v
    return elem_e, float(np.sum(elem_e))


def compute_reaction_forces(
    displacement: FloatArray,
    stiffness_matrix: FloatArray | Any,
    bc_nodes: Sequence[int] | NDArray[np.integer[Any]],
    *,
    dof_per_node: int = 3,
) -> NDArray[np.float64]:
    """``K @ u`` restricted to DOFs of ``bc_nodes``."""
    u = np.asarray(displacement, dtype=np.float64).ravel()
    nodes = np.asarray(list(bc_nodes), dtype=np.int64).ravel()
    if nodes.size == 0:
        return np.zeros(0, dtype=np.float64)
    dof_idx: list[int] = []
    for n in nodes:
        b = int(n) * dof_per_node
        dof_idx.extend(range(b, b + dof_per_node))
    dof_idx_arr = np.array(dof_idx, dtype=np.int64)
    try:
        K = stiffness_matrix.toarray()  # type: ignore[attr-defined]
    except AttributeError:
        K = np.asarray(stiffness_matrix, dtype=np.float64)
    K = np.asarray(K, dtype=np.float64)
    if K.shape != (u.size, u.size):
        raise ValueError("K must be square and match u length")
    return (K @ u)[dof_idx_arr]


@dataclass
class MeshLike:
    nodes: NDArray[np.float64]
    connectivity: NDArray[np.int64]


def compute_error_indicator(
    stress_field: FloatArray,
    mesh: MeshLike,
    *,
    component_index: int | None = None,
) -> dict[str, Any]:
    """ZZ-style patch LS recovery; element error norm and global indicator."""
    sigma_e = np.asarray(stress_field, dtype=np.float64)
    nodes = np.asarray(mesh.nodes, dtype=np.float64)
    conn = np.asarray(mesh.connectivity, dtype=np.int64)
    if sigma_e.ndim != 2 or sigma_e.shape[1] != 6:
        raise ValueError("stress_field must be (n_elem, 6)")
    n_elem = sigma_e.shape[0]
    n_nodes = nodes.shape[0]
    if conn.shape[0] != n_elem:
        raise ValueError("connectivity rows must match elements")

    adj: list[list[int]] = [[] for _ in range(n_nodes)]
    centroids = np.zeros((n_elem, 3), dtype=np.float64)
    for e in range(n_elem):
        idx = conn[e]
        idx = idx[(idx >= 0) & (idx < n_nodes)]
        if idx.size == 0:
            continue
        centroids[e] = np.mean(nodes[idx], axis=0)
        for nid in idx:
            adj[int(nid)].append(e)

    recovered = np.zeros((n_nodes, 6), dtype=np.float64)

    def fit_patch(nid: int, comp: int) -> float:
        els = adj[nid]
        if not els:
            return 0.0
        X = centroids[els]
        y = sigma_e[els, comp]
        if X.shape[0] < 4:
            return float(np.mean(y))
        A = np.c_[np.ones(X.shape[0]), X]
        coef, *_ = np.linalg.lstsq(A, y, rcond=None)
        p = nodes[nid]
        return float(coef[0] + coef[1] * p[0] + coef[2] * p[1] + coef[3] * p[2])

    comps = range(6) if component_index is None else [int(component_index)]
    for nid in range(n_nodes):
        for c in comps:
            recovered[nid, c] = fit_patch(nid, c)

    elem_err = np.zeros(n_elem, dtype=np.float64)
    for e in range(n_elem):
        idx = conn[e]
        idx = idx[(idx >= 0) & (idx < n_nodes)]
        if idx.size == 0:
            continue
        s_star = np.mean(recovered[idx], axis=0)
        diff = sigma_e[e] - s_star
        if component_index is None:
            elem_err[e] = float(np.linalg.norm(diff))
        else:
            elem_err[e] = abs(diff[int(component_index)])

    g = float(np.sum(elem_err**2))
    return {
        "recovered_nodal": recovered,
        "element_error": elem_err,
        "global_indicator": g,
        "eta_energy": math.sqrt(max(g, 0.0)),
    }


def rainflow_counting(signal: Sequence[float] | FloatArray) -> list[tuple[float, float]]:
    """Three-point rainflow on extrema; returns ``(range, mean)`` cycles."""
    y = np.asarray(signal, dtype=np.float64).ravel()
    if y.size < 2:
        return []
    ext: list[float] = [float(y[0])]
    for i in range(1, y.size - 1):
        if (y[i] > y[i - 1] and y[i] >= y[i + 1]) or (y[i] < y[i - 1] and y[i] <= y[i + 1]):
            ext.append(float(y[i]))
    ext.append(float(y[-1]))
    cycles: list[tuple[float, float]] = []
    stack: list[float] = []
    for value in ext:
        stack.append(value)
        while len(stack) >= 3:
            s0, s1, s2 = stack[-3], stack[-2], stack[-1]
            r1, r2 = abs(s1 - s0), abs(s2 - s1)
            if r2 <= r1:
                cycles.append((r2, 0.5 * (s1 + s2)))
                stack.pop(-2)
            else:
                break
    while len(stack) >= 2:
        a, b = stack[-2], stack[-1]
        cycles.append((abs(b - a), 0.5 * (a + b)))
        stack.pop()
    return cycles


def sn_interpolate(stress_amplitude: float, sn_table: NDArray[np.float64]) -> float:
    """Log-log interpolation on ``[S_a, N_f]`` table."""
    t = np.asarray(sn_table, dtype=np.float64)
    if t.ndim != 2 or t.shape[1] != 2:
        raise ValueError("sn_table shape (n, 2)")
    s, n = t[:, 0], t[:, 1]
    if np.any(s <= 0) or np.any(n <= 0):
        raise ValueError("positive S and N_f required")
    sa = abs(float(stress_amplitude))
    if sa <= float(np.min(s)):
        return float(n[np.argmin(s)])
    if sa >= float(np.max(s)):
        return float(n[np.argmax(s)])
    order = np.argsort(s)
    s, n = s[order], n[order]
    ls, ln = np.log10(s), np.log10(n)
    lsa = math.log10(sa)
    idx = int(np.searchsorted(ls, lsa))
    i0, i1 = idx - 1, idx
    tfrac = (lsa - ls[i0]) / (ls[i1] - ls[i0] + 1e-30)
    return float(10 ** (ln[i0] + tfrac * (ln[i1] - ln[i0])))


def miner_damage(
    cycles: Sequence[tuple[float, float]],
    sn_table: NDArray[np.float64],
) -> float:
    """Miner sum with amplitude = half stress range."""
    d = 0.0
    for rng, _ in cycles:
        amp = abs(rng) * 0.5
        if amp <= 0:
            continue
        nf = sn_interpolate(amp, sn_table)
        d += 1.0 / nf
    return float(d)


def compute_fatigue_damage(
    stress_history: Sequence[float] | FloatArray,
    sn_curve: NDArray[np.float64],
) -> dict[str, Any]:
    cyc = rainflow_counting(stress_history)
    return {"cycles": cyc, "damage": miner_damage(cyc, sn_curve), "n_cycles_extracted": len(cyc)}


def compute_buckling_load_factor(
    stiffness: FloatArray,
    geometric_stiffness: FloatArray,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Solve ``(K + lambda * Kg) phi = 0`` via ``K phi = mu Kg phi`` with ``lambda = -mu``.

    ``Kg`` must be symmetric positive definite for ``scipy.linalg.eigh``.
    """
    K, Kg = np.asarray(stiffness, dtype=np.float64), np.asarray(geometric_stiffness, dtype=np.float64)
    if K.shape != Kg.shape or K.ndim != 2:
        raise ValueError("K and Kg same square shape")
    mu, modes = scipy_linalg.eigh(K, Kg)
    load_factors = -mu
    o = np.argsort(load_factors)
    return load_factors[o], modes[:, o]


def compute_modal_effective_mass(
    eigenvectors: FloatArray,
    mass_matrix: FloatArray,
    *,
    direction: NDArray[np.float64] | None = None,
) -> dict[str, NDArray[np.float64]]:
    Phi, M = np.asarray(eigenvectors, dtype=np.float64), np.asarray(mass_matrix, dtype=np.float64)
    n = M.shape[0]
    r = np.ones(n) if direction is None else np.asarray(direction, dtype=np.float64).ravel()
    if r.size != n:
        raise ValueError("direction size mismatch")
    nm = Phi.shape[1]
    gamma = np.zeros(nm)
    meff = np.zeros(nm)
    for j in range(nm):
        ph = Phi[:, j]
        mjj = float(ph @ M @ ph)
        if mjj <= 0:
            continue
        num = float(ph @ M @ r)
        gamma[j] = num / mjj
        meff[j] = num * num / mjj
    return {"participation": gamma, "effective_mass": meff}


def compute_frequency_response(
    K: FloatArray,
    M: FloatArray,
    C: FloatArray,
    F: FloatArray,
    frequencies: Sequence[float] | FloatArray,
) -> NDArray[np.complex128]:
    Km, Mm, Cc = np.asarray(K, float), np.asarray(M, float), np.asarray(C, float)
    f = np.asarray(F, float).ravel()
    ws = np.asarray(list(frequencies), float).ravel()
    out = np.zeros((ws.size, f.size), dtype=np.complex128)
    for i, w in enumerate(ws):
        out[i] = np.linalg.solve(Km - (w**2) * Mm + 1j * w * Cc, f)
    return out


def membrane_stress(stress_values: FloatArray, coords: FloatArray) -> NDArray[np.float64]:
    s = np.asarray(stress_values, dtype=np.float64)
    if s.ndim != 2 or s.shape[1] != 6:
        raise ValueError("(n,6) Voigt required")
    return np.mean(s, axis=0)


def bending_stress(stress_values: FloatArray, coords: FloatArray) -> NDArray[np.float64]:
    s = np.asarray(stress_values, dtype=np.float64)
    z = np.asarray(coords, dtype=np.float64).ravel()
    if z.size != s.shape[0]:
        raise ValueError("coords length mismatch")
    zc = z - np.mean(z)
    bend = np.zeros(6)
    for k in range(6):
        if np.max(np.abs(zc)) < 1e-14:
            continue
        coef, *_ = np.linalg.lstsq(np.c_[np.ones_like(zc), zc], s[:, k], rcond=None)
        bend[k] = float(coef[1] * (float(np.max(z)) - float(np.min(z))) * 0.5)
    return bend


def compute_stress_linearization(
    stress_path: FloatArray,
    thickness: float,
    *,
    coords: FloatArray | None = None,
) -> dict[str, NDArray[np.float64]]:
    s = np.asarray(stress_path, dtype=np.float64)
    if s.ndim != 2 or s.shape[1] != 6:
        raise ValueError("(n,6) stress_path")
    t = float(thickness)
    if t <= 0:
        raise ValueError("positive thickness")
    z = np.linspace(-0.5 * t, 0.5 * t, s.shape[0]) if coords is None else np.asarray(coords, float).ravel()
    if z.size != s.shape[0]:
        raise ValueError("coords rows mismatch")
    mem = membrane_stress(s, z)
    bend = bending_stress(s, z)
    idx = int(np.argmax(von_mises_from_voigt(s)))
    tot = s[idx]
    return {
        "membrane": mem,
        "bending": bend,
        "peak": tot - mem - bend,
        "total_outer": tot,
        "path_coords": z,
    }


def peak_stress(
    total: FloatArray,
    membrane_part: FloatArray,
    bending_part: FloatArray,
) -> NDArray[np.float64]:
    """Nonlinear peak stress: ``sigma_peak = sigma_total - sigma_m - sigma_b`` (ASME)."""
    a = np.asarray(total, dtype=np.float64).ravel()
    m = np.asarray(membrane_part, dtype=np.float64).ravel()
    b = np.asarray(bending_part, dtype=np.float64).ravel()
    if a.size != 6 or m.size != 6 or b.size != 6:
        raise ValueError("total, membrane_part, bending_part must be length-6 Voigt vectors")
    return a - m - b


def validate_connectivity(
    connectivity: NDArray[np.integer[Any]],
    n_nodes: int,
    *,
    name: str = "connectivity",
) -> NDArray[np.int64]:
    """Return int64 connectivity; raise if indices are out of ``[0, n_nodes)``."""
    c = np.asarray(connectivity, dtype=np.int64)
    if c.ndim != 2:
        raise ValueError(f"{name} must be 2-D")
    if c.size and (np.min(c) < -1 or np.max(c) >= n_nodes):
        bad = c[(c >= 0) & (c >= n_nodes)]
        if bad.size:
            raise ValueError(f"{name} contains node index >= n_nodes ({n_nodes})")
    return c


def global_zz_energy_norm_ratio(
    element_error: FloatArray,
    strain_energy_total: float,
    *,
    volumes: FloatArray | None = None,
) -> dict[str, float]:
    """Relate ZZ element error norms to a rough relative energy error indicator.

    Computes ``eta = sqrt(sum_e (e_e^2 * V_e)) / max(U_tot, eps)`` when volumes
    are supplied; otherwise uses ``sqrt(sum e_e^2) / max(U_tot, eps)``.
    """
    ee = np.asarray(element_error, dtype=np.float64).ravel()
    if ee.size == 0:
        return {"relative_indicator": 0.0, "numerator": 0.0}
    if volumes is not None:
        v = np.asarray(volumes, dtype=np.float64).ravel()
        if v.size != ee.size:
            raise ValueError("volumes must match element_error length")
        num = float(np.sqrt(np.sum((ee**2) * v)))
    else:
        num = float(np.sqrt(np.sum(ee**2)))
    den = max(abs(float(strain_energy_total)), 1e-30)
    return {"relative_indicator": num / den, "numerator": num, "denominator": den}


def build_node_element_patch(
    connectivity: NDArray[np.integer[Any]],
    n_nodes: int,
) -> list[list[int]]:
    """For each node, list of element indices that touch it (for recovery / averaging)."""
    conn = validate_connectivity(connectivity, n_nodes)
    adj: list[list[int]] = [[] for _ in range(n_nodes)]
    for e in range(conn.shape[0]):
        for nid in conn[e]:
            if 0 <= int(nid) < n_nodes:
                adj[int(nid)].append(e)
    return adj


def extrapolate_constant_field_to_nodes(
    element_values: NDArray[np.float64],
    connectivity: NDArray[np.integer[Any]],
    n_nodes: int,
) -> NDArray[np.float64]:
    """Average scalar or vector element constants to nodes (last axis arbitrary)."""
    ev = np.asarray(element_values, dtype=np.float64)
    conn = validate_connectivity(connectivity, n_nodes)
    if ev.shape[0] != conn.shape[0]:
        raise ValueError("element_values leading dim must match n_elem")
    out_shape = (n_nodes,) + ev.shape[1:]
    nodal = np.zeros(out_shape, dtype=np.float64)
    counts = np.zeros(n_nodes, dtype=np.float64)
    for e in range(conn.shape[0]):
        row = conn[e]
        valid = row[(row >= 0) & (row < n_nodes)]
        for nid in valid:
            nodal[int(nid)] += ev[e]
            counts[int(nid)] += 1.0
    nz = counts > 0
    nodal[nz] /= counts[nz, np.newaxis] if ev.ndim > 1 else counts[nz]
    return nodal


def log_singular_stiffness_warning(matrix: FloatArray, *, label: str = "K") -> None:
    """Emit a debug log if the matrix is ill-conditioned (sanity check for dynamics)."""
    a = np.asarray(matrix, dtype=np.float64)
    if a.ndim != 2 or a.shape[0] != a.shape[1]:
        return
    try:
        w = np.linalg.cond(a)
        if w > 1e12:
            logger.warning("%s condition number very large: %s", label, w)
    except np.linalg.LinAlgError:
        logger.debug("%s singular or non-finite", label)


__all__ = [
    "MeshLike",
    "bending_stress",
    "compute_buckling_load_factor",
    "compute_error_indicator",
    "compute_fatigue_damage",
    "compute_frequency_response",
    "compute_modal_effective_mass",
    "compute_reaction_forces",
    "compute_strain_energy",
    "compute_stress_at_nodes",
    "compute_stress_linearization",
    "extrapolate_constant_field_to_nodes",
    "global_zz_energy_norm_ratio",
    "build_node_element_patch",
    "log_singular_stiffness_warning",
    "membrane_stress",
    "miner_damage",
    "peak_stress",
    "rainflow_counting",
    "sn_interpolate",
    "validate_connectivity",
]
