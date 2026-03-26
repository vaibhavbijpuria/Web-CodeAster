"""Contact mechanics helpers: pair definitions, detection, Code_Aster command snippets.

Implements node-to-surface style gap detection for coarse pre-checks, generation of
``DEFI_CONTACT``-style command blocks for Code_Aster studies, approximate contact
force post-processing from gap kinematics, and validation against boundary-condition
group overlap.

This module is intentionally mesh-agnostic: pass NumPy arrays for node coordinates
and surface connectivity. Production workflows should cross-check generated commands
with the official Code_Aster documentation for your version.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Iterable, Sequence

import numpy as np
from numpy.typing import NDArray

logger = logging.getLogger(__name__)

FloatArray = NDArray[np.floating[Any]]


class ContactAlgorithm(str, Enum):
    """Supported contact algorithm keywords for command generation."""

    PENALISATION = "PENALISATION"
    LAGRANGIEN = "LAGRANGIEN"
    GCP = "GCP"
    LAC = "LAC"


class FrictionModel(str, Enum):
    """Friction constitutive labels."""

    COULOMB = "COULOMB"
    TRESCA = "TRESCA"


class ContactStatus(str, Enum):
    OPEN = "open"
    SLIDING = "sliding"
    STICKING = "sticking"


@dataclass
class ContactPair:
    """One master/slave contact interface definition."""

    name: str
    master_group: str
    slave_group: str
    friction_coefficient: float = 0.0
    algorithm: ContactAlgorithm = ContactAlgorithm.PENALISATION
    friction_model: FrictionModel = FrictionModel.COULOMB
    penalty_normal: float | None = None
    penalty_tangent: float | None = None
    search_distance: float | None = None
    meta: dict[str, Any] = field(default_factory=dict)


def _triangle_normal(p0: NDArray[np.float64], p1: NDArray[np.float64], p2: NDArray[np.float64]) -> NDArray[np.float64]:
    e1, e2 = p1 - p0, p2 - p0
    n = np.cross(e1, e2)
    ln = np.linalg.norm(n)
    if ln < 1e-30:
        return np.zeros(3, dtype=np.float64)
    return n / ln


def _project_point_on_triangle(
    p: NDArray[np.float64],
    a: NDArray[np.float64],
    b: NDArray[np.float64],
    c: NDArray[np.float64],
) -> tuple[NDArray[np.float64], float]:
    """Closest point on triangle ABC to P; return (closest, signed distance along normal)."""
    n = _triangle_normal(a, b, c)
    if np.linalg.norm(n) < 1e-14:
        return a.copy(), 0.0
    # plane projection
    t = float(np.dot(p - a, n))
    proj = p - t * n
    # Barycentric inside test + clamp to edges (Möller–Trumbore style simplified)
    v0, v1, v2 = b - a, c - a, proj - a
    d00 = float(np.dot(v0, v0))
    d01 = float(np.dot(v0, v1))
    d11 = float(np.dot(v1, v1))
    d20 = float(np.dot(v2, v0))
    d21 = float(np.dot(v2, v1))
    denom = d00 * d11 - d01 * d01 + 1e-30
    v = (d11 * d20 - d01 * d21) / denom
    w = (d00 * d21 - d01 * d20) / denom
    u = 1.0 - v - w
    if u >= 0 and v >= 0 and w >= 0:
        closest = u * a + v * b + w * c
    else:
        # fall back: closest of edges (coarse)
        def closest_seg(q: NDArray[np.float64], s0: NDArray[np.float64], s1: NDArray[np.float64]) -> NDArray[np.float64]:
            t2 = float(np.dot(q - s0, s1 - s0)) / (np.dot(s1 - s0, s1 - s0) + 1e-30)
            t2 = max(0.0, min(1.0, t2))
            return s0 + t2 * (s1 - s0)

        c1 = closest_seg(proj, a, b)
        c2 = closest_seg(proj, b, c)
        c3 = closest_seg(proj, c, a)
        d1 = np.linalg.norm(proj - c1)
        d2 = np.linalg.norm(proj - c2)
        d3 = np.linalg.norm(proj - c3)
        candidates = [(d1, c1), (d2, c2), (d3, c3)]
        closest = min(candidates, key=lambda x: x[0])[1]
    signed_gap = float(np.dot(p - closest, n))
    return closest, signed_gap


@dataclass
class MeshContactView:
    """Node coordinates and group masks for contact detection."""

    nodes: NDArray[np.float64]
    master_faces: NDArray[np.int64]
    slave_node_indices: NDArray[np.int64]
    master_group: str
    slave_group: str


def detect_contact(
    mesh: MeshContactView,
    *,
    penetration_tol: float = 1e-9,
    friction_coefficient: float = 0.0,
    tangential_threshold: float = 1e-6,
) -> list[dict[str, Any]]:
    """Node-to-triangle closest master face for each slave node.

    For each slave node, finds the closest point on master surface triangles,
    computes gap (signed along master normal) and classifies status:

    * ``open``: gap > tol
    * ``sticking``: |gap| <= tol and (no tangential motion proxy → zero here)
    * ``sliding``: placeholder when friction > 0 and tangential test passes

    Returns one dict per slave node with keys: ``slave_node``, ``master_face``,
    ``gap``, ``penetration``, ``closest_point``, ``normal``, ``status``.
    """
    nodes = np.asarray(mesh.nodes, dtype=np.float64)
    mf = np.asarray(mesh.master_faces, dtype=np.int64)
    slaves = np.asarray(mesh.slave_node_indices, dtype=np.int64).ravel()
    out: list[dict[str, Any]] = []
    if mf.ndim != 2 or mf.shape[1] != 3:
        raise ValueError("master_faces must be (n_tri, 3) node indices")

    for sn in slaves:
        if sn < 0 or sn >= nodes.shape[0]:
            logger.warning("slave node index %s out of range", sn)
            continue
        p = nodes[int(sn)]
        best_d = math.inf
        best_rec: dict[str, Any] | None = None
        for fi in range(mf.shape[0]):
            i0, i1, i2 = int(mf[fi, 0]), int(mf[fi, 1]), int(mf[fi, 2])
            a, b, c = nodes[i0], nodes[i1], nodes[i2]
            q, g = _project_point_on_triangle(p, a, b, c)
            d = float(np.linalg.norm(p - q))
            if d < best_d:
                n = _triangle_normal(a, b, c)
                pen = max(0.0, -g)
                if g > penetration_tol:
                    st = ContactStatus.OPEN
                elif friction_coefficient <= 0:
                    st = ContactStatus.SLIDING
                else:
                    st = ContactStatus.STICKING if d < tangential_threshold else ContactStatus.SLIDING
                best_d = d
                best_rec = {
                    "slave_node": int(sn),
                    "master_face": int(fi),
                    "gap": g,
                    "penetration": pen,
                    "closest_point": q,
                    "normal": n,
                    "status": st.value,
                }
        if best_rec is not None:
            out.append(best_rec)
    return out


def generate_contact_comm(contact_pairs: Sequence[ContactPair]) -> str:
    """Emit a Code_Aster-style ``DEFI_CONTACT`` command block (template, not executed)."""
    lines: list[str] = []
    lines.append("# --- Generated contact definitions (verify against Code_Aster manual) ---")
    for cp in contact_pairs:
        lines.append(f"# Pair: {cp.name}")
        lines.append("DEFI_CONTACT(")
        lines.append(f"    INFO=_F(ALGO='{cp.algorithm.value}',")
        lines.append(f"           FROTTEMENT='{cp.friction_model.value}',")
        lines.append(f"           COEF_FROT={cp.friction_coefficient:.8g},")
        if cp.penalty_normal is not None:
            lines.append(f"           PENALISATION_NORMALE={cp.penalty_normal:.8g},")
        if cp.penalty_tangent is not None:
            lines.append(f"           PENALISATION_TANGENTE={cp.penalty_tangent:.8g},")
        if cp.search_distance is not None:
            lines.append(f"           DISTANCE_RECHERCHE={cp.search_distance:.8g},")
        lines.append("           ),")
        lines.append(f"    ZONE_ESCLAVE=_F(GROUP_MA_ESCLAVE='{cp.slave_group}',")
        lines.append(f"                    GROUP_MA_MAITRE='{cp.master_group}',")
        lines.append("                    ),")
        lines.append("    )")
        lines.append("")
    return "\n".join(lines)


def compute_contact_forces(
    displacement: FloatArray,
    contact_pairs: Sequence[ContactPair],
    *,
    stiffness_scale: float = 1.0,
    gap_records: Sequence[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Approximate normal contact pressure proxy from gap and penalty-style scale.

    Without a full FE assembly, returns a diagnostic dict: if ``gap_records`` is
    provided (from ``detect_contact``), ``pressure_proxy[i] = k * penetration_i``.
    """
    u = np.asarray(displacement, dtype=np.float64).ravel()
    _ = u  # reserved for future coupling to nodal gap rates
    result: dict[str, Any] = {"pairs": [], "stiffness_scale": float(stiffness_scale)}
    if gap_records is None:
        for cp in contact_pairs:
            result["pairs"].append(
                {
                    "name": cp.name,
                    "note": "No gap_records; run detect_contact on mesh view first.",
                }
            )
        return result
    k = float(stiffness_scale)
    pressures = [k * float(rec.get("penetration", 0.0)) for rec in gap_records]
    result["gap_records"] = list(gap_records)
    result["pressure_proxy"] = pressures
    return result


def validate_contact_definition(
    contact_pairs: Sequence[ContactPair],
    mesh: dict[str, Any],
    *,
    bc_groups: Iterable[str] | None = None,
) -> list[str]:
    """Check contact groups for obvious conflicts with BC groups (overlap warnings)."""
    warnings: list[str] = []
    bc_set = set(bc_groups or [])
    groups_ma = set(mesh.get("groups_ma", []) or [])
    groups_no = set(mesh.get("groups_no", []) or [])
    for cp in contact_pairs:
        for g in (cp.master_group, cp.slave_group):
            if g in bc_set:
                warnings.append(f"Contact group '{g}' also listed as BC group — verify constraints.")
            if groups_ma and g not in groups_ma and g not in groups_no:
                warnings.append(f"Group '{g}' not found in mesh group lists — may be undefined.")
    if not contact_pairs:
        warnings.append("No contact pairs defined.")
    for cp in contact_pairs:
        if cp.friction_coefficient < 0:
            warnings.append(f"Pair '{cp.name}' has negative friction coefficient.")
        if cp.algorithm == ContactAlgorithm.LAGRANGIEN and cp.penalty_normal is not None:
            warnings.append(f"Pair '{cp.name}': penalty set with LAGRANGIEN — usually redundant.")
    return warnings


def summarize_contact_state(gap_records: Sequence[dict[str, Any]]) -> dict[str, int]:
    """Count open/sliding/sticking from ``detect_contact`` output."""
    counts = {s.value: 0 for s in ContactStatus}
    for rec in gap_records:
        st = str(rec.get("status", "open"))
        if st in counts:
            counts[st] += 1
        else:
            counts[ContactStatus.OPEN.value] += 1
    return counts


def pair_from_dict(data: dict[str, Any]) -> ContactPair:
    """Build ``ContactPair`` from JSON-like dict (API boundary)."""
    algo = ContactAlgorithm(str(data.get("algorithm", ContactAlgorithm.PENALISATION.value)))
    fr = FrictionModel(str(data.get("friction_model", FrictionModel.COULOMB.value)))
    return ContactPair(
        name=str(data["name"]),
        master_group=str(data["master_group"]),
        slave_group=str(data["slave_group"]),
        friction_coefficient=float(data.get("friction_coefficient", 0.0)),
        algorithm=algo,
        friction_model=fr,
        penalty_normal=data.get("penalty_normal"),
        penalty_tangent=data.get("penalty_tangent"),
        search_distance=data.get("search_distance"),
        meta=dict(data.get("meta") or {}),
    )


def friction_coulomb_threshold(
    normal_force: float,
    friction_coefficient: float,
    *,
    tangential_traction: float,
) -> bool:
    """Return True if |t_t| <= mu * |t_n| (Coulomb stick condition, scalar proxy)."""
    mu = float(friction_coefficient)
    tn = abs(float(normal_force))
    tt = abs(float(tangential_traction))
    return tt <= mu * tn + 1e-12


def merge_contact_pairs(pairs: Sequence[ContactPair]) -> list[ContactPair]:
    """Deduplicate by ``name`` (last wins), preserving order of first occurrence names."""
    seen: dict[str, ContactPair] = {}
    order: list[str] = []
    for p in pairs:
        if p.name not in seen:
            order.append(p.name)
        seen[p.name] = p
    return [seen[k] for k in order]


def estimate_contact_search_radius(nodes: FloatArray, slave_indices: Sequence[int]) -> float:
    """Heuristic search radius from slave-node bounding sphere diameter fraction."""
    xyz = np.asarray(nodes, dtype=np.float64)
    idx = np.asarray(list(slave_indices), dtype=np.int64).ravel()
    if idx.size == 0:
        return 0.0
    pts = xyz[idx]
    c = np.mean(pts, axis=0)
    r = float(np.max(np.linalg.norm(pts - c, axis=1)))
    return max(r * 0.25, 1e-6)


def export_contact_pairs_json_serializable(pairs: Sequence[ContactPair]) -> list[dict[str, Any]]:
    """Serialize pairs for REST / job payloads."""
    out: list[dict[str, Any]] = []
    for p in pairs:
        out.append(
            {
                "name": p.name,
                "master_group": p.master_group,
                "slave_group": p.slave_group,
                "friction_coefficient": p.friction_coefficient,
                "algorithm": p.algorithm.value,
                "friction_model": p.friction_model.value,
                "penalty_normal": p.penalty_normal,
                "penalty_tangent": p.penalty_tangent,
                "search_distance": p.search_distance,
                "meta": dict(p.meta),
            }
        )
    return out


__all__ = [
    "ContactAlgorithm",
    "ContactPair",
    "ContactStatus",
    "FrictionModel",
    "MeshContactView",
    "compute_contact_forces",
    "detect_contact",
    "estimate_contact_search_radius",
    "export_contact_pairs_json_serializable",
    "friction_coulomb_threshold",
    "generate_contact_comm",
    "merge_contact_pairs",
    "pair_from_dict",
    "summarize_contact_state",
    "validate_contact_definition",
]
