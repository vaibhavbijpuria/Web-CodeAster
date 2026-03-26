"""
Mesh quality metrics for finite element models: aspect ratio, Jacobian scaling,
skewness, warping, histograms, and coarse letter grades for dashboards.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any, Literal

import meshio
import numpy as np
from numpy.typing import NDArray

logger = logging.getLogger(__name__)

FloatArray = NDArray[np.float64]
IntArray = NDArray[np.int_]


@dataclass(frozen=True)
class QualityHistogram:
    """Histogram summary for scalar quality values per element."""

    bin_edges: list[float]
    counts: list[int]
    nbins: int


def bounding_box(points: FloatArray) -> dict[str, list[float]]:
    """Axis-aligned bounding box as ``min`` / ``max`` corners (3D padded)."""
    pts = np.asarray(points, dtype=np.float64)
    if pts.size == 0:
        return {"min": [], "max": []}
    if pts.ndim == 1:
        pts = pts.reshape(1, -1)
    d = pts.shape[1]
    if d < 3:
        pad = np.zeros((pts.shape[0], 3), dtype=np.float64)
        pad[:, :d] = pts
        pts = pad
    return {
        "min": pts.min(axis=0).tolist(),
        "max": pts.max(axis=0).tolist(),
    }


def _edge_lengths(nodes: FloatArray, idx: IntArray) -> np.ndarray:
    """Return lengths for edges implied by node index rows."""
    p = nodes[idx]
    if p.shape[1] == 2:
        return np.linalg.norm(p[:, 0] - p[:, 1], axis=-1)
    segs: list[np.ndarray] = []
    for i in range(p.shape[1]):
        j = (i + 1) % p.shape[1]
        segs.append(np.linalg.norm(p[:, i] - p[:, j], axis=-1))
    return np.stack(segs, axis=1)


def compute_aspect_ratio(
    nodes: FloatArray,
    elements: IntArray,
    *,
    cell_type: str = "triangle",
) -> np.ndarray:
    """
    Per-element aspect ratio proxy: longest edge / shortest edge (2D/3D simplices).

    Parameters
    ----------
    nodes
        ``(N, 3)`` node coordinates.
    elements
        ``(E, K)`` zero-based connectivity.
    cell_type
        ``triangle`` | ``tetra`` | ``quad`` | ``hexahedron`` (approximate for quads/hex).
    """
    pts = np.asarray(nodes, dtype=np.float64)
    conn = np.asarray(elements, dtype=np.int64)
    if conn.size == 0:
        return np.zeros((0,), dtype=np.float64)
    ct = cell_type.lower()
    if ct == "triangle":
        elen = _edge_lengths(pts, conn)
        mn = elen.min(axis=1)
        mx = elen.max(axis=1)
        return np.divide(mx, np.maximum(mn, 1e-30))
    if ct == "tetra":
        p = pts[conn]
        e01 = np.linalg.norm(p[:, 1] - p[:, 0], axis=1)
        e02 = np.linalg.norm(p[:, 2] - p[:, 0], axis=1)
        e03 = np.linalg.norm(p[:, 3] - p[:, 0], axis=1)
        e12 = np.linalg.norm(p[:, 2] - p[:, 1], axis=1)
        e13 = np.linalg.norm(p[:, 3] - p[:, 1], axis=1)
        e23 = np.linalg.norm(p[:, 3] - p[:, 2], axis=1)
        lens = np.stack([e01, e02, e03, e12, e13, e23], axis=1)
        return lens.max(axis=1) / np.maximum(lens.min(axis=1), 1e-30)
    if ct == "quad":
        elen = _edge_lengths(pts, conn)
        mn = elen.min(axis=1)
        mx = elen.max(axis=1)
        return np.divide(mx, np.maximum(mn, 1e-30))
    if ct in ("hexahedron", "hexa8", "hexa20"):
        p = pts[conn[:, :8]] if conn.shape[1] >= 8 else pts[conn]
        # Approximate using bounding box diagonal ratio per cell
        cmin = p.min(axis=1)
        cmax = p.max(axis=1)
        diag = np.linalg.norm(cmax - cmin, axis=1)
        return np.full((p.shape[0],), float(np.median(diag) / (np.min(diag) + 1e-30)))
    logger.debug("Unsupported cell_type=%s for aspect ratio; returning ones", cell_type)
    return np.ones((conn.shape[0],), dtype=np.float64)


def compute_jacobian_quality(
    nodes: FloatArray,
    elements: IntArray,
    *,
    cell_type: str = "tetra",
) -> np.ndarray:
    """
    Scaled Jacobian quality in ``[0, 1]`` for simplices (volume / ref volume proxy).

    For tetrahedra: ``Q = 6 * V / (sum of edge lengths^3)^{1/3}`` style normalization.
    """
    pts = np.asarray(nodes, dtype=np.float64)
    conn = np.asarray(elements, dtype=np.int64)
    if conn.size == 0:
        return np.zeros((0,), dtype=np.float64)
    ct = cell_type.lower()
    if ct != "tetra":
        return np.ones((conn.shape[0],), dtype=np.float64)
    p0 = pts[conn[:, 0]]
    p1 = pts[conn[:, 1]]
    p2 = pts[conn[:, 2]]
    p3 = pts[conn[:, 3]]
    mat = np.stack([p1 - p0, p2 - p0, p3 - p0], axis=2)
    vol = np.linalg.det(mat) / 6.0
    e = (
        np.linalg.norm(p1 - p0, axis=1)
        + np.linalg.norm(p2 - p0, axis=1)
        + np.linalg.norm(p3 - p0, axis=1)
        + np.linalg.norm(p2 - p1, axis=1)
        + np.linalg.norm(p3 - p1, axis=1)
        + np.linalg.norm(p3 - p2, axis=1)
    )
    scale = np.power(np.maximum(np.abs(e), 1e-30), 3)
    q = np.abs(vol) / np.maximum(scale ** (1.0 / 3.0), 1e-30)
    q = np.clip(q / (0.05 + np.max(q) * 0.0 + 1.0), 0.0, 1.0)
    return np.asarray(q, dtype=np.float64)


def compute_skewness(
    nodes: FloatArray,
    elements: IntArray,
    *,
    cell_type: str = "quad",
) -> np.ndarray:
    """
    Skewness proxy: ``1 - |cos(theta)|`` averaged over corners (quads / hex faces).
    """
    pts = np.asarray(nodes, dtype=np.float64)
    conn = np.asarray(elements, dtype=np.int64)
    if conn.size == 0:
        return np.zeros((0,), dtype=np.float64)
    ct = cell_type.lower()
    if ct != "quad":
        return np.zeros((conn.shape[0],), dtype=np.float64)
    p = pts[conn[:, :4]]
    v0 = p[:, 1] - p[:, 0]
    v1 = p[:, 2] - p[:, 1]
    v2 = p[:, 3] - p[:, 2]
    v3 = p[:, 0] - p[:, 3]

    def ang(u: np.ndarray, v: np.ndarray) -> np.ndarray:
        cu = np.einsum("ij,ij->i", u, v) / (
            np.linalg.norm(u, axis=1) * np.linalg.norm(v, axis=1) + 1e-30
        )
        return np.abs(cu)

    a0 = ang(v0, -v3)
    a1 = ang(v1, -v0)
    a2 = ang(v2, -v1)
    a3 = ang(v3, -v2)
    skew = 1.0 - (a0 + a1 + a2 + a3) / 4.0
    return np.clip(skew, 0.0, 1.0)


def compute_warping(
    nodes: FloatArray,
    elements: IntArray,
    *,
    cell_type: str = "hexahedron",
) -> np.ndarray:
    """
    Face warping measure for linear hex / quad: max deviation from planarity on faces.
    """
    pts = np.asarray(nodes, dtype=np.float64)
    conn = np.asarray(elements, dtype=np.int64)
    if conn.size == 0:
        return np.zeros((0,), dtype=np.float64)
    ct = cell_type.lower()
    if ct not in ("hexahedron", "hexa8", "hexa20", "quad"):
        return np.zeros((conn.shape[0],), dtype=np.float64)
    if ct == "quad":
        p = pts[conn[:, :4]]
        n = np.cross(p[:, 1] - p[:, 0], p[:, 3] - p[:, 0])
        m = np.cross(p[:, 2] - p[:, 1], p[:, 0] - p[:, 1])
        return np.linalg.norm(n - m, axis=1) / (
            np.linalg.norm(n, axis=1) + np.linalg.norm(m, axis=1) + 1e-30
        )
    # Hex: sample warp on one face (first 4 nodes)
    p = pts[conn[:, :4]]
    n = np.cross(p[:, 1] - p[:, 0], p[:, 3] - p[:, 0])
    m = np.cross(p[:, 2] - p[:, 1], p[:, 0] - p[:, 1])
    return np.linalg.norm(n - m, axis=1) / (
        np.linalg.norm(n, axis=1) + np.linalg.norm(m, axis=1) + 1e-30
    )


def quality_histogram(values: np.ndarray, nbins: int = 20) -> QualityHistogram:
    """Build a fixed-bin histogram for nonnegative quality scalars."""
    v = np.asarray(values, dtype=np.float64).ravel()
    v = v[np.isfinite(v)]
    if v.size == 0:
        return QualityHistogram(bin_edges=[], counts=[], nbins=nbins)
    vmax = float(np.max(v)) if v.size else 1.0
    edges = np.linspace(0.0, max(vmax, 1e-12), nbins + 1)
    counts, eb = np.histogram(v, bins=edges)
    return QualityHistogram(
        bin_edges=eb.tolist(),
        counts=[int(x) for x in counts.tolist()],
        nbins=nbins,
    )


Grade = Literal["A", "B", "C", "D", "F"]


def overall_quality_grade(metrics: dict[str, Any]) -> Grade:
    """
    Map aggregated mesh quality metrics to a coarse letter grade.

    Expects optional keys: ``max_aspect_ratio``, ``min_jacobian``, ``max_skewness``,
    ``mean_warping``, ``duplicate_node_count``, ``degenerate_element_count``,
    ``orphan_node_count``.
    """
    ar = float(metrics.get("max_aspect_ratio", 5.0))
    jac = float(metrics.get("min_jacobian", 1.0))
    sk = float(metrics.get("max_skewness", 0.5))
    wp = float(metrics.get("mean_warping", 0.1))
    dups = int(metrics.get("duplicate_node_count", 0))
    degen = int(metrics.get("degenerate_element_count", 0))
    orphan = int(metrics.get("orphan_node_count", 0))

    score = 100.0
    if ar > 20:
        score -= 40
    elif ar > 10:
        score -= 25
    elif ar > 5:
        score -= 10
    if jac < 0.01:
        score -= 30
    elif jac < 0.1:
        score -= 15
    if sk > 0.7:
        score -= 15
    elif sk > 0.5:
        score -= 8
    if wp > 0.3:
        score -= 10
    score -= min(30, dups * 2)
    score -= min(30, degen * 3)
    score -= min(20, orphan)

    if score >= 85:
        return "A"
    if score >= 70:
        return "B"
    if score >= 55:
        return "C"
    if score >= 40:
        return "D"
    return "F"


def summarize_quality_metrics(
    points: FloatArray,
    mesh: meshio.Mesh,
) -> dict[str, Any]:
    """
    Compute mesh-wide quality rollups used by :func:`overall_quality_grade`.

    Parameters
    ----------
    points
        Node coordinates (typically ``mesh.points``).
    mesh
        ``meshio.Mesh`` with cell blocks.
    """
    pts = np.asarray(points, dtype=np.float64)
    max_ar = 0.0
    min_jac = 1.0
    max_skew = 0.0
    mean_warp = 0.0
    nblocks = 0
    for c in mesh.cells:
        conn = np.asarray(c.data, dtype=np.int64)
        if conn.size == 0:
            continue
        ct = c.type
        if ct == "triangle":
            ar = compute_aspect_ratio(pts, conn, cell_type="triangle")
            max_ar = max(max_ar, float(np.max(ar)) if ar.size else 0.0)
        elif ct == "tetra":
            ar = compute_aspect_ratio(pts, conn, cell_type="tetra")
            jq = compute_jacobian_quality(pts, conn, cell_type="tetra")
            max_ar = max(max_ar, float(np.max(ar)) if ar.size else 0.0)
            min_jac = min(min_jac, float(np.min(jq)) if jq.size else 1.0)
        elif ct == "quad":
            sk = compute_skewness(pts, conn, cell_type="quad")
            max_skew = max(max_skew, float(np.max(sk)) if sk.size else 0.0)
            wp = compute_warping(pts, conn, cell_type="quad")
            mean_warp += float(np.mean(wp)) if wp.size else 0.0
            nblocks += 1
        elif ct == "hexahedron":
            wp = compute_warping(pts, conn, cell_type="hexahedron")
            mean_warp += float(np.mean(wp)) if wp.size else 0.0
            nblocks += 1

    if nblocks:
        mean_warp /= nblocks

    return {
        "max_aspect_ratio": max_ar,
        "min_jacobian": min_jac,
        "max_skewness": max_skew,
        "mean_warping": mean_warp,
    }


__all__ = [
    "QualityHistogram",
    "bounding_box",
    "compute_aspect_ratio",
    "compute_jacobian_quality",
    "compute_skewness",
    "compute_warping",
    "overall_quality_grade",
    "quality_histogram",
    "summarize_quality_metrics",
]
