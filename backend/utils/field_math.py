"""
Tensor and field operations for FE post-processing: stress invariants, energy
densities, interpolation, gradients, and Gauss-to-node extrapolation helpers.
"""

from __future__ import annotations

import logging
from typing import Any

import numpy as np
from numpy.typing import NDArray
from scipy.interpolate import LinearNDInterpolator, NearestNDInterpolator
logger = logging.getLogger(__name__)

FloatArray = NDArray[np.float64]


def _as_voigt6(t: FloatArray) -> FloatArray:
    x = np.asarray(t, dtype=np.float64)
    if x.ndim == 1 and x.size == 6:
        return x.reshape(1, 6)
    if x.shape[-1] == 6:
        return x
    raise ValueError(f"Expected Voigt shape (..., 6), got {x.shape}")


def von_mises_stress(stress_tensor: FloatArray) -> np.ndarray:
    """
    Von Mises equivalent stress from symmetric stress in Voigt form
    ``[s11, s22, s33, s12, s13, s23]``.
    """
    s = _as_voigt6(stress_tensor)
    s11, s22, s33 = s[..., 0], s[..., 1], s[..., 2]
    s12, s13, s23 = s[..., 3], s[..., 4], s[..., 5]
    return np.sqrt(
        0.5
        * (
            (s11 - s22) ** 2
            + (s22 - s33) ** 2
            + (s33 - s11) ** 2
            + 6.0 * (s12**2 + s23**2 + s13**2)
        )
    )


def principal_stresses(stress_tensor: FloatArray) -> np.ndarray:
    """Return principal stresses (descending) as ``(..., 3)``."""
    s = _as_voigt6(stress_tensor)
    n = int(np.prod(s.shape[:-1]))
    out = np.zeros((n, 3), dtype=np.float64)
    flat = s.reshape(n, 6)
    for i in range(n):
        t = np.array(
            [
                [flat[i, 0], flat[i, 3], flat[i, 4]],
                [flat[i, 3], flat[i, 1], flat[i, 5]],
                [flat[i, 4], flat[i, 5], flat[i, 2]],
            ],
            dtype=np.float64,
        )
        w = np.linalg.eigvalsh(t)
        out[i] = w[::-1]
    return out.reshape(s.shape[:-1] + (3,))


def strain_energy_density(stress: FloatArray, strain: FloatArray) -> np.ndarray:
    """Strain energy density ``0.5 * sigma : epsilon`` in Voigt form."""
    sig = _as_voigt6(stress)
    eps = _as_voigt6(strain)
    return 0.5 * np.sum(sig * eps, axis=-1)


def displacement_magnitude(displacement: FloatArray) -> np.ndarray:
    """Euclidean norm of displacement vectors ``(..., 3)``."""
    u = np.asarray(displacement, dtype=np.float64)
    return np.sqrt(np.sum(u**2, axis=-1))


def interpolate_field(
    field: FloatArray,
    from_mesh: tuple[FloatArray, Any],
    to_mesh: tuple[FloatArray, Any],
    *,
    method: str = "linear",
) -> np.ndarray:
    """
    Interpolate nodal *field* from *from_mesh* points to *to_mesh* points.

    Parameters
    ----------
    field
        ``(Nf, C)`` or ``(Nf,)`` values at source nodes.
    from_mesh
        ``(points, None)`` — only source ``points`` array is used.
    to_mesh
        ``(points, None)`` — target points.
    method
        ``linear`` (Delaunay) or ``nearest``.
    """
    src_pts = np.asarray(from_mesh[0], dtype=np.float64)
    tgt_pts = np.asarray(to_mesh[0], dtype=np.float64)
    vals = np.asarray(field, dtype=np.float64)
    if vals.ndim == 1:
        vals = vals.reshape(-1, 1)
    dim = src_pts.shape[1]
    if dim not in (2, 3):
        raise ValueError("interpolate_field supports 2D/3D point clouds only")
    out = np.zeros((tgt_pts.shape[0], vals.shape[1]), dtype=np.float64)
    for c in range(vals.shape[1]):
        if method == "nearest":
            itp = NearestNDInterpolator(src_pts[:, :dim], vals[:, c])
        else:
            try:
                itp = LinearNDInterpolator(src_pts[:, :dim], vals[:, c], fill_value=np.nan)
            except Exception as exc:  # noqa: BLE001
                logger.warning("LinearNDInterpolator failed (%s); falling back to nearest", exc)
                itp = NearestNDInterpolator(src_pts[:, :dim], vals[:, c])
        col = itp(tgt_pts[:, :dim])
        nan_mask = np.isnan(col)
        if np.any(nan_mask):
            nitp = NearestNDInterpolator(src_pts[:, :dim], vals[:, c])
            col[nan_mask] = nitp(tgt_pts[nan_mask, :dim])
        out[:, c] = col
    return out


def gradient_field(
    scalar_field: FloatArray,
    mesh: Any,
) -> np.ndarray:
    """
    Per-node gradient estimate using local least-squares fits on nearest neighbors.

    *mesh* must expose ``points`` like ``meshio.Mesh``.
    """
    pts = np.asarray(mesh.points, dtype=np.float64)
    u = np.asarray(scalar_field, dtype=np.float64).ravel()
    grad = np.zeros((pts.shape[0], pts.shape[1]), dtype=np.float64)
    for i in range(pts.shape[0]):
        dist = np.linalg.norm(pts - pts[i], axis=1)
        idx = np.argsort(dist)[1 : min(12, pts.shape[0])]
        if idx.size < pts.shape[1]:
            continue
        mat = pts[idx] - pts[i]
        du = u[idx] - u[i]
        try:
            g, *_ = np.linalg.lstsq(mat, du, rcond=None)
        except np.linalg.LinAlgError:
            g = np.zeros(pts.shape[1], dtype=np.float64)
        grad[i] = g
    return grad


def divergence_field(vector_field: FloatArray, mesh: Any) -> np.ndarray:
    """Approximate divergence at nodes using the same LSQ stencil as :func:`gradient_field`."""
    pts = np.asarray(mesh.points, dtype=np.float64)
    v = np.asarray(vector_field, dtype=np.float64)
    if v.shape[0] != pts.shape[0]:
        raise ValueError("vector_field rows must match mesh node count")
    div = np.zeros((pts.shape[0],), dtype=np.float64)
    for i in range(pts.shape[0]):
        dist = np.linalg.norm(pts - pts[i], axis=1)
        idx = np.argsort(dist)[1 : min(10, pts.shape[0])]
        if idx.size < pts.shape[1]:
            continue
        mat = pts[idx] - pts[i]
        out = np.zeros(pts.shape[1], dtype=np.float64)
        for d in range(pts.shape[1]):
            dv = v[idx, d] - v[i, d]
            try:
                g, *_ = np.linalg.lstsq(mat, dv, rcond=None)
                out[d] = g[d]
            except np.linalg.LinAlgError:
                continue
        div[i] = float(np.sum(out))
    return div


def average_to_nodes(
    element_field: FloatArray,
    connectivity: np.ndarray,
    n_nodes: int,
) -> np.ndarray:
    """
    Average element-centered values to nodes (Laplacian-style patch average).

    Parameters
    ----------
    element_field
        ``(E, C)`` or ``(E,)`` per element data.
    connectivity
        ``(E, K)`` zero-based indices.
    n_nodes
        Total node count.
    """
    ef = np.asarray(element_field, dtype=np.float64)
    if ef.ndim == 1:
        ef = ef.reshape(-1, 1)
    conn = np.asarray(connectivity, dtype=np.int64)
    e, c = ef.shape
    acc = np.zeros((n_nodes, c), dtype=np.float64)
    w = np.zeros((n_nodes, 1), dtype=np.float64)
    for i in range(e):
        rows = conn[i]
        acc[rows] += ef[i]
        w[rows] += 1.0
    w = np.maximum(w, 1e-30)
    return acc / w


def extrapolate_gauss_to_nodes(
    gauss_field: FloatArray,
    elements: np.ndarray,
    nodes: FloatArray,
) -> np.ndarray:
    """
    Extrapolate per-element constant Gauss data to nodes via simple averaging.

    Parameters
    ----------
    gauss_field
        ``(E, C)`` samples (one Gauss point / element assumed).
    elements
        ``(E, K)`` connectivity (zero-based).
    nodes
        ``(N, 3)`` coordinates (unused; reserved for higher-order extrapolation).
    """
    _ = np.asarray(nodes, dtype=np.float64)
    gf = np.asarray(gauss_field, dtype=np.float64)
    conn = np.asarray(elements, dtype=np.int64)
    n_nodes = int(conn.max() + 1) if conn.size else 0
    return average_to_nodes(gf, conn, n_nodes)


__all__ = [
    "average_to_nodes",
    "displacement_magnitude",
    "divergence_field",
    "extrapolate_gauss_to_nodes",
    "gradient_field",
    "interpolate_field",
    "principal_stresses",
    "strain_energy_density",
    "von_mises_stress",
]
