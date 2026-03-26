"""CAD-style geometry utilities: mass properties, sections, bounding boxes, distances."""

from __future__ import annotations

import logging
from typing import Any, Sequence

import numpy as np
from numpy.typing import NDArray

logger = logging.getLogger(__name__)

FloatArray = NDArray[np.floating[Any]]


def _tet_volume(a: NDArray[np.float64], b: NDArray[np.float64], c: NDArray[np.float64], d: NDArray[np.float64]) -> float:
    return abs(float(np.dot(a - d, np.cross(b - d, c - d))) / 6.0)


def compute_mass_properties(
    nodes: FloatArray,
    elements: NDArray[np.integer[Any]],
    densities: FloatArray,
    *,
    assume_tets: bool = True,
) -> dict[str, Any]:
    """Total mass, center of gravity, and inertia tensor (about global origin).

    For 4-node tetrahedra in ``elements`` (n_tet, 4), volume and centroid per
    element use the standard formula; inertia uses ``sum rho V (d^2 I - d d^T)``
    with ``d`` the vector from origin to element centroid (parallel axis from
    centroid to origin composed with solid tet inertia approximated as point mass
    at centroid for simplicity — suitable for coarse FEA lumping).

    Parameters
    ----------
    nodes
        (n_nodes, 3) coordinates.
    elements
        (n_elem, 4) connectivity for tets when ``assume_tets`` is True.
    densities
        Per-element density, length ``n_elem``.
    """
    xyz = np.asarray(nodes, dtype=np.float64)
    conn = np.asarray(elements, dtype=np.int64)
    rho = np.asarray(densities, dtype=np.float64).ravel()
    if not assume_tets or conn.ndim != 2 or conn.shape[1] != 4:
        raise ValueError("Currently only 4-node tetrahedra are supported")
    if rho.size != conn.shape[0]:
        raise ValueError("densities must match element count")
    total_m = 0.0
    cg_num = np.zeros(3, dtype=np.float64)
    I = np.zeros((3, 3), dtype=np.float64)
    eye = np.eye(3, dtype=np.float64)
    for e in range(conn.shape[0]):
        i0, i1, i2, i3 = conn[e]
        a, b, c, d = xyz[i0], xyz[i1], xyz[i2], xyz[i3]
        v = _tet_volume(a, b, c, d)
        if v <= 0:
            logger.debug("Non-positive tet volume at element %s", e)
        ce = 0.25 * (a + b + c + d)
        m = rho[e] * v
        total_m += m
        cg_num += m * ce
        dvec = ce.reshape(3, 1)
        r2 = float(np.dot(ce, ce))
        I += m * (r2 * eye - dvec @ dvec.T)
    if total_m <= 0:
        raise ValueError("Total mass is non-positive; check mesh and densities")
    cg = cg_num / total_m
    return {
        "mass": float(total_m),
        "center_of_gravity": cg.tolist(),
        "inertia_origin": I.tolist(),
    }


def compute_bounding_box(nodes: FloatArray) -> dict[str, Any]:
    """Axis-aligned bounding box: min, max, dimensions."""
    p = np.asarray(nodes, dtype=np.float64)
    if p.ndim != 2 or p.shape[1] != 3:
        raise ValueError("nodes must be (n, 3)")
    mn = np.min(p, axis=0)
    mx = np.max(p, axis=0)
    return {
        "min": mn.tolist(),
        "max": mx.tolist(),
        "dimensions": (mx - mn).tolist(),
    }


def compute_surface_area(surface_faces: NDArray[np.integer[Any]], nodes: FloatArray) -> float:
    """Sum triangle areas for connectivity (n_tri, 3)."""
    f = np.asarray(surface_faces, dtype=np.int64)
    xyz = np.asarray(nodes, dtype=np.float64)
    if f.ndim != 2 or f.shape[1] != 3:
        raise ValueError("surface_faces must be (n_tri, 3)")
    area = 0.0
    for row in f:
        a, b, c = xyz[row[0]], xyz[row[1]], xyz[row[2]]
        area += 0.5 * float(np.linalg.norm(np.cross(b - a, c - a)))
    return area


def compute_volume(elements: NDArray[np.integer[Any]], nodes: FloatArray) -> float:
    """Sum tetrahedral volumes (closed mesh may still be approximate if non-manifold)."""
    conn = np.asarray(elements, dtype=np.int64)
    xyz = np.asarray(nodes, dtype=np.float64)
    if conn.ndim != 2 or conn.shape[1] != 4:
        raise ValueError("elements must be (n_tet, 4)")
    vol = 0.0
    for row in conn:
        a, b, c, d = xyz[row[0]], xyz[row[1]], xyz[row[2]], xyz[row[3]]
        vol += _tet_volume(a, b, c, d)
    return float(vol)


def compute_section_properties(nodes_2d: FloatArray) -> dict[str, float]:
    """Area, centroid, Ix, Iy, Ixy, principal moments, Zx/Zy for a closed 2-D polygon.

    Vertices ordered CCW along the boundary (single loop). Uses Green's theorem
    for area and first moments; second moments via boundary integration formulas.
    """
    p = np.asarray(nodes_2d, dtype=np.float64)
    if p.ndim != 2 or p.shape[1] != 2:
        raise ValueError("nodes_2d must be (n, 2)")
    if p.shape[0] < 3:
        raise ValueError("need at least 3 vertices")
    x = p[:, 0]
    y = p[:, 1]
    xn = np.roll(x, -1)
    yn = np.roll(y, -1)
    cross = x * yn - xn * y
    A = 0.5 * np.sum(cross)
    if abs(A) < 1e-18:
        raise ValueError("degenerate polygon area")
    Cx = (1.0 / (6.0 * A)) * np.sum((x + xn) * cross)
    Cy = (1.0 / (6.0 * A)) * np.sum((y + yn) * cross)
    Ix = (1.0 / 12.0) * np.sum(cross * (y**2 + y * yn + yn**2))
    Iy = (1.0 / 12.0) * np.sum(cross * (x**2 + x * xn + xn**2))
    Ixy = (1.0 / 24.0) * np.sum(cross * (x * yn + 2 * x * y + 2 * xn * yn + xn * y))
    Ix_c = float(Ix - A * Cy**2)
    Iy_c = float(Iy - A * Cx**2)
    Ixy_c = float(Ixy - A * Cx * Cy)
    theta = 0.5 * np.arctan2(2 * Ixy_c, Ix_c - Iy_c)
    I1 = Ix_c * np.cos(theta) ** 2 + Iy_c * np.sin(theta) ** 2 - Ixy_c * np.sin(2 * theta)
    I2 = Ix_c + Iy_c - I1
    ymax = float(np.max(np.abs(y - Cy)))
    xmax = float(np.max(np.abs(x - Cx)))
    Zx = Ix_c / ymax if ymax > 1e-12 else float("inf")
    Zy = Iy_c / xmax if xmax > 1e-12 else float("inf")
    return {
        "area": float(A),
        "centroid_x": float(Cx),
        "centroid_y": float(Cy),
        "Ix_centroid": Ix_c,
        "Iy_centroid": Iy_c,
        "Ixy_centroid": Ixy_c,
        "I_principal_max": float(max(I1, I2)),
        "I_principal_min": float(min(I1, I2)),
        "principal_angle_rad": float(theta),
        "section_modulus_x": float(Zx),
        "section_modulus_y": float(Zy),
    }


def point_in_solid(
    point: Sequence[float],
    surface_faces: NDArray[np.integer[Any]],
    nodes: FloatArray,
    *,
    rng: np.random.Generator | None = None,
) -> bool:
    """Parity ray cast: odd intersections with triangle soup ⇒ inside (heuristic)."""
    rng = rng or np.random.default_rng(0)
    p = np.asarray(point, dtype=np.float64).reshape(3)
    f = np.asarray(surface_faces, dtype=np.int64)
    xyz = np.asarray(nodes, dtype=np.float64)
    direction = rng.standard_normal(3)
    direction /= np.linalg.norm(direction) + 1e-30
    count = 0
    for row in f:
        a, b, c = xyz[row[0]], xyz[row[1]], xyz[row[2]]
        if _ray_triangle_intersect(p, direction, a, b, c):
            count += 1
    return count % 2 == 1


def _ray_triangle_intersect(
    orig: NDArray[np.float64],
    direc: NDArray[np.float64],
    v0: NDArray[np.float64],
    v1: NDArray[np.float64],
    v2: NDArray[np.float64],
    eps: float = 1e-10,
) -> bool:
    edge1, edge2 = v1 - v0, v2 - v0
    pvec = np.cross(direc, edge2)
    det = float(np.dot(edge1, pvec))
    if abs(det) < eps:
        return False
    inv_det = 1.0 / det
    tvec = orig - v0
    u = float(np.dot(tvec, pvec) * inv_det)
    if u < 0.0 or u > 1.0:
        return False
    qvec = np.cross(tvec, edge1)
    v = float(np.dot(direc, qvec) * inv_det)
    if v < 0.0 or u + v > 1.0:
        return False
    t = float(np.dot(edge2, qvec) * inv_det)
    return t > eps


def closest_point_on_surface(
    point: Sequence[float],
    surface_faces: NDArray[np.integer[Any]],
    nodes: FloatArray,
) -> tuple[NDArray[np.float64], float]:
    """Brute-force closest point on triangle set; returns (closest, distance)."""
    p = np.asarray(point, dtype=np.float64).reshape(3)
    f = np.asarray(surface_faces, dtype=np.int64)
    xyz = np.asarray(nodes, dtype=np.float64)
    best_d = float("inf")
    best_q = p.copy()
    for row in f:
        a, b, c = xyz[row[0]], xyz[row[1]], xyz[row[2]]
        q = _closest_point_on_triangle(p, a, b, c)
        d = float(np.linalg.norm(p - q))
        if d < best_d:
            best_d, best_q = d, q
    return best_q, best_d


def _closest_point_on_triangle(
    p: NDArray[np.float64],
    a: NDArray[np.float64],
    b: NDArray[np.float64],
    c: NDArray[np.float64],
) -> NDArray[np.float64]:
    ab, ac, ap = b - a, c - a, p - a
    d1 = float(np.dot(ab, ap))
    d2 = float(np.dot(ac, ap))
    if d1 <= 0 and d2 <= 0:
        return a.copy()
    bp = p - b
    d3 = float(np.dot(ab, bp))
    d4 = float(np.dot(ac, bp))
    if d3 >= 0 and d4 <= d3:
        return b.copy()
    vc = d1 * d4 - d3 * d2
    if vc <= 0 and d1 >= 0 and d3 <= 0:
        v = d1 / (d1 - d3 + 1e-30)
        return a + v * ab
    cp = p - c
    d5 = float(np.dot(ab, cp))
    d6 = float(np.dot(ac, cp))
    if d6 >= 0 and d5 <= d6:
        return c.copy()
    vb = d5 * d2 - d1 * d6
    if vb <= 0 and d2 >= 0 and d6 <= 0:
        w = d2 / (d2 - d6 + 1e-30)
        return a + w * ac
    va = d3 * d6 - d5 * d4
    if va <= 0 and (d4 - d3) >= 0 and (d5 - d6) >= 0:
        w = (d4 - d3) / (d4 - d3 + d5 - d6 + 1e-30)
        return b + w * (c - b)
    denom = 1.0 / (va + vb + vc + 1e-30)
    v = vb * denom
    w = vc * denom
    return a + ab * v + ac * w


def distance_field(
    points: FloatArray,
    surface_faces: NDArray[np.integer[Any]],
    nodes: FloatArray,
    *,
    signed: bool = False,
    reference_point: Sequence[float] | None = None,
) -> NDArray[np.float64]:
    """Unsigned distance from each query point to surface; optional crude sign."""
    q = np.asarray(points, dtype=np.float64)
    if q.ndim == 1:
        q = q.reshape(1, -1)
    if q.shape[1] != 3:
        raise ValueError("points must be (m, 3)")
    dists = np.zeros(q.shape[0], dtype=np.float64)
    for i in range(q.shape[0]):
        _, d = closest_point_on_surface(q[i], surface_faces, nodes)
        dists[i] = d
    if not signed:
        return dists
    if reference_point is None:
        ref = np.mean(np.asarray(nodes, dtype=np.float64), axis=0)
    else:
        ref = np.asarray(reference_point, dtype=np.float64).reshape(3)
    inside = point_in_solid(ref, surface_faces, nodes)
    sgn = -1.0 if inside else 1.0
    return dists * sgn


def rectangle_section_properties(width: float, height: float) -> dict[str, float]:
    """Analytical rectangle for unit tests: centroid at origin if centered."""
    w, h = float(width), float(height)
    A = w * h
    Ix = w * h**3 / 12.0
    Iy = h * w**3 / 12.0
    return {"area": A, "Ix": Ix, "Iy": Iy, "Ixy": 0.0}


def circle_section_properties(radius: float) -> dict[str, float]:
    r = float(radius)
    A = np.pi * r**2
    I = np.pi * r**4 / 4.0
    return {"area": float(A), "Ix": float(I), "Iy": float(I), "Ixy": 0.0}


__all__ = [
    "circle_section_properties",
    "closest_point_on_surface",
    "compute_bounding_box",
    "compute_mass_properties",
    "compute_section_properties",
    "compute_surface_area",
    "compute_volume",
    "distance_field",
    "point_in_solid",
    "rectangle_section_properties",
]
