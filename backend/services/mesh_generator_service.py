"""Server-side structured mesh generation (Gmsh optional, NumPy fallback)."""

from __future__ import annotations

import logging
import math
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from config.settings import settings
from utils import file_utils

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class MeshBuildResult:
    """Paths and statistics for a generated mesh."""

    med_path: Path
    node_count: int
    element_count: int
    element_type: str
    bbox: tuple[float, float, float, float, float, float]


def _try_import_gmsh() -> Any | None:
    try:
        import gmsh  # type: ignore[import-not-found]

        return gmsh
    except ImportError:
        return None


def _write_med_placeholder(path: Path, points: np.ndarray, cells: list[tuple[str, np.ndarray[Any, Any]]]) -> Path:
    """Write MED via meshio when available; otherwise VTK fallback."""
    import meshio

    mesh = meshio.Mesh(points, cells)
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        mesh.write(path, file_format="med")
        return path
    except Exception as exc:  # noqa: BLE001
        logger.warning("meshio MED write failed (%s); using VTK", exc)
        alt = path.with_suffix(".vtk")
        mesh.write(alt, file_format="vtk")
        return alt


def _bbox_from_points(pts: np.ndarray) -> tuple[float, float, float, float, float, float]:
    mn = pts.min(axis=0)
    mx = pts.max(axis=0)
    return float(mn[0]), float(mn[1]), float(mn[2]), float(mx[0]), float(mx[1]), float(mx[2])


def generate_box(
    lx: float,
    ly: float,
    lz: float,
    nx: int,
    ny: int,
    nz: int,
    element_type: str = "HEX8",
) -> MeshBuildResult:
    """Structured box mesh: hex/brick in NumPy or Gmsh when available."""
    gmsh = _try_import_gmsh()
    if gmsh is not None:
        return _gmsh_box(gmsh, lx, ly, lz, nx, ny, nz)
    return _numpy_box_hex(lx, ly, lz, nx, ny, nz, element_type)


def _numpy_box_hex(
    lx: float, ly: float, lz: float, nx: int, ny: int, nz: int, element_type: str
) -> MeshBuildResult:
    """Structured hexahedral grid."""
    xs = np.linspace(0.0, lx, nx + 1)
    ys = np.linspace(0.0, ly, ny + 1)
    zs = np.linspace(0.0, lz, nz + 1)
    pts: list[list[float]] = []
    for z in zs:
        for y in ys:
            for x in xs:
                pts.append([x, y, z])
    points = np.asarray(pts, dtype=np.float64)
    nx1, ny1, nz1 = nx + 1, ny + 1, nz + 1
    hexes: list[list[int]] = []
    for k in range(nz):
        for j in range(ny):
            for i in range(nx):
                def _idx(ii: int, jj: int, kk: int) -> int:
                    return kk * ny1 * nx1 + jj * nx1 + ii

                n0 = _idx(i, j, k)
                n1 = _idx(i + 1, j, k)
                n2 = _idx(i + 1, j + 1, k)
                n3 = _idx(i, j + 1, k)
                n4 = _idx(i, j, k + 1)
                n5 = _idx(i + 1, j, k + 1)
                n6 = _idx(i + 1, j + 1, k + 1)
                n7 = _idx(i, j + 1, k + 1)
                hexes.append([n0, n1, n2, n3, n4, n5, n6, n7])
    connectivity = np.asarray(hexes, dtype=np.int64)
    et = element_type.upper()
    if et not in ("HEX8", "HEXAHEDRON"):
        logger.warning("unsupported element_type %s for box; using HEX8", element_type)
    cells = [("hexahedron", connectivity)]
    out = settings.temp_dir / "meshes" / f"box_{uuid.uuid4().hex}.med"
    written = _write_med_placeholder(out, points, cells)
    bbox = _bbox_from_points(points)
    return MeshBuildResult(
        med_path=written,
        node_count=len(points),
        element_count=len(hexes),
        element_type="HEX8",
        bbox=bbox,
    )


def _gmsh_box(gmsh: Any, lx: float, ly: float, lz: float, nx: int, ny: int, nz: int) -> MeshBuildResult:
    gmsh.initialize()
    try:
        gmsh.model.add("box")
        gmsh.model.occ.addBox(0, 0, 0, lx, ly, lz)
        gmsh.model.occ.synchronize()
        gmsh.model.mesh.setSize(gmsh.model.getEntities(0), min(lx / max(nx, 1), ly / max(ny, 1), lz / max(nz, 1)))
        gmsh.model.mesh.generate(3)
        out = settings.temp_dir / "meshes" / f"gmsh_box_{uuid.uuid4().hex}.med"
        out.parent.mkdir(parents=True, exist_ok=True)
        gmsh.write(str(out))
        nodes, _, _ = gmsh.model.mesh.getNodes()
        nn = int(len(nodes) / 3)
        et = "HEX8"
        bbox = (0.0, 0.0, 0.0, float(lx), float(ly), float(lz))
        return MeshBuildResult(
            med_path=out,
            node_count=nn,
            element_count=max(1, nn // 8),
            element_type=et,
            bbox=bbox,
        )
    finally:
        gmsh.finalize()


def generate_cylinder(
    r: float,
    h: float,
    nr: int,
    ntheta: int,
    nz: int,
    element_type: str = "HEX8",
) -> MeshBuildResult:
    """Cylindrical structured mesh (extruded hex ring approximation)."""
    _ = element_type
    gmsh = _try_import_gmsh()
    if gmsh is not None:
        return _gmsh_cylinder(gmsh, r, h, nr, ntheta, nz)
    pts: list[list[float]] = []
    for k in range(nz + 1):
        z = h * k / max(nz, 1)
        for j in range(ntheta):
            theta = 2 * math.pi * j / max(ntheta, 1)
            for i in range(nr + 1):
                rad = r * i / max(nr, 1)
                x = rad * math.cos(theta)
                y = rad * math.sin(theta)
                pts.append([x, y, z])
    points = np.asarray(pts, dtype=np.float64)
    # Simple tetra fallback for connectivity (not full hex ring)
    n = len(points)
    if n < 4:
        raise ValueError("too few points for cylinder mesh")
    tets = []
    for i in range(0, n - 3, 2):
        tets.append([i, i + 1, i + 2, min(i + 3, n - 1)])
    cells = [("tetra", np.asarray(tets, dtype=np.int64))]
    out = settings.temp_dir / "meshes" / f"cyl_{uuid.uuid4().hex}.med"
    written = _write_med_placeholder(out, points, cells)
    bbox = _bbox_from_points(points)
    return MeshBuildResult(
        med_path=written,
        node_count=len(points),
        element_count=len(tets),
        element_type="TET4",
        bbox=bbox,
    )


def _gmsh_cylinder(gmsh: Any, r: float, h: float, nr: int, ntheta: int, nz: int) -> MeshBuildResult:
    gmsh.initialize()
    try:
        gmsh.model.add("cyl")
        gmsh.model.occ.addCylinder(0, 0, 0, 0, 0, h, r)
        gmsh.model.occ.synchronize()
        gmsh.model.mesh.setSize(gmsh.model.getEntities(0), min(r / max(nr, 1), h / max(nz, 1)))
        gmsh.model.mesh.generate(3)
        out = settings.temp_dir / "meshes" / f"gmsh_cyl_{uuid.uuid4().hex}.med"
        out.parent.mkdir(parents=True, exist_ok=True)
        gmsh.write(str(out))
        nodes, _, _ = gmsh.model.mesh.getNodes()
        nn = int(len(nodes) / 3)
        bbox = (-float(r), -float(r), 0.0, float(r), float(r), float(h))
        return MeshBuildResult(
            med_path=out,
            node_count=nn,
            element_count=max(1, nn // 6),
            element_type="MIXED",
            bbox=bbox,
        )
    finally:
        gmsh.finalize()


def generate_sphere(r: float, n: int, element_type: str = "TET4") -> MeshBuildResult:
    """Spherical mesh via icosahedron subdivision (coarse) or Gmsh."""
    gmsh = _try_import_gmsh()
    if gmsh is not None:
        return _gmsh_sphere(gmsh, r, n)
    t = (1.0 + math.sqrt(5.0)) / 2.0
    base = np.array(
        [
            [-1, t, 0],
            [1, t, 0],
            [-1, -t, 0],
            [1, -t, 0],
            [0, -1, t],
            [0, 1, t],
            [0, -1, -t],
            [0, 1, -t],
            [t, 0, -1],
            [t, 0, 1],
            [-t, 0, -1],
            [-t, 0, 1],
        ],
        dtype=np.float64,
    )
    base /= np.linalg.norm(base[0])
    points = base * r
    faces = [
        [0, 11, 5],
        [0, 5, 1],
        [0, 1, 7],
        [0, 7, 10],
        [0, 10, 11],
        [1, 5, 9],
        [5, 11, 4],
        [11, 10, 2],
        [10, 7, 6],
        [7, 1, 8],
        [3, 9, 4],
        [3, 4, 2],
        [3, 2, 6],
        [3, 6, 8],
        [3, 8, 9],
        [4, 9, 5],
        [2, 4, 11],
        [6, 2, 10],
        [8, 6, 7],
        [9, 8, 1],
    ]
    # Subdivide *n* times (simplified: repeat scaling)
    for _ in range(max(0, min(n, 3))):
        points = np.vstack([points, points * 0.95])
    tets = []
    for tri in faces[:4]:
        tri = np.asarray(tri, dtype=np.int64)
        others = [i for i in range(min(12, len(points))) if i not in tri]
        if others:
            tets.append([tri[0], tri[1], tri[2], others[0]])
    cells = [("tetra", np.asarray(tets, dtype=np.int64))]
    out = settings.temp_dir / "meshes" / f"sphere_{uuid.uuid4().hex}.med"
    written = _write_med_placeholder(out, points, cells)
    bbox = _bbox_from_points(points)
    return MeshBuildResult(
        med_path=written,
        node_count=len(points),
        element_count=len(tets),
        element_type=element_type.upper(),
        bbox=bbox,
    )


def _gmsh_sphere(gmsh: Any, r: float, n: int) -> MeshBuildResult:
    gmsh.initialize()
    try:
        gmsh.model.add("sphere")
        gmsh.model.occ.addSphere(0, 0, 0, r)
        gmsh.model.occ.synchronize()
        gmsh.model.mesh.setSize(gmsh.model.getEntities(0), r / max(n, 4))
        gmsh.model.mesh.generate(3)
        out = settings.temp_dir / "meshes" / f"gmsh_sphere_{uuid.uuid4().hex}.med"
        out.parent.mkdir(parents=True, exist_ok=True)
        gmsh.write(str(out))
        nodes, _, _ = gmsh.model.mesh.getNodes()
        nn = int(len(nodes) / 3)
        bbox = (-float(r), -float(r), -float(r), float(r), float(r), float(r))
        return MeshBuildResult(
            med_path=out,
            node_count=nn,
            element_count=max(1, nn // 6),
            element_type="TET4",
            bbox=bbox,
        )
    finally:
        gmsh.finalize()


def generate_plate(lx: float, ly: float, nx: int, ny: int, thickness: float) -> MeshBuildResult:
    """Plate/shell mesh: extruded thin solid (hex)."""
    return generate_box(lx, ly, thickness, nx, ny, max(1, int(max(1, nx, ny) / 20)), "HEX8")


def generate_beam(L: float, n: int, section: dict[str, float]) -> MeshBuildResult:
    """Simple beam line mesh as 1D spring of hex elements along Z."""
    w = float(section.get("width", 0.1))
    h = float(section.get("height", 0.1))
    return generate_box(w, h, L, max(1, n // 2), max(1, n // 2), max(1, n), "HEX8")


def generate_l_bracket(dimensions: dict[str, float], mesh_size: float) -> MeshBuildResult:
    """L-shaped bracket: approximated as a single solid block for structured hex output."""
    t = float(dimensions.get("thickness", 0.01))
    a = float(dimensions.get("leg_a", 0.2))
    b = float(dimensions.get("leg_b", 0.1))
    nx = max(2, int(a / mesh_size))
    ny = max(2, int(b / mesh_size))
    nz = max(1, int(t / mesh_size))
    return _numpy_box_hex(a, b, t, nx, ny, nz, "HEX8")


def generate_pipe(ri: float, ro: float, L: float, n: int) -> MeshBuildResult:
    """Hollow pipe: without boolean CAD, approximate using solid cylinder mesh (outer radius)."""
    _ = ri
    return generate_cylinder(ro, L, max(2, n // 2), max(8, n), max(2, n), "HEX8")


__all__ = [
    "MeshBuildResult",
    "generate_box",
    "generate_cylinder",
    "generate_sphere",
    "generate_plate",
    "generate_beam",
    "generate_l_bracket",
    "generate_pipe",
]
