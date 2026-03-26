"""Multi-format mesh conversion utilities built on ``meshio``.

Supports common CAE interchange formats and MED (via ``meshio``) with optional
unit scaling, validation, and post-conversion statistics.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import meshio
import numpy as np

logger = logging.getLogger(__name__)

_EXTENSION_HINTS: dict[str, str] = {
    ".med": "med",
    ".msh": "gmsh",
    ".gmsh": "gmsh",
    ".vtk": "vtk",
    ".vtu": "vtu-xml",
    ".stl": "stl",
    ".inp": "abaqus",
    ".bdf": "nastran",
    ".nas": "nastran",
    ".mesh": "medit",
    ".unv": "ansys",
}


def _read_magic(path: Path, n: int = 8) -> bytes:
    with path.open("rb") as fh:
        return fh.read(n)


def detect_format(filepath: str | Path) -> str:
    """Infer mesh format from extension and magic bytes.

    Returns
    -------
    str
        A ``meshio``-compatible format string or ``"unknown"``.
    """
    path = Path(filepath)
    ext = path.suffix.lower()
    if ext in _EXTENSION_HINTS:
        return _EXTENSION_HINTS[ext]

    magic = b""
    try:
        magic = _read_magic(path)
    except OSError as exc:
        logger.warning("Could not read magic for %s: %s", path, exc)

    if magic.startswith(b"# vtk"):
        return "vtk"
    if magic.startswith(b"<?xml") or magic.startswith(b"<VTKFile"):
        return "vtu-xml"
    if magic.startswith(b"solid") or magic.startswith(b"STL"):
        return "stl"
    if magic.startswith(b"$MeshFormat"):
        return "gmsh"
    if magic.startswith(b"CDB"):
        return "ansys"
    if magic.startswith(b"BEGIN BULK"):
        return "nastran"
    if magic[:8] == b"\x89HDF\r\n\x1a\n":
        return "med"

    return ext.lstrip(".") or "unknown"


def _scale_mesh_points(mesh: meshio.Mesh, scale: float) -> meshio.Mesh:
    if scale == 1.0:
        return mesh
    pts = np.asarray(mesh.points, dtype=np.float64) * scale
    return meshio.Mesh(pts, mesh.cells, point_sets=mesh.point_sets, cell_sets=mesh.cell_sets)


@dataclass
class ConversionStats:
    """Statistics emitted after a successful conversion."""

    node_count: int
    element_count: int
    cell_types: dict[str, int]
    bounds_min: list[float]
    bounds_max: list[float]
    warnings: list[str] = field(default_factory=list)


def _cell_type_histogram(mesh: meshio.Mesh) -> dict[str, int]:
    hist: dict[str, int] = {}
    for c in mesh.cells:
        hist[c.type] = hist.get(c.type, 0) + int(c.data.shape[0])
    return hist


def mesh_statistics(mesh: meshio.Mesh) -> ConversionStats:
    """Compute node/element counts, type histogram, and axis-aligned bounds."""
    pts = np.asarray(mesh.points, dtype=np.float64)
    node_count = int(pts.shape[0])
    hist = _cell_type_histogram(mesh)
    element_count = int(sum(hist.values()))
    if node_count == 0:
        bmin: list[float] = []
        bmax: list[float] = []
    else:
        bmin = pts.min(axis=0).tolist()
        bmax = pts.max(axis=0).tolist()
    return ConversionStats(
        node_count=node_count,
        element_count=element_count,
        cell_types=hist,
        bounds_min=bmin,
        bounds_max=bmax,
    )


def find_duplicate_nodes(points: np.ndarray, tol: float = 1e-9) -> np.ndarray:
    """Return indices of duplicate nodes (lexicographic rounding at *tol* scale)."""
    if points.size == 0:
        return np.array([], dtype=np.int64)
    scaled = np.round(points / tol).astype(np.int64)
    _, unique_idx, counts = np.unique(
        scaled, axis=0, return_index=True, return_counts=True
    )
    dup_mask = counts > 1
    if not np.any(dup_mask):
        return np.array([], dtype=np.int64)
    all_idx = np.arange(points.shape[0])
    return np.setdiff1d(all_idx, unique_idx, assume_unique=False)


def _triangle_area(p0: np.ndarray, p1: np.ndarray, p2: np.ndarray) -> float:
    return 0.5 * float(np.linalg.norm(np.cross(p1 - p0, p2 - p0)))


def _tet_volume(p0: np.ndarray, p1: np.ndarray, p2: np.ndarray, p3: np.ndarray) -> float:
    mat = np.stack([p1 - p0, p2 - p0, p3 - p0], axis=1)
    return float(np.linalg.det(mat) / 6.0)


def degenerate_elements(
    mesh: meshio.Mesh,
    *,
    tol_area: float = 1e-18,
    tol_vol: float = 1e-24,
) -> list[str]:
    """Flag obviously degenerate simplices (zero area/volume)."""
    pts = np.asarray(mesh.points, dtype=np.float64)
    bad: list[str] = []
    for cell in mesh.cells:
        data = np.asarray(cell.data, dtype=np.int64)
        if data.size == 0:
            continue
        ctype = cell.type
        for i, idx in enumerate(data):
            nodes = pts[idx]
            if ctype == "triangle" and nodes.shape[0] == 3:
                a = _triangle_area(nodes[0], nodes[1], nodes[2])
                if a <= tol_area:
                    bad.append(f"{ctype}[{i}] area={a:.3e}")
            elif ctype == "tetra" and nodes.shape[0] == 4:
                v = _tet_volume(nodes[0], nodes[1], nodes[2], nodes[3])
                if abs(v) <= tol_vol:
                    bad.append(f"{ctype}[{i}] vol={v:.3e}")
    return bad


def find_orphan_nodes(mesh: meshio.Mesh) -> np.ndarray:
    """Return indices of nodes not referenced by any element."""
    n = int(np.asarray(mesh.points).shape[0])
    if n == 0:
        return np.array([], dtype=np.int64)
    used = np.zeros(n, dtype=bool)
    for c in mesh.cells:
        idx = np.asarray(c.data, dtype=np.int64)
        if idx.size:
            used[np.unique(idx)] = True
    return np.where(~used)[0].astype(np.int64)


def validate_mesh(mesh: meshio.Mesh) -> dict[str, Any]:
    """Validate mesh: duplicate nodes, degenerate elements, and orphan nodes."""
    pts = np.asarray(mesh.points, dtype=np.float64)
    dups = find_duplicate_nodes(pts)
    degen = degenerate_elements(mesh)
    orphan = find_orphan_nodes(mesh)
    return {
        "duplicate_node_indices": dups.tolist(),
        "duplicate_node_count": int(dups.size),
        "degenerate_elements": degen,
        "orphan_node_indices": orphan.tolist(),
        "orphan_node_count": int(orphan.size),
        "ok": bool(dups.size == 0 and len(degen) == 0 and orphan.size == 0),
    }


def read_mesh_any(path: str | Path, file_format: str | None = None) -> meshio.Mesh:
    """Read with optional explicit format; falls back to meshio auto-detect."""
    p = Path(path)
    fmt = file_format or detect_format(p)
    try:
        return meshio.read(p, file_format=fmt if fmt != "unknown" else None)
    except Exception:
        logger.exception("meshio.read failed for %s (fmt=%s)", p, fmt)
        raise


def convert_to_med(
    input_path: str | Path,
    output_path: str | Path,
    *,
    scale: float = 1.0,
    validate: bool = True,
) -> ConversionStats:
    """Convert any meshio-supported format to MED."""
    mesh = read_mesh_any(input_path)
    mesh = _scale_mesh_points(mesh, scale)
    if validate:
        v = validate_mesh(mesh)
        if not v["ok"]:
            logger.warning("Mesh validation issues before write: %s", v)
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    meshio.write(out, mesh, file_format="med")
    stats = mesh_statistics(mesh)
    if validate:
        stats.warnings.append(f"duplicate_nodes:{validate_mesh(mesh)['duplicate_node_count']}")
    return stats


def convert_from_med(
    input_path: str | Path,
    output_path: str | Path,
    target_format: str,
    *,
    scale: float = 1.0,
    validate: bool = True,
) -> ConversionStats:
    """Convert MED to another meshio-supported format (e.g. vtk, stl)."""
    mesh = read_mesh_any(input_path, file_format="med")
    mesh = _scale_mesh_points(mesh, scale)
    if validate:
        v = validate_mesh(mesh)
        if not v["ok"]:
            logger.warning("Mesh validation issues: %s", v)
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fmt = target_format.lower().lstrip(".")
    meshio.write(out, mesh, file_format=fmt)
    return mesh_statistics(mesh)


def preserve_groups_read_write(
    input_path: str | Path,
    output_path: str | Path,
    *,
    target_format: str,
    scale: float = 1.0,
) -> tuple[meshio.Mesh, ConversionStats]:
    """Read mesh, apply scale, and write while retaining ``point_sets`` / ``cell_sets`` when possible."""
    mesh = read_mesh_any(input_path)
    mesh = _scale_mesh_points(mesh, scale)
    meshio.write(Path(output_path), mesh, file_format=target_format.lower().lstrip("."))
    return mesh, mesh_statistics(mesh)


def convert_with_hook(
    input_path: str | Path,
    output_path: str | Path,
    target_format: str,
    *,
    preprocess: Callable[[meshio.Mesh], meshio.Mesh] | None = None,
) -> ConversionStats:
    """Convert with optional user preprocessing hook (e.g. z-coord clamp)."""
    mesh = read_mesh_any(input_path)
    if preprocess:
        mesh = preprocess(mesh)
    meshio.write(Path(output_path), mesh, file_format=target_format.lower().lstrip("."))
    return mesh_statistics(mesh)


def batch_convert(
    paths: list[Path],
    out_dir: Path,
    target_format: str,
) -> list[tuple[Path, ConversionStats]]:
    """Convert many files to *target_format* into *out_dir*."""
    out_dir.mkdir(parents=True, exist_ok=True)
    results: list[tuple[Path, ConversionStats]] = []
    for p in paths:
        out = out_dir / (p.stem + f".{target_format.lstrip('.')}")
        st = convert_with_hook(p, out, target_format)
        results.append((out, st))
    return results


def element_type_distribution(mesh: meshio.Mesh) -> dict[str, float]:
    """Return percentage share per cell type."""
    hist = _cell_type_histogram(mesh)
    total = float(sum(hist.values()) or 1)
    return {k: (v / total) for k, v in hist.items()}


def estimate_mesh_size_bytes(mesh: meshio.Mesh) -> int:
    """Rough memory footprint of nodes + connectivity arrays."""
    pts = np.asarray(mesh.points)
    nbytes = pts.nbytes
    for c in mesh.cells:
        nbytes += np.asarray(c.data).nbytes
    return int(nbytes)


def merge_meshes(paths: list[str | Path], output_path: str | Path) -> ConversionStats:
    """Concatenate meshes by appending points and offsetting connectivity."""
    if not paths:
        raise ValueError("paths must be non-empty")
    meshes = [read_mesh_any(p) for p in paths]
    offset = 0
    all_points: list[np.ndarray] = []
    all_cells: list[meshio.CellBlock] = []
    for m in meshes:
        pts = np.asarray(m.points, dtype=np.float64)
        all_points.append(pts)
        for c in m.cells:
            data = np.asarray(c.data, dtype=np.int64) + offset
            all_cells.append(meshio.CellBlock(c.type, data))
        offset += pts.shape[0]
    combined = meshio.Mesh(np.vstack(all_points), all_cells)
    meshio.write(Path(output_path), combined)
    return mesh_statistics(combined)


def convert_file(src: Path, dst: Path, *, file_format: str | None = None) -> Path:
    """Backward-compatible alias: read *src* and write *dst*."""
    mesh = meshio.read(src)
    fmt = file_format or (dst.suffix.lstrip(".") or "vtk")
    dst.parent.mkdir(parents=True, exist_ok=True)
    meshio.write(dst, mesh, file_format=fmt)
    logger.info("Converted %s -> %s (%s)", src, dst, fmt)
    return dst


def inspect_file(path: str | Path) -> dict[str, Any]:
    """Lightweight inspection without full validation."""
    fmt = detect_format(path)
    try:
        mesh = read_mesh_any(path, file_format=fmt if fmt != "unknown" else None)
        stats = mesh_statistics(mesh)
        return {
            "format": fmt,
            "node_count": stats.node_count,
            "element_count": stats.element_count,
            "cell_types": stats.cell_types,
            "bounds": {"min": stats.bounds_min, "max": stats.bounds_max},
        }
    except Exception as exc:
        return {"format": fmt, "error": str(exc)}


__all__ = [
    "ConversionStats",
    "batch_convert",
    "convert_file",
    "convert_from_med",
    "convert_to_med",
    "convert_with_hook",
    "degenerate_elements",
    "detect_format",
    "element_type_distribution",
    "estimate_mesh_size_bytes",
    "find_duplicate_nodes",
    "find_orphan_nodes",
    "inspect_file",
    "merge_meshes",
    "mesh_statistics",
    "preserve_groups_read_write",
    "read_mesh_any",
    "validate_mesh",
]
