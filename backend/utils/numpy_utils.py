"""NumPy helpers for mesh data, binary API payloads, and elementary FEA reductions."""

from __future__ import annotations

import logging
import struct
from typing import Any

import numpy as np
from numpy.typing import NDArray

logger = logging.getLogger(__name__)

FloatArray = NDArray[np.floating[Any]]
IntArray = NDArray[np.integer[Any]]


def array_to_binary(arr: np.ndarray) -> bytes:
    """Serialize ndarray with a tiny header: dtype string, shape, raw bytes."""
    a = np.asarray(arr)
    header = json_header(a.dtype.str, a.shape)
    return header + a.tobytes(order="C")


def json_header(dtype_str: str, shape: tuple[int, ...]) -> bytes:
    """Length-prefixed UTF-8 JSON header for :func:`array_to_binary`."""
    import json

    meta = {"dtype": dtype_str, "shape": list(shape)}
    raw = json.dumps(meta, separators=(",", ":")).encode("utf-8")
    return struct.pack("<I", len(raw)) + raw


def binary_to_array(data: bytes, dtype: np.dtype[Any] | None = None, shape: tuple[int, ...] | None = None) -> np.ndarray:
    """Inverse of :func:`array_to_binary` when *dtype*/*shape* omitted from header."""
    import json

    if len(data) < 4:
        raise ValueError("buffer too small")
    (n,) = struct.unpack("<I", data[:4])
    meta = json.loads(data[4 : 4 + n].decode("utf-8"))
    dt = np.dtype(meta["dtype"]) if dtype is None else dtype
    sh = tuple(int(x) for x in meta["shape"]) if shape is None else shape
    payload = data[4 + n :]
    return np.frombuffer(payload, dtype=dt).reshape(sh)


def compute_element_volumes(
    nodes: FloatArray,
    elements: IntArray,
    element_types: list[str],
) -> NDArray[np.float64]:
    """Per-element volume for 3D linear tets/hex (approximate for hex via Jacobian).

    Parameters
    ----------
    nodes:
        ``(n_nodes, 3)`` coordinates.
    elements:
        ``(n_elem, n_loc)`` 0-based connectivity.
    element_types:
        Parallel list of tags: ``TET4``, ``HEX8``, ``HEX20`` (only ``TET4``/``HEX8`` implemented).
    """
    n = np.asarray(nodes, dtype=np.float64)
    el = np.asarray(elements, dtype=np.int64)
    vols = np.zeros((el.shape[0],), dtype=np.float64)
    types = list(element_types) + ["UNKNOWN"] * max(0, el.shape[0] - len(element_types))
    for i, row in enumerate(el):
        typ = types[i] if i < len(types) else "UNKNOWN"
        coords = n[row]
        t = str(typ).upper()
        if t in ("TET4", "TETRA", "TE4"):
            v0, v1, v2, v3 = coords
            vols[i] = abs(np.dot(v1 - v0, np.cross(v2 - v0, v3 - v0))) / 6.0
        elif t in ("HEX8", "HE8"):
            # Split hex into 5 tets (same center) — coarse but positive for regular hex
            c = coords.mean(axis=0)
            tet_idx = [(0, 1, 2, c), (0, 2, 3, c), (4, 5, 6, c), (4, 6, 7, c), (0, 4, 1, c)]
            vsum = 0.0
            for a, b, d, cc in tet_idx:
                p0, p1, p2, p3 = coords[a], coords[b], coords[d], cc
                vsum += abs(np.dot(p1 - p0, np.cross(p2 - p0, p3 - p0))) / 6.0
            vols[i] = vsum
        else:
            logger.debug("Unknown element type %s; volume set to NaN", typ)
            vols[i] = float("nan")
    return vols


def compute_element_centroids(
    nodes: FloatArray,
    elements: IntArray,
) -> NDArray[np.float64]:
    """Barycentric mean of nodal coordinates for each element."""
    n = np.asarray(nodes, dtype=np.float64)
    el = np.asarray(elements, dtype=np.int64)
    coords = n[el]
    return coords.mean(axis=1)


def interpolate_nodal_to_element(
    nodal_values: FloatArray,
    elements: IntArray,
) -> NDArray[np.float64]:
    """Average nodal field to element centers (simple mean over element nodes)."""
    v = np.asarray(nodal_values, dtype=np.float64)
    el = np.asarray(elements, dtype=np.int64)
    gathered = v[el]
    return gathered.mean(axis=1)


def interpolate_element_to_nodal(
    element_values: FloatArray,
    elements: IntArray,
    n_nodes: int,
) -> NDArray[np.float64]:
    """Spread element constant to nodes and average overlaps."""
    ev = np.asarray(element_values, dtype=np.float64)
    if ev.ndim == 1:
        ev = ev[:, np.newaxis]
    el = np.asarray(elements, dtype=np.int64)
    n_comp = ev.shape[1]
    acc = np.zeros((n_nodes, n_comp), dtype=np.float64)
    cnt = np.zeros((n_nodes,), dtype=np.float64)
    for e_idx, row in enumerate(el):
        for nid in row:
            acc[nid] += ev[e_idx]
            cnt[nid] += 1.0
    cnt = np.maximum(cnt, 1.0)[:, np.newaxis]
    out = acc / cnt
    return out.squeeze() if out.shape[1] == 1 else out


def compute_nodal_averaging_weights(
    elements: IntArray,
    n_nodes: int,
) -> NDArray[np.float64]:
    """Inverse-distance style weights placeholder: uniform partition of unity."""
    el = np.asarray(elements, dtype=np.int64)
    w = np.zeros((el.shape[0], el.shape[1]), dtype=np.float64)
    w[:] = 1.0 / el.shape[1]
    return w


def extract_surface_from_volume(
    elements: IntArray,
    element_types: list[str],
) -> tuple[NDArray[np.int64], list[str]]:
    """Naive surface extraction: faces that appear once in tet mesh (TET4 only)."""
    el = np.asarray(elements, dtype=np.int64)
    faces: dict[tuple[int, ...], int] = {}
    types = list(element_types) + ["UNKNOWN"] * max(0, el.shape[0] - len(element_types))
    for i, row in enumerate(el):
        typ = types[i] if i < len(types) else "UNKNOWN"
        if str(typ).upper() not in ("TET4", "TETRA", "TE4"):
            continue
        a, b, c, d = row.tolist()
        for f in (
            tuple(sorted((a, b, c))),
            tuple(sorted((a, b, d))),
            tuple(sorted((a, c, d))),
            tuple(sorted((b, c, d))),
        ):
            faces[f] = faces.get(f, 0) + 1
    boundary = [k for k, v in faces.items() if v == 1]
    tri = np.array(boundary, dtype=np.int64) if boundary else np.zeros((0, 3), dtype=np.int64)
    tags = ["TRIA3"] * len(boundary)
    return tri, tags


def coordinate_transformation(
    coords: FloatArray,
    rotation_matrix: NDArray[np.float64],
    translation: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Apply ``R @ x + t`` to ``(N,3)`` coordinates."""
    R = np.asarray(rotation_matrix, dtype=np.float64)
    t = np.asarray(translation, dtype=np.float64).reshape(3)
    X = np.asarray(coords, dtype=np.float64)
    return (R @ X.T).T + t


__all__ = [
    "array_to_binary",
    "binary_to_array",
    "compute_element_volumes",
    "compute_element_centroids",
    "interpolate_nodal_to_element",
    "interpolate_element_to_nodal",
    "compute_nodal_averaging_weights",
    "extract_surface_from_volume",
    "coordinate_transformation",
]
