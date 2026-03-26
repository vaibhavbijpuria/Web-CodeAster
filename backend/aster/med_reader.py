"""Comprehensive MED (HDF5) mesh and result reader for Code_Aster exports.

This module implements ``MedReader``, a production-oriented reader for MED 3.x and 4.x
files using ``h5py``. It follows common MED HDF5 path conventions used by ``libmed``
and Code_Aster (``IMPR_RESU`` / ``LIRE_MAILLAGE``).

References (path layout):
    - ``/ENS_MAA/<mesh>/NOE/COO`` — node coordinates
    - ``/ENS_MAA/<mesh>/MAI/<type>/NOD`` — element connectivity
    - ``/ENS_MAA/<mesh>/NOE/GRO`` / ``NOEUDES`` — node groups (naming varies by version)
    - ``/ENS_MAA/<mesh>/MAI/<type>/GRO`` — element groups
    - Result fields are discovered under ``/CHA/``, ``/RESULTS/``, or version-specific trees.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterator

import h5py
import numpy as np

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# MED geometric type codes (libmed / Code_Aster conventions)
# ---------------------------------------------------------------------------

# Official libmed / Code_Aster geometric type identifiers (MED 3.x / 4.x)
MED_GEOMETRY_TYPE_MAP: dict[int, str] = {
    0: "NONE",
    1: "POI1",
    102: "SEG2",
    103: "SEG3",
    203: "TRIA3",
    206: "TRIA6",
    304: "QUAD4",
    308: "QUAD8",
    404: "TETRA4",
    410: "TETRA10",
    506: "PENTA6",
    513: "PENTA15",
    705: "PYRA5",
    713: "PYRA13",
    808: "HEXA8",
    820: "HEXA20",
}

# Backward-compatible alias requested by integration layers
MED_GEOM_TYPE_TO_INTERNAL = MED_GEOMETRY_TYPE_MAP

INTERNAL_TYPES: frozenset[str] = frozenset(
    {
        "POI1",
        "SEG2",
        "SEG3",
        "TRIA3",
        "TRIA6",
        "QUAD4",
        "QUAD8",
        "TETRA4",
        "TETRA10",
        "HEXA8",
        "HEXA20",
        "PENTA6",
        "PENTA15",
        "PYRA5",
        "PYRA13",
    }
)


def med_type_to_internal(med_code: int | str) -> str:
    """Map MED integer geometric type to internal string label."""
    if isinstance(med_code, str):
        s = med_code.strip().upper()
        if s in INTERNAL_TYPES:
            return s
        m = re.match(r"(\d+)", s)
        if m:
            return med_type_to_internal(int(m.group(1)))
        return s or "UNKNOWN"
    return MED_GEOMETRY_TYPE_MAP.get(int(med_code), f"UNKNOWN_{med_code}")


@dataclass
class MedMeshData:
    """Structured mesh payload returned by :meth:`MedReader.read_mesh`."""

    mesh_name: str
    nodes: np.ndarray
    node_ids: np.ndarray | None
    elements: dict[str, np.ndarray]
    element_type_codes: dict[str, int]
    med_version: tuple[int, int] | None
    raw_paths: dict[str, str] = field(default_factory=dict)


@dataclass
class MedFieldData:
    """Field tensor/array with optional time / mode index metadata."""

    name: str
    values: np.ndarray
    location: str  # 'NOEU', 'ELNO', 'ELGA', 'UNKNOWN'
    mesh_name: str | None
    time_index: int | None
    time_value: float | None
    mode_index: int | None
    ncomp: int | None
    dtype: str


class MedReaderError(Exception):
    """Raised when a MED file cannot be parsed or is inconsistent."""


def _safe_dataset(f: h5py.File, path: str) -> h5py.Dataset | None:
    obj = f.get(path)
    return obj if isinstance(obj, h5py.Dataset) else None


def _iter_subgroups(g: h5py.Group) -> Iterator[tuple[str, h5py.Group]]:
    for k in g.keys():
        obj = g[k]
        if isinstance(obj, h5py.Group):
            yield k, obj


def _read_med_version(f: h5py.File) -> tuple[int, int] | None:
    for path in ("/INFO_GENERAL", "/INFO_MED", "INFO_GENERAL"):
        ds = _safe_dataset(f, path)
        if ds is None and path in f and isinstance(f[path], h5py.Group):
            grp = f[path]
            for key in ("MAJ", "MIN", "majeur", "mineur"):
                if key in grp and isinstance(grp[key], h5py.Dataset):
                    try:
                        maj = int(np.asarray(grp[key][...]).flat[0])
                        return maj, 0
                    except (TypeError, ValueError):
                        continue
        if ds is not None:
            try:
                raw = ds[...]
                if raw.dtype.kind in "SU":
                    s = str(np.asarray(raw).item())
                    m = re.search(r"(\d+)\.(\d+)", s)
                    if m:
                        return int(m.group(1)), int(m.group(2))
            except Exception:
                pass
    return None


def _discover_mesh_names(f: h5py.File) -> list[str]:
    ens = f.get("/ENS_MAA")
    if isinstance(ens, h5py.Group):
        return [k for k in ens.keys() if k not in ("INFO",)]
    # Fallback: scan top-level for mesh-like groups
    return [k for k in f.keys() if k not in ("INFO_GENERAL", "INFO_MED", "FAS", "CHA")]


def _normalize_coords(coo: np.ndarray) -> np.ndarray:
    arr = np.asarray(coo, dtype=np.float64)
    if arr.ndim != 2:
        raise MedReaderError(f"Coordinate array must be 2D, got shape {arr.shape}")
    # MED Fortran storage: (3, N) vs (N, 3)
    if arr.shape[0] == 3 and arr.shape[1] >= 1:
        return arr.T.copy()
    if arr.shape[1] == 3:
        return arr.copy()
    if arr.shape[1] == 2:
        out = np.zeros((arr.shape[0], 3), dtype=np.float64)
        out[:, :2] = arr
        return out
    raise MedReaderError(f"Unsupported coordinate layout: {arr.shape}")


def _read_connectivity(nod: np.ndarray) -> np.ndarray:
    conn = np.asarray(nod, dtype=np.int64)
    if conn.ndim != 2:
        raise MedReaderError(f"Connectivity must be 2D, got {conn.shape}")
    # MED uses 1-based indexing in many exports
    cmin = int(conn.min()) if conn.size else 0
    if cmin >= 1:
        conn = conn - 1
    return conn


def _walk_all_datasets(group: h5py.Group, prefix: str = "") -> list[str]:
    out: list[str] = []
    for name, obj in group.items():
        path = f"{prefix}/{name}" if prefix else name
        if isinstance(obj, h5py.Dataset):
            out.append(path)
        elif isinstance(obj, h5py.Group):
            out.extend(_walk_all_datasets(obj, path))
    return out


class MedReader:
    """High-level MED file reader with mesh, group, and field discovery."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        if not self.path.exists():
            raise FileNotFoundError(self.path)
        self._mesh_name: str | None = None
        self._file_handle: h5py.File | None = None

    def __enter__(self) -> MedReader:
        try:
            self._file_handle = h5py.File(self.path, "r")
        except OSError as exc:
            raise MedReaderError(f"Cannot open MED/HDF5 file: {self.path}") from exc
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        if self._file_handle is not None:
            self._file_handle.close()
            self._file_handle = None

    def _file(self) -> h5py.File:
        if self._file_handle is None:
            try:
                self._file_handle = h5py.File(self.path, "r")
            except OSError as exc:
                raise MedReaderError(f"Cannot open MED/HDF5 file: {self.path}") from exc
        return self._file_handle

    def close(self) -> None:
        if self._file_handle is not None:
            self._file_handle.close()
            self._file_handle = None

    def set_mesh(self, mesh_name: str) -> None:
        """Select default mesh name for subsequent reads."""
        self._mesh_name = mesh_name

    def _default_mesh_name(self, f: h5py.File) -> str:
        if self._mesh_name:
            return self._mesh_name
        names = _discover_mesh_names(f)
        if not names:
            raise MedReaderError("No mesh found under /ENS_MAA")
        return names[0]

    def read_mesh(self, mesh_name: str | None = None) -> MedMeshData:
        """Read nodes, element connectivities per type, and bookkeeping arrays.

        Returns
        -------
        MedMeshData
            Nodes shaped (N, 3), elements dict keyed by internal type string.
        """
        with h5py.File(self.path, "r") as f:
            ver = _read_med_version(f)
            mname = mesh_name or self._mesh_name or self._default_mesh_name(f)
            base = f"/ENS_MAA/{mname}"
            if base not in f:
                raise MedReaderError(f"Mesh group missing: {base}")

            grp_mesh = f[base]
            coo_path = f"{base}/NOE/COO"
            ds_coo = _safe_dataset(f, coo_path)
            if ds_coo is None:
                # Alternate layouts
                alt = f"{base}/NOE"
                if isinstance(f.get(alt), h5py.Group):
                    ng = f[alt]
                    if "COO" in ng:
                        ds_coo = ng["COO"]  # type: ignore[assignment]
            if ds_coo is None:
                raise MedReaderError(f"Node coordinates not found at {coo_path}")

            nodes = _normalize_coords(ds_coo[...])

            node_ids: np.ndarray | None = None
            for nid_path in (f"{base}/NOE/NUL", f"{base}/NOE/NUM"):
                ds = _safe_dataset(f, nid_path)
                if ds is not None:
                    node_ids = np.asarray(ds[...], dtype=np.int64).ravel()
                    break

            elements: dict[str, np.ndarray] = {}
            type_codes: dict[str, int] = {}
            raw_paths: dict[str, str] = {}

            mai = grp_mesh.get("MAI")
            if isinstance(mai, h5py.Group):
                for type_key, type_grp in _iter_subgroups(mai):
                    code = int(type_key) if type_key.isdigit() else 0
                    label = med_type_to_internal(code if code else type_key)
                    nod_path = None
                    if isinstance(type_grp, h5py.Group):
                        if "NOD" in type_grp:
                            nod_path = f"{type_grp.name}/NOD"
                        elif "NODULE" in type_grp:
                            nod_path = f"{type_grp.name}/NODULE"
                    if nod_path is None:
                        continue
                    ds_nod = f[nod_path]
                    if not isinstance(ds_nod, h5py.Dataset):
                        continue
                    conn = _read_connectivity(ds_nod[...])
                    elements[label] = conn
                    type_codes[label] = code
                    raw_paths[label] = nod_path

            if not elements:
                logger.warning("No element connectivity found under %s/MAI", base)

            return MedMeshData(
                mesh_name=mname,
                nodes=nodes,
                node_ids=node_ids,
                elements=elements,
                element_type_codes=type_codes,
                med_version=ver,
                raw_paths=raw_paths,
            )

    def read_groups(self, mesh_name: str | None = None) -> dict[str, Any]:
        """Read node and element groups with symbolic names when available."""
        out: dict[str, Any] = {"node_groups": {}, "element_groups": {}}
        with h5py.File(self.path, "r") as f:
            mname = mesh_name or self._mesh_name or self._default_mesh_name(f)
            base = f"/ENS_MAA/{mname}"

            # Node groups: try NOE/GRO / NOEUDES / GROUP_NO
            for ng_path in (
                f"{base}/NOE/GRO",
                f"{base}/NOE/NOEUDES",
                f"{base}/NOE/GROUP_NO",
            ):
                obj = f.get(ng_path)
                if isinstance(obj, h5py.Group):
                    for gname, gobj in obj.items():
                        if isinstance(gobj, h5py.Dataset):
                            out["node_groups"][gname] = np.asarray(gobj[...])
                        elif isinstance(gobj, h5py.Group):
                            for dsname in ("NBR", "NUM", "ID"):
                                if dsname in gobj and isinstance(gobj[dsname], h5py.Dataset):
                                    out["node_groups"][f"{gname}/{dsname}"] = np.asarray(
                                        gobj[dsname][...]
                                    )
                elif isinstance(obj, h5py.Dataset):
                    out["node_groups"]["_default"] = np.asarray(obj[...])

            # Element groups under MAI/<type>/GRO or GROUMAI
            mai = f.get(f"{base}/MAI")
            if isinstance(mai, h5py.Group):
                for tname, tgrp in _iter_subgroups(mai):
                    if not isinstance(tgrp, h5py.Group):
                        continue
                    gro = tgrp.get("GRO") or tgrp.get("GROU_MA")
                    if isinstance(gro, h5py.Group):
                        for gname, gobj in gro.items():
                            if isinstance(gobj, h5py.Dataset):
                                key = f"{tname}/{gname}"
                                out["element_groups"][key] = np.asarray(gobj[...])

        return out

    def list_timesteps(self) -> list[tuple[int, float | None]]:
        """List (sequence_index, time_value) pairs discovered in the file."""
        seq: list[tuple[int, float | None]] = []
        with h5py.File(self.path, "r") as f:
            for root in ("/CHA", "/FAS", "/RESULTS", "/POST"):
                grp = f.get(root)
                if not isinstance(grp, h5py.Group):
                    continue
                for name, obj in grp.items():
                    if isinstance(obj, h5py.Group):
                        for tname, tobj in obj.items():
                            if isinstance(tobj, h5py.Group) and re.match(
                                r"^T\d+$", tname, re.I
                            ):
                                idx = int(tname[1:])
                                tv: float | None = None
                                if "CO" in tobj and isinstance(tobj["CO"], h5py.Dataset):
                                    try:
                                        tv = float(np.asarray(tobj["CO"][...]).flat[0])
                                    except Exception:
                                        tv = None
                                seq.append((idx, tv))
            seq = sorted(set(seq), key=lambda x: x[0])
        if not seq:
            seq = [(0, 0.0)]
        return seq

    def list_fields(self) -> list[str]:
        """List available field names (stress, displacement, temperature, ...)."""
        names: set[str] = set()
        with h5py.File(self.path, "r") as f:
            all_paths = _walk_all_datasets(f)
            for p in all_paths:
                low = p.lower()
                if any(
                    x in low
                    for x in (
                        "depl",
                        "sigm",
                        "epsi",
                        "temp",
                        "vari",
                        "reac",
                        "coor",
                    )
                ):
                    names.add(p.split("/")[-1])
            # Structured CHA
            cha = f.get("/CHA")
            if isinstance(cha, h5py.Group):
                names.update(cha.keys())
        return sorted(names)

    def read_field(
        self,
        field_name: str,
        *,
        mesh_name: str | None = None,
        time_index: int = 0,
        mode_index: int | None = None,
    ) -> MedFieldData:
        """Read a field array by symbolic name with optional time/mode selection."""
        with h5py.File(self.path, "r") as f:
            mname = mesh_name or self._mesh_name or self._default_mesh_name(f)
            # Try direct CHA / field tree
            candidates: list[str] = []
            for root in ("/CHA", "/FAS", "/RESULTS"):
                grp = f.get(root)
                if isinstance(grp, h5py.Group) and field_name in grp:
                    candidates.append(f"{root}/{field_name}")

            # Fallback search by leaf name
            if not candidates:
                all_paths = _walk_all_datasets(f)
                for p in all_paths:
                    if p.rsplit("/", 1)[-1] == field_name or field_name in p:
                        candidates.append(p)

            if not candidates:
                raise MedReaderError(f"Field {field_name!r} not found")

            path = candidates[0]
            obj = f[path]
            location = "UNKNOWN"
            if "NOEU" in path.upper() or "NOE" in path.upper():
                location = "NOEU"
            elif "ELNO" in path.upper():
                location = "ELNO"
            elif "ELGA" in path.upper() or "GAUSS" in path.upper():
                location = "ELGA"

            values: np.ndarray
            time_val: float | None = None
            if isinstance(obj, h5py.Dataset):
                values = np.asarray(obj[...], dtype=np.float64)
            else:
                # Navigate time groups T*
                keys = [k for k in obj.keys() if re.match(r"^T\d+$", k, re.I)]
                keys_sorted = sorted(keys, key=lambda x: int(x[1:]))
                if keys_sorted:
                    tk = keys_sorted[min(time_index, len(keys_sorted) - 1)]
                    tg = obj[tk]
                    if isinstance(tg, h5py.Group):
                        if "CO" in tg and isinstance(tg["CO"], h5py.Dataset):
                            try:
                                time_val = float(np.asarray(tg["CO"][...]).flat[0])
                            except Exception:
                                time_val = None
                        # dataset inside
                        ds_keys = [k for k in tg.keys() if isinstance(tg[k], h5py.Dataset)]
                        if ds_keys:
                            key = ds_keys[0]
                            values = np.asarray(tg[key][...], dtype=np.float64)
                        else:
                            raise MedReaderError(f"No dataset under time group {path}/{tk}")
                    else:
                        values = np.asarray(tg[...], dtype=np.float64)
                else:
                    # mode index M*
                    mkeys = [k for k in obj.keys() if re.match(r"^M\d+$", k, re.I)]
                    if mkeys and mode_index is not None:
                        mk = sorted(mkeys, key=lambda x: int(x[1:]))[
                            min(mode_index, len(mkeys) - 1)
                        ]
                        mg = obj[mk]
                        if isinstance(mg, h5py.Dataset):
                            values = np.asarray(mg[...], dtype=np.float64)
                        else:
                            dsk = [k for k in mg.keys() if isinstance(mg[k], h5py.Dataset)]
                            values = np.asarray(mg[dsk[0]][...], dtype=np.float64)
                    else:
                        dsk = [k for k in obj.keys() if isinstance(obj[k], h5py.Dataset)]
                        if not dsk:
                            raise MedReaderError(f"Cannot resolve field data at {path}")
                        values = np.asarray(obj[dsk[0]][...], dtype=np.float64)

            ncomp: int | None
            if values.ndim >= 2:
                ncomp = int(values.shape[-1])
            else:
                ncomp = 1

            return MedFieldData(
                name=field_name,
                values=values,
                location=location,
                mesh_name=mname,
                time_index=time_index,
                time_value=time_val,
                mode_index=mode_index,
                ncomp=ncomp,
                dtype=str(values.dtype),
            )


def quick_read_mesh(path: str | Path) -> MedMeshData:
    """Functional helper: read mesh without manual context management."""
    return MedReader(path).read_mesh()


read_med_mesh = quick_read_mesh


def summarize_med(path: str | Path) -> dict[str, Any]:
    """Return a JSON-serializable summary dict for diagnostics."""
    p = Path(path)
    out: dict[str, Any] = {"path": str(p), "meshes": [], "fields": [], "version": None}
    try:
        with h5py.File(p, "r") as f:
            out["version"] = _read_med_version(f)
            out["meshes"] = _discover_mesh_names(f)
            reader = MedReader(p)
            out["fields"] = reader.list_fields()
    except Exception as exc:
        out["error"] = str(exc)
    return out


@dataclass
class MedDataset:
    """Legacy-compatible thin wrapper around :class:`MedReader` for field arrays."""

    path: Path
    _reader: MedReader = field(init=False, repr=False)

    def __post_init__(self) -> None:
        self._reader = MedReader(self.path)

    @classmethod
    def from_file(cls, path: Path | str) -> MedDataset:
        """Open a MED file and return a dataset handle."""
        p = Path(path)
        if not p.exists():
            raise FileNotFoundError(p)
        return cls(path=p)

    def list_fields(self) -> list[str]:
        return self._reader.list_fields()

    def get_field_array(self, field_name: str, *, time_index: int = 0) -> np.ndarray:
        """Return raw field values as ``numpy.ndarray``."""
        fd = self._reader.read_field(field_name, time_index=time_index)
        return np.asarray(fd.values, dtype=np.float64)

    def get_mesh(self) -> tuple[np.ndarray, np.ndarray | None, dict[str, Any]]:
        """Return nodes, first connectivity block (if any), metadata dict."""
        data = self._reader.read_mesh()
        conn: np.ndarray | None = None
        if data.elements:
            first_key = next(iter(data.elements))
            conn = np.asarray(data.elements[first_key], dtype=np.int64)
        meta = {
            "mesh_name": data.mesh_name,
            "element_types": list(data.elements.keys()),
            "med_version": data.med_version,
        }
        return data.nodes, conn, meta


__all__ = [
    "INTERNAL_TYPES",
    "MED_GEOM_TYPE_TO_INTERNAL",
    "MED_GEOMETRY_TYPE_MAP",
    "MedDataset",
    "MedFieldData",
    "MedMeshData",
    "MedReader",
    "MedReaderError",
    "med_type_to_internal",
    "quick_read_mesh",
    "read_med_mesh",
    "summarize_med",
]
