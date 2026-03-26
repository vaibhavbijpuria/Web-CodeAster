"""Result loading, field extraction, derived quantities, export, and Redis-backed caches."""

from __future__ import annotations

import csv
import io
import json
import logging
import uuid
from pathlib import Path
from typing import Any

import numpy as np
from scipy.interpolate import griddata
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from aster.med_reader import MedDataset, MedReaderError
from aster.result_extractor import (
    ResultExtractor,
    displacement_magnitude,
    principal_stresses_from_voigt,
    von_mises_from_voigt,
)
from models.database import Job, Result

logger = logging.getLogger(__name__)

_CACHE_PREFIX = "result:field:"
_CACHE_TTL_SEC = 3600


async def get_result_for_job(session: AsyncSession, job_id: uuid.UUID) -> Result | None:
    q = await session.execute(select(Result).where(Result.job_id == job_id).limit(1))
    return q.scalar_one_or_none()


async def get_result_by_id(session: AsyncSession, result_id: uuid.UUID) -> Result | None:
    return await session.get(Result, result_id)


async def load_result(session: AsyncSession, job_id: uuid.UUID) -> dict[str, Any]:
    """Read MED path for *job_id* and return catalog of fields and mesh summary."""
    res = await get_result_for_job(session, job_id)
    if res is None or not res.file_path:
        raise FileNotFoundError("No result file for job")
    path = Path(res.file_path)
    ds = MedDataset.from_file(path)
    fields = ds.list_fields()
    nodes, _conn, meta = ds.get_mesh()
    return {
        "result_id": str(res.id),
        "job_id": str(job_id),
        "path": str(path),
        "fields": fields,
        "mesh": {
            "node_count": int(nodes.shape[0]),
            "meta": meta,
        },
        "stored_fields": dict(res.fields) if isinstance(res.fields, dict) else {},
    }


async def list_fields(session: AsyncSession, job_id: uuid.UUID) -> dict[str, Any]:
    res = await get_result_for_job(session, job_id)
    if res is None:
        return {}
    return dict(res.fields)


def _select_component(arr: np.ndarray, component: str | None) -> np.ndarray:
    if component is None or arr.ndim < 2:
        return arr
    key = component.lower()
    idx = {"x": 0, "y": 1, "z": 2, "1": 0, "2": 1, "3": 2}.get(key, 0)
    if idx >= arr.shape[-1]:
        idx = 0
    return arr[:, idx]


async def get_field_data(
    session: AsyncSession,
    result_id: uuid.UUID,
    field_name: str,
    *,
    timestep: int | None = None,
    component: str | None = None,
) -> np.ndarray:
    res = await get_result_by_id(session, result_id)
    if res is None or not res.file_path:
        raise FileNotFoundError("result not found")
    ds = MedDataset.from_file(Path(res.file_path))
    ti = int(timestep or 0)
    arr = ds.get_field_array(field_name, time_index=ti)
    return _select_component(np.asarray(arr, dtype=np.float64), component)


async def get_field_statistics(
    session: AsyncSession,
    result_id: uuid.UUID,
    field_name: str,
    *,
    timestep: int | None = None,
    component: str | None = None,
) -> dict[str, float]:
    arr = await get_field_data(
        session, result_id, field_name, timestep=timestep, component=component
    )
    flat = np.asarray(arr, dtype=np.float64).ravel()
    if flat.size == 0:
        return {"min": 0.0, "max": 0.0, "mean": 0.0, "std": 0.0}
    return {
        "min": float(np.min(flat)),
        "max": float(np.max(flat)),
        "mean": float(np.mean(flat)),
        "std": float(np.std(flat)),
    }


async def get_field_at_nodes(
    session: AsyncSession,
    result_id: uuid.UUID,
    field_name: str,
    *,
    timestep: int | None = None,
) -> np.ndarray:
    """Return nodal field array (best-effort: same as raw MED ordering)."""
    return await get_field_data(session, result_id, field_name, timestep=timestep)


async def get_field_at_elements(
    session: AsyncSession,
    result_id: uuid.UUID,
    field_name: str,
    *,
    timestep: int | None = None,
) -> np.ndarray:
    """Element-centered or ELNO field — identical read path; location is MED-dependent."""
    return await get_field_data(session, result_id, field_name, timestep=timestep)


async def compute_derived_field(
    session: AsyncSession,
    result_id: uuid.UUID,
    base_field: str,
    derived: str,
    *,
    timestep: int | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Compute von Mises, principal stresses, displacement magnitude, etc."""
    res = await get_result_by_id(session, result_id)
    if res is None or not res.file_path:
        raise FileNotFoundError("result not found")
    path = Path(res.file_path)
    ex = ResultExtractor(path)
    arr, _meta = ex.get_field(base_field, time_index=int(timestep or 0))
    kind = derived.lower().strip()
    if kind == "von_mises":
        out, fmeta = ex.compute_derived("von_mises", stress=arr)
    elif kind in ("principal", "principal_stresses"):
        out, fmeta = ex.compute_derived("principal", stress=arr)
    elif kind in ("magnitude", "disp_mag", "displacement_magnitude"):
        out, fmeta = ex.compute_derived("disp_mag", displacement=arr)
    elif kind in ("hydrostatic",):
        out, fmeta = ex.compute_derived("hydrostatic", stress=arr)
    elif kind in ("strain_energy", "strain_energy_density"):
        raise ValueError("strain_energy requires strain tensor field")
    else:
        raise ValueError(f"unsupported derived field: {derived}")
    info: dict[str, Any] = {
        "name": fmeta.name,
        "shape": list(fmeta.shape),
        "min": fmeta.min,
        "max": fmeta.max,
        "mean": fmeta.mean,
    }
    return out, info


async def get_probe_value(
    session: AsyncSession,
    result_id: uuid.UUID,
    field_name: str,
    node_id: int,
    *,
    all_timesteps: bool = False,
) -> dict[str, Any]:
    """Return a single node's value across time steps when *all_timesteps* is True."""
    res = await get_result_by_id(session, result_id)
    if res is None or not res.file_path:
        raise FileNotFoundError("result not found")
    path = Path(res.file_path)
    ex = ResultExtractor(path)
    times = ex.get_timesteps()
    history: list[dict[str, Any]] = []
    for ti, tv in times:
        arr, _ = ex.get_field(field_name, time_index=ti)
        a = np.asarray(arr, dtype=np.float64)
        if a.ndim == 1:
            val = float(a[node_id]) if node_id < a.shape[0] else float("nan")
        else:
            row = a[node_id] if node_id < a.shape[0] else np.zeros(a.shape[1])
            val = row.tolist()
        history.append({"time_index": ti, "time_value": tv, "value": val})
    if not all_timesteps:
        return history[-1] if history else {}
    return {"node_id": node_id, "history": history}


async def get_line_probe(
    session: AsyncSession,
    result_id: uuid.UUID,
    field_name: str,
    start: tuple[float, float, float],
    end: tuple[float, float, float],
    n_points: int,
    *,
    timestep: int | None = None,
) -> dict[str, Any]:
    """Interpolate nodal *field* along a line segment in physical space."""
    res = await get_result_by_id(session, result_id)
    if res is None or not res.file_path:
        raise FileNotFoundError("result not found")
    path = Path(res.file_path)
    from aster.med_reader import MedReader as MedReaderType

    with MedReaderType(path) as reader:
        mesh = reader.read_mesh()
        nodes = np.asarray(mesh.nodes, dtype=np.float64)
    field = await get_field_data(session, result_id, field_name, timestep=timestep)
    if field.shape[0] != nodes.shape[0]:
        raise ValueError("field node count does not match mesh nodes")
    t = np.linspace(0.0, 1.0, int(max(2, n_points)))
    p0 = np.array(start, dtype=np.float64)
    p1 = np.array(end, dtype=np.float64)
    samples = p0 + np.outer(t, (p1 - p0))
    values: list[float | list[float]] = []
    for pt in samples:
        dist = np.linalg.norm(nodes - pt, axis=1)
        idx = int(np.argmin(dist))
        if field.ndim == 1:
            values.append(float(field[idx]))
        else:
            values.append(field[idx].tolist())
    return {"s": t.tolist(), "points": samples.tolist(), "values": values}


async def export_results(
    session: AsyncSession,
    result_id: uuid.UUID,
    format: str,
    fields: list[str],
    timesteps: list[int] | None,
) -> bytes:
    """Export selected fields to CSV or VTK legacy (text)."""
    fmt = format.lower().strip()
    res = await get_result_by_id(session, result_id)
    if res is None or not res.file_path:
        raise FileNotFoundError("result not found")
    path = Path(res.file_path)
    ds = MedDataset.from_file(path)
    times = timesteps if timesteps is not None else [0]
    if fmt == "csv":
        buf = io.StringIO()
        writer = csv.writer(buf)
        writer.writerow(["field", "time_index", "row", "c0", "c1", "c2", "c3", "c4", "c5"])
        for fname in fields:
            for ti in times:
                arr = ds.get_field_array(fname, time_index=ti)
                a = np.asarray(arr, dtype=np.float64)
                for i in range(a.shape[0]):
                    row = [fname, ti, i]
                    row.extend([float(x) for x in a[i].ravel()[:6]])
                    writer.writerow(row)
        return buf.getvalue().encode("utf-8")
    if fmt == "vtk":
        from aster.med_reader import MedReader as MedReaderType

        with MedReaderType(path) as reader:
            mesh = reader.read_mesh()
            pts = np.asarray(mesh.nodes, dtype=np.float64)
        lines = [
            "# vtk DataFile Version 3.0",
            "Web Code_Aster export",
            "ASCII",
            "DATASET UNSTRUCTURED_GRID",
            f"POINTS {pts.shape[0]} float",
        ]
        for i in range(pts.shape[0]):
            lines.append(f"{pts[i,0]} {pts[i,1]} {pts[i,2]}")
        lines.append(f"POINT_DATA {pts.shape[0]}")
        for fname in fields:
            for ti in times:
                arr = ds.get_field_array(fname, time_index=ti)
                a = np.asarray(arr, dtype=np.float64)
                if a.ndim == 1:
                    lines.append(f"SCALARS {fname}_t{ti} float 1")
                    lines.append("LOOKUP_TABLE default")
                    for j in range(a.shape[0]):
                        lines.append(str(float(a[j])))
                else:
                    lines.append(f"VECTORS {fname}_t{ti} float")
                    for j in range(a.shape[0]):
                        v = a[j]
                        pad = np.zeros(3, dtype=np.float64)
                        pad[: min(3, v.shape[0])] = v[: min(3, v.shape[0])]
                        lines.append(f"{pad[0]} {pad[1]} {pad[2]}")
        return ("\n".join(lines) + "\n").encode("utf-8")
    raise ValueError(f"unsupported export format: {format}")


async def cache_field_data(
    session: AsyncSession,
    result_id: uuid.UUID,
    field_name: str,
    *,
    timestep: int = 0,
) -> str:
    """Store float64 array bytes in Redis; returns cache key."""
    import redis as redis_sync

    from config.settings import settings

    key = f"{_CACHE_PREFIX}{result_id}:{field_name}:t{timestep}"
    data = await get_field_data(session, result_id, field_name, timestep=timestep)
    raw = np.asarray(data, dtype=np.float64).tobytes()
    meta = json.dumps({"shape": list(data.shape), "dtype": "float64"}).encode()
    r = redis_sync.Redis.from_url(settings.redis_url, decode_responses=False)
    r.setex(key + ":meta", _CACHE_TTL_SEC, meta)
    r.setex(key, _CACHE_TTL_SEC, raw)
    return key


async def get_convergence_history(job_id: uuid.UUID) -> list[dict[str, float]]:
    """Parse solver residual history from job log when present."""
    from config.database import get_session_factory

    factory = get_session_factory()
    try:
        async with factory() as session:
            job = await session.get(Job, job_id)
            if job is None or not job.log_path:
                return []
            text = Path(job.log_path).read_text(encoding="utf-8", errors="replace")
    except OSError:
        return []

    history: list[dict[str, float]] = []
    iter_no = 0
    for line in text.splitlines():
        if "RESI" in line.upper() or "ITER" in line.upper():
            parts = line.replace("=", " ").split()
            for i, p in enumerate(parts):
                if p.upper() in ("RESI", "RESIDU", "RESIDUAL") and i + 1 < len(parts):
                    try:
                        val = float(parts[i + 1])
                        history.append({"iteration": float(iter_no), "residual": val})
                        iter_no += 1
                    except ValueError:
                        continue
    return history


async def get_reaction_forces(
    session: AsyncSession,
    result_id: uuid.UUID,
    group_name: str,
) -> dict[str, float]:
    """Sum reaction forces on a node group if ``REAC_NODA`` (or similar) exists."""
    res = await get_result_by_id(session, result_id)
    if res is None or not res.file_path:
        raise FileNotFoundError("result not found")
    path = Path(res.file_path)
    ex = ResultExtractor(path)
    for candidate in ("REAC_NODA", "REAC_NODA_1", "FORC_NODA"):
        try:
            arr, _ = ex.get_field(candidate)
        except Exception:
            continue
        a = np.asarray(arr, dtype=np.float64)
        if a.ndim == 2 and a.shape[1] >= 3:
            return {
                "fx": float(np.sum(a[:, 0])),
                "fy": float(np.sum(a[:, 1])),
                "fz": float(np.sum(a[:, 2])),
                "group": group_name,
                "field": candidate,
            }
    logger.info("No reaction field found; group %s ignored", group_name)
    return {"fx": 0.0, "fy": 0.0, "fz": 0.0, "group": group_name, "field": None}


async def load_field_array_session(
    session: AsyncSession,
    job_id: uuid.UUID,
    field_name: str,
    *,
    component: str | None = None,
    time_index: int | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Load a primary field array from the linked result MED (if present)."""
    res = await get_result_for_job(session, job_id)
    if res is None or not res.file_path:
        raise FileNotFoundError("No result file for job")
    path = Path(res.file_path)
    ds = MedDataset.from_file(path)
    ti = int(time_index or 0)
    try:
        arr = ds.get_field_array(field_name, time_index=ti)
    except MedReaderError:
        arr = ds.get_field_array(field_name.upper(), time_index=ti)
    arr = np.asarray(arr, dtype=np.float64)
    meta: dict[str, Any] = {"shape": list(arr.shape), "dtype": str(arr.dtype)}
    derived: dict[str, Any] = {}
    fn_lower = field_name.lower()
    if "depl" in fn_lower or "disp" in fn_lower:
        derived["magnitude"] = displacement_magnitude(arr).tolist()
    elif "sigm" in fn_lower or "stress" in fn_lower:
        try:
            derived["von_mises"] = von_mises_from_voigt(arr).tolist()
            derived["principal"] = principal_stresses_from_voigt(arr).tolist()
        except Exception as exc:
            logger.debug("derived stress: %s", exc)
    meta["derived"] = derived
    if component and arr.ndim == 2:
        arr = _select_component(arr, component)
        meta["shape"] = list(arr.shape)
    return arr, meta


async def table_data_for_job(session: AsyncSession, job_id: uuid.UUID) -> dict[str, Any]:
    """Return summary table for UI."""
    res = await get_result_for_job(session, job_id)
    if res is None:
        return {"columns": [], "rows": []}
    rows: list[list[Any]] = [
        ["result_id", str(res.id)],
        ["name", res.name],
        ["fields", str(list(res.fields.keys()))],
    ]
    return {"columns": ["key", "value"], "rows": rows}


def interpolate_field_scattered(
    nodes: np.ndarray,
    values: np.ndarray,
    points: np.ndarray,
) -> np.ndarray:
    """Thin wrapper around SciPy ``griddata`` for tests and API helpers."""
    if nodes.shape[0] != values.shape[0] and values.size // max(1, nodes.shape[0]) > 1:
        raise ValueError("nodes/values length mismatch")
    v = values if values.ndim == 1 else values[:, 0]
    return griddata(nodes[:, :3], v, points[:, :3], method="linear")


__all__ = [
    "cache_field_data",
    "compute_derived_field",
    "export_results",
    "get_convergence_history",
    "get_field_at_elements",
    "get_field_at_nodes",
    "get_field_data",
    "get_field_statistics",
    "get_line_probe",
    "get_probe_value",
    "get_reaction_forces",
    "get_result_by_id",
    "get_result_for_job",
    "interpolate_field_scattered",
    "list_fields",
    "load_field_array_session",
    "load_result",
    "table_data_for_job",
]
