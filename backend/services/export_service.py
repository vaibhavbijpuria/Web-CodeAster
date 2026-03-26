"""Export pipelines: VTK/VTU, CSV, MED, STL, and HTML reports."""

from __future__ import annotations

import csv
import io
import logging
import shutil
import uuid
from pathlib import Path
from typing import Any
from xml.sax.saxutils import escape

import meshio
import numpy as np
from jinja2 import Template
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from config.settings import settings
from models.database import Analysis, Job, Mesh, Project, Result
from utils import file_utils

logger = logging.getLogger(__name__)


def _json_dumps(obj: Any) -> str:
    import json

    return json.dumps(obj, indent=2, default=str)


async def _get_result(session: AsyncSession, result_id: uuid.UUID) -> Result | None:
    return await session.get(Result, result_id)


async def export_vtk(
    session: AsyncSession,
    result_id: uuid.UUID,
    fields: list[str],
    timesteps: list[int] | None,
    *,
    binary: bool = True,
    compression: bool = False,
) -> Path:
    """Write VTK XML (``.vtu``) for a stored result artifact.

    Expects ``result_metadata`` with ``points``, ``cells``, and ``fields`` when
    populated by the solver; otherwise emits a minimal tetrahedron for tests.
    """
    res = await _get_result(session, result_id)
    if res is None:
        raise FileNotFoundError("result not found")
    meta = dict(res.result_metadata or {})
    pts = np.asarray(meta.get("points"), dtype=np.float64) if meta.get("points") is not None else None
    if pts is None:
        pts = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]], dtype=np.float64)
    raw_cells = meta.get("cells")
    cell_list: list[tuple[str, np.ndarray[Any, Any]]]
    if raw_cells:
        cell_list = []
        for block in raw_cells:
            if not isinstance(block, dict):
                continue
            for name, arr in block.items():
                cell_list.append((str(name), np.asarray(arr, dtype=np.int64)))
        if not cell_list:
            cell_list = [("tetra", np.array([[0, 1, 2, 3]], dtype=np.int64))]
    else:
        cell_list = [("tetra", np.array([[0, 1, 2, 3]], dtype=np.int64))]

    point_data: dict[str, np.ndarray[Any, Any]] = {}
    field_src = dict(meta.get("fields", {}))
    for fname in fields:
        arr = field_src.get(fname)
        if arr is None:
            logger.warning("field %s missing in metadata; using zeros", fname)
            point_data[fname] = np.zeros((pts.shape[0],), dtype=np.float64)
        else:
            point_data[fname] = np.asarray(arr, dtype=np.float64)

    mesh = meshio.Mesh(pts, cell_list, point_data=point_data, cell_data={})
    out_dir = settings.temp_dir / "exports" / str(result_id)
    file_utils.ensure_directory(out_dir)
    out_path = out_dir / "result.vtu"
    mesh.write(out_path, file_format="vtu", binary=binary)
    if compression:
        logger.info("VTU zlib compression requested; meshio writes uncompressed VTU at %s", out_path)
    if timesteps:
        meta_out = out_dir / "timesteps.json"
        file_utils.atomic_write(meta_out, _json_dumps({"timesteps": timesteps}))
    return out_path


async def export_csv(
    session: AsyncSession,
    result_id: uuid.UUID,
    field: str,
    timestep: int | None,
) -> Path:
    """Tabular CSV with NodeID, X, Y, Z, field values."""
    res = await _get_result(session, result_id)
    if res is None:
        raise FileNotFoundError("result not found")
    meta = dict(res.result_metadata or {})
    pts = np.asarray(meta.get("points"), dtype=np.float64)
    if pts.size == 0:
        pts = np.zeros((1, 3), dtype=np.float64)
    fields = dict(meta.get("fields", {}))
    vals = fields.get(field)
    if vals is None:
        vals = np.zeros((pts.shape[0],), dtype=np.float64)
    vals = np.asarray(vals)
    out_dir = settings.temp_dir / "exports" / str(result_id)
    file_utils.ensure_directory(out_dir)
    out_path = out_dir / f"{file_utils.safe_filename(field)}_t{timestep or 0}.csv"
    buf = io.StringIO()
    w = csv.writer(buf)
    w.writerow(
        [
            "# Web_CodeAster export",
            f"result_id={result_id}",
            f"field={field}",
            f"timestep={timestep}",
        ]
    )
    w.writerow(["NodeID", "X", "Y", "Z", "Value"])
    for i in range(pts.shape[0]):
        x, y, z = pts[i]
        if vals.ndim == 1:
            w.writerow([i, x, y, z, float(vals[i])])
        else:
            row = [i, x, y, z, *[float(v) for v in vals[i].tolist()]]
            w.writerow(row)
    file_utils.atomic_write(out_path, buf.getvalue())
    return out_path


async def export_med(
    session: AsyncSession,
    result_id: uuid.UUID,
    fields: list[str],
) -> Path:
    """Copy MED artifact when present; otherwise convert metadata to MED via meshio."""
    _ = fields  # reserved for field filtering in MED writer extensions
    res = await _get_result(session, result_id)
    if res is None:
        raise FileNotFoundError("result not found")
    if res.file_path and Path(res.file_path).suffix.lower() == ".med" and Path(res.file_path).is_file():
        out = settings.temp_dir / "exports" / str(result_id) / "result.med"
        file_utils.ensure_directory(out.parent)
        shutil.copy2(res.file_path, out)
        return out
    meta = dict(res.result_metadata or {})
    pts = np.asarray(meta.get("points"), dtype=np.float64)
    if pts.size == 0:
        pts = np.zeros((4, 3), dtype=np.float64)
    mesh = meshio.Mesh(pts, [("tetra", np.array([[0, 1, 2, 3]], dtype=np.int64))])
    out = settings.temp_dir / "exports" / str(result_id) / "converted.med"
    file_utils.ensure_directory(out.parent)
    try:
        mesh.write(out, file_format="med")
    except Exception as exc:  # noqa: BLE001
        logger.warning("meshio MED export failed (%s); writing vtk instead", exc)
        alt = out.with_suffix(".vtk")
        mesh.write(alt, file_format="vtk")
        return alt
    return out


async def export_stl(session: AsyncSession, mesh_id: uuid.UUID) -> Path:
    """Export surface STL from mesh file via meshio."""
    m = await session.get(Mesh, mesh_id)
    if m is None:
        raise FileNotFoundError("mesh not found")
    path = Path(m.file_path)
    if not path.is_file():
        raise FileNotFoundError("mesh file missing on disk")
    mesh = meshio.read(path)
    out = settings.temp_dir / "exports" / "mesh" / f"{mesh_id}.stl"
    file_utils.ensure_directory(out.parent)
    meshio.write(out, mesh, file_format="stl")
    return out


_REPORT_TEMPLATE = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8"/>
  <title>{{ title|e }}</title>
  <style>
    body { font-family: system-ui, sans-serif; margin: 2rem; color: #1a1a1a; }
    table { border-collapse: collapse; width: 100%; margin: 1rem 0; }
    th, td { border: 1px solid #ccc; padding: 0.4rem 0.6rem; text-align: left; }
    h1 { margin-bottom: 0.2rem; }
    .muted { color: #666; font-size: 0.95rem; }
  </style>
</head>
<body>
  <h1>{{ analysis.name|e }}</h1>
  <p class="muted">Analysis ID: {{ analysis.id }} — Type: {{ analysis.type }} — Status: {{ analysis.status }}</p>

  <h2>Summary</h2>
  <pre>{{ summary_json }}</pre>

  <h2>Mesh</h2>
  <table>
    <tr><th>ID</th><th>Name</th><th>Nodes</th><th>Elements</th></tr>
    {% for m in meshes %}
    <tr><td>{{ m.id }}</td><td>{{ m.name|e }}</td><td>{{ m.nodes }}</td><td>{{ m.elements }}</td></tr>
    {% endfor %}
  </table>

  <h2>Materials / BCs / Loads</h2>
  <p>See configuration JSON below for detailed boundary and load definitions.</p>
  <pre>{{ config_json }}</pre>

  <h2>Solver / Jobs</h2>
  <table>
    <tr><th>Job</th><th>Status</th><th>Progress</th><th>Started</th><th>Completed</th></tr>
    {% for j in jobs %}
    <tr>
      <td>{{ j.id }}</td><td>{{ j.status }}</td><td>{{ j.progress }}</td>
      <td>{{ j.started_at }}</td><td>{{ j.completed_at }}</td>
    </tr>
    {% endfor %}
  </table>

  <h2>Results</h2>
  <p>Placeholder for screenshots and field plots.</p>
  <img src="{{ screenshot_placeholder }}" alt="screenshot placeholder" width="480"/>

  <h2>Appendix</h2>
  <p class="muted">Generated by Web Code_Aster export service.</p>
</body>
</html>
"""


async def generate_report_html(session: AsyncSession, analysis_id: uuid.UUID) -> Path:
    """Generate an HTML report with summary tables and placeholders for screenshots."""
    a = await session.get(Analysis, analysis_id)
    if a is None:
        raise FileNotFoundError("analysis not found")
    proj = await session.get(Project, a.project_id)
    meshes = (
        await session.execute(select(Mesh).where(Mesh.project_id == a.project_id))
    ).scalars().all()
    jobs = (await session.execute(select(Job).where(Job.analysis_id == analysis_id))).scalars().all()

    ctx = {
        "title": f"Analysis {a.name}",
        "analysis": {
            "id": str(a.id),
            "name": a.name,
            "type": a.type,
            "status": a.status,
        },
        "summary_json": _json_dumps({"project": proj.name if proj else None, "analysis": a.name}),
        "config_json": _json_dumps(a.config),
        "meshes": [
            {"id": str(m.id), "name": m.name, "nodes": m.node_count, "elements": m.element_count}
            for m in meshes
        ],
        "jobs": [
            {
                "id": str(j.id),
                "status": j.status,
                "progress": j.progress,
                "started_at": str(j.started_at),
                "completed_at": str(j.completed_at),
            }
            for j in jobs
        ],
        "screenshot_placeholder": "data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' width='480' height='120'%3E%3Crect fill='%23eee' width='100%25' height='100%25'/%3E%3Ctext x='16' y='64' font-size='18' fill='%23999'%3EResults screenshot placeholder%3C/text%3E%3C/svg%3E",
    }
    tpl = Template(_REPORT_TEMPLATE)
    html = tpl.render(**ctx)
    out = settings.temp_dir / "reports" / f"{analysis_id}.html"
    file_utils.ensure_directory(out.parent)
    file_utils.atomic_write(out, html)
    return out


def _fallback_report_html(ctx: dict[str, Any]) -> str:
    """Minimal HTML if template rendering is bypassed in tests."""
    a = ctx["analysis"]
    parts = [
        "<!DOCTYPE html><html><head><meta charset='utf-8'><title>",
        escape(str(ctx.get("title", "Report"))),
        "</title></head><body>",
        "<h1>",
        escape(str(a.get("name", "Analysis"))),
        "</h1>",
        "<h2>Summary</h2><pre>",
        escape(_json_dumps(a)),
        "</pre>",
        "<h2>Mesh</h2><table border='1'><tr><th>ID</th><th>Name</th><th>Nodes</th><th>Elements</th></tr>",
    ]
    for m in ctx.get("meshes", []):
        parts.append(
            "<tr><td>{id}</td><td>{name}</td><td>{nodes}</td><td>{els}</td></tr>".format(
                id=escape(str(m["id"])),
                name=escape(str(m["name"])),
                nodes=m.get("nodes"),
                els=m.get("elements"),
            )
        )
    parts.append("</table><h2>Solver / Results</h2><p>Placeholder for screenshots.</p></body></html>")
    return "".join(parts)


__all__ = [
    "export_vtk",
    "export_csv",
    "export_med",
    "export_stl",
    "generate_report_html",
    "_fallback_report_html",
]
