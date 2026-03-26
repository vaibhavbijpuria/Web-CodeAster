"""HTML/PDF analysis and validation reports using Jinja2 (optional PDF backends)."""

from __future__ import annotations

import base64
import logging
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from jinja2 import Environment, BaseLoader, select_autoescape
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import selectinload

from models.database import Analysis, Job, Project

logger = logging.getLogger(__name__)

SUMMARY_TEMPLATE = """
<!DOCTYPE html>
<html lang="en">
<head><meta charset="utf-8"/><title>{{ title }}</title>
<style>
body{font-family:Georgia,serif;margin:2rem;color:#1a1a1a;}
header{border-bottom:2px solid #333;padding-bottom:1rem;}
h1{font-size:1.6rem;} .muted{color:#555;font-size:0.95rem;}
</style>
</head>
<body>
<header>
  <h1>{{ project_name }} - {{ analysis.name }}</h1>
  <p class="muted">{{ date }} | {{ analyst }}</p>
</header>
<section><h2>Executive summary</h2>
<p>Type: <strong>{{ analysis.type }}</strong>. Status: <strong>{{ analysis.status }}</strong>.</p>
<p>{{ executive_text }}</p>
</section>
</body>
</html>
"""

STANDARD_TEMPLATE = """
<!DOCTYPE html>
<html lang="en">
<head><meta charset="utf-8"/><title>{{ title }}</title>
<style>
body{font-family:system-ui,sans-serif;margin:2rem;line-height:1.45;color:#222;}
table{border-collapse:collapse;width:100%;margin:1rem 0;}
th,td{border:1px solid #ccc;padding:0.4rem 0.6rem;text-align:left;}
th{background:#f0f4f8;}
.logo{max-height:48px;margin-bottom:1rem;}
section{margin-bottom:2rem;}
pre.comm{background:#f7f7f7;padding:1rem;overflow:auto;font-size:0.85rem;}
</style>
</head>
<body>
{% if logo_data_uri %}<img class="logo" src="{{ logo_data_uri }}" alt="logo"/>{% endif %}
<h1>{{ project_name }} - Analysis report</h1>
<p class="meta">{{ date }} | Analyst: {{ analyst }}</p>

<section><h2>Model</h2>
<table><tr><th>Item</th><th>Value</th></tr>
{% for k,v in mesh_stats.items() %}<tr><td>{{ k }}</td><td>{{ v }}</td></tr>{% endfor %}
</table></section>

<section><h2>Boundary conditions</h2>
<table><tr><th>Name</th><th>Details</th></tr>
{% for row in bcs %}<tr><td>{{ row.name }}</td><td>{{ row.detail }}</td></tr>{% endfor %}
</table></section>

<section><h2>Loading</h2>
<table><tr><th>Name</th><th>Details</th></tr>
{% for row in loads %}<tr><td>{{ row.name }}</td><td>{{ row.detail }}</td></tr>{% endfor %}
</table></section>

<section><h2>Solver</h2>
<table><tr><th>Key</th><th>Value</th></tr>
{% for k,v in solver_info.items() %}<tr><td>{{ k }}</td><td>{{ v }}</td></tr>{% endfor %}
</table></section>

<section><h2>Results summary</h2>
<table><tr><th>Field</th><th>Min</th><th>Max</th><th>Mean</th></tr>
{% for r in results_summary %}<tr>
<td>{{ r.field }}</td><td>{{ r.min }}</td><td>{{ r.max }}</td><td>{{ r.mean }}</td>
</tr>{% endfor %}
</table>
{% for img in contour_images %}
<figure><img src="{{ img.src }}" style="max-width:100%%" alt="{{ img.caption }}"/>
<figcaption>{{ img.caption }}</figcaption></figure>
{% endfor %}
</section>

<section><h2>Conclusions</h2><p>{{ conclusions }}</p></section>

<section><h2>Appendix - .comm excerpt</h2><pre class="comm">{{ comm_excerpt }}</pre></section>
</body>
</html>
"""

DETAILED_TEMPLATE = """
<!DOCTYPE html>
<html lang="en">
<head><meta charset="utf-8"/><title>{{ title }}</title>
<style>
body{font-family:'Segoe UI',Roboto,sans-serif;margin:2rem;color:#111;}
h1,h2{color:#0d47a1;} table{border-collapse:collapse;width:100%%;}
th,td{border:1px solid #bbb;padding:0.35rem 0.5rem;}
.appendix{font-size:0.9rem;}
</style>
</head>
<body>
<h1>Detailed engineering report</h1>
<p>{{ project_name }} / {{ analysis.name }} - {{ date }}</p>

<h2>Materials</h2>
<table><tr><th>Material</th><th>Properties</th></tr>
{% for m in materials %}<tr><td>{{ m.name }}</td><td><pre>{{ m.props }}</pre></td></tr>{% endfor %}
</table>

<h2>Full configuration (JSON)</h2>
<pre class="appendix">{{ config_json }}</pre>

<h2>Extended results</h2>
<pre class="appendix">{{ extended_results }}</pre>
</body>
</html>
"""

report_templates: dict[str, str] = {
    "summary": SUMMARY_TEMPLATE,
    "standard": STANDARD_TEMPLATE,
    "detailed": DETAILED_TEMPLATE,
}


def _env() -> Environment:
    return Environment(
        loader=BaseLoader(),
        autoescape=select_autoescape(enabled_extensions=("html", "xml")),
    )


def _encode_image_b64(path: str | Path) -> str:
    p = Path(path)
    data = p.read_bytes()
    ext = p.suffix.lower().lstrip(".") or "png"
    if ext == "jpg":
        ext = "jpeg"
    b64 = base64.b64encode(data).decode("ascii")
    return f"data:image/{ext};base64,{b64}"


def render_template_string(name: str, context: dict[str, Any]) -> str:
    """Render a named template from ``report_templates``."""
    src = report_templates.get(name)
    if not src:
        raise KeyError(f"Unknown template: {name}")
    return _env().from_string(src).render(**context)


async def generate_analysis_report(
    session: AsyncSession,
    analysis_id: uuid.UUID,
    *,
    template: str = "standard",
    analyst: str = "Web Code_Aster",
    logo_path: str | Path | None = None,
    contour_image_paths: list[tuple[str, str]] | None = None,
    results_summary: list[dict[str, Any]] | None = None,
    conclusions: str = "",
    comm_excerpt: str = "",
) -> str:
    """Build HTML report for *analysis_id* using stored config and related project/job data."""
    q = await session.execute(
        select(Analysis)
        .options(
            selectinload(Analysis.project),
            selectinload(Analysis.jobs).selectinload(Job.results),
        )
        .where(Analysis.id == analysis_id)
        .limit(1)
    )
    analysis = q.scalar_one_or_none()
    if analysis is None:
        raise FileNotFoundError(f"Analysis not found: {analysis_id}")

    project: Project | None = analysis.project
    project_name = project.name if project else "Project"

    cfg = dict(analysis.config or {})
    model = cfg.get("model", {})
    mesh_stats = {
        "mesh_id": cfg.get("mesh_id", "-"),
        "phenomenon": model.get("phenomenon", "-"),
        "modelisation": model.get("modelisation", "-"),
    }

    bcs_rows: list[dict[str, str]] = []
    for bc in cfg.get("boundary_conditions", []) or []:
        if isinstance(bc, dict):
            bcs_rows.append({"name": str(bc.get("name", "")), "detail": repr(bc)})
    load_rows: list[dict[str, str]] = []
    for ld in cfg.get("loads", []) or []:
        if isinstance(ld, dict):
            load_rows.append({"name": str(ld.get("name", "")), "detail": repr(ld)})

    solver_info = dict(cfg.get("solver", {}) or {})
    latest_job: Job | None = None
    if analysis.jobs:
        latest_job = max(analysis.jobs, key=lambda j: j.created_at)
        solver_info.setdefault("last_job_status", latest_job.status)
        if latest_job.completed_at:
            solver_info.setdefault("completed_at", str(latest_job.completed_at))

    if results_summary is None:
        results_summary = []
        if latest_job and latest_job.results:
            for res in latest_job.results:
                fields = res.fields if isinstance(res.fields, dict) else {}
                for fname, meta in fields.items():
                    if isinstance(meta, dict) and all(k in meta for k in ("min", "max", "mean")):
                        results_summary.append(
                            {
                                "field": fname,
                                "min": meta.get("min"),
                                "max": meta.get("max"),
                                "mean": meta.get("mean"),
                            }
                        )

    materials = cfg.get("materials", []) or []
    mat_rows: list[dict[str, str]] = []
    for m in materials:
        if isinstance(m, dict):
            mat_rows.append({"name": str(m.get("name", "material")), "props": repr(m.get("properties", {}))})

    import json

    config_json = json.dumps(cfg, indent=2, default=str)

    contour_images: list[dict[str, str]] = []
    if contour_image_paths:
        for caption, pth in contour_image_paths:
            try:
                contour_images.append({"caption": caption, "src": _encode_image_b64(pth)})
            except OSError as exc:
                logger.warning("Could not embed image %s: %s", pth, exc)

    logo_data_uri = _encode_image_b64(logo_path) if logo_path else None

    now = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    executive = (
        f"Analysis '{analysis.name}' ({analysis.type}) is in status '{analysis.status}'. "
        "Review boundary conditions, loads, and solver settings in the standard report."
    )

    if template == "summary":
        ctx = {
            "title": f"Summary - {analysis.name}",
            "project_name": project_name,
            "analysis": analysis,
            "date": now,
            "analyst": analyst,
            "executive_text": executive,
        }
        return render_template_string("summary", ctx)

    if template == "detailed":
        ext_res = ""
        if latest_job and latest_job.results:
            ext_res = "\n".join(
                f"Result {r.name}: {r.file_path or 'no file'} meta={r.result_metadata}"
                for r in latest_job.results
            )
        ctx = {
            "title": f"Detailed - {analysis.name}",
            "project_name": project_name,
            "analysis": analysis,
            "date": now,
            "materials": mat_rows,
            "config_json": config_json,
            "extended_results": ext_res or "No results attached.",
        }
        return render_template_string("detailed", ctx)

    ctx = {
        "title": f"Report - {analysis.name}",
        "project_name": project_name,
        "analysis": analysis,
        "date": now,
        "analyst": analyst,
        "mesh_stats": mesh_stats,
        "bcs": bcs_rows,
        "loads": load_rows,
        "solver_info": solver_info,
        "results_summary": results_summary or [],
        "contour_images": contour_images,
        "conclusions": conclusions or "Pending engineering review.",
        "comm_excerpt": comm_excerpt or "# (attach .comm export here)",
        "logo_data_uri": logo_data_uri,
    }
    return render_template_string("standard", ctx)


def html_to_pdf(html: str, pdf_path: str | Path) -> None:
    """Write *pdf_path* using WeasyPrint if installed, else wkhtmltopdf via subprocess.

    Raises RuntimeError if no backend is available.
    """
    pdf_path = Path(pdf_path)
    try:
        from weasyprint import HTML  # type: ignore[import-untyped]

        HTML(string=html).write_pdf(str(pdf_path))
        return
    except ImportError:
        logger.debug("weasyprint not installed")
    import shutil
    import subprocess

    wk = shutil.which("wkhtmltopdf")
    if not wk:
        raise RuntimeError("No PDF backend: install weasyprint or wkhtmltopdf")
    proc = subprocess.run(
        [wk, "-", str(pdf_path)],
        input=html.encode("utf-8"),
        capture_output=True,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(proc.stderr.decode("utf-8", errors="replace") or "wkhtmltopdf failed")


def generate_validation_report(test_results: list[dict[str, Any]]) -> str:
    """HTML table summarizing validation test outcomes."""
    rows = "".join(
        "<tr>"
        f"<td>{t.get('name','')}</td>"
        f"<td>{t.get('status','')}</td>"
        f"<td>{t.get('message','')}</td>"
        f"<td>{t.get('duration_sec','')}</td>"
        "</tr>"
        for t in test_results
    )
    return f"""<!DOCTYPE html>
<html><head><meta charset="utf-8"/><title>Validation</title>
<style>table{{border-collapse:collapse;width:100%;}}td,th{{border:1px solid #ccc;padding:6px;}}</style>
</head><body><h1>Validation report</h1>
<table><tr><th>Test</th><th>Status</th><th>Message</th><th>s</th></tr>{rows}</table>
</body></html>"""


def register_custom_template(name: str, source: str) -> None:
    """Add or replace a template in ``report_templates``."""
    report_templates[name] = source


def merge_report_context(base: dict[str, Any], extra: dict[str, Any]) -> dict[str, Any]:
    """Shallow merge for template context building."""
    out = dict(base)
    out.update(extra)
    return out


__all__ = [
    "generate_analysis_report",
    "generate_validation_report",
    "html_to_pdf",
    "merge_report_context",
    "register_custom_template",
    "render_template_string",
    "report_templates",
]
