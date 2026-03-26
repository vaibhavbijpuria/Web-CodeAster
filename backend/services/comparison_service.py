"""Result comparison: field deltas, analytical benchmarks, convergence, HTML reports.

Core routines work on in-memory ``numpy`` arrays. ``compare_results`` loads MED-backed
fields through ``services.result_service`` when a database session is available.

Typical workflow:

1. Extract nodal or element fields as ``numpy`` arrays (same shape).
2. Call ``compare_fields`` for RMS / max / correlation metrics.
3. Optionally build an HTML snippet with ``generate_comparison_report``.
"""

from __future__ import annotations

import base64
import io
import logging
import uuid
from dataclasses import dataclass, field
from typing import Any, Callable, Sequence

import numpy as np
from numpy.typing import NDArray
from sqlalchemy.ext.asyncio import AsyncSession

logger = logging.getLogger(__name__)

FloatArray = NDArray[np.floating[Any]]


@dataclass
class FieldComparisonResult:
    """Structured output from ``compare_fields``."""

    field_name: str
    difference: NDArray[np.float64]
    abs_difference: NDArray[np.float64]
    pct_difference: NDArray[np.float64]
    rms_difference: float
    max_difference: float
    max_location_index: int
    correlation: float
    shape: tuple[int, ...] = field(default_factory=tuple)

    def to_dict(self) -> dict[str, Any]:
        return {
            "field_name": self.field_name,
            "rms_difference": self.rms_difference,
            "max_difference": self.max_difference,
            "max_location_index": int(self.max_location_index),
            "correlation": self.correlation,
            "shape": list(self.shape),
        }


def compare_fields(
    field_a: FloatArray,
    field_b: FloatArray,
    field_name: str = "field",
    *,
    epsilon: float = 1e-30,
) -> FieldComparisonResult:
    """Absolute difference, percent diff, RMS, max, Pearson correlation."""
    a = np.asarray(field_a, dtype=np.float64)
    b = np.asarray(field_b, dtype=np.float64)
    if a.shape != b.shape:
        raise ValueError(f"Shape mismatch for {field_name}: {a.shape} vs {b.shape}")
    diff = a - b
    ad = np.abs(diff)
    denom = np.maximum(np.abs(a), epsilon)
    pct = ad / denom * 100.0
    flat_a, flat_b, flat_d = a.ravel(), b.ravel(), diff.ravel()
    rms = float(np.sqrt(np.mean(flat_d**2)))
    idx = int(np.argmax(ad))
    max_diff = float(flat_d.ravel()[idx])
    if flat_a.size == 0:
        corr = float("nan")
    else:
        if np.std(flat_a) < 1e-15 or np.std(flat_b) < 1e-15:
            corr = 1.0 if np.allclose(flat_a, flat_b) else 0.0
        else:
            corr = float(np.corrcoef(flat_a, flat_b)[0, 1])
    return FieldComparisonResult(
        field_name=field_name,
        difference=diff,
        abs_difference=ad,
        pct_difference=pct,
        rms_difference=rms,
        max_difference=max_diff,
        max_location_index=idx,
        correlation=corr,
        shape=tuple(int(x) for x in a.shape),
    )


async def compare_results(
    session: AsyncSession,
    result_id_1: uuid.UUID,
    result_id_2: uuid.UUID,
    field_name: str,
    *,
    timestep: int | None = None,
    component: str | None = None,
) -> FieldComparisonResult:
    """Load two result fields from storage and compare (delegates to ``result_service``)."""
    from services import result_service as rs

    a = await rs.get_field_data(session, result_id_1, field_name, timestep=timestep, component=component)
    b = await rs.get_field_data(session, result_id_2, field_name, timestep=timestep, component=component)
    return compare_fields(a, b, field_name=field_name)


def compare_with_analytical(
    field_numeric: FloatArray,
    nodes: FloatArray,
    analytical_fn: Callable[[NDArray[np.float64]], NDArray[np.float64]],
    *,
    field_name: str = "field",
) -> dict[str, Any]:
    """Evaluate analytical function at node coordinates and compute error norms."""
    vals = np.asarray(field_numeric, dtype=np.float64)
    xyz = np.asarray(nodes, dtype=np.float64)
    if xyz.ndim != 2 or xyz.shape[1] not in (1, 2, 3):
        raise ValueError("nodes must be (n, 1..3)")
    n = xyz.shape[0]
    if vals.shape[0] != n:
        raise ValueError("field_numeric leading dimension must match nodes")
    ref = np.asarray(analytical_fn(xyz), dtype=np.float64)
    if ref.shape != vals.shape:
        raise ValueError("analytical_fn output shape must match field_numeric")
    diff = vals - ref
    l2 = float(np.linalg.norm(diff.ravel()))
    linf = float(np.max(np.abs(diff)))
    ref_norm = float(np.linalg.norm(ref.ravel()))
    rel = l2 / (ref_norm + 1e-30)
    return {
        "field_name": field_name,
        "l2_error": l2,
        "linf_error": linf,
        "relative_l2": rel,
        "analytical_sample": ref.ravel()[: min(8, ref.size)].tolist(),
        "numeric_sample": vals.ravel()[: min(8, vals.size)].tolist(),
    }


def compare_convergence(
    result_metrics: Sequence[tuple[int, float]],
    *,
    assume_power_law: bool = True,
) -> dict[str, Any]:
    """Given (dof_or_h_inv, metric) pairs, estimate convergence rate and Richardson extrapolation.

    Fits ``log(error) = log(C) + p log(h)`` with h ∝ 1/dof for last three points.
    """
    if len(result_metrics) < 2:
        raise ValueError("Need at least two refinement levels")
    xs = np.array([float(x[0]) for x in result_metrics], dtype=np.float64)
    ys = np.array([float(x[1]) for x in result_metrics], dtype=np.float64)
    if np.any(xs <= 0) or np.any(~np.isfinite(ys)):
        raise ValueError("Degrees of freedom must be positive; metrics must be finite")
    h = 1.0 / xs
    order = np.argsort(h)
    h, ys = h[order], ys[order]
    log_h = np.log(h + 1e-30)
    log_e = np.log(np.maximum(np.abs(ys), 1e-30))
    rate = float("nan")
    if assume_power_law and log_h.size >= 2:
        coef = np.polyfit(log_h, log_e, 1)
        rate = float(coef[0])
    rich = None
    if h.size >= 2:
        e0, e1 = ys[-2], ys[-1]
        h0, h1 = h[-2], h[-1]
        if abs(h0 - h1) > 1e-30 and not np.isnan(rate):
            try:
                p_est = max(rate, 1e-6)
                rich_val = float(e1 - (e1 - e0) / (1.0 - (h1 / h0) ** p_est))
                rich = rich_val
            except Exception as exc:  # noqa: BLE001
                logger.debug("Richardson extrapolation skipped: %s", exc)
    return {
        "h_sequence": h.tolist(),
        "metric_sequence": ys.tolist(),
        "estimated_order": rate,
        "richardson_extrapolation": rich,
    }


def _svg_line_plot(x: Sequence[float], y: Sequence[float], title: str) -> str:
    w, hgt = 640, 240
    xs = np.asarray(x, dtype=np.float64)
    ys = np.asarray(y, dtype=np.float64)
    if xs.size < 2:
        xs = np.array([0.0, 1.0])
        ys = np.array([0.0, 0.0])
    xn = (xs - np.min(xs)) / (np.ptp(xs) + 1e-30)
    yn = (ys - np.min(ys)) / (np.ptp(ys) + 1e-30)
    pts = []
    for i in range(xn.size):
        px = 40 + xn[i] * (w - 80)
        py = hgt - 40 - yn[i] * (hgt - 80)
        pts.append(f"{px:.1f},{py:.1f}")
    poly = " ".join(pts)
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{hgt}">'
        f'<rect width="100%" height="100%" fill="#fafafa"/>'
        f'<text x="20" y="24" font-size="14" fill="#333">{title}</text>'
        f'<polyline fill="none" stroke="#1a73e8" stroke-width="2" points="{poly}"/>'
        "</svg>"
    )


def generate_comparison_report(comparison_result: FieldComparisonResult | dict[str, Any]) -> str:
    """Minimal HTML report with embedded SVG trend when dict carries sequences."""
    if isinstance(comparison_result, FieldComparisonResult):
        cr = comparison_result
        body = (
            f"<h2>Field: {cr.field_name}</h2>"
            f"<table border='1' cellpadding='6'><tr><th>RMS</th><th>Max</th><th>Corr</th></tr>"
            f"<tr><td>{cr.rms_difference:.6g}</td><td>{cr.max_difference:.6g}</td>"
            f"<td>{cr.correlation:.6g}</td></tr></table>"
        )
        return f"<!DOCTYPE html><html><head><meta charset='utf-8'/><title>Comparison</title></head><body>{body}</body></html>"
    data = dict(comparison_result)
    title = str(data.get("title", "Comparison report"))
    rows = data.get("table_rows") or []
    svg = ""
    if "plot_x" in data and "plot_y" in data:
        raw = _svg_line_plot(data["plot_x"], data["plot_y"], str(data.get("plot_title", "Metric")))
        svg = f"<p><img src='data:image/svg+xml;base64,{base64.b64encode(raw.encode()).decode()}'/></p>"
    trs = "".join(f"<tr><td>{r[0]}</td><td>{r[1]}</td></tr>" for r in rows)
    table = f"<table border='1' cellpadding='6'><tr><th>Key</th><th>Value</th></tr>{trs}</table>"
    return (
        "<!DOCTYPE html><html><head><meta charset='utf-8'/>"
        f"<title>{title}</title></head><body><h1>{title}</h1>{table}{svg}</body></html>"
    )


def save_report_html(html: str, path: str) -> None:
    """Write HTML report to *path* (UTF-8)."""
    with io.open(path, "w", encoding="utf-8") as fh:
        fh.write(html)


def batch_compare(
    pairs: Sequence[tuple[str, FloatArray, FloatArray]],
) -> list[FieldComparisonResult]:
    """Compare multiple named field pairs."""
    out: list[FieldComparisonResult] = []
    for name, a, b in pairs:
        out.append(compare_fields(a, b, field_name=name))
    return out


def fields_compatible(a: FloatArray, b: FloatArray) -> bool:
    """Return True if arrays have identical shape and finite dtypes."""
    aa = np.asarray(a)
    bb = np.asarray(b)
    return aa.shape == bb.shape and np.issubdtype(aa.dtype, np.floating) and np.issubdtype(bb.dtype, np.floating)


def tolerance_compare(
    field_a: FloatArray,
    field_b: FloatArray,
    *,
    rtol: float = 1e-5,
    atol: float = 1e-8,
) -> dict[str, Any]:
    """Element-wise ``numpy.allclose`` with reporting."""
    a = np.asarray(field_a, dtype=np.float64)
    b = np.asarray(field_b, dtype=np.float64)
    if a.shape != b.shape:
        raise ValueError("shape mismatch")
    ok = bool(np.allclose(a, b, rtol=rtol, atol=atol))
    diff = np.abs(a - b)
    return {
        "allclose": ok,
        "max_abs_diff": float(np.max(diff)) if diff.size else 0.0,
        "rtol": rtol,
        "atol": atol,
    }


def field_summary_stats(arr: FloatArray) -> dict[str, float]:
    """Min, max, mean, std for any numeric array."""
    a = np.asarray(arr, dtype=np.float64).ravel()
    if a.size == 0:
        return {"min": 0.0, "max": 0.0, "mean": 0.0, "std": 0.0}
    return {
        "min": float(np.min(a)),
        "max": float(np.max(a)),
        "mean": float(np.mean(a)),
        "std": float(np.std(a)),
    }


def relative_l2(a: FloatArray, b: FloatArray) -> float:
    """``||a-b||_2 / ||b||_2``."""
    aa = np.asarray(a, dtype=np.float64).ravel()
    bb = np.asarray(b, dtype=np.float64).ravel()
    if aa.size != bb.size:
        raise ValueError("length mismatch")
    num = float(np.linalg.norm(aa - bb))
    den = float(np.linalg.norm(bb))
    return num / (den + 1e-30)


def correlation_matrix(fields: Sequence[FloatArray]) -> NDArray[np.float64]:
    """Pearson correlation between flattened fields (same length)."""
    mats = [np.asarray(f, dtype=np.float64).ravel() for f in fields]
    n = len(mats)
    if n == 0:
        return np.zeros((0, 0))
    m = mats[0].size
    for f in mats:
        if f.size != m:
            raise ValueError("All fields must have same flattened size")
    stacked = np.vstack(mats)
    return np.corrcoef(stacked)


__all__ = [
    "FieldComparisonResult",
    "batch_compare",
    "compare_convergence",
    "compare_fields",
    "compare_results",
    "compare_with_analytical",
    "correlation_matrix",
    "field_summary_stats",
    "fields_compatible",
    "generate_comparison_report",
    "relative_l2",
    "save_report_html",
    "tolerance_compare",
]
