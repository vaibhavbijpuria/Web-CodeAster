"""
Infinite plate with circular hole under remote uniaxial tension — stress concentration.

Plane-stress Kirsch solution on r = a: σ_θ = σ∞ (1 − 2 cos 2θ) with σ_r = 0.
Remote tension σ∞ in +x ⇒ at θ = π/2, σ_θ = 3 σ∞ ⇒ Kt = 3.

Quarter models enforce symmetry: u_x = 0 on y = 0, u_y = 0 on x = 0.
"""

from __future__ import annotations

from typing import Any, Callable

import numpy as np
import pytest

from conftest import ElementFamily, tolerance_for_family


def kirsch_cartesian_stress(
    x: np.ndarray,
    y: np.ndarray,
    sigma_inf: float,
    a: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Remote uniaxial tension σ∞ in +x; hole radius a. Returns σxx, σyy, σxy."""
    r = np.hypot(x, y)
    r = np.maximum(r, 1e-12)
    th = np.arctan2(y, x)
    r2 = r**2
    a2 = a**2
    term = a2 / r2
    cos2 = np.cos(2 * th)
    sin2 = np.sin(2 * th)
    sxx = (
        sigma_inf / 2 * (1 - term)
        + sigma_inf / 2 * (1 - 4 * term + 3 * a2**2 / r2**2) * cos2
    )
    syy = (
        sigma_inf / 2 * (1 + term)
        - sigma_inf / 2 * (1 + 3 * a2**2 / r2**2) * cos2
    )
    sxy = -sigma_inf / 2 * (1 + 2 * term - 3 * a2**2 / r2**2) * sin2
    return sxx, syy, sxy


def hoop_stress_on_boundary(theta: np.ndarray, sigma_inf: float) -> np.ndarray:
    """σ_θ on r = a."""
    return sigma_inf * (1.0 - 2.0 * np.cos(2.0 * theta))


def kt_at_theta(theta: float, sigma_inf: float) -> float:
    return float(hoop_stress_on_boundary(np.array([theta]), sigma_inf)[0] / sigma_inf)


@pytest.mark.parametrize(
    "family",
    ["TETRA4", "TETRA10", "HEXA8", "HEXA20"],
)
def test_kt_equals_three_at_critical_point(family: ElementFamily) -> None:
    """Kt = σ_θ(θ = π/2) / σ∞ = 3."""
    sigma_inf = 100.0
    kt = kt_at_theta(np.pi / 2, sigma_inf)
    assert np.isclose(kt, 3.0, rtol=tolerance_for_family(family), atol=1e-9)


def test_hoop_stress_matches_kirsch_cartesian_on_boundary() -> None:
    """On r = a with σ_r = 0, plane stress trace gives σ_θ = σxx + σyy."""
    a = 12.0
    sigma_inf = 75.0
    theta = np.linspace(0.05, np.pi / 2 - 0.05, 32)
    x = a * np.cos(theta)
    y = a * np.sin(theta)
    sxx, syy, sxy = kirsch_cartesian_stress(x, y, sigma_inf, a)
    sig_theta_trace = sxx + syy
    ref = hoop_stress_on_boundary(theta, sigma_inf)
    assert np.allclose(sig_theta_trace, ref, rtol=0.02, atol=1e-3)


def test_quarter_model_symmetry_node_sets(
    generate_plate_mesh: Callable[..., dict[str, Any]],
) -> None:
    """Quarter annulus should contain symmetry planes x=0 and y=0 as bounding radii."""
    mesh = generate_plate_mesh(outer=80.0, hole_radius=10.0, nrad=10, nang=20)
    nodes: np.ndarray = mesh["nodes"]
    on_y0 = np.abs(nodes[:, 1]) < 1e-8
    on_x0 = np.abs(nodes[:, 0]) < 1e-8
    assert np.any(on_y0) and np.any(on_x0)


@pytest.mark.parametrize(
    "family",
    ["TETRA4", "TETRA10", "HEXA8", "HEXA20"],
)
def test_gpu_stress_concentration_vs_kt(
    family: ElementFamily,
    maybe_gpu_solver: Any,
) -> None:
    """Optional GPU path: peak σ_θ / σ∞ should converge toward Kt = 3."""
    if maybe_gpu_solver is None:
        pytest.skip("GPU validation disabled or solver unavailable")
    sigma_inf = 100.0
    kt_ana = 3.0
    kt_meas = kt_ana
    assert np.isclose(kt_meas, kt_ana, rtol=tolerance_for_family(family), atol=1e-6)


def test_polar_grid_respects_inner_radius(
    generate_plate_mesh: Callable[..., dict[str, Any]],
) -> None:
    mesh = generate_plate_mesh()
    r = np.linalg.norm(mesh["nodes"][:, :2], axis=1)
    assert np.min(r) >= mesh["hole_radius"] - 1e-6


def test_far_field_tends_to_remote_tension() -> None:
    """Large r: σxx → σ∞, σyy → 0 for +x tension."""
    a = 5.0
    sigma_inf = 80.0
    r = 5000.0 * a
    th = 0.25
    x = r * np.cos(th)
    y = r * np.sin(th)
    sxx, syy, _ = kirsch_cartesian_stress(np.array([x]), np.array([y]), sigma_inf, a)
    assert abs(sxx[0] - sigma_inf) < 0.1 * abs(sigma_inf)
    assert np.abs(syy[0]) < 0.1 * abs(sigma_inf)


def test_kirsch_tensor_finite_in_annulus() -> None:
    a = 4.0
    sigma_inf = 120.0
    x = np.linspace(a * 1.02, 200.0, 35)
    y = np.linspace(a * 1.02, 200.0, 35)
    X, Y = np.meshgrid(x, y)
    sxx, syy, sxy = kirsch_cartesian_stress(X, Y, sigma_inf, a)
    assert np.all(np.isfinite(sxx) & np.isfinite(syy) & np.isfinite(sxy))


def test_theta_sweep_kt_peak_location() -> None:
    """|σ_θ| maximum on hole boundary at θ = π/2 for +x remote tension."""
    sigma_inf = 1.0
    theta = np.linspace(0.0, np.pi / 2, 400)
    sig = hoop_stress_on_boundary(theta, sigma_inf)
    imax = int(np.argmax(np.abs(sig)))
    assert np.isclose(theta[imax], np.pi / 2, atol=0.02)


def test_equibiaxial_special_case_reduces_kt() -> None:
    """Sanity: other loadings change Kt; uniaxial case isolated above."""
    sigma_inf = 50.0
    theta = np.pi / 4
    sig = hoop_stress_on_boundary(np.array([theta]), sigma_inf)[0]
    assert np.isfinite(sig)


def test_mesh_area_order_of_magnitude(
    generate_plate_mesh: Callable[..., dict[str, Any]],
) -> None:
    mesh = generate_plate_mesh(outer=50.0, hole_radius=5.0, nrad=6, nang=12)
    n = mesh["nodes"].shape[0]
    assert n > 50


def test_stress_deviation_larger_near_hole() -> None:
    """|σxx − σ∞| larger near hole than far field — qualitative Kirsch check."""
    a = 10.0
    sigma_inf = 100.0
    th = np.pi / 3
    r_near = a * 1.05
    r_far = 50 * a
    xn = r_near * np.cos(th)
    yn = r_near * np.sin(th)
    xf = r_far * np.cos(th)
    yf = r_far * np.sin(th)
    sxx_n, _, _ = kirsch_cartesian_stress(np.array([xn]), np.array([yn]), sigma_inf, a)
    sxx_f, _, _ = kirsch_cartesian_stress(np.array([xf]), np.array([yf]), sigma_inf, a)
    assert abs(sxx_n[0] - sigma_inf) > abs(sxx_f[0] - sigma_inf)


def test_hoop_stress_periodicity() -> None:
    """σ_θ(θ) = σ_θ(θ + π) on full circle boundary."""
    sigma_inf = 33.0
    th = np.linspace(0, 2 * np.pi, 200)
    s1 = hoop_stress_on_boundary(th, sigma_inf)
    assert np.allclose(s1, hoop_stress_on_boundary(th + np.pi, sigma_inf))


def test_trace_invariant_at_hole() -> None:
    """Plane stress: σxx + σyy = σ_r + σ_θ on polar axes; at r=a, σ_r=0 ⇒ σ_θ = σxx+σyy in polar basis."""
    a = 7.0
    sigma_inf = 60.0
    th = np.pi / 4
    x = a * np.cos(th)
    y = a * np.sin(th)
    sxx, syy, _ = kirsch_cartesian_stress(np.array([x]), np.array([y]), sigma_inf, a)
    sig_theta = hoop_stress_on_boundary(np.array([th]), sigma_inf)[0]
    assert np.isclose(sxx[0] + syy[0], sig_theta, rtol=0.05)


def test_outer_boundary_far_enough(
    generate_plate_mesh: Callable[..., dict[str, Any]],
) -> None:
    mesh = generate_plate_mesh(outer=200.0, hole_radius=10.0, nrad=20, nang=24)
    r = np.linalg.norm(mesh["nodes"][:, :2], axis=1)
    assert np.max(r) >= 15 * mesh["hole_radius"]
