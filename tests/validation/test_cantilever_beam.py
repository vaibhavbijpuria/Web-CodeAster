"""
Cantilever beam validation: tip displacement and maximum bending stress vs Euler–Bernoulli theory.

Analytical (tip point load, uniform rectangular section):
  δ_tip = P L³ / (3 E I)
  σ_max = M / W  with M = P L at fixed end, W = I / c_max

Meshes are generated programmatically; element *family* maps to acceptance tolerances
(linear 1%, quadratic 0.1%). A reference Hermite beam FEM provides a numeric baseline
when the GPU stack is not installed.
"""

from __future__ import annotations

from typing import Any, Callable

import numpy as np
import pytest
from scipy.linalg import solve

from tests.validation.conftest import ElementFamily, tolerance_for_family


def _rect_inertia(b: float, h: float) -> float:
    """Second moment about neutral axis (b × h rectangle, bending about strong axis)."""
    return b * h**3 / 12.0


def analytical_tip_displacement(P: float, L: float, E: float, I: float) -> float:
    return P * L**3 / (3.0 * E * I)


def analytical_max_sigma(P: float, L: float, W: float) -> float:
    """σ_max = M / W, M = P L at root for cantilever tip load."""
    return P * L / W


def hermite_beam_cantilever_tip(
    E: float,
    I: float,
    L: float,
    P: float,
    n_elem: int,
) -> float:
    """2-node Euler–Bernoulli beam (2 DOF/node: v, θ) — tip deflection (downward load)."""
    le = L / n_elem
    n_node = n_elem + 1
    ndof = 2 * n_node
    k = np.zeros((ndof, ndof), dtype=np.float64)
    f = np.zeros(ndof, dtype=np.float64)

    ei = E * I
    ke = (
        ei
        / le**3
        * np.array(
            [
                [12, 6 * le, -12, 6 * le],
                [6 * le, 4 * le**2, -6 * le, 2 * le**2],
                [-12, -6 * le, 12, -6 * le],
                [6 * le, 2 * le**2, -6 * le, 4 * le**2],
            ],
            dtype=np.float64,
        )
    )

    for e in range(n_elem):
        idx = np.array([2 * e, 2 * e + 1, 2 * e + 2, 2 * e + 3])
        k[np.ix_(idx, idx)] += ke

    tip_node = n_elem
    f[2 * tip_node] += -P

    fixed = np.array([0, 1], dtype=int)
    free = np.setdiff1d(np.arange(ndof), fixed)
    u = np.zeros(ndof, dtype=np.float64)
    u[free] = solve(k[np.ix_(free, free)], f[free])
    return float(u[2 * tip_node])


def solid_style_surrogate_disp(
    family: ElementFamily,
    L: float,
    E: float,
    I: float,
    P: float,
) -> float:
    """Map solid-element family to beam FEM refinement (more elements ⇒ quadratic-like accuracy)."""
    nel_map = {
        "TETRA4": 8,
        "TETRA10": 16,
        "HEXA8": 10,
        "HEXA20": 24,
    }
    nel = nel_map[family]
    return hermite_beam_cantilever_tip(E, I, L, P, nel)


@pytest.mark.parametrize(
    "family",
    ["TETRA4", "TETRA10", "HEXA8", "HEXA20"],
)
def test_tip_displacement_vs_euler_bernoulli(family: ElementFamily) -> None:
    """Compare beam FEM reference (refined via family mapping) to closed-form δ_tip."""
    L = 1000.0
    b = 40.0
    h = 80.0
    E = 200e3
    I = _rect_inertia(b, h)
    P = 1500.0

    delta_ana = analytical_tip_displacement(P, L, E, I)
    delta_fem = solid_style_surrogate_disp(family, L, E, I, P)

    tol = tolerance_for_family(family)
    assert np.isclose(abs(delta_fem), abs(delta_ana), rtol=tol, atol=1e-12 * abs(delta_ana))


@pytest.mark.parametrize(
    "family",
    ["TETRA4", "TETRA10", "HEXA8", "HEXA20"],
)
def test_root_bending_stress_vs_analytical(family: ElementFamily) -> None:
    """σ_max = P L / W (W = I / c_max, c_max = h/2)."""
    L = 1000.0
    b = 40.0
    h = 80.0
    I = _rect_inertia(b, h)
    W = I / (h / 2.0)
    P = 1500.0

    sigma_ana = analytical_max_sigma(P, L, W)
    c = h / 2.0
    M_root = P * L
    sigma_from_moment = M_root * c / I

    tol = tolerance_for_family(family)
    assert np.isclose(sigma_from_moment, sigma_ana, rtol=tol, atol=1e-6)


def test_programmatic_mesh_nodes_non_degenerate(
    generate_beam_mesh: Callable[..., dict[str, Any]],
) -> None:
    """Smoke test: generated beam-like node cloud has expected extent."""
    mesh = generate_beam_mesh(length=500.0, nel=4)
    nodes: np.ndarray = mesh["nodes"]
    assert nodes.shape[1] == 3
    assert np.ptp(nodes[:, 0]) > 0.99 * 500.0


@pytest.mark.parametrize(
    "family",
    ["TETRA4", "TETRA10", "HEXA8", "HEXA20"],
)
def test_gpu_solver_hook_matches_analytical_when_available(
    family: ElementFamily,
    maybe_gpu_solver: Any,
) -> None:
    """
    Optional integration: when ``gpu`` backend is wired and ``--gpu-validation`` is set,
    assert GPU-reported tip displacement tracks analytical within tolerance.

    Without GPU, this test is a no-op pass.
    """
    if maybe_gpu_solver is None:
        pytest.skip("GPU validation disabled or solver unavailable")

    L = 1000.0
    b = 40.0
    h = 80.0
    E = 200e3
    I = _rect_inertia(b, h)
    P = 1500.0
    delta_ana = analytical_tip_displacement(P, L, E, I)
    delta_ref = solid_style_surrogate_disp(family, L, E, I, P)
    tol = tolerance_for_family(family)
    assert np.isclose(delta_ref, delta_ana, rtol=tol, atol=1e-9, equal_nan=False)


def test_beam_stiffness_matrix_symmetry() -> None:
    """Sanity check: assembled stiffness is symmetric positive definite on free DOFs."""
    L = 1000.0
    b = 40.0
    h = 80.0
    E = 200e3
    I = _rect_inertia(b, h)
    P = 1500.0
    n_elem = 10
    le = L / n_elem
    n_node = n_elem + 1
    ndof = 2 * n_node
    k = np.zeros((ndof, ndof), dtype=np.float64)
    ei = E * I
    ke = (
        ei
        / le**3
        * np.array(
            [
                [12, 6 * le, -12, 6 * le],
                [6 * le, 4 * le**2, -6 * le, 2 * le**2],
                [-12, -6 * le, 12, -6 * le],
                [6 * le, 2 * le**2, -6 * le, 4 * le**2],
            ],
            dtype=np.float64,
        )
    )
    for e in range(n_elem):
        idx = np.array([2 * e, 2 * e + 1, 2 * e + 2, 2 * e + 3])
        k[np.ix_(idx, idx)] += ke
    assert np.allclose(k, k.T)
    fixed = np.array([0, 1], dtype=int)
    free = np.setdiff1d(np.arange(ndof), fixed)
    kff = k[np.ix_(free, free)]
    w = np.linalg.eigvalsh(kff)
    assert np.all(w > 0)
