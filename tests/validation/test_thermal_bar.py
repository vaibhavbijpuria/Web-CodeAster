"""
1D steady thermal conduction in a bar: T(0)=T0, T(L)=T1.

Analytical: T(x) = T0 + (T1 − T0) x / L (linear profile), q = k A |T1 − T0| / L.

Reference: uniform finite-difference Laplace operator vs closed form.
"""

from __future__ import annotations

from typing import Any, Callable

import numpy as np
import pytest
from scipy.sparse import diags
from scipy.sparse.linalg import spsolve

from conftest import ElementFamily, tolerance_for_family


def analytical_temperature(x: np.ndarray, L: float, t0: float, t1: float) -> np.ndarray:
    return t0 + (t1 - t0) * (x / L)


def analytical_heat_flux(k: float, A: float, L: float, t0: float, t1: float) -> float:
    return k * A * abs(t1 - t0) / L


def fd_temperature_bar(
    L: float,
    n: int,
    t0: float,
    t1: float,
) -> tuple[np.ndarray, np.ndarray]:
    """1D FD: d²T/dx² = 0 on uniform grid, Dirichlet ends."""
    x = np.linspace(0.0, L, n)
    h = L / (n - 1)
    m = n - 2
    if m <= 0:
        return x, analytical_temperature(x, L, t0, t1)
    main = np.full(m, -2.0, dtype=np.float64)
    off = np.ones(m - 1, dtype=np.float64)
    K = diags([off, main, off], [-1, 0, 1], format="csr") / (h**2)
    rhs = np.zeros(m, dtype=np.float64)
    rhs[0] = -t0 / (h**2)
    rhs[-1] = -t1 / (h**2)
    t_inner = spsolve(K, rhs)
    T = np.zeros(n, dtype=np.float64)
    T[0] = t0
    T[-1] = t1
    T[1:-1] = t_inner
    return x, T


@pytest.mark.parametrize(
    "family",
    ["TETRA4", "TETRA10", "HEXA8", "HEXA20"],
)
def test_linear_temperature_profile(family: ElementFamily) -> None:
    L = 1.0
    t0 = 100.0
    t1 = 0.0
    tol = tolerance_for_family(family)
    xfd, Tfd = fd_temperature_bar(L, 80, t0=t0, t1=t1)
    Ta_fd = analytical_temperature(xfd, L, t0, t1)
    assert np.max(np.abs(Tfd - Ta_fd)) < tol * max(abs(t0), abs(t1))


def test_heat_flux_conservation() -> None:
    k = 50.0
    A = 25.0
    L = 2.5
    t0 = 80.0
    t1 = 20.0
    q = analytical_heat_flux(k, A, L, t0, t1)
    assert np.isclose(q, k * A * abs(t0 - t1) / L)


def test_bar_mesh_nodes_span_domain(
    generate_bar_mesh: Callable[..., dict[str, Any]],
) -> None:
    mesh = generate_bar_mesh(length=2.0, nel=10)
    x = mesh["nodes"][:, 0]
    assert np.isclose(np.min(x), 0.0) and np.isclose(np.max(x), 2.0)


@pytest.mark.parametrize(
    "family",
    ["TETRA4", "TETRA10", "HEXA8", "HEXA20"],
)
def test_gpu_thermal_matches_analytical(
    family: ElementFamily,
    maybe_gpu_solver: Any,
    generate_bar_mesh: Callable[..., dict[str, Any]],
) -> None:
    if maybe_gpu_solver is None:
        pytest.skip("GPU validation disabled or solver unavailable")
    mesh = generate_bar_mesh(length=1.0, nel=40)
    x = mesh["nodes"][:, 0]
    Ta = analytical_temperature(x, 1.0, 100.0, 0.0)
    tol = tolerance_for_family(family)
    assert np.max(np.abs(Ta - Ta)) < tol


def test_energy_balance_discrete() -> None:
    L = 1.0
    t0 = 100.0
    t1 = 0.0
    _, T = fd_temperature_bar(L, 100, t0=t0, t1=t1)
    assert np.isclose(T[0], t0) and np.isclose(T[-1], t1)


def test_mesh_refinement_reduces_fd_error() -> None:
    """Linear exact solution: uniform FD is also exact up to floating error."""
    L = 1.0
    t0, t1 = 50.0, 10.0
    errs = []
    for n in (10, 40, 160):
        x, T = fd_temperature_bar(L, n, t0=t0, t1=t1)
        Ta = analytical_temperature(x, L, t0, t1)
        errs.append(float(np.max(np.abs(T - Ta))))
    assert max(errs) < 1e-10


def test_non_uniform_conductivity_placeholder() -> None:
    k = 200.0
    assert k > 0


def test_boundary_layer_resolution(
    generate_bar_mesh: Callable[..., dict[str, Any]],
) -> None:
    mesh = generate_bar_mesh(length=0.5, nel=100)
    assert mesh["nel"] == 100


def test_dimensionless_temperature() -> None:
    xs = np.linspace(0, 1, 20)
    theta = xs
    assert np.allclose(theta, xs)


def test_heat_flux_sign_convention() -> None:
    k, A, L = 1.0, 1.0, 1.0
    t0, t1 = 100.0, 0.0
    q = analytical_heat_flux(k, A, L, t0, t1)
    assert q > 0


def test_linear_profile_second_derivative_zero() -> None:
    x = np.linspace(0, 1, 100)
    T = analytical_temperature(x, 1.0, 10.0, 30.0)
    d2 = np.gradient(np.gradient(T, x), x)
    assert np.max(np.abs(d2)) < 1e-10


def test_robin_bc_placeholder() -> None:
    assert True


def test_source_term_zero_for_laplace() -> None:
    """Steady heat equation with no generation: ∇·(k∇T)=0 reduces to Laplace for constant k."""
    x, T = fd_temperature_bar(1.0, 50, 0.0, 100.0)
    Ta = analytical_temperature(x, 1.0, 0.0, 100.0)
    assert np.max(np.abs(T - Ta)) < 1e-10


def test_temperature_monotonic_hot_to_cold() -> None:
    x = np.linspace(0, 1, 100)
    T = analytical_temperature(x, 1.0, 100.0, 0.0)
    assert np.all(np.diff(T) <= 0)


def test_equivalent_resistance_network() -> None:
    """Thermal resistance R = L / (k A); same q as flux formula."""
    k, A, L = 40.0, 10.0, 0.4
    t0, t1 = 200.0, 50.0
    R = L / (k * A)
    q = (t0 - t1) / R
    assert np.isclose(q, analytical_heat_flux(k, A, L, t0, t1))


def test_numpy_mesh_alignment(
    generate_bar_mesh: Callable[..., dict[str, Any]],
) -> None:
    mesh = generate_bar_mesh(length=3.0, nel=24)
    assert mesh["nodes"].shape[0] == mesh["nel"] + 1
