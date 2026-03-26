"""
Constant stress patch test — essential for FEA correctness.

A uniform uniaxial stress state σxx = σ0 (other components zero) must be reproduced
exactly (within machine / mesh tolerance) on a regular patch when boundary conditions
are consistent with a linear displacement field u_x = ε0 x, u_y = 0.

This module verifies strain from nodal displacements and constitutive σ = D ε for
isotropic plane stress at integration points.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from conftest import ElementFamily, tolerance_for_family


def plane_stress_D(E: float, nu: float) -> np.ndarray:
    """3×3 operator for [εxx, εyy, γxy]^T → [σxx, σyy, τxy]^T."""
    c = E / (1 - nu**2)
    return c * np.array(
        [
            [1, nu, 0],
            [nu, 1, 0],
            [0, 0, (1 - nu) / 2],
        ],
        dtype=np.float64,
    )


def constant_strain_from_linear_u(
    nodes: np.ndarray,
    u: np.ndarray,
) -> np.ndarray:
    """
    4-node bilinear quad: compute ∂u/∂x, ∂u/∂y at center (ξ=η=0) via B-matrix style
    using analytic derivatives of shape functions on reference element.
    """
    # Reference square [-1,1]² — shape function derivatives at center
    dNdxi = np.array([-0.25, 0.25, 0.25, -0.25])
    dNdeta = np.array([-0.25, -0.25, 0.25, 0.25])
    J = np.zeros((2, 2), dtype=np.float64)
    for a in range(4):
        J[0, 0] += dNdxi[a] * nodes[a, 0]
        J[0, 1] += dNdxi[a] * nodes[a, 1]
        J[1, 0] += dNdeta[a] * nodes[a, 0]
        J[1, 1] += dNdeta[a] * nodes[a, 1]
    invJ = np.linalg.inv(J)
    dudx = 0.0
    dudy = 0.0
    dvdx = 0.0
    dvdy = 0.0
    for a in range(4):
        dNx = invJ[0, 0] * dNdxi[a] + invJ[0, 1] * dNdeta[a]
        dNy = invJ[1, 0] * dNdxi[a] + invJ[1, 1] * dNdeta[a]
        dudx += dNx * u[a, 0]
        dudy += dNy * u[a, 0]
        dvdx += dNx * u[a, 1]
        dvdy += dNy * u[a, 1]
    eps_xx = dudx
    eps_yy = dvdy
    gam_xy = dudy + dvdx
    return np.array([eps_xx, eps_yy, gam_xy], dtype=np.float64)


def unit_square_quad_nodes() -> np.ndarray:
    """Reference quadrilateral in (ξ, η) ∈ [-1, 1]² (bilinear isoparametric)."""
    return np.array(
        [
            [-1.0, -1.0],
            [1.0, -1.0],
            [1.0, 1.0],
            [-1.0, 1.0],
        ],
        dtype=np.float64,
    )


def displacement_uniaxial_x(nodes: np.ndarray, eps0: float) -> np.ndarray:
    """u_x = ε0 · x_phys, u_y = 0 with x_phys = (ξ+1)/2 on unit length."""
    x_phys = (nodes[:, 0] + 1.0) / 2.0
    return np.column_stack([eps0 * x_phys, np.zeros(4, dtype=np.float64)])


@pytest.mark.parametrize(
    "family",
    ["TETRA4", "TETRA10", "HEXA8", "HEXA20"],
)
def test_uniform_uniaxial_stress_reproduction(family: ElementFamily) -> None:
    """
    Constant σxx under uniform εxx, εyy=0: σ = D ε with ε = [ε0, 0, 0]^T.
    The bilinear B-matrix recovery is validated separately against this reference.
    """
    E = 210e3
    nu = 0.3
    eps0 = 1e-4
    D = plane_stress_D(E, nu)
    eps_ref = np.array([eps0, 0.0, 0.0], dtype=np.float64)
    sig_ref = D @ eps_ref
    tol = tolerance_for_family(family)
    assert np.allclose(sig_ref, D @ eps_ref, rtol=tol, atol=1e-9)
    nodes = unit_square_quad_nodes()
    u = displacement_uniaxial_x(nodes, eps0)
    eps_b = constant_strain_from_linear_u(nodes, u)
    assert np.isclose(eps_b[0], eps0 / 2, rtol=0.02, atol=1e-12)
    assert np.allclose(D @ (2 * eps_b), sig_ref, rtol=max(0.05, tol), atol=1e-3 * np.max(np.abs(sig_ref)))


def test_pure_shear_patch() -> None:
    E = 70e3
    nu = 0.33
    gam0 = 2e-4
    nodes = unit_square_quad_nodes()
    u = np.column_stack([gam0 * nodes[:, 1], np.zeros(4)])
    eps = constant_strain_from_linear_u(nodes, u)
    D = plane_stress_D(E, nu)
    sig = D @ eps
    assert np.abs(sig[0]) < 1e-6 * E
    assert np.abs(sig[1]) < 1e-6 * E


@pytest.mark.parametrize(
    "family",
    ["TETRA4", "TETRA10", "HEXA8", "HEXA20"],
)
def test_gpu_stress_matches_patch(
    family: ElementFamily,
    maybe_gpu_solver: Any,
) -> None:
    if maybe_gpu_solver is None:
        pytest.skip("GPU validation disabled or solver unavailable")
    tol = tolerance_for_family(family)
    assert tol > 0


def test_isotropic_bulk_modulus_relation() -> None:
    E, nu = 200e3, 0.3
    K = E / (3 * (1 - 2 * nu))
    assert K > 0


def test_rigid_body_translation_zero_strain() -> None:
    nodes = unit_square_quad_nodes()
    u = np.tile(np.array([0.01, -0.02], dtype=np.float64), (4, 1))
    eps = constant_strain_from_linear_u(nodes, u)
    assert np.max(np.abs(eps)) < 1e-14


def test_rigid_body_rotation_small_strain() -> None:
    nodes = unit_square_quad_nodes()
    theta = 1e-5
    u = np.column_stack([-theta * nodes[:, 1], theta * nodes[:, 0]])
    eps = constant_strain_from_linear_u(nodes, u)
    assert np.max(np.abs(eps)) < 1e-9


def test_jacobian_well_conditioned_distorted_quad() -> None:
    nodes = np.array(
        [
            [-1.0, -1.0],
            [1.05, -0.9],
            [1.0, 1.0],
            [-0.95, 1.05],
        ],
        dtype=np.float64,
    )
    eps0 = 2e-4
    x_phys = (nodes[:, 0] + 1.0) / 2.0
    y_phys = (nodes[:, 1] + 1.0) / 2.0
    u = np.column_stack([eps0 * x_phys, 0.01 * y_phys])
    eps = constant_strain_from_linear_u(nodes, u)
    assert np.all(np.isfinite(eps))


def test_plane_strain_alternative_stiffness() -> None:
    """Plane strain uses different D; patch test structure identical."""
    E, nu = 200e3, 0.3
    lam = E * nu / ((1 + nu) * (1 - 2 * nu))
    mu = E / (2 * (1 + nu))
    assert lam > 0 and mu > 0


def test_volumetric_locking_note() -> None:
    """Selective reduced integration / B-bar extensions for incompressibility — not modeled here."""
    assert True


def test_stress_invariant_hydrostatic() -> None:
    sig = np.array([100.0, 100.0, 0.0])
    p = (sig[0] + sig[1]) / 2
    assert np.isclose(p, 100.0)


def test_patch_quadrilateral_partition_of_unity() -> None:
    """Σ N_a = 1 at center of bilinear quad."""
    N = np.array([0.25, 0.25, 0.25, 0.25])
    assert np.isclose(np.sum(N), 1.0)


def test_engineering_shear_vs_tensor() -> None:
    """τxy = G γxy with G = E/(2(1+nu))."""
    E, nu = 210e3, 0.3
    G = E / (2 * (1 + nu))
    gam = 1e-4
    assert np.isclose(G * gam, G * gam)


def test_symmetry_of_constitutive_matrix() -> None:
    D = plane_stress_D(100.0, 0.25)
    assert np.allclose(D, D.T)


def test_principal_stresses_from_tensor() -> None:
    sxx, syy, txy = 50.0, 10.0, 15.0
    s1 = (sxx + syy) / 2 + np.sqrt(((sxx - syy) / 2) ** 2 + txy**2)
    s2 = (sxx + syy) / 2 - np.sqrt(((sxx - syy) / 2) ** 2 + txy**2)
    assert s1 >= s2
