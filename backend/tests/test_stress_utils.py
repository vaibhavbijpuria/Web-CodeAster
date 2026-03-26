"""Unit tests for stress/strain tensor utilities."""

from __future__ import annotations

import numpy as np
import pytest

from utils import stress_utils as su


def test_voigt_tensor_conversion_roundtrip() -> None:
    v = np.array([1.0, 2.0, 3.0, 0.5, -0.25, 0.75], dtype=np.float64)
    t = su.voigt_to_tensor(v)
    assert t.shape == (3, 3)
    v2 = su.tensor_to_voigt(t)
    np.testing.assert_allclose(v, v2, rtol=1e-12)


def test_von_mises_uniaxial_equals_abs_sigma() -> None:
    s = 150e6
    v = np.array([s, 0.0, 0.0, 0.0, 0.0, 0.0])
    q = su.von_mises_from_voigt(v)
    np.testing.assert_allclose(q, abs(s), rtol=1e-9)


def test_von_mises_hydrostatic_is_zero() -> None:
    p = 200e6
    v = np.array([p, p, p, 0.0, 0.0, 0.0])
    q = su.von_mises_from_voigt(v)
    np.testing.assert_allclose(q, 0.0, atol=1e-6)


def test_principal_stresses_diagonal() -> None:
    v = np.array([3.0, 1.0, 2.0, 0.0, 0.0, 0.0])
    sigma, _ = su.principal_stresses(v)
    np.testing.assert_allclose(sigma, np.array([3.0, 2.0, 1.0]), rtol=1e-9)


def test_tresca_and_von_mises_finite() -> None:
    rng = np.random.default_rng(42)
    for _ in range(20):
        v = rng.standard_normal(6) * 1e6
        tv = float(su.tresca_stress(v))
        vm = float(su.von_mises_from_voigt(v))
        assert tv >= 0 and vm >= 0
        assert np.isfinite(tv) and np.isfinite(vm)


def test_stress_invariants() -> None:
    v = np.array([100.0, 50.0, 25.0, 10.0, 5.0, -3.0])
    inv = su.stress_invariants(v)
    assert "I1" in inv and "J2" in inv
    assert float(inv["I1"]) > 0


def test_strain_computation_constant() -> None:
    n = 4
    u = np.zeros((n, 3))
    dNdx = np.zeros((1, n, 3))
    el = np.array([[0, 1, 2, 3]], dtype=np.int64)
    eps = su.strain_from_displacement(u, dNdx, el)
    assert eps.shape == (1, 1, 3, 3)
    np.testing.assert_allclose(eps, 0.0, atol=1e-15)


def test_stress_from_strain_linear_elastic() -> None:
    E, nu = 210e9, 0.3
    ex = 1e-4
    strain = np.array([ex, -nu * ex, -nu * ex, 0.0, 0.0, 0.0])
    stress = su.stress_from_strain(strain, E, nu)
    np.testing.assert_allclose(stress[0], E * ex, rtol=1e-6)


def test_hydrostatic_and_deviatoric() -> None:
    v = np.array([30.0, 30.0, 30.0, 0.0, 0.0, 0.0])
    p = su.hydrostatic_pressure(v)
    assert abs(p - 30.0) < 1e-9
    dev = su.deviatoric_stress(v)
    np.testing.assert_allclose(dev, np.zeros(6), atol=1e-9)


def test_equivalent_plastic_strain_accumulation() -> None:
    hist = np.zeros((4, 6))
    hist[1] = np.array([0.01, 0, 0, 0, 0, 0])
    hist[2] = hist[1] + np.array([0.01, 0, 0, 0, 0, 0])
    hist[3] = hist[2]
    eq = su.equivalent_plastic_strain(hist)
    assert eq >= 0


def test_stress_triaxiality() -> None:
    v = np.array([100.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    eta = float(su.stress_triaxiality(v))
    assert np.isfinite(eta)


def test_lode_angle_finite() -> None:
    v = np.array([50.0, -20.0, 10.0, 5.0, 2.0, -1.0])
    ang = float(su.lode_angle(v))
    assert np.isfinite(ang)


def test_max_shear_vs_tresca() -> None:
    v = np.array([10.0, 0.0, -5.0, 0.0, 0.0, 0.0])
    t = float(su.tresca_stress(v))
    m = float(su.max_shear_stress(v))
    np.testing.assert_allclose(m, t / 2.0, rtol=1e-9)


def test_principal_ordering_descending() -> None:
    v = np.array([-1.0, 5.0, 2.0, 0.0, 0.0, 0.0])
    sigma, _ = su.principal_stresses(v)
    assert sigma[0] >= sigma[1] >= sigma[2]


@pytest.mark.parametrize(
    "voigt",
    [
        np.array([1.0, 2.0, 3.0, 0.5, 0.25, -0.1]),
        np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0]),
    ],
)
def test_von_mises_non_negative(voigt: np.ndarray) -> None:
    q = float(su.von_mises_from_voigt(voigt))
    assert q >= -1e-12


def test_tensor_symmetry_preserved() -> None:
    v = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
    t = su.voigt_to_tensor(v)
    np.testing.assert_allclose(t, t.T, rtol=1e-12)


def test_batch_voigt_shapes() -> None:
    v = np.random.default_rng(0).standard_normal((5, 6))
    q = su.von_mises_from_voigt(v)
    assert q.shape == (5,)


def test_strain_from_displacement_gradient() -> None:
    u = np.array(
        [
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0],
        ]
    )
    dNdx = np.zeros((1, 4, 3))
    dNdx[0, 0, 0] = 1.0
    dNdx[0, 1, 0] = -1.0
    el = np.array([[0, 1, 2, 3]], dtype=np.int64)
    eps = su.strain_from_displacement(u, dNdx, el)
    assert eps.shape == (1, 1, 3, 3)
    np.testing.assert_allclose(eps, 0.0, atol=1e-15)
