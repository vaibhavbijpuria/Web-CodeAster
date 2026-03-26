"""Tests for stress/strain post-processing in :mod:`aster.result_extractor`."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from aster.result_extractor import (
    ResultExtractor,
    build_frequency_snapshot,
    deviatoric_stress,
    displacement_magnitude,
    equivalent_plastic_strain,
    export_numpy_bundle,
    hydrostatic_pressure,
    load_stress_strain_for_cycle,
    principal_stresses_from_voigt,
    strain_energy_density,
    summarize_field,
    von_mises_from_voigt,
)


def test_von_mises_computation() -> None:
    s6 = np.array(
        [
            [100e6, 0, 0, 0, 0, 0],
            [50e6, 50e6, 0, 50e6, 0, 0],
        ],
        dtype=np.float64,
    )
    vm = von_mises_from_voigt(s6)
    assert vm.shape[0] == 2
    assert vm[0] > 0


def test_principal_stresses() -> None:
    s6 = np.array([[100e6, 0, 0, 0, 0, 0]], dtype=np.float64)
    p = principal_stresses_from_voigt(s6)
    assert p.shape == (1, 3)


def test_displacement_magnitude() -> None:
    u = np.array([[1.0, 0.0, 0.0], [3.0, 4.0, 0.0]], dtype=np.float64)
    m = displacement_magnitude(u)
    assert np.isclose(m[0], 1.0)
    assert np.isclose(m[1], 5.0)


def test_field_interpolation_grid() -> None:
    from scipy.interpolate import griddata

    nodes = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], dtype=np.float64)
    vals = np.array([0.0, 1.0, 2.0])
    q = np.array([[0.25, 0.25, 0.0]])
    out = griddata(nodes[:, :2], vals, q[:, :2], method="linear")
    assert np.isfinite(out[0])


def test_stress_tensor_operations() -> None:
    s6 = np.ones((5, 6), dtype=np.float64) * 1e5
    h = hydrostatic_pressure(s6)
    assert h.shape[0] == 5
    d = deviatoric_stress(s6)
    assert d.shape == s6.shape


def test_strain_energy() -> None:
    sig = np.ones((3, 6), dtype=np.float64)
    eps = np.ones((3, 6), dtype=np.float64) * 1e-4
    u = strain_energy_density(sig, eps)
    assert u.shape[0] == 3


def test_equivalent_plastic_strain() -> None:
    ep = np.array([[0.01, 0, 0, 0, 0, 0]], dtype=np.float64)
    eq = equivalent_plastic_strain(ep)
    assert eq.size == 1


def test_summarize_field() -> None:
    a = np.linspace(-1, 1, 20)
    s = summarize_field(a)
    assert s["min"] is not None and s["max"] is not None


def test_export_numpy_bundle_missing_file(tmp_path: Path) -> None:
    p = tmp_path / "missing.med"
    with pytest.raises(FileNotFoundError):
        export_numpy_bundle(p, tmp_path / "out.npz")


def test_load_stress_strain_cycle_empty(tmp_path: Path) -> None:
    p = tmp_path / "empty.med"
    p.write_bytes(b"")
    with pytest.raises(Exception):
        load_stress_strain_for_cycle(p, time_indices=[0])


def test_build_frequency_snapshot_missing(tmp_path: Path) -> None:
    p = tmp_path / "x.med"
    p.write_bytes(b"")
    with pytest.raises(Exception):
        build_frequency_snapshot(p)


def test_result_extractor_class_methods(tmp_path: Path) -> None:
    """Instantiate :class:`ResultExtractor` only when a readable MED exists."""
    p = tmp_path / "fake.med"
    p.write_bytes(b"not hdf5")
    with pytest.raises(Exception):
        ResultExtractor(p)


def test_compute_derived_principal() -> None:
    s = np.ones((2, 6), dtype=np.float64) * 10e6
    ex = ResultExtractor.__new__(ResultExtractor)
    out, meta = ex.compute_derived("principal", stress=s)
    assert meta.name == "PRINCIPAL"


def test_compute_derived_invalid() -> None:
    ex = ResultExtractor.__new__(ResultExtractor)
    with pytest.raises(ValueError):
        ex.compute_derived("unknown_kind", stress=np.ones((1, 6)))


def test_von_mises_single_row() -> None:
    s6 = np.array([100e6, 0, 0, 0, 0, 0], dtype=np.float64)
    vm = von_mises_from_voigt(s6)
    assert vm.shape == (1,)


def test_principal_rank() -> None:
    s6 = np.array([[200e6, 0, 0, 0, 0, 0]], dtype=np.float64)
    p = principal_stresses_from_voigt(s6)
    assert p[0, 0] >= p[0, 1] >= p[0, 2]


def test_displacement_magnitude_single() -> None:
    u = np.array([3.0, 4.0, 0.0])
    assert np.isclose(float(displacement_magnitude(u)), 5.0)


def test_strain_energy_zero_strain() -> None:
    sig = np.ones((1, 6))
    eps = np.zeros((1, 6))
    u = strain_energy_density(sig, eps)
    assert np.allclose(u, 0.0)


def test_hydrostatic_constant() -> None:
    s6 = np.ones((10, 6)) * 2e5
    h = hydrostatic_pressure(s6)
    assert np.allclose(h, 2e5)


def test_deviatoric_trace() -> None:
    s6 = np.random.randn(20, 6).astype(np.float64) * 1e4
    d = deviatoric_stress(s6)
    p = hydrostatic_pressure(d)
    assert np.abs(np.mean(p)) < 1e-6 * max(1.0, np.max(np.abs(s6)))


def test_summarize_empty() -> None:
    s = summarize_field(np.array([]))
    assert s["min"] is None


def test_equivalent_plastic_scalar() -> None:
    x = np.array([0.02])
    eq = equivalent_plastic_strain(x)
    assert eq.shape == (1,)


def test_frequency_snapshot_requires_med(tmp_path: Path) -> None:
    p = tmp_path / "bad.med"
    p.write_text("x", encoding="utf-8")
    with pytest.raises(Exception):
        build_frequency_snapshot(p)
