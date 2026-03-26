"""Unit tests for ``aster.post_processing`` and related ``utils.cad_utils`` helpers."""

from __future__ import annotations

import numpy as np
import pytest

from aster import post_processing as pp
from utils import cad_utils as cad


def test_rainflow_counting_basic() -> None:
    sig = [0.0, 2.0, -1.0, 3.0, 0.0]
    cyc = pp.rainflow_counting(sig)
    assert isinstance(cyc, list)
    assert all(len(t) == 2 for t in cyc)
    ranges = [abs(r) for r, _ in cyc]
    assert all(r >= 0 for r in ranges)


def test_sn_interpolation_loglog() -> None:
    sn = np.array([[100.0, 1e6], [200.0, 1e5], [400.0, 1e4]], dtype=np.float64)
    n150 = pp.sn_interpolate(150.0, sn)
    assert 1e4 < n150 < 1e6
    n100 = pp.sn_interpolate(100.0, sn)
    assert abs(n100 - 1e6) < 1e-3


def test_miner_damage_linear_sn() -> None:
    sn = np.array([[50.0, 100.0], [100.0, 50.0]], dtype=np.float64)
    cycles = [(100.0, 0.0)]
    d = pp.miner_damage(cycles, sn)
    nf = pp.sn_interpolate(50.0, sn)
    assert d == pytest.approx(1.0 / nf, rel=1e-6)


def test_stress_linearization_constant() -> None:
    s = np.ones((5, 6), dtype=np.float64) * 10.0
    out = pp.compute_stress_linearization(s, thickness=2.0)
    np.testing.assert_allclose(out["membrane"], 10.0, rtol=1e-5)
    np.testing.assert_allclose(out["bending"], 0.0, atol=1e-5)


def test_stress_linearization_linear_through_thickness() -> None:
    z = np.linspace(-1.0, 1.0, 11)
    s = np.zeros((11, 6), dtype=np.float64)
    s[:, 0] = z * 5.0
    out = pp.compute_stress_linearization(s, thickness=2.0, coords=z)
    assert abs(out["membrane"][0]) < 0.2
    assert abs(out["bending"][0]) > 0.5


def test_zz_error_estimator_constant_field() -> None:
    nodes = np.array(
        [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [1.0, 1.0, 0.0],
        ],
        dtype=np.float64,
    )
    conn = np.array([[0, 1, 2], [1, 3, 2]], dtype=np.int64)
    sigma = np.ones((2, 6), dtype=np.float64) * 7.0
    mesh = pp.MeshLike(nodes=nodes, connectivity=conn)
    res = pp.compute_error_indicator(sigma, mesh)
    assert res["eta_energy"] < 1.0


def test_mass_properties_single_tet() -> None:
    nodes = np.array(
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )
    elements = np.array([[0, 1, 2, 3]], dtype=np.int64)
    rho = np.array([1000.0])
    mp = cad.compute_mass_properties(nodes, elements, rho)
    assert mp["mass"] == pytest.approx(1000.0 / 6.0, rel=1e-5)


def test_section_properties_rectangle() -> None:
    w, h = 2.0, 4.0
    poly = np.array([[0.0, 0.0], [w, 0.0], [w, h], [0.0, h]], dtype=np.float64)
    sec = cad.compute_section_properties(poly)
    assert sec["area"] == pytest.approx(w * h, rel=1e-5)
    Ix_anal = w * h**3 / 12.0
    assert sec["Ix_centroid"] == pytest.approx(Ix_anal, rel=1e-4)


def test_section_properties_circle_approx() -> None:
    n = 64
    ang = np.linspace(0, 2 * np.pi, n, endpoint=False)
    r = 1.5
    poly = np.column_stack([r * np.cos(ang), r * np.sin(ang)])
    sec = cad.compute_section_properties(poly)
    ref = cad.circle_section_properties(r)
    assert sec["area"] == pytest.approx(ref["area"], rel=0.02)


def test_stress_extrapolation_two_elements() -> None:
    conn = np.array([[0, 1, 2], [1, 3, 2]], dtype=np.int64)
    es = np.array([[1.0, 0, 0, 0, 0, 0], [3.0, 0, 0, 0, 0, 0]], dtype=np.float64)
    nodal = pp.compute_stress_at_nodes(es, conn, n_nodes=4)
    assert nodal[1, 0] == pytest.approx(2.0)


def test_compute_strain_energy() -> None:
    s = np.ones((2, 6))
    e = np.ones((2, 6))
    v = np.array([1.0, 2.0])
    ee, tot = pp.compute_strain_energy(s, e, v)
    assert tot == pytest.approx(0.5 * np.sum(np.sum(s * e, axis=1) * v))


def test_buckling_eigenvalues() -> None:
    K = np.eye(3) * 2.0
    Kg = np.eye(3) * 0.5
    lam, _ = pp.compute_buckling_load_factor(K, Kg)
    assert lam[0] == pytest.approx(-4.0, rel=1e-5)


def test_modal_effective_mass() -> None:
    M = np.eye(2)
    Phi = np.array([[1.0, 1.0], [1.0, -1.0]], dtype=np.float64)
    out = pp.compute_modal_effective_mass(Phi, M, direction=np.array([1.0, 0.0]))
    assert out["effective_mass"].shape == (2,)


def test_global_zz_energy_norm_ratio() -> None:
    ee = np.array([1.0, 2.0])
    r = pp.global_zz_energy_norm_ratio(ee, strain_energy_total=10.0)
    assert r["relative_indicator"] > 0


def test_validate_connectivity() -> None:
    c = np.array([[0, 1, 2]], dtype=np.int64)
    pp.validate_connectivity(c, n_nodes=3)


def test_validate_connectivity_bad_index() -> None:
    c = np.array([[0, 1, 5]], dtype=np.int64)
    with pytest.raises(ValueError):
        pp.validate_connectivity(c, n_nodes=3)


def test_peak_stress() -> None:
    tot = np.ones(6) * 3
    m = np.ones(6)
    b = np.ones(6)
    pk = pp.peak_stress(tot, m, b)
    np.testing.assert_allclose(pk, np.ones(6))


def test_frequency_response_shape() -> None:
    K = np.eye(2) * 4.0
    M = np.eye(2)
    C = np.eye(2) * 0.1
    F = np.array([1.0, 0.0])
    u = pp.compute_frequency_response(K, M, C, F, [0.0, 1.0])
    assert u.shape == (2, 2)


def test_extrapolate_constant_field_to_nodes() -> None:
    conn = np.array([[0, 1], [1, 2]], dtype=np.int64)
    ev = np.array([[1.0], [3.0]])
    n = pp.extrapolate_constant_field_to_nodes(ev, conn, n_nodes=3)
    assert n[1, 0] == pytest.approx(2.0)


def test_miner_damage_empty_cycles() -> None:
    sn = np.array([[100.0, 1e6]], dtype=np.float64)
    assert pp.miner_damage([], sn) == 0.0


def test_compute_fatigue_damage() -> None:
    hist = np.sin(np.linspace(0, 4 * np.pi, 200)) * 50 + 10
    sn = np.array([[10.0, 1e9], [100.0, 1e3]], dtype=np.float64)
    out = pp.compute_fatigue_damage(hist, sn)
    assert "damage" in out
    assert out["damage"] >= 0.0


def test_build_node_element_patch() -> None:
    conn = np.array([[0, 1, 2], [1, 2, 3]], dtype=np.int64)
    patch = pp.build_node_element_patch(conn, n_nodes=4)
    assert set(patch[1]) == {0, 1}


def test_compute_reaction_forces_fixed_node() -> None:
    K = np.eye(6, dtype=np.float64) * 2.0
    u = np.array([0.1, 0.0, 0.0, 0.0, 0.0, 0.0])
    r = pp.compute_reaction_forces(u, K, [0], dof_per_node=3)
    np.testing.assert_allclose(r, np.array([0.2, 0.0, 0.0]))


def test_sn_interpolate_clamp_low() -> None:
    sn = np.array([[100.0, 1e5], [200.0, 1e4]], dtype=np.float64)
    n = pp.sn_interpolate(50.0, sn)
    assert n == pytest.approx(1e5)


def test_log_singular_stiffness_warning(caplog: pytest.LogCaptureFixture) -> None:
    import logging

    caplog.set_level(logging.WARNING)
    A = np.diag([1e-20, 1.0, 1.0])
    pp.log_singular_stiffness_warning(A)
    assert any("condition" in r.message.lower() for r in caplog.records)


def test_compute_reaction_empty_bc() -> None:
    K = np.eye(3)
    u = np.zeros(3)
    r = pp.compute_reaction_forces(u, K, [], dof_per_node=3)
    assert r.size == 0


def test_membrane_bending_explicit() -> None:
    z = np.array([-1.0, 0.0, 1.0])
    s = np.zeros((3, 6))
    s[:, 0] = np.array([-10.0, 0.0, 10.0])
    m = pp.membrane_stress(s, z)
    b = pp.bending_stress(s, z)
    assert abs(m[0]) < 1e-9
    assert abs(b[0]) > 1.0


def test_compute_strain_energy_mismatch_raises() -> None:
    with pytest.raises(ValueError):
        pp.compute_strain_energy(np.ones((2, 6)), np.ones((3, 6)), np.ones(2))


def test_compute_stress_at_nodes_invalid_method() -> None:
    with pytest.raises(ValueError):
        pp.compute_stress_at_nodes(np.ones((1, 6)), np.zeros((1, 3), dtype=np.int64), 5, method="bad")


def test_cad_bounding_box() -> None:
    nodes = np.array([[0.0, 0.0, 0.0], [1.0, 2.0, 3.0]], dtype=np.float64)
    bb = cad.compute_bounding_box(nodes)
    assert bb["dimensions"] == [1.0, 2.0, 3.0]


def test_cad_surface_area_square() -> None:
    nodes = np.array(
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [1.0, 1.0, 0.0]],
        dtype=np.float64,
    )
    faces = np.array([[0, 1, 2], [1, 3, 2]], dtype=np.int64)
    a = cad.compute_surface_area(faces, nodes)
    assert a == pytest.approx(1.0, rel=1e-5)


def test_cad_volume_two_tets() -> None:
    nodes = np.array(
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [1.0, 1.0, 1.0]],
        dtype=np.float64,
    )
    tets = np.array([[0, 1, 2, 3], [1, 2, 3, 4]], dtype=np.int64)
    v = cad.compute_volume(tets, nodes)
    assert v > 0.0


def test_closest_point_on_surface() -> None:
    nodes = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float64)
    faces = np.array([[0, 1, 2]], dtype=np.int64)
    q, d = cad.closest_point_on_surface([0.25, 0.25, 1.0], faces, nodes)
    assert d == pytest.approx(1.0, rel=1e-4)
    assert abs(q[2]) < 1e-6


def test_distance_field_unsigned() -> None:
    nodes = np.array([[0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [0.0, 2.0, 0.0]], dtype=np.float64)
    faces = np.array([[0, 1, 2]], dtype=np.int64)
    pts = np.array([[0.0, 0.0, 1.0], [0.0, 0.0, 2.0]], dtype=np.float64)
    d = cad.distance_field(pts, faces, nodes, signed=False)
    np.testing.assert_allclose(d, [1.0, 2.0], rtol=1e-3)


def test_rectangle_section_analytical_match() -> None:
    w, h = 3.0, 1.0
    ref = cad.rectangle_section_properties(w, h)
    poly = np.array([[0.0, 0.0], [w, 0.0], [w, h], [0.0, h]], dtype=np.float64)
    sec = cad.compute_section_properties(poly)
    assert sec["area"] == pytest.approx(ref["area"], rel=1e-4)
    assert sec["Ix_centroid"] == pytest.approx(ref["Ix"], rel=1e-3)


def test_mass_properties_negative_density_raises() -> None:
    nodes = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
    el = np.array([[0, 1, 2, 3]], dtype=np.int64)
    with pytest.raises(ValueError):
        cad.compute_mass_properties(nodes, el, np.array([-1.0]))


def test_services_comparison_helpers() -> None:
    from services import comparison_service as cs

    a = np.ones((4, 2))
    b = a + 1e-7
    assert cs.fields_compatible(a, b)
    assert cs.tolerance_compare(a, b, rtol=1e-5)["allclose"] is True
    st = cs.field_summary_stats(a)
    assert st["mean"] == pytest.approx(1.0)
