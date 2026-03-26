"""Tests for ``aster.contact_manager``."""

from __future__ import annotations

import numpy as np
import pytest

from aster.contact_manager import (
    ContactAlgorithm,
    ContactPair,
    FrictionModel,
    MeshContactView,
    compute_contact_forces,
    detect_contact,
    estimate_contact_search_radius,
    export_contact_pairs_json_serializable,
    friction_coulomb_threshold,
    generate_contact_comm,
    merge_contact_pairs,
    pair_from_dict,
    summarize_contact_state,
    validate_contact_definition,
)


def test_detect_contact_two_patches_gap() -> None:
    nodes = np.array(
        [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 0.5],
            [1.0, 0.0, 0.5],
            [0.0, 1.0, 0.5],
        ],
        dtype=np.float64,
    )
    master_faces = np.array([[0, 1, 2]], dtype=np.int64)
    slave_nodes = np.array([3, 4, 5], dtype=np.int64)
    mesh = MeshContactView(
        nodes=nodes,
        master_faces=master_faces,
        slave_node_indices=slave_nodes,
        master_group="M",
        slave_group="S",
    )
    rec = detect_contact(mesh, penetration_tol=1e-6)
    assert len(rec) == 3
    for r in rec:
        assert r["gap"] > 0.4


def test_generate_contact_comm_contains_algo() -> None:
    p = ContactPair(
        name="c1",
        master_group="MAITRE",
        slave_group="ESCLAVE",
        friction_coefficient=0.2,
        algorithm=ContactAlgorithm.PENALISATION,
        friction_model=FrictionModel.COULOMB,
        penalty_normal=1e8,
    )
    text = generate_contact_comm([p])
    assert "DEFI_CONTACT" in text
    assert "PENALISATION" in text
    assert "MAITRE" in text and "ESCLAVE" in text


def test_friction_coulomb_in_output() -> None:
    p = ContactPair(
        name="x",
        master_group="A",
        slave_group="B",
        friction_coefficient=0.35,
    )
    comm = generate_contact_comm([p])
    assert "COEF_FROT=0.35" in comm or "COEF_FROT=0.35000000" in comm or "0.35" in comm


def test_friction_coulomb_threshold_stick() -> None:
    assert friction_coulomb_threshold(100.0, 0.2, tangential_traction=10.0) is True
    assert friction_coulomb_threshold(10.0, 0.2, tangential_traction=10.0) is False


def test_validate_overlapping_surfaces_warns() -> None:
    p = ContactPair(name="p", master_group="G1", slave_group="G2")
    mesh = {"groups_ma": ["G3"], "groups_no": []}
    warns = validate_contact_definition([p], mesh, bc_groups=["G1"])
    assert any("BC group" in w for w in warns)


def test_merge_contact_pairs() -> None:
    a = ContactPair("n", "m", "s")
    b = ContactPair("n", "m2", "s2")
    m = merge_contact_pairs([a, b])
    assert len(m) == 1
    assert m[0].master_group == "m2"


def test_export_contact_pairs_json_serializable() -> None:
    p = ContactPair("n", "m", "s", friction_coefficient=0.1)
    data = export_contact_pairs_json_serializable([p])
    assert data[0]["friction_coefficient"] == 0.1


def test_compute_contact_forces_with_gaps() -> None:
    p = ContactPair("n", "m", "s")
    gaps = [{"penetration": 0.01}, {"penetration": 0.02}]
    out = compute_contact_forces(np.zeros(3), [p], stiffness_scale=1e6, gap_records=gaps)
    assert out["pressure_proxy"] == pytest.approx([1e4, 2e4])


def test_pair_validation_negative_friction() -> None:
    p = ContactPair("n", "m", "s", friction_coefficient=-0.1)
    w = validate_contact_definition([p], {})
    assert any("negative friction" in x for x in w)


def test_summarize_contact_state() -> None:
    rec = [
        {"status": "open"},
        {"status": "sliding"},
        {"status": "sticking"},
        {"status": "open"},
    ]
    s = summarize_contact_state(rec)
    assert s["open"] == 2
    assert s["sliding"] == 1
    assert s["sticking"] == 1


def test_estimate_contact_search_radius() -> None:
    nodes = np.array([[0.0, 0.0, 0.0], [3.0, 0.0, 0.0], [0.0, 4.0, 0.0]], dtype=np.float64)
    r = estimate_contact_search_radius(nodes, [0, 1, 2])
    assert r > 0.5


def test_pair_from_dict_roundtrip() -> None:
    d = {
        "name": "p",
        "master_group": "M",
        "slave_group": "S",
        "friction_coefficient": 0.15,
        "algorithm": "LAGRANGIEN",
        "friction_model": "TRESCA",
    }
    p = pair_from_dict(d)
    assert p.algorithm == ContactAlgorithm.LAGRANGIEN
    assert p.friction_model == FrictionModel.TRESCA


def test_generate_contact_comm_lagrangien() -> None:
    p = ContactPair(
        "lag",
        "M",
        "S",
        algorithm=ContactAlgorithm.LAGRANGIEN,
        penalty_normal=1e6,
    )
    txt = generate_contact_comm([p])
    assert "LAGRANGIEN" in txt


def test_detect_contact_invalid_slave_index_logs(caplog: pytest.LogCaptureFixture) -> None:
    import logging

    caplog.set_level(logging.WARNING)
    nodes = np.zeros((2, 3))
    mesh = MeshContactView(nodes, np.array([[0, 1, 0]], dtype=np.int64), np.array([5]), "M", "S")
    out = detect_contact(mesh)
    assert out == []


def test_validate_empty_pairs() -> None:
    w = validate_contact_definition([], {})
    assert any("No contact pairs" in x for x in w)


def test_compute_contact_forces_no_gaps() -> None:
    p = ContactPair("n", "m", "s")
    out = compute_contact_forces(np.zeros(6), [p])
    assert "pairs" in out


def test_friction_model_tresca_in_comm() -> None:
    p = ContactPair("t", "M", "S", friction_model=FrictionModel.TRESCA)
    comm = generate_contact_comm([p])
    assert "TRESCA" in comm


def test_contact_pair_penalty_optional() -> None:
    p = ContactPair("n", "m", "s", penalty_normal=None, search_distance=0.02)
    comm = generate_contact_comm([p])
    assert "DISTANCE_RECHERCHE" in comm or "0.02" in comm
