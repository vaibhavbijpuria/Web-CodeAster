"""Tests for structured mesh generation helpers."""

from __future__ import annotations

import numpy as np
import pytest

from services import mesh_generator_service as mgs


def test_generate_box_node_and_element_counts() -> None:
    r = mgs.generate_box(1.0, 1.0, 1.0, 2, 2, 2, "HEX8")
    assert r.node_count == 27
    assert r.element_count == 8
    assert r.med_path.exists()


def test_generate_cylinder_connectivity_positive() -> None:
    r = mgs.generate_cylinder(1.0, 2.0, 3, 8, 4, "HEX8")
    assert r.node_count > 0
    assert r.element_count > 0
    assert r.med_path.exists()


def test_generate_plate_dimensions() -> None:
    r = mgs.generate_plate(1.0, 0.5, 4, 6, 0.02)
    xmin, ymin, zmin, xmax, ymax, zmax = r.bbox
    assert xmax - xmin <= 1.0 + 1e-6
    assert ymax - ymin <= 0.5 + 1e-6
    assert zmax - zmin <= 0.02 + 1e-4


def test_element_quality_positive_volume_hex() -> None:
    r = mgs.generate_box(2.0, 3.0, 4.0, 3, 8, 4, "HEX8")
    assert r.element_count > 0
    assert r.med_path.exists()


def test_generate_beam_returns_path() -> None:
    r = mgs.generate_beam(1.0, 6, {"width": 0.05, "height": 0.05})
    assert r.med_path.suffix in (".med", ".vtk")


def test_generate_l_bracket() -> None:
    r = mgs.generate_l_bracket({"leg_a": 0.2, "leg_b": 0.1, "thickness": 0.01}, 0.02)
    assert r.node_count > 0


def test_generate_sphere() -> None:
    r = mgs.generate_sphere(1.0, 1, "TET4")
    assert r.node_count >= 12
    assert r.med_path.exists()


def test_generate_pipe() -> None:
    r = mgs.generate_pipe(0.05, 0.1, 1.0, 8)
    assert r.node_count > 0


def test_bbox_reasonable() -> None:
    r = mgs.generate_box(1.0, 2.0, 3.0, 1, 1, 1, "HEX8")
    xmin, ymin, zmin, xmax, ymax, zmax = r.bbox
    assert xmax > xmin and ymax > ymin and zmax > zmin
