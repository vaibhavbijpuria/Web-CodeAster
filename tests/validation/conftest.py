"""
Shared fixtures for GPU / FEA validation tests (meshes, materials, tolerances).

Run from repository root::

    pytest tests/validation -q

Ensure ``backend`` is on ``PYTHONPATH`` so optional ``gpu`` imports resolve when needed.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any, Callable, Literal

import numpy as np
import pytest

_REPO_ROOT = Path(__file__).resolve().parents[1]
_BACKEND = _REPO_ROOT / "backend"
if str(_BACKEND) not in sys.path:
    sys.path.insert(0, str(_BACKEND))

ElementFamily = Literal["TETRA4", "TETRA10", "HEXA8", "HEXA20"]


def pytest_configure(config: pytest.Config) -> None:
    os.environ.setdefault("VALIDATION_SEED", "42")


@pytest.fixture(scope="session")
def rng() -> np.random.Generator:
    seed = int(os.environ.get("VALIDATION_SEED", "42"))
    return np.random.default_rng(seed)


@pytest.fixture
def steel_elastic() -> dict[str, Any]:
    """Typical structural steel (MPa / mm / tonne-compatible density scale for tests)."""
    return {"E": 200e3, "nu": 0.3, "rho": 7.85e-9, "name": "steel"}


@pytest.fixture
def generate_beam_mesh(rng: np.random.Generator) -> Callable[..., dict[str, Any]]:
    """Factory: 3D beam-like box corner samples along +X (cantilever axis)."""

    def _make(
        *,
        length: float = 1000.0,
        width: float = 40.0,
        height: float = 80.0,
        nel: int = 8,
    ) -> dict[str, Any]:
        xs = np.linspace(0.0, length, nel + 1)
        nodes: list[np.ndarray] = []
        for x in xs:
            for dy in (0.0, width):
                for dz in (0.0, height):
                    jitter = rng.normal(0, 1e-6, size=3)
                    nodes.append(np.array([x, dy, dz], dtype=np.float64) + jitter)
        nodes_arr = np.vstack(nodes)
        return {
            "nodes": nodes_arr,
            "length": length,
            "width": width,
            "height": height,
            "nel": nel,
        }

    return _make


@pytest.fixture
def generate_plate_mesh(rng: np.random.Generator) -> Callable[..., dict[str, Any]]:
    """Quarter annular plate nodes in XY (infinite plate with hole — symmetry wedge)."""

    def _make(
        *,
        outer: float = 100.0,
        hole_radius: float = 10.0,
        nrad: int = 12,
        nang: int = 24,
    ) -> dict[str, Any]:
        r = np.linspace(hole_radius, outer, nrad)
        theta = np.linspace(0.0, np.pi / 2, nang)
        rr, tt = np.meshgrid(r, theta, indexing="ij")
        x = rr * np.cos(tt)
        y = rr * np.sin(tt)
        z = np.zeros_like(x)
        jitter = rng.normal(0, 1e-9, size=x.shape + (3,))
        pts = np.stack([x, y, z], axis=-1) + jitter
        return {
            "nodes": pts.reshape(-1, 3),
            "hole_radius": hole_radius,
            "outer": outer,
        }

    return _make


@pytest.fixture
def generate_bar_mesh() -> Callable[..., dict[str, Any]]:
    """1D bar nodes along x for thermal / truss-style checks."""

    def _make(
        *,
        length: float = 1.0,
        nel: int = 20,
    ) -> dict[str, Any]:
        x = np.linspace(0.0, length, nel + 1)
        nodes = np.column_stack([x, np.zeros_like(x), np.zeros_like(x)])
        return {"nodes": nodes, "length": length, "nel": nel}

    return _make


def tolerance_for_family(element_family: ElementFamily) -> float:
    """1% linear elements, 0.1% quadratic (project acceptance criteria)."""
    if element_family in ("TETRA4", "HEXA8"):
        return 0.01
    return 0.001


def pytest_addoption(parser: pytest.Parser) -> None:
    parser.addoption(
        "--gpu-validation",
        action="store_true",
        default=False,
        help="Run optional checks against installed webaster_gpu backend.",
    )


@pytest.fixture(scope="session")
def gpu_validation_requested(pytestconfig: pytest.Config) -> bool:
    return bool(pytestconfig.getoption("--gpu-validation"))


@pytest.fixture
def maybe_gpu_solver(gpu_validation_requested: bool):
    """Yield ``GPUSolver`` from backend when ``--gpu-validation`` and imports succeed."""
    if not gpu_validation_requested:
        yield None
        return
    try:
        from gpu.gpu_solver import GPUSolver  # noqa: WPS433

        yield GPUSolver()
    except Exception:  # pragma: no cover
        yield None
