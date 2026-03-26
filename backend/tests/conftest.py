"""Shared pytest fixtures: sample payloads and optional integration client."""

from __future__ import annotations

import os
import uuid
from typing import Any

import pytest
from fastapi.testclient import TestClient

from main import app

_HAS_TEST_DB = bool(os.environ.get("TEST_DATABASE_URL"))


@pytest.fixture
def test_client() -> TestClient:
    """HTTP client against the FastAPI app (uses configured ``database_url`` from settings)."""
    if not _HAS_TEST_DB:
        pytest.skip("Set TEST_DATABASE_URL for API integration tests")
    return TestClient(app, raise_server_exceptions=True)


@pytest.fixture
def sample_project_payload() -> dict[str, Any]:
    return {"name": "Pytest project", "description": "integration", "status": "draft"}


@pytest.fixture
def sample_mesh_bytes() -> bytes:
    return b"""solid mesh
facet normal 0 0 1
  outer loop
    vertex 0 0 0
    vertex 1 0 0
    vertex 0 1 0
  endloop
endfacet
endsolid mesh
"""


@pytest.fixture
def sample_material_payload() -> dict[str, Any]:
    return {
        "name": "Steel pytest",
        "type": "elastic",
        "properties": {"E": 210e9, "nu": 0.3, "rho": 7800},
        "is_library": False,
    }


@pytest.fixture
def sample_mesh_id() -> str:
    return str(uuid.uuid4())


@pytest.fixture
def sample_analysis_config(sample_mesh_id: str) -> dict[str, Any]:
    return {
        "mesh_id": sample_mesh_id,
        "model": {"phenomenon": "MECANIQUE", "modelisation": "3D"},
        "materials": [{"type": "elastic", "properties": {"E": 210e9, "nu": 0.3, "rho": 7800}}],
        "boundary_conditions": [
            {"name": "fix", "dof": ["DX", "DY", "DZ"], "groups": ["FIX"], "values": {}}
        ],
        "loads": [
            {
                "name": "l1",
                "type": "force",
                "values": {"group": "LOAD", "fx": 0, "fy": 0, "fz": -1000},
            }
        ],
        "solver": {"method": "MUMPS", "rtol": 1e-8},
    }
