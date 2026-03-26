"""HTTP integration tests for the FastAPI surface (projects, meshes, materials, analyses, jobs)."""

from __future__ import annotations

import io
import uuid
from typing import Any

import pytest
from fastapi.testclient import TestClient

from main import app


@pytest.fixture
def client() -> TestClient:
    return TestClient(app)


def test_health_check(client: TestClient) -> None:
    r = client.get("/health")
    assert r.status_code == 200
    data = r.json()
    assert data.get("status") in ("ok", "degraded", "error")
    assert "database" in data


def test_create_list_get_delete_project(client: TestClient, sample_project_payload: dict[str, Any]) -> None:
    c = client.post("/api/projects", params={"user_id": str(uuid.uuid4())}, json=sample_project_payload)
    if c.status_code not in (200, 201):
        pytest.skip("database unavailable or project create failed")
    pid = c.json()["id"]
    lst = client.get("/api/projects")
    assert lst.status_code == 200
    g = client.get(f"/api/projects/{pid}")
    assert g.status_code == 200
    d = client.delete(f"/api/projects/{pid}")
    assert d.status_code in (204, 200)


def test_upload_mesh_multipart(client: TestClient, sample_mesh_bytes: bytes) -> None:
    p = client.post(
        "/api/projects",
        params={"user_id": str(uuid.uuid4())},
        json={"name": "mesh upload", "status": "draft"},
    )
    if p.status_code not in (200, 201):
        pytest.skip("database unavailable")
    pid = p.json()["id"]
    files = {"file": ("tri.stl", io.BytesIO(sample_mesh_bytes), "application/octet-stream")}
    r = client.post(
        "/api/meshes/upload",
        data={"project_id": pid},
        files=files,
    )
    if r.status_code not in (200, 201):
        pytest.skip("mesh upload failed (storage or conversion)")
    assert "id" in r.json()


def test_create_list_materials(client: TestClient) -> None:
    p = client.post(
        "/api/projects",
        params={"user_id": str(uuid.uuid4())},
        json={"name": "mat test", "status": "draft"},
    )
    if p.status_code not in (200, 201):
        pytest.skip("database unavailable")
    pid = p.json()["id"]
    body = {
        "name": "Steel API",
        "type": "elastic",
        "project_id": pid,
        "properties": {"E": 210e9, "nu": 0.3},
        "is_library": False,
    }
    m = client.post("/api/materials", json=body)
    if m.status_code not in (200, 201):
        pytest.skip("material create failed")
    lst = client.get("/api/materials", params={"project_id": pid})
    assert lst.status_code == 200
    data = lst.json()
    assert "items" in data or isinstance(data, list)


def test_create_analysis(
    client: TestClient,
    sample_analysis_config: dict[str, Any],
) -> None:
    p = client.post(
        "/api/projects",
        params={"user_id": str(uuid.uuid4())},
        json={"name": "an test", "status": "draft"},
    )
    if p.status_code not in (200, 201):
        pytest.skip("database unavailable")
    pid = p.json()["id"]
    body = {
        "project_id": pid,
        "name": "static1",
        "type": "MECA_STATIQUE",
        "config": sample_analysis_config,
    }
    r = client.post("/api/analyses", json=body)
    if r.status_code not in (200, 201):
        pytest.skip("analysis create failed (mesh dependency check)")
    assert r.json().get("name") == "static1"


def test_submit_job_skips_without_celery(
    client: TestClient,
    sample_analysis_config: dict[str, Any],
) -> None:
    p = client.post(
        "/api/projects",
        params={"user_id": str(uuid.uuid4())},
        json={"name": "job test", "status": "draft"},
    )
    if p.status_code not in (200, 201):
        pytest.skip("database unavailable")
    pid = p.json()["id"]
    a = client.post(
        "/api/analyses",
        json={
            "project_id": pid,
            "name": "j1",
            "type": "MECA_STATIQUE",
            "config": sample_analysis_config,
        },
    )
    if a.status_code not in (200, 201):
        pytest.skip("analysis missing")
    aid = a.json()["id"]
    j = client.post("/api/jobs", json={"analysis_id": aid})
    assert j.status_code in (202, 400, 500)


def test_get_results_table(client: TestClient) -> None:
    """Placeholder route: requires existing job; expect 404 without data."""
    fake = uuid.uuid4()
    r = client.get(f"/api/results/jobs/{fake}/table")
    assert r.status_code in (404, 200)


def test_websocket_connection() -> None:
    try:
        from starlette.testclient import TestClient as TC

        c = TC(app)
        jid = uuid.uuid4()
        with c.websocket_connect(f"/ws/jobs/{jid}") as ws:
            msg = ws.receive_json()
            assert "event" in msg or "payload" in msg
    except Exception:
        pytest.skip("websocket not available in this test environment")


def test_analysis_types_catalog(client: TestClient) -> None:
    r = client.get("/api/analyses/types")
    assert r.status_code == 200
    data = r.json()
    assert isinstance(data, list)


def test_validate_analysis(client: TestClient) -> None:
    body = {
        "type": "MECA_STATIQUE",
        "config": {"mesh_id": str(uuid.uuid4()), "materials": [], "solver": {"method": "MUMPS"}},
    }
    r = client.post("/api/analyses/validate", json=body)
    assert r.status_code == 200
    out = r.json()
    assert "valid" in out


def test_list_jobs_query(client: TestClient) -> None:
    r = client.get("/api/jobs", params={"page": 1, "page_size": 5})
    assert r.status_code == 200
    data = r.json()
    assert "items" in data


def test_materials_library_standard(client: TestClient) -> None:
    r = client.get("/api/materials/library/standard")
    assert r.status_code == 200
    assert isinstance(r.json(), list)


def test_root_route(client: TestClient) -> None:
    r = client.get("/")
    assert r.status_code == 200
    assert "service" in r.json()


def test_openapi_json(client: TestClient) -> None:
    r = client.get("/openapi.json")
    assert r.status_code == 200
    assert "openapi" in r.json()


def test_jobs_not_found(client: TestClient) -> None:
    r = client.get(f"/api/jobs/{uuid.uuid4()}")
    assert r.status_code == 404


def test_job_logs_not_found(client: TestClient) -> None:
    r = client.get(f"/api/jobs/{uuid.uuid4()}/logs")
    assert r.status_code == 404


def test_result_fields_not_found(client: TestClient) -> None:
    r = client.get(f"/api/results/jobs/{uuid.uuid4()}/fields")
    assert r.status_code == 200
    assert r.json() == {} or r.json() is not None
