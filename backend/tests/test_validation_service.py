"""Tests for validation service."""

from __future__ import annotations

import uuid
from unittest.mock import AsyncMock, MagicMock

import pytest

from services import validation_service as vs


def test_missing_material_warning() -> None:
    r = vs.validate_mesh_material_compatibility(uuid.uuid4(), [])
    assert any(w.code == "no_materials" for w in r.warnings)


def test_invalid_bc_group() -> None:
    r = vs.validate_bc_groups(
        [{"name": "x", "groups": ["MISSING"]}],
        uuid.uuid4(),
        {"FIX"},
    )
    assert not r.ok


def test_solver_compatibility() -> None:
    r = vs.validate_solver_compatibility("MUMPS", "MECA_STATIQUE")
    assert r.ok


def test_validate_load_groups() -> None:
    r = vs.validate_load_groups(
        [{"values": {"group": "GONE"}}],
        uuid.uuid4(),
        {"FIX"},
    )
    assert not r.ok


def test_summarize_for_api() -> None:
    vr = vs.ValidationResult(ok=False)
    vr.add_error("e", "msg")
    d = vs.summarize_for_api(vr)
    assert d["ok"] is False
    assert d["errors"][0]["code"] == "e"


def test_analysis_prerequisites_missing_mesh_id() -> None:
    import asyncio

    async def _run() -> vs.ValidationResult:
        session = AsyncMock()
        aid = uuid.uuid4()
        a = MagicMock()
        a.id = aid
        a.project_id = uuid.uuid4()
        a.config = {}
        session.get.return_value = a
        return await vs.validate_analysis_prerequisites(session, aid)

    r = asyncio.run(_run())
    assert not r.ok
