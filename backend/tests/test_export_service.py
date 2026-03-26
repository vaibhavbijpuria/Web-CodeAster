"""Tests for export service (VTK, CSV, MED, STL, HTML)."""

from __future__ import annotations

import asyncio
import uuid
from unittest.mock import AsyncMock, MagicMock

import pytest

from utils import file_utils


def test_export_vtk_format(tmp_path, monkeypatch) -> None:
    from config.settings import settings as app_settings

    monkeypatch.setattr(app_settings, "temp_dir", tmp_path)

    from services import export_service as es

    rid = uuid.uuid4()
    res = MagicMock()
    res.result_metadata = {
        "points": [[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]],
        "cells": [{"tetra": [[0, 1, 2, 3]]}],
        "fields": {"S": [0.0, 1.0, 2.0, 3.0]},
    }
    session = AsyncMock()
    session.get.return_value = res
    path = asyncio.run(es.export_vtk(session, rid, ["S"], None))
    assert path.suffix == ".vtu"
    assert path.exists()


def test_export_csv_content(tmp_path, monkeypatch) -> None:
    from config.settings import settings as app_settings

    monkeypatch.setattr(app_settings, "temp_dir", tmp_path)

    from services import export_service as es

    rid = uuid.uuid4()
    res = MagicMock()
    res.result_metadata = {
        "points": [[0, 0, 0], [1, 0, 0]],
        "fields": {"S": [10.0, 20.0]},
    }
    session = AsyncMock()
    session.get.return_value = res
    path = asyncio.run(es.export_csv(session, rid, "S", 0))
    txt = path.read_text(encoding="utf-8")
    assert "NodeID" in txt
    assert "Web_CodeAster" in txt


def test_export_med_structure(tmp_path, monkeypatch) -> None:
    from config.settings import settings as app_settings

    monkeypatch.setattr(app_settings, "temp_dir", tmp_path)

    from services import export_service as es

    rid = uuid.uuid4()
    res = MagicMock()
    res.file_path = None
    res.result_metadata = {
        "points": [[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]],
    }
    session = AsyncMock()
    session.get.return_value = res
    path = asyncio.run(es.export_med(session, rid, ["S"]))
    assert path.exists()


def test_fallback_report_html() -> None:
    from services.export_service import _REPORT_TEMPLATE, _fallback_report_html

    assert "Mesh" in _REPORT_TEMPLATE
    ctx = {
        "title": "T",
        "analysis": {"name": "A"},
        "meshes": [{"id": "1", "name": "m", "nodes": 1, "elements": 1}],
    }
    html = _fallback_report_html(ctx)
    assert "<html" in html.lower()


def test_safe_filename_export(tmp_path) -> None:
    p = tmp_path / "weird/../name.txt"
    assert ".." not in file_utils.safe_filename(str(p))
