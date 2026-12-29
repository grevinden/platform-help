"""Regression tests for the R120 audit fixes (read-time, no corpus rebuild)."""

from __future__ import annotations

from platform_help.search import Searcher
from platform_help.server import create_server


def _stub_searcher() -> Searcher:
    s = object.__new__(Searcher)
    s.versions = ["8.3.27.2490"]
    s.manifest = {}
    return s


def test_owner_truncation_marker_on_fallback_branch():
    s = _stub_searcher()
    owner = {"name": "СредстваПочты", "description": "слово " * 150}
    s._mark_owner_truncation(owner)
    assert owner["truncated"] is True
    assert "400 символов" in owner["truncation_note"]
    assert len(owner["description"]) == 400
    short = {"name": "Массив", "description": "Короткое описание"}
    s._mark_owner_truncation(short)
    assert "truncated" not in short


def test_graph_output_schema_declares_window_capped():
    mcp = create_server(_stub_searcher())
    tools = {t.name: t for t in mcp._tool_manager.list_tools()}
    gp = tools["graph"].fn_metadata.output_schema["properties"]
    assert "window_capped" in gp


def test_help_schema_documents_r120_contracts():
    mcp = create_server(_stub_searcher())
    text = str(mcp._resource_manager._resources["help://schema"].fn())
    assert "150 ближайших векторов" in text
    assert "window_capped=true" in text
    assert "Массив.Дабавить" in text
    assert "version_note (object)" in text
