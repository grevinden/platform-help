"""Regression tests for the R117 audit fixes (read-time, no corpus rebuild)."""

from __future__ import annotations

import asyncio

from platform_help.search import Searcher
from platform_help.server import create_server


def _stub_searcher() -> Searcher:
    s = object.__new__(Searcher)
    s.versions = ["8.3.27.2490"]
    s.manifest = {}
    return s


def _call_tool(tool, arguments: dict):
    return asyncio.run(tool.run(arguments, None, convert_result=True)).structured_content


def test_graph_output_schema_declares_identity_gap():
    mcp = create_server(_stub_searcher())
    tools = {t.name: t for t in mcp._tool_manager.list_tools()}
    gp = tools["graph"].fn_metadata.output_schema["properties"]
    assert "identity_gap" in gp
    op = tools["object"].fn_metadata.output_schema["properties"]
    assert "notes" not in op


def test_all_search_validation_errors_share_phase_took_ms_and_completeness():
    mcp = create_server(_stub_searcher())
    tools = {t.name: t for t in mcp._tool_manager.list_tools()}
    cases = [
        {"query": "Скопировать", "kind": "bogus"},
        {"query": ""},
        {"query": "Массив", "limit": 0},
        {"query": "А" * 2100},
        {"query": "Массив", "version": "   "},
    ]
    base = None
    for args in cases:
        r = _call_tool(tools["search"], args)
        assert r["found"] is False and r["total"] == 0, (args, r)
        assert isinstance(r["took_ms"], dict) and r["took_ms"]["total"] == 0.0, (args, r)
        keys = set(r)
        if base is None:
            base = keys
        assert keys == base, (args, keys ^ base)


def test_help_schema_documents_r117_contracts():
    mcp = create_server(_stub_searcher())
    text = str(mcp._resource_manager._resources["help://schema"].fn())
    assert "identity_gap (object/search/graph)" in text
    assert "машинные пояснения object()" not in text


def test_path_miss_omits_empty_role_suggestions(tmp_path):
    from tests.test_r115_fixes import _searcher, _seed
    db, sidecar = tmp_path / "db", tmp_path / "sidecar"
    _seed(db, sidecar)
    s = _searcher(db, sidecar)
    try:
        r = s.path("qqzz", "ТаблицаЗначений")
        assert r["found"] is False
        assert not r.get("suggestions")
    finally:
        s.close()


def test_gibberish_hint_names_consonant_burst_not_repeats(tmp_path):
    from tests.test_r115_fixes import _searcher, _seed
    db, sidecar = tmp_path / "db", tmp_path / "sidecar"
    _seed(db, sidecar)
    s = _searcher(db, sidecar)
    try:
        r = s.search("чшкрлнгцх")
        assert "повторяющиеся буквы" not in str(r.get("hint") or "")
        assert "согласных" in str(r.get("hint") or "")
        r2 = s.search("щщщщ")
        assert "повторяющиеся буквы" in str(r2.get("hint") or "")
    finally:
        s.close()