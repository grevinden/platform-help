"""Regression tests for the R116 audit fixes (read-time, no corpus rebuild)."""

from __future__ import annotations

import asyncio
from pathlib import Path

from platform_help.search import Searcher
from platform_help.server import create_server


def _stub_searcher() -> Searcher:
    s = object.__new__(Searcher)
    s.versions = ["8.3.27.2490"]
    s.manifest = {}
    s.sql = lambda query: {"ok": True, "rows": [], "count": 0, "truncated": False}
    return s


def _call_tool(tool, arguments: dict):
    return asyncio.run(tool.run(arguments, None, convert_result=True)).structured_content


def test_graph_schemas_include_direction_query_correction():
    mcp = create_server(_stub_searcher())
    tools = {t.name: t for t in mcp._tool_manager.list_tools()}
    gp = tools["graph"].fn_metadata.output_schema["properties"]
    assert {"direction", "direction_note", "query_correction"} <= set(gp)
    sp = tools["search"].fn_metadata.output_schema["properties"]
    assert {"query", "query_executed", "promotion_caveat", "concept_promoted"} <= set(sp)


def test_search_arg_errors_use_phase_took_ms_and_tool_hints():
    mcp = create_server(_stub_searcher())
    tools = {t.name: t for t in mcp._tool_manager.list_tools()}
    err = _call_tool(tools["search"], {"query": "А" * 2100})
    assert isinstance(err["took_ms"], dict) and "total" in err["took_ms"]
    assert "search query до 2000" in err["hint"]
    lim = _call_tool(tools["search"], {"query": "Массив", "limit": 0})
    assert isinstance(lim["took_ms"], dict) and "total" in lim["took_ms"]
    fb = _call_tool(tools["feedback"], {"message": "А" * 4100, "category": "other"})
    assert "feedback message до 4000" in fb["hint"]
    sql = _call_tool(tools["sql"], {"query": "SELECT " + "a" * 8100})
    assert "sql query до 8000" in sql["hint"]


def test_search_echoes_raw_query_wording(tmp_path: Path):
    # No corpus needed: both the argument-error and the success branch echo
    # the caller's exact wording while the searcher normalizes its own query.
    s = _stub_searcher()
    s.search = lambda *a, **kw: {
        "query": "Массив",
        "results": [], "suggestions": [], "versions": [],
        "more_results": False, "truncated": False,
        "took_ms": {"embedding": 0.0, "collect": 0.0, "rerank": 0.0, "suggest": 0.0, "overhead": 0.0, "total": 0.0},
    }
    mcp = create_server(s)
    tools = {t.name: t for t in mcp._tool_manager.list_tools()}
    r = _call_tool(tools["search"], {"query": "  Массив  ", "limit": 0})
    assert r["query"] == "  Массив  "
    ok = _call_tool(tools["search"], {"query": "  Массив  "})
    assert ok["query"] == "  Массив  "


def test_graph_similar_echoes_direction_and_explains_ignored(tmp_path: Path):
    from tests.test_r115_fixes import _searcher, _seed
    db, sidecar = tmp_path / "db", tmp_path / "sidecar"
    _seed(db, sidecar)
    s = _searcher(db, sidecar)
    try:
        mcp = create_server(s)
        tools = {t.name: t for t in mcp._tool_manager.list_tools()}
        r = _call_tool(tools["graph"], {"mode": "similar", "name": "ТаблицаЗначений", "direction": "in"})
        assert r["direction"] == "in"
        assert "similar не применяется" in str(r.get("direction_note") or "")
    finally:
        s.close()


def test_graph_miss_marks_gibberish_and_omits_empty_suggestions(tmp_path: Path):
    from tests.test_r115_fixes import _searcher, _seed
    db, sidecar = tmp_path / "db", tmp_path / "sidecar"
    _seed(db, sidecar)
    s = _searcher(db, sidecar)
    try:
        nb = s.neighbors("щщщщ")
        assert nb["found"] is False
        assert nb.get("junk_tokens") == ["щщщщ"]
        assert "случайный набор клавиш" in str(nb.get("hint") or "")
        assert nb.get("suggestions") is None
        pt = s.path("qqzz", "ТаблицаЗначений")
        assert pt["found"] is False
        assert pt.get("junk_tokens") == ["qqzz"]
    finally:
        s.close()


def test_graph_path_same_node_has_explanatory_note(tmp_path: Path):
    from tests.test_r115_fixes import _searcher, _seed
    db, sidecar = tmp_path / "db", tmp_path / "sidecar"
    _seed(db, sidecar)
    s = _searcher(db, sidecar)
    try:
        r = s.path("ТаблицаЗначений", "ТаблицаЗначений")
        assert r["found"] is True and r["length"] == 0
        assert "совпадают" in str(r.get("note") or "")
    finally:
        s.close()


def test_help_schema_documents_r116_contracts():
    mcp = create_server(_stub_searcher())
    text = str(mcp._resource_manager._resources["help://schema"].fn())
    for needle in (
        "cross_encoder_rerank",
        "trim/case-fold",
        "В neighbors/path оно описывает применённый обход",
    ):
        assert needle in text
