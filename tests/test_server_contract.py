"""MCP-level contract: structuredContent for all tools and real is_error for sql."""

from __future__ import annotations

import asyncio
import json
from typing import Any

from platform_help.search import Searcher
from platform_help.server import create_server


def _server(sql_result: Any) -> Any:
    searcher = object.__new__(Searcher)
    searcher.versions = ["8.3.27.2490"]
    searcher.manifest = {}
    searcher.sql = lambda query: sql_result(query) if callable(sql_result) else sql_result
    return create_server(searcher)


def _call(tool: Any, arguments: dict[str, Any]) -> Any:
    return asyncio.run(tool.run(arguments, None, convert_result=True))


def test_all_tools_advertise_structured_output() -> None:
    mcp = _server({"ok": True, "rows": [], "count": 0, "truncated": False})
    tools = {t.name: t for t in mcp._tool_manager.list_tools()}
    assert set(tools) == {"search", "object", "graph", "sql"}
    for name, tool in tools.items():
        assert tool.fn_metadata.output_schema is not None, name


def test_sql_success_has_text_and_structured_content() -> None:
    payload = {
        "ok": True,
        "query": "SELECT name FROM card LIMIT 1",
        "rows": [{"name": "ТаблицаЗначений"}],
        "count": 1,
        "truncated": False,
    }
    mcp = _server(payload)
    result = _call(mcp._tool_manager.get_tool("sql"), {"query": payload["query"]})
    assert result.is_error is False
    assert result.structured_content == payload
    assert json.loads(result.content[0].text) == payload


def test_sql_guard_error_sets_mcp_is_error() -> None:
    payload = {
        "ok": False,
        "is_error": True,
        "error": "Разрешены только read-only запросы: SELECT/INFO/SHOW/RETURN.",
        "hint": "Разрешён один read-only запрос (SELECT/INFO/SHOW/RETURN).",
    }
    mcp = _server(payload)
    result = _call(mcp._tool_manager.get_tool("sql"), {"query": "DELETE card"})
    assert result.is_error is True
    expected = dict(payload, rows=[], count=0, truncated=False)
    assert result.structured_content == expected
    assert json.loads(result.content[0].text) == expected
    assert "read-only" in result.structured_content["error"]


def test_sql_empty_and_count_note_shapes() -> None:
    empty = {
        "ok": True,
        "query": "SELECT name FROM card WHERE name = 'НетТакогоХYZ' LIMIT 1",
        "rows": [],
        "count": 0,
        "truncated": False,
        "hint": "Запрос выполнен, но строк нет.",
    }
    mcp = _server(empty)
    result = _call(mcp._tool_manager.get_tool("sql"), {"query": empty["query"]})
    assert result.is_error is False
    assert result.structured_content["rows"] == []
    assert result.structured_content["count"] == 0

    count_payload = {
        "ok": True,
        "query": "SELECT count() AS c FROM card GROUP ALL",
        "rows": [{"c": 4441}],
        "count": 1,
        "truncated": False,
        "note": "Авто-добавлен GROUP ALL",
    }
    mcp = _server(count_payload)
    result = _call(mcp._tool_manager.get_tool("sql"), {"query": "SELECT count() AS c FROM card"})
    assert result.is_error is False
    assert "GROUP ALL" in result.structured_content["note"]


def test_sql_exception_becomes_is_error() -> None:
    def boom(_query: str) -> Any:
        raise RuntimeError("unexpected backend failure")

    mcp = _server(boom)
    result = _call(mcp._tool_manager.get_tool("sql"), {"query": "SELECT 1"})
    assert result.is_error is True
    assert result.structured_content["ok"] is False
    assert "backend failure" in result.structured_content["error"]


def test_validation_errors_are_russian_and_flagged() -> None:
    mcp = _server({"ok": True, "rows": [], "count": 0, "truncated": False})
    for args in (
        {"mode": "edges"},
        {"mode": "neighbors"},
        {"mode": "similar"},
        {"mode": "path", "source": "A"},
    ):
        result = _call(mcp._tool_manager.get_tool("graph"), args)
        assert result.is_error is True
        assert result.structured_content["ok"] is False
        assert any(ch in result.structured_content["error"] for ch in "для Д")


def test_annotations_and_required_schema_fields() -> None:
    mcp = _server({"ok": True, "rows": [], "count": 0, "truncated": False})
    tool = mcp._tool_manager.get_tool("sql")
    assert tool.annotations is not None
    assert tool.annotations.read_only_hint is True
    schema = tool.fn_metadata.output_schema
    assert schema is not None
    assert {"ok", "rows", "count", "truncated"} <= set(schema["properties"]) <= set(schema.get("required", [])) or {
        "ok", "rows", "count", "truncated"
    } <= set(schema.get("required", []))


def test_search_object_graph_share_structured_contract() -> None:
    searcher = object.__new__(Searcher)
    searcher.versions = ["8.3.27.2490"]
    searcher.manifest = {}
    searcher.search = lambda query, **kw: {"query": query, "results": [], "versions": ["8.3.27.2490"]}
    searcher.object = lambda name, version=None: {"name": name, "found": False, "suggestions": [], "hint": "hint"}
    searcher.neighbors = lambda *a, **kw: {"edges": [], "total_edges": 0}
    mcp = create_server(searcher)
    r = _call(mcp._tool_manager.get_tool("search"), {"query": "ИнтернетПрокси", "limit": 5})
    assert r.is_error is False and r.structured_content["ok"] is True
    assert json.loads(r.content[0].text) == r.structured_content
    r = _call(mcp._tool_manager.get_tool("object"), {"name": "ТЗ"})
    assert r.is_error is False and r.structured_content["ok"] is True
    assert r.structured_content["found"] is False
    r = _call(mcp._tool_manager.get_tool("graph"), {"mode": "neighbors", "name": "ТаблицаЗначений"})
    assert r.is_error is False and r.structured_content["ok"] is True



def test_object_payload_accepts_grouped_members_and_types() -> None:
    """Real object() answers use maps for members/types; outputSchema must match them."""
    payload = {
        "found": True,
        "object": {"name": "ТаблицаЗначений", "kind": "type"},
        "owner": None,
        "members": {
            "methods": [{"id": "card:m1", "name": "НайтиСтроки", "kind": "method"}],
            "properties": [{"id": "card:p1", "name": "Колонки", "kind": "property"}],
            "constructors": [],
        },
        "types": {"returns": [], "params": [], "property": [], "element": []},
        "examples": [],
        "see_also": [],
        "versions": [],
        "changed": False,
        "ambiguous": False,
        "alias_used": "колонкитаблицызначений",
        "alias_of": "КоллекцияКолонокТаблицыЗначений",
    }
    searcher = object.__new__(Searcher)
    searcher.versions = ["8.3.27.2490"]
    searcher.manifest = {}
    searcher.object = lambda name, version=None: dict(payload, name=name)
    mcp = create_server(searcher)
    result = _call(mcp._tool_manager.get_tool("object"), {"name": "КолонкиТаблицыЗначений"})
    assert result.is_error is False
    assert result.structured_content["members"]["methods"][0]["name"] == "НайтиСтроки"
    assert result.structured_content["types"] == payload["types"]
    assert json.loads(result.content[0].text) == result.structured_content
