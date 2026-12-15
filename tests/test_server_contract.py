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
    assert result.structured_content == payload
    assert json.loads(result.content[0].text) == payload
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
