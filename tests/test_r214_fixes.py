"""Audit R214: the low_confidence clause no longer promises 'explanation only
in weak_note' with the stale format-mask repro, and the SDK JSON-string
coercion of scalar arguments is disabled so '{"a":1}' reaches the validators
as a string (the envelope 'скаляры не приводятся молча' holds literally).
"""

from __future__ import annotations

import asyncio
from typing import Any

import pytest
from mcp.server.mcpserver.exceptions import ToolError

from platform_help.search import Searcher
from platform_help.server import create_server


def _server(**kwargs: Any) -> Any:
    searcher = object.__new__(Searcher)
    searcher.versions = ["8.3.27.2490"]
    searcher.manifest = {}
    return create_server(searcher, **kwargs)


def _call(tool: Any, arguments: dict[str, Any]) -> Any:
    return asyncio.run(tool.run(arguments, None, convert_result=True))


def _text(mcp: Any) -> str:
    return str(mcp._resource_manager._resources["help://schema"].fn())


def test_low_confidence_clause_current_behavior() -> None:
    text = _text(_server())
    # the stale promise is gone from the repro sentence
    assert "пояснение остаётся только в weak_note, repro" not in text
    assert "С R208/M-1 ветка format_mask пишет пояснение маски и в hint" in text
    assert "случая «пустой hint и пояснение только в weak_note»" in text
    assert "R214/M-1" in text


def test_r138b_example_marked_as_pre_r212() -> None:
    text = _text(_server())
    # 'messagebox' now hits results via english_substr (R212/M-2), so the
    # translation-suggestions example is historical, not a live repro
    assert "пример до R212/M-2 — 'messagebox' → 'Предупреждение'" in text


def test_scalar_pre_parse_identity_for_all_tools() -> None:
    mcp = _server()
    for tool in mcp._tool_manager.list_tools():
        probe = {"query": '{"a":1}', "limit": "5", "list": "[1,2]"}
        assert tool.fn_metadata.pre_parse_json(probe) == probe, tool.name


def test_feedback_json_string_query_saved_as_string(tmp_path: Any) -> None:
    path = tmp_path / "feedback.jsonl"
    mcp = _server(feedback_path=path)
    tool = mcp._tool_manager.get_tool("feedback")
    result = _call(tool, {
        "message": "проверка коэркции r214",
        "query": '{"probe":"r214-coercion"}',
    })
    payload = result.structured_content
    assert payload["ok"] is True, payload
    assert payload["query"] == '{"probe":"r214-coercion"}'
    line = path.read_text(encoding="utf-8")
    assert '"probe\\":\\"r214-coercion' in line or '{"probe":"r214-coercion"}' in line


def test_real_dict_argument_still_rejected(tmp_path: Any) -> None:
    mcp = _server(feedback_path=tmp_path / "feedback.jsonl")
    tool = mcp._tool_manager.get_tool("feedback")
    payload = _call(tool, {"message": "r214", "query": {"a": 1}}).structured_content
    assert payload["ok"] is False
    assert "должен быть строкой или null; получен тип dict" in payload["error"]
    assert "Скаляры не приводятся молча" in payload["hint"]


def test_scalar_validators_still_honest() -> None:
    mcp = _server()
    search = mcp._tool_manager.get_tool("search")
    payload = _call(search, {"query": "Массив", "limit": "пять"}).structured_content
    assert payload["ok"] is False
    assert "JSON-числом" in payload["error"]
    payload = _call(search, {"query": "Массив", "kind": "мусор"}).structured_content
    assert payload["ok"] is False
    assert "Неизвестный kind" in payload["error"]
    # unknown arguments are refused by the framework schema (extra=forbid);
    # the transport turns this into the Russian "Неизвестные аргументы" envelope
    sql = mcp._tool_manager.get_tool("sql")
    with pytest.raises(ToolError, match="Extra inputs are not permitted"):
        _call(sql, {"query": "SELECT 1", "limit": "5"})


def test_plain_strings_pass_through_untouched(tmp_path: Any) -> None:
    path = tmp_path / "feedback.jsonl"
    mcp = _server(feedback_path=path)
    tool = mcp._tool_manager.get_tool("feedback")
    payload = _call(tool, {
        "message": "r214 plain",
        "query": "обычный текст без json",
        "expected": "[обычный, не json]"[:10],
    }).structured_content
    assert payload["ok"] is True
    assert payload["query"] == "обычный текст без json"