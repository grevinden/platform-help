"""MCP-level contract: structuredContent for all tools and real is_error for sql."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from mcp.server.mcpserver.exceptions import ResourceNotFoundError

from platform_help.search import Searcher
from platform_help.server import (
    INSTRUCTIONS,
    RussianTransportErrorsMiddleware,
    create_server,
)


def _server(sql_result: Any, **kwargs: Any) -> Any:
    searcher = object.__new__(Searcher)
    searcher.versions = ["8.3.27.2490"]
    searcher.manifest = {}
    searcher.sql = lambda query: sql_result(query) if callable(sql_result) else sql_result
    return create_server(searcher, **kwargs)


def _call(tool: Any, arguments: dict[str, Any]) -> Any:
    return asyncio.run(tool.run(arguments, None, convert_result=True))


def test_all_tools_advertise_structured_output() -> None:
    mcp = _server({"ok": True, "rows": [], "count": 0, "truncated": False})
    tools = {t.name: t for t in mcp._tool_manager.list_tools()}
    assert set(tools) == {"search", "object", "graph", "sql", "feedback", "feedback_list"}
    for name, tool in tools.items():
        assert tool.fn_metadata.output_schema is not None, name


def test_feedback_writes_jsonl_and_confirms(tmp_path: Any) -> None:
    path = tmp_path / "feedback.jsonl"
    mcp = _server({}, feedback_path=path)
    result = _call(mcp._tool_manager.get_tool("feedback"), {
        "message": "search вернул чужого владельца",
        "category": "wrong_answer",
        "tool": "search",
        "query": "НайтиСтроки",
        "expected": "ТаблицаЗначений.НайтиСтроки",
        "severity": "high",
    })
    assert result.is_error is False
    body = result.structured_content
    assert body["ok"] is True and body["saved"] is True
    assert body["path"] == "feedback.jsonl"
    assert body["category"] == "wrong_answer" and body["severity"] == "high"
    assert json.loads(result.content[0].text) == body
    lines = path.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 1
    record = json.loads(lines[0])
    assert record["message"] == "search вернул чужого владельца"
    assert record["query"] == "НайтиСтроки"
    assert record["expected"] == "ТаблицаЗначений.НайтиСтроки"
    assert record["tool"] == "search" and record["id"].startswith("fb-")
    assert record["created_at"].endswith("+00:00")


def test_feedback_appends_and_rejects_bad_arguments(tmp_path: Any) -> None:
    path = tmp_path / "feedback.jsonl"
    mcp = _server({}, feedback_path=path)
    tool = mcp._tool_manager.get_tool("feedback")
    assert tool.parameters["required"] == ["message"]
    first = _call(tool, {"message": "первый отзыв"})
    assert first.is_error is False
    second = _call(tool, {"message": "второй отзыв", "category": "idea"})
    assert second.is_error is False
    assert len(path.read_text(encoding="utf-8").strip().splitlines()) == 2
    bad = _call(tool, {"message": ["список вместо строки"]})
    assert bad.is_error is True
    assert bad.structured_content["ok"] is False
    assert "Аргумент message должен быть строкой" in bad.structured_content["error"]
    unknown = _call(tool, {"message": "тест", "category": "unknown"})
    assert unknown.is_error is True
    assert "wrong_answer" in unknown.structured_content["hint"]
    assert len(path.read_text(encoding="utf-8").strip().splitlines()) == 2


def test_feedback_deduplicates_and_list_shows_saved(tmp_path: Any) -> None:
    path = tmp_path / "feedback.jsonl"
    mcp = _server({}, feedback_path=path)
    fb = mcp._tool_manager.get_tool("feedback")
    lst = mcp._tool_manager.get_tool("feedback_list")
    args = {"message": "одинаковая жалоба", "category": "wrong_answer", "query": "НайтиСтроки"}
    first = _call(fb, args)
    second = _call(fb, args)
    assert first.structured_content["saved"] is True
    assert second.structured_content["saved"] is False
    assert second.structured_content["duplicate"] is True
    assert second.structured_content["id"] == first.structured_content["id"]
    assert len(path.read_text(encoding="utf-8").strip().splitlines()) == 1
    forced = _call(fb, dict(args, dedup=False))
    assert forced.structured_content["saved"] is True
    listed = _call(lst, {"limit": 5})
    assert listed.is_error is False
    body = listed.structured_content
    assert body["count"] == 2 and len(body["items"]) == 2
    assert body["order"] == "newest_first"
    # newest-first: the forced (later) record comes first
    assert body["items"][0]["message"] == "одинаковая жалоба"
    assert body["path"] == "feedback.jsonl"


def test_instructions_advertise_feedback() -> None:
    assert "ОБРАТНАЯ СВЯЗЬ" in INSTRUCTIONS
    assert "feedback(message" in INSTRUCTIONS
    assert "feedback_list" in INSTRUCTIONS
    assert "duplicate:true" in INSTRUCTIONS
    assert "wrong_answer" in INSTRUCTIONS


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
    # took_ms is now uniform across all four tools (R108/F7).
    body = dict(result.structured_content)
    assert isinstance(body.pop("took_ms"), (int, float))
    assert body == payload
    text = json.loads(result.content[0].text)
    assert isinstance(text.pop("took_ms"), (int, float))
    assert text == payload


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
    body = dict(result.structured_content)
    assert isinstance(body.pop("took_ms"), (int, float))
    assert body == expected
    text = json.loads(result.content[0].text)
    assert isinstance(text.pop("took_ms"), (int, float))
    assert text == expected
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



def test_tool_argument_validation_is_russian_and_structured() -> None:
    mcp = _server({"ok": True, "rows": [], "count": 0, "truncated": False})
    cases = (
        ("search", {"query": ""}, "Пустой"),
        ("search", {"query": "ТаблицаЗначений", "kind": "bogus"}, "kind"),
        ("object", {"name": ""}, "Пустое"),
        ("sql", {"query": ""}, "Пустой"),
        ("graph", {"mode": "bogus"}, "mode"),
        ("graph", {"mode": "neighbors", "name": "X", "direction": "sideways"}, "direction"),
    )
    for name, args, needle in cases:
        result = _call(mcp._tool_manager.get_tool(name), args)
        assert result.is_error is True, (name, args)
        payload = result.structured_content
        assert payload is not None and payload["ok"] is False, (name, payload)
        assert needle in payload["error"], (name, payload)
        assert json.loads(result.content[0].text) == payload


def test_search_positive_results_are_cached() -> None:
    searcher = object.__new__(Searcher)
    searcher.versions = ["8.3.27.2490"]
    searcher._cache_lock = __import__("threading").RLock()
    searcher._db_lock = __import__("threading").RLock()
    searcher._miss_cache = {}
    searcher._positive_cache = {}
    calls: list[str] = []

    def collect(query: str, **_: Any) -> tuple[dict, dict]:
        calls.append(query)
        return {"r1": SimpleNamespace(id="r1", score=1.0, sources={"exact": 0.1})}, {}

    searcher._collect = collect
    searcher._load_cards = lambda ids: {
        "r1": {"id": "r1", "name": "ТаблицаЗначений", "kind": "type", "canonical_id": "k1", "version": "8.3.27.2490", "versions": ["8.3.27.2490"]}
    }
    searcher._apply_colbert = lambda *a, **kw: None
    searcher._graph_boost = lambda *a, **kw: None
    searcher._rerank = lambda *a, **kw: "disabled"
    first = searcher.search("ТаблицаЗначений НайтиСтроки", limit=3)
    second = searcher.search("ТаблицаЗначений НайтиСтроки", limit=3)
    assert first["results"] and second["results"] == first["results"]
    assert "served_from_cache" not in first
    assert second["served_from_cache"] is True
    assert second["took_ms"]["total"] <= first["took_ms"]["total"]
    assert len(calls) == 1



def test_overloaded_method_hint_is_data_driven() -> None:
    searcher = object.__new__(Searcher)
    searcher.versions = ["8.3.27.2490"]
    searcher._cache_lock = __import__("threading").RLock()
    searcher._db_lock = __import__("threading").RLock()
    searcher._miss_cache = {}
    searcher._positive_cache = {}
    hits = {
        f"r{i}": SimpleNamespace(id=f"r{i}", score=1.0 - i / 10, sources={"exact": 0.1})
        for i in range(3)
    }
    searcher._collect = lambda query, **kw: (hits, {})
    searcher._load_cards = lambda ids: {
        f"r{i}": {
            "id": f"r{i}", "name": "Записать", "kind": "method", "canonical_id": f"k{i}",
            "type_name": f"Тип{i}", "version": "8.3.27.2490", "versions": ["8.3.27.2490"],
        }
        for i in range(3)
    }
    searcher._apply_colbert = lambda *a, **kw: None
    searcher._graph_boost = lambda *a, **kw: None
    searcher._rerank = lambda *a, **kw: "disabled"
    result = searcher.search("как записать документ", limit=5)
    assert result["overloaded"][0]["name"] == "Записать"
    assert len(result["overloaded"][0]["owners"]) == 3
    assert "Владельца" in result["hint"] or "владельца" in result["hint"]


def test_path_reports_auto_resolution() -> None:
    searcher = object.__new__(Searcher)
    searcher._cache_lock = __import__("threading").RLock()
    searcher._db_lock = __import__("threading").RLock()
    searcher._find_object = lambda name, **kw: (
        [{"id": "card:2", "name": "Синий"}] if name == "B" else [{"id": "card:1", "name": "A"}]
    )
    searcher._adjacent_edges = lambda record: []
    result = searcher.path("A", "B")
    assert result["auto_resolved"] == ["target"]
    assert result["resolved"]["target"] == {"query": "B", "name": "Синий", "exact": False}


def test_method_intent_ranks_methods_above_properties() -> None:
    searcher = object.__new__(Searcher)
    searcher.versions = ["8.3.27.2490"]
    searcher._cache_lock = __import__("threading").RLock()
    searcher._db_lock = __import__("threading").RLock()
    searcher._miss_cache = {}
    searcher._positive_cache = {}
    hits = {
        "m1": SimpleNamespace(id="m1", score=0.2, sources={"exact": 0.1}),
        "p1": SimpleNamespace(id="p1", score=0.9, sources={"exact": 0.1}),
    }
    searcher._collect = lambda query, **kw: (hits, {})
    searcher._load_cards = lambda ids: {
        "m1": {
            "id": "m1", "name": "Получить", "kind": "method", "canonical_id": "km",
            "type_name": "РегистрНакопления", "version": "8.3.27.2490",
            "versions": ["8.3.27.2490"],
        },
        "p1": {
            "id": "p1", "name": "ОбменДанными", "kind": "property", "canonical_id": "kp",
            "type_name": "РегистрНакопления", "version": "8.3.27.2490",
            "versions": ["8.3.27.2490"],
        },
    }
    searcher._apply_colbert = lambda *a, **kw: None
    searcher._graph_boost = lambda *a, **kw: None
    searcher._rerank = lambda *a, **kw: "disabled"
    assert searcher.search("методы регистра накопления", limit=5)["results"][0]["kind"] == "method"
    assert searcher.search("свойства регистра накопления", limit=5)["results"][0]["kind"] == "property"


def test_method_intent_loads_low_ranked_methods() -> None:
    searcher = object.__new__(Searcher)
    searcher.versions = ["8.3.27.2490"]
    searcher._cache_lock = __import__("threading").RLock()
    searcher._db_lock = __import__("threading").RLock()
    searcher._miss_cache = {}
    searcher._positive_cache = {}
    hits = {
        f"r{i}": SimpleNamespace(id=f"r{i}", score=1.0 - i / 200, sources={"exact": 0.1})
        for i in range(100)
    }
    searcher._collect = lambda query, **kw: (hits, {})

    def load(ids: Any) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for i in range(100):
            rid = f"r{i}"
            if rid not in ids:
                continue
            out[rid] = {
                "id": rid,
                "name": "Получить" if i == 90 else f"Свойство{i}",
                "kind": "method" if i == 90 else "property",
                "canonical_id": f"k{i}",
                "version": "8.3.27.2490",
                "versions": ["8.3.27.2490"],
            }
        return out

    searcher._load_cards = load
    searcher._apply_colbert = lambda *a, **kw: None
    searcher._graph_boost = lambda *a, **kw: None
    searcher._rerank = lambda *a, **kw: "disabled"
    result = searcher.search("методы регистра накопления", limit=3)
    assert result["results"][0]["kind"] == "method"

def test_search_cache_meta_follows_current_request_limit() -> None:
    searcher = object.__new__(Searcher)
    searcher.versions = ["8.3.27.2490"]
    searcher._cache_lock = __import__("threading").RLock()
    searcher._db_lock = __import__("threading").RLock()
    searcher._miss_cache = {}
    searcher._positive_cache = {}
    searcher._collect = lambda query, **kw: (
        {"r1": SimpleNamespace(id="r1", score=0.5, sources={"exact": 0.1})}, {},
    )
    searcher._load_cards = lambda ids: {
        "r1": {
            "id": "r1", "name": "НайтиСтроки", "kind": "method",
            "canonical_id": "kn", "type_name": "ТаблицаЗначений",
            "version": "8.3.27.2490", "versions": ["8.3.27.2490"],
        }
    }
    searcher._group = lambda hits: [{"name": "НайтиСтроки", "kind": "method", "type_name": "ТаблицаЗначений"}]
    searcher._apply_colbert = lambda *a, **kw: None
    searcher._graph_boost = lambda *a, **kw: None
    searcher._rerank = lambda *a, **kw: "disabled"

    first = searcher.search("поиск строк", limit=80000)
    assert first["truncated"] is True and "limit=80000" in first["note"]
    second = searcher.search("поиск строк", limit=50)
    assert second["truncated"] is False and "note" not in second
    third = searcher.search("поиск строк", limit=61)
    assert third["truncated"] is True and "limit=61" in third["note"] and "80000" not in third["note"]

    searcher._collect = lambda query, **kw: ({}, {})
    searcher._suggest = lambda query, limit=5: []
    miss1 = searcher.search("другой запрос без совпадений", limit=80000)
    assert miss1["results"] == [] and "limit=80000" in miss1["note"]
    miss2 = searcher.search("другой запрос без совпадений", limit=50)
    assert miss2["results"] == [] and miss2["truncated"] is False and "note" not in miss2
    miss3 = searcher.search("другой запрос без совпадений", limit=99)
    assert "limit=99" in miss3["note"] and "80000" not in miss3["note"]

    negative = searcher.search("поиск строк", limit=-5)
    assert "limit=-5" in negative["hint"]


def test_wrong_type_arguments_stay_in_russian_contract() -> None:
    searcher = object.__new__(Searcher)
    searcher.versions = ["8.3.27.2490"]
    searcher.manifest = {}
    searcher.search = lambda query, **kw: {"query": query, "results": [], "versions": []}
    searcher.object = lambda name, version=None: {"name": name, "found": False}
    def fake_sql(query):
        if not str(query).upper().startswith(("SELECT", "INFO", "SHOW", "RETURN")):
            return {
                "ok": False, "is_error": True,
                "error": "Разрешены только read-only запросы: SELECT/INFO/SHOW/RETURN.",
                "rows": [], "count": 0, "truncated": False,
            }
        return {"ok": True, "rows": [], "count": 0, "truncated": False, "query": query}

    searcher.sql = fake_sql
    searcher.neighbors = lambda *a, **kw: {"edges": []}
    mcp = create_server(searcher)

    r = _call(mcp._tool_manager.get_tool("search"), {"query": "ТаблицаЗначений", "limit": None})
    assert r.is_error is False and r.structured_content is not None
    assert r.structured_content["ok"] is True

    # Numbers are no longer coerced into names (audit R56 / fb-f2b65e0827e7).
    r = _call(mcp._tool_manager.get_tool("object"), {"name": 12345})
    assert r.is_error is True and "должен быть строкой" in r.structured_content["error"]

    r = _call(mcp._tool_manager.get_tool("sql"), {"query": 42})
    # A non-SQL scalar is a Russian type error with rows/count, not pydantic
    # text and not the read-only guard (audit R54 / fb-14bc14fbe698).
    assert r.is_error is True and r.structured_content["rows"] == []
    assert r.structured_content["count"] == 0 and "строкой" in r.structured_content["error"]

    r = _call(mcp._tool_manager.get_tool("graph"), {"mode": "neighbors", "name": 77, "limit": None})
    assert r.is_error is True and "Аргумент name" in r.structured_content["error"]


def test_output_schemas_cover_real_payload_keys() -> None:
    mcp = _server({"ok": True, "rows": [], "count": 0, "truncated": False})
    tools = {t.name: t for t in mcp._tool_manager.list_tools()}
    search = set(tools["search"].fn_metadata.output_schema["properties"])
    assert {"ok", "query", "results", "versions", "available_versions", "hint", "truncated"} <= search
    obj = set(tools["object"].fn_metadata.output_schema["properties"])
    assert {"found", "object", "members", "types", "changed", "version_note", "parent_found",
            "member_suggestions", "suggestions", "hint", "alias_used", "alias_of", "ambiguous"} <= obj
    gr = set(tools["graph"].fn_metadata.output_schema["properties"])
    assert {"ok", "found", "object", "edges", "similar", "path", "length", "total_edges",
            "truncated", "relations_scanned", "hint", "source", "target", "name",
            "suggestions", "parent_found", "member_suggestions",
            "member_suggestions_names"} <= gr
    fb = set(tools["feedback"].fn_metadata.output_schema["properties"])
    # Validation answers really do return allowed_* and is_error (audit R51 /
    # fb-5952180eafa3): the outputSchema must declare every actual field.
    assert {"allowed_categories", "allowed_severities", "allowed_tools", "is_error"} <= fb


def test_path_miss_returns_structured_russian_result() -> None:
    class FakeSearcher:
        versions = ["8.3.27.2490"]
        def path(self, source, target):
            return {
                "found": False,
                "resolved": {"source": {"query": source, "name": "Не то", "exact": False}, "target": None},
                "auto_resolved": ["source"],
                "suggestions": {"source": [], "target": ["ТаблицаЗначений"]},
                "hint": "Укажите точные имена/ID объектов из результатов search().",
            }
    mcp = create_server(FakeSearcher())  # type: ignore[arg-type]
    result = _call(mcp._tool_manager.get_tool("graph"), {"mode": "path", "source": "НечтоНесуществующееXYZ", "target": "ТаблицаЗначений"})
    assert result.is_error is False, result
    assert result.structured_content is not None
    assert result.structured_content.get("found") is False
    # When not resolved, source/target may be omitted (avoids null in object-typed schema).
    if "source" in result.structured_content:
        assert result.structured_content.get("source") is None or isinstance(result.structured_content.get("source"), dict)
    if "target" in result.structured_content:
        assert result.structured_content.get("target") is None or isinstance(result.structured_content.get("target"), dict)


def test_collection_arguments_are_russian_structured_errors() -> None:
    mcp = _server({"ok": True, "rows": [], "count": 0, "truncated": False})
    for name, args in (
        ("search", {"query": ["ТаблицаЗначений"]}),
        ("object", {"name": {"value": "ТаблицаЗначений"}}),
        ("sql", {"query": ["SELECT 1"]}),
        ("graph", {"mode": "neighbors", "name": ["ТаблицаЗначений"]}),
    ):
        result = _call(mcp._tool_manager.get_tool(name), args)
        assert result.is_error is True, name
        assert result.structured_content["ok"] is False, name
        # Single contract (audit R56 / fb-f2b65e0827e7): every string argument
        # rejects non-strings with the same Russian type error.
        assert "должен быть строкой" in result.structured_content["error"], name
        if name == "sql":
            assert result.structured_content["rows"] == []
            assert result.structured_content["count"] == 0


def test_input_schemas_are_typed_with_descriptions_enums_defaults() -> None:
    mcp = _server({"ok": True, "rows": [], "count": 0, "truncated": False})
    from platform_help.server import GRAPH_DIRECTIONS, GRAPH_MODES, SEARCH_KINDS
    from platform_help.store import EDGE_TABLES

    tools = {t.name: t for t in mcp._tool_manager.list_tools()}
    props = {n: t.parameters["properties"] for n, t in tools.items()}
    assert tools["search"].parameters["required"] == ["query"]
    assert tools["object"].parameters["required"] == ["name"]
    assert tools["sql"].parameters["required"] == ["query"]
    for tname, ps in props.items():
        for pname, p in ps.items():
            assert p.get("description"), (tname, pname)
            assert p.get("type") or p.get("anyOf"), (tname, pname)
    # Required parameters carry no default in the advertised schema.
    assert "default" not in props["search"]["query"]
    assert "default" not in props["object"]["name"]
    assert "default" not in props["sql"]["query"]
    # Enums mirror the runtime constants.
    mode_props = props["graph"]["mode"]
    mode_variants = mode_props["anyOf"]
    assert any(v.get("enum") == list(GRAPH_MODES) for v in mode_variants), mode_variants
    assert {"type": "null"} in mode_variants, mode_variants
    assert props["graph"]["direction"]["enum"] == list(GRAPH_DIRECTIONS)
    assert sorted(EDGE_TABLES) in [v.get("enum") for v in props["graph"]["relation"]["anyOf"]]
    assert list(SEARCH_KINDS) in [v.get("enum") for v in props["search"]["kind"]["anyOf"]]
    assert ["8.3.27.2490"] in [v.get("enum") for v in props["search"]["version"]["anyOf"]]
    assert ["8.3.27.2490"] in [v.get("enum") for v in props["object"]["version"]["anyOf"]]
    # Integer parameters are bounded and defaults match the function signatures.
    # limit is a soft knob: 0/>50 are explained at runtime, not rejected by schema.
    assert "minimum" not in props["search"]["limit"]
    assert "maximum" not in props["search"]["limit"]
    assert "урезается" in props["search"]["limit"]["description"]
    assert "maximum" not in props["graph"]["limit"]  # жёсткого среза у graph нет
    for pname in ("name", "source", "target", "query"):
        variants = props["graph"][pname]["anyOf"]
        assert {"type": "string"} in variants and {"type": "null"} in variants, pname
    assert props["search"]["limit"]["default"] == 8
    assert props["graph"]["limit"]["default"] == 20
    assert mode_props["default"] is None
    assert "Не задан — neighbors" in mode_props["description"]
    assert props["graph"]["direction"]["default"] == "both"


def test_schema_advises_but_runtime_keeps_russian_errors() -> None:
    # Values outside the advertised enums must not be rejected by pydantic in
    # English: the tools validate themselves and answer in Russian with
    # isError, while non-enum version stays a working (lenient) filter.
    searcher = object.__new__(Searcher)
    searcher.versions = ["8.3.27.2490"]
    searcher.manifest = {}
    searcher.search = lambda query, **kw: {"query": query, "results": [], "versions": ["8.3.27.2490"]}
    searcher.neighbors = lambda *a, **kw: {"edges": [], "total_edges": 0}
    mcp = create_server(searcher)
    r = _call(mcp._tool_manager.get_tool("search"), {"query": "ТЗ", "kind": "кот"})
    assert r.is_error is True and "kind" in r.structured_content["error"]
    assert any("\u0410" <= ch <= "\u044f" for ch in r.structured_content["error"])
    r = _call(mcp._tool_manager.get_tool("graph"), {"mode": "прыг", "name": "ТаблицаЗначений"})
    assert r.is_error is True and "Неизвестный mode" in r.structured_content["error"]
    r = _call(mcp._tool_manager.get_tool("search"), {"query": "ТЗ", "version": "9.9.9"})
    assert r.is_error is False and r.structured_content["ok"] is True

def test_version_schema_allows_unknown_version_for_version_note() -> None:
    mcp = _server({"ok": True, "rows": [], "count": 0, "truncated": False})
    tools = {t.name: t for t in mcp._tool_manager.list_tools()}
    for name in ("search", "object"):
        variants = tools[name].parameters["properties"]["version"].get("anyOf", [])
        strings = [v for v in variants if v.get("type") == "string"]
        assert any("enum" not in v for v in strings), name

def test_feedback_path_is_logical_not_absolute(tmp_path: Any, monkeypatch: Any) -> None:
    # R79 / fb-794e84571def: internal absolute paths must not leak to agents.
    monkeypatch.chdir(tmp_path)
    mcp = _server({}, feedback_path="relative_feedback.jsonl")
    result = _call(mcp._tool_manager.get_tool("feedback"), {"message": "путь"})
    body = result.structured_content
    assert body["saved"] is True
    assert body["path"] == "relative_feedback.jsonl"
    assert "/" not in body["path"]
    listed = _call(mcp._tool_manager.get_tool("feedback_list"), {"limit": 5})
    assert listed.structured_content["path"] == body["path"]
    dup = _call(mcp._tool_manager.get_tool("feedback"), {"message": "путь"})
    assert dup.structured_content["duplicate"] is True
    assert dup.structured_content["path"] == "relative_feedback.jsonl"


def test_sql_warns_on_uppercase_in_out_but_not_on_membership() -> None:
    def sql_result(_query: str) -> dict[str, Any]:
        return {"ok": True, "rows": [{}], "count": 1, "truncated": False}

    mcp = _server(sql_result)
    tool = mcp._tool_manager.get_tool("sql")
    res = _call(tool, {"query": "SELECT IN, OUT FROM has_method LIMIT 2"})
    assert "заглавные" in res.structured_content["note"].lower()
    res2 = _call(tool, {"query": "SELECT name FROM card WHERE kind IN ('type') LIMIT 2"})
    assert "note" not in res2.structured_content or "заглавные" not in str(res2.structured_content.get("note", "")).lower()
    res3 = _call(tool, {"query": "SELECT name FROM card WHERE name = 'print IN out' LIMIT 2"})
    assert "note" not in res3.structured_content or "заглавные" not in str(res3.structured_content.get("note", "")).lower()
    # 'x' IN kind is the membership operator, not a field: no warning (R50).
    res4 = _call(tool, {"query": "SELECT kind FROM card WHERE 'type' IN kind LIMIT 1"})
    assert "note" not in res4.structured_content or "заглавные" not in str(res4.structured_content.get("note", "")).lower()
    res5 = _call(tool, {"query": "SELECT 'a' IN kind AS hit FROM card LIMIT 1"})
    assert "note" not in res5.structured_content or "заглавные" not in str(res5.structured_content.get("note", "")).lower()


def test_empty_version_string_is_rejected_russian(tmp_path: Any) -> None:
    searcher = object.__new__(Searcher)
    searcher.versions = ["8.3.27.2490"]
    searcher.manifest = {}
    searcher.search = lambda query, **kw: {
        "query": query, "results": [], "versions": ["8.3.27.2490"],
    }
    searcher.object = lambda name, version=None: {"found": True, "name": name}
    mcp = create_server(searcher)
    bad = _call(mcp._tool_manager.get_tool("search"), {"query": "ТЗ", "version": ""})
    assert bad.is_error is True
    assert "пустой строкой" in bad.structured_content["error"]
    assert "8.3.27.2490" in bad.structured_content["hint"]
    bad_o = _call(mcp._tool_manager.get_tool("object"), {"name": "ТЗ", "version": "  "})
    assert bad_o.is_error is True
    assert "пустой строкой" in bad_o.structured_content["error"]


def test_feedback_result_schema_advertises_record_fields() -> None:
    mcp = _server({})
    tool = mcp._tool_manager.get_tool("feedback")
    props = tool.fn_metadata.output_schema.get("properties", tool.fn_metadata.output_schema)
    for field in ("created_at", "server_version", "id", "saved"):
        assert field in str(props)


def test_middleware_rewrites_unknown_session_404_to_russian() -> None:
    from starlette.applications import Starlette
    from starlette.responses import PlainTextResponse
    from starlette.routing import Route
    from starlette.testclient import TestClient

    from platform_help.server import RussianTransportErrorsMiddleware

    async def not_found(request):
        return PlainTextResponse("Session not found", status_code=404)

    app = Starlette(routes=[Route("/mcp", not_found, methods=["POST"])])
    app.add_middleware(RussianTransportErrorsMiddleware, path="/mcp")
    client = TestClient(app)
    res = client.post(
        "/mcp", json={"jsonrpc": "2.0", "id": 1, "method": "tools/list"},
        headers={"mcp-session-id": "stale-session"},
    )
    assert res.status_code == 404
    assert "не найдена или истекла" in res.json()["error"]["message"]


def test_unknown_arguments_are_rejected_with_russian_error() -> None:
    searcher = object.__new__(Searcher)
    searcher.versions = ["8.3.27.2490"]
    searcher.manifest = {}
    searcher.search = lambda query, **kw: {
        "query": query, "results": [], "versions": ["8.3.27.2490"],
    }
    mcp = create_server(searcher)
    bad = asyncio.run(mcp.call_tool("search", {"query": "ТЗ", "kindd": "method"}))
    assert bad.is_error is True
    # The error names the offending argument and lists allowed ones
    # (audit R52 / fb-74d73781b317).
    assert "Неизвестн" in bad.structured_content["error"]
    assert "kindd" in bad.structured_content["error"]
    assert "query" in bad.structured_content["hint"]
    good = asyncio.run(mcp.call_tool("search", {"query": "ТЗ"}))
    assert good.is_error is False


def test_non_numeric_limit_is_rejected_not_defaulted() -> None:
    # A malformed limit must not silently fall back to the default
    # (audit R53 / fb-2d4e0cc90d79).
    searcher = object.__new__(Searcher)
    searcher.versions = ["8.3.27.2490"]
    searcher.manifest = {}
    searcher.search = lambda query, **kw: {
        "query": query, "results": [], "versions": ["8.3.27.2490"],
    }
    mcp = create_server(searcher)
    bad = asyncio.run(mcp.call_tool("search", {"query": "Сообщить", "limit": "abc"}))
    assert bad.is_error is True
    assert "JSON-числом" in bad.structured_content["error"]
    assert "abc" in bad.structured_content["error"]
    # Numeric strings are rejected too: the contract advertises type integer
    # and 'scalars are not silently converted' (audit R59 / fb-5c4c5e13f716).
    numeric_str = asyncio.run(mcp.call_tool("search", {"query": "Сообщить", "limit": "3"}))
    assert numeric_str.is_error is True
    assert "Строковые числа" in numeric_str.structured_content["error"]
    ok = asyncio.run(mcp.call_tool("search", {"query": "Сообщить", "limit": 3}))
    assert ok.is_error is False


def test_graph_notes_every_ignored_argument_per_mode() -> None:
    # fb-70138251809b: neighbors must announce the dropped query, like the
    # other modes already do.
    searcher = object.__new__(Searcher)
    searcher.versions = ["8.3.27.2490"]
    searcher.manifest = {}
    searcher.neighbors = lambda name, *, direction="both", relation=None, limit=20: {
        "found": True, "object": {"name": name}, "edges": [], "total_edges": 0,
    }
    searcher.similar = lambda name, limit=10: {
        "found": True, "object": {"name": name}, "similar": [],
    }
    searcher.path = lambda source, target, *, direction="both": {
        "found": True, "path": [],
    }
    mcp = create_server(searcher)
    r = asyncio.run(mcp.call_tool("graph", {"mode": "neighbors", "name": "Массив", "query": "x"}))
    assert "проигнорирован" in r.structured_content["note"]
    r2 = asyncio.run(mcp.call_tool("graph", {"mode": "neighbors", "name": "Массив"}))
    assert "проигнорирован" not in (r2.structured_content.get("note") or "")
    r3 = asyncio.run(mcp.call_tool("graph", {"mode": "similar", "name": "СокрЛП", "query": "y"}))
    assert "query" in r3.structured_content["note"] and "проигнорированы" in r3.structured_content["note"]
    r4 = asyncio.run(mcp.call_tool("graph", {"mode": "path", "source": "А", "target": "Б", "query": "z"}))
    assert "проигнорирован" in r4.structured_content["note"]


def test_graph_registry_names_every_ignored_argument() -> None:
    # fb-fc3c15931dc8: one applicability registry, every mode, every ignored arg.
    searcher = object.__new__(Searcher)
    searcher.versions = ["8.3.27.2490"]
    searcher.manifest = {}
    searcher.neighbors = lambda name, *, direction="both", relation=None, limit=20: {
        "found": True, "object": {"name": name}, "edges": [], "total_edges": 0,
    }
    searcher.path = lambda source, target, *, direction="both": {"found": True, "path": []}
    searcher.edges = lambda query, *, limit=20, relation=None: {
        "found": True, "edges": [], "total_edges": 0,
    }
    mcp = create_server(searcher)
    r = asyncio.run(mcp.call_tool(
        "graph", {"mode": "neighbors", "name": "ТаблицаЗначений", "source": "X", "target": "Y"}
    ))
    note = r.structured_content["note"]
    assert "source" in note and "target" in note and "проигнорированы" in note
    r2 = asyncio.run(mcp.call_tool(
        "graph", {"mode": "path", "source": "А", "target": "Б", "name": "Лишнее", "relation": "has_method"}
    ))
    note2 = r2.structured_content["note"]
    assert "name" in note2 and "relation" in note2
    r3 = asyncio.run(mcp.call_tool(
        "graph", {"mode": "edges", "query": "кто возвращает", "name": "Лишнее", "direction": "in"}
    ))
    note3 = r3.structured_content["note"]
    assert "name" in note3 and "direction" in note3
    r4 = asyncio.run(mcp.call_tool("graph", {"mode": "neighbors", "name": "Массив", "limit": 3}))
    assert "проигнорированы" not in (r4.structured_content.get("note") or "")


def test_sql_select_star_from_card_warns_about_internals() -> None:
    mcp = _server({"ok": True, "rows": [{}], "count": 1, "truncated": False})
    r = asyncio.run(mcp.call_tool("sql", {"query": "SELECT * FROM card LIMIT 1"}))
    assert "card_internals" in r.structured_content["note"]
    r2 = asyncio.run(mcp.call_tool("sql", {"query": "SELECT name FROM card LIMIT 1"}))
    assert "card_internals" not in (r2.structured_content.get("note") or "")


def test_sql_relation_table_count_notes_per_version_documents() -> None:
    # fb-11e5a62a6b21: raw count() over relation tables disagrees with
    # graph()/object() unless grouped by the other endpoint.
    mcp = _server({"ok": True, "rows": [{"n": 38}], "count": 1, "truncated": False})
    r = asyncio.run(mcp.call_tool("sql", {"query": "SELECT count(*) AS n FROM has_method WHERE in = card:x GROUP ALL"}))
    assert "документами на версию" in r.structured_content["note"]
    r2 = asyncio.run(mcp.call_tool("sql", {"query": "SELECT count() FROM (SELECT out FROM has_method WHERE in = card:x GROUP BY out)"}))
    assert "документами на версию" not in (r2.structured_content.get("note") or "")
    r3 = asyncio.run(mcp.call_tool("sql", {"query": "SELECT count(*) FROM card GROUP ALL"}))
    assert "документами на версию" not in (r3.structured_content.get("note") or "")


def test_warmup_heats_rerank_and_embedding() -> None:
    # fb-3cd53a16d130: serve startup preheats the services.
    calls = []

    class FakeEmbed:
        def rerank(self, query, candidates):
            calls.append(("rerank", query))
            return {"warmup:card": 0.5}

        def encode_hybrid(self, texts, *, batch_size=32):
            calls.append(("encode", texts[0]))
            return [object()]

    searcher = object.__new__(Searcher)
    searcher.embed = FakeEmbed()
    searcher.rerank_enabled = True
    assert searcher.warmup() == {"embedding": True, "rerank": True}
    assert [c[0] for c in calls] == ["rerank", "encode"]
    cold = object.__new__(Searcher)
    cold.embed = None
    assert cold.warmup() == {"embedding": False, "rerank": False}


def test_framework_validation_errors_are_russian() -> None:
    # resources/read without uri used to answer English 'Invalid request
    # parameters' (audit R53 / fb-8e4a3e1ee898).
    from pydantic import ValidationError

    from platform_help.server import _RussianValidationErrors

    class Ctx:
        method = "resources/read"

    async def boom(_ctx):
        raise ValidationError.from_exception_data(
            "ReadResourceRequest",
            [{"type": "missing", "loc": ("uri",), "msg": "Field required", "input": {}}],
        )

    mw = _RussianValidationErrors()
    try:
        asyncio.run(mw(Ctx(), boom))
        raise AssertionError("MCPError expected")
    except Exception as exc:  # noqa: BLE001 - asserting the exact mapping
        assert type(exc).__name__ == "MCPError"
        assert "Недопустимые параметры метода resources/read" in str(exc.message)
        assert "uri" in str(exc.message)


def test_diagnostic_contract_is_visible_to_mcp_clients() -> None:
    mcp = _server({"ok": True, "rows": [], "count": 0, "truncated": False})
    tools = {t.name: t for t in mcp._tool_manager.list_tools()}
    assert "force_lexical" in tools["search"].parameters["properties"]
    schema = mcp._resource_manager._resources["help://schema"].fn()
    for field in ("aka", "iter_element_types", "property_types", "description", "version"):
        assert field in schema["card"]
    # SurrealDB does not store NONE values; the resource lists the full real
    # field set plus a separate internals section (audit R50 / fb-a90933301a06,
    # completed in R52 / fb-b2c97703f13a).
    for field in ("examples", "see_also", "is_readonly", "source"):
        assert field in schema["card"]
    for field in ("embedding", "sparse_values", "name_words"):
        assert field in schema["card_internals"]
    assert "null" in schema["note"]
    assert "aka" in schema["note"]

    sql_mcp = _server({
        "ok": True, "rows": [{"a": None, "b": None}], "count": 1, "truncated": False,
    })
    res = _call(
        sql_mcp._tool_manager.get_tool("sql"),
        {"query": "SELECT IN.name AS a, OUT.name AS b FROM returns_type LIMIT 2"},
    )
    assert "in.name" in res.structured_content["note"]


def test_feedback_list_clamps_limit_with_note(tmp_path: Any) -> None:
    path = tmp_path / "feedback.jsonl"
    mcp = _server({}, feedback_path=path)
    fb = mcp._tool_manager.get_tool("feedback")
    for i in range(3):
        _call(fb, {"message": f"отзыв {i}", "dedup": False})
    listed = _call(mcp._tool_manager.get_tool("feedback_list"), {"limit": 51})
    body = listed.structured_content
    assert body["ok"] is True and body["total_stored"] == 3
    # Unified convention (audit R58 / fb-072a3c1d6354): limit < 1 is a
    # structured error in every tool, not an empty list with a hint.
    negative = _call(mcp._tool_manager.get_tool("feedback_list"), {"limit": -3})
    assert negative.is_error is True
    assert "limit=-3 недопустим" in negative.structured_content["error"]
    zero = _call(mcp._tool_manager.get_tool("feedback_list"), {"limit": 0})
    assert zero.is_error is True and "limit=0" in zero.structured_content["error"]
    assert body["count"] == 3
    # The clamp note only appears when the request actually exceeded the cap.
    assert "note" not in body or "50" in body["note"]
    # fb-c08889f4759c: the cap carries the same boolean marker as search().
    assert body["truncated"] is True
    small = _call(mcp._tool_manager.get_tool("feedback_list"), {"limit": 2})
    assert "truncated" not in small.structured_content
    schema = mcp._tool_manager.get_tool("feedback_list").parameters["properties"]["limit"]
    assert "minimum" not in schema and "maximum" not in schema


def test_feedback_tool_enum_covers_meta_tools() -> None:
    mcp = _server({}, feedback_path=Path("unused.jsonl"))
    tool = mcp._tool_manager.get_tool("feedback")
    enum = tool.parameters["properties"]["tool"]["enum"]
    assert "feedback_list" in enum and "feedback" in enum
    res = _call(tool, {"message": "проверка", "tool": "feedback_list"})
    assert res.is_error is False and res.structured_content["tool"] == "feedback_list"


def test_unknown_resource_error_is_russian() -> None:
    mcp = _server({})

    async def read() -> None:
        await mcp.read_resource("help://nonsense")

    try:
        asyncio.run(read())
    except ResourceNotFoundError as exc:
        assert "Неизвестный ресурс" in str(exc)
        assert "help://stats" in str(exc)
    else:  # pragma: no cover
        raise AssertionError("ResourceNotFoundError not raised")


def test_session_less_requests_get_russian_jsonrpc_error() -> None:
    from starlette.applications import Starlette
    from starlette.responses import PlainTextResponse
    from starlette.routing import Route
    from starlette.testclient import TestClient

    async def ok(request: Any) -> PlainTextResponse:
        return PlainTextResponse("ok")

    app = Starlette(routes=[Route("/mcp", ok, methods=["POST", "GET"])])
    app.add_middleware(RussianTransportErrorsMiddleware, path="/mcp")
    client = TestClient(app)
    bad = client.post("/mcp", json={"jsonrpc": "2.0", "id": 1, "method": "tools/list"})
    assert bad.status_code == 400
    assert "mcp-session-id" in bad.json()["error"]["message"]
    # initialize legitimately has no session yet.
    init = client.post("/mcp", json={"jsonrpc": "2.0", "id": 1, "method": "initialize"})
    assert init.status_code == 200 and init.text == "ok"
    with_sid = client.post(
        "/mcp",
        json={"jsonrpc": "2.0", "id": 1, "method": "tools/list"},
        headers={"mcp-session-id": "abc"},
    )
    assert with_sid.status_code == 200 and with_sid.text == "ok"


def test_malformed_json_32700_is_localized_on_http_400() -> None:
    # fb-d0d5a10601c1: the SDK answers a malformed body with an English -32700
    # over HTTP 400; the Russian contract must cover that status too.
    from starlette.applications import Starlette
    from starlette.responses import JSONResponse
    from starlette.routing import Route
    from starlette.testclient import TestClient

    async def parse_fail(request: Any) -> JSONResponse:
        return JSONResponse(
            {
                "jsonrpc": "2.0",
                "id": None,
                "error": {"code": -32700, "message": "Parse error: key must be a string at line 1 column 18"},
            },
            status_code=400,
        )

    app = Starlette(routes=[Route("/mcp", parse_fail, methods=["POST"])])
    app.add_middleware(RussianTransportErrorsMiddleware, path="/mcp")
    client = TestClient(app)
    r = client.post(
        "/mcp",
        content=b'{"jsonrpc":"2.0",broken',
        headers={"Content-Type": "application/json", "mcp-session-id": "abc"},
    )
    assert r.status_code == 400
    err = r.json()["error"]
    assert err["code"] == -32700
    assert "Ошибка разбора JSON" in err["message"]
    assert "Parse error" in err["data"]["error_raw"]


def test_sql_paren_in_gets_substring_semantics_note() -> None:
    # fb-e820fbc1c7c8: IN ('строка') is SurrealQL substring containment.
    mcp = _server({"ok": True, "rows": [{"name": "СокрЛ"}], "count": 1, "truncated": False})
    r = asyncio.run(mcp.call_tool("sql", {"query": "SELECT name FROM card WHERE name IN ('СокрЛП') LIMIT 5"}))
    assert r.is_error is not True
    assert "Containment" in r.structured_content["note"]
    plain = asyncio.run(mcp.call_tool("sql", {"query": "SELECT name FROM card LIMIT 1"}))
    assert "Containment" not in (plain.structured_content.get("note") or "")


def test_sql_non_string_query_reports_wrong_type() -> None:
    # fb-14bc14fbe698: the type problem must not hide behind the guard text.
    mcp = _server({"ok": True, "rows": [], "count": 0, "truncated": False})
    r = asyncio.run(mcp.call_tool("sql", {"query": 42}))
    assert r.is_error is True
    assert "строкой" in r.structured_content["error"]
    assert "int" in r.structured_content["error"]


def test_graph_similar_notes_ignored_params_and_neighbors_truncation() -> None:
    searcher = object.__new__(Searcher)
    searcher.versions = ["8.3.27.2490"]
    searcher.manifest = {}
    searcher.similar = lambda name, limit=10: {
        "found": True, "object": {"name": name}, "similar": [],
    }
    searcher.neighbors = lambda name, *, direction="both", relation=None, limit=20: {
        "found": True, "object": {"name": name},
        "edges": [{"relation": "has_method"}] * 20,
        "total_edges": 125, "truncated": True,
    }
    mcp = create_server(searcher)
    r = asyncio.run(mcp.call_tool("graph", {"mode": "similar", "name": "СокрЛП", "relation": "has_method"}))
    assert "проигнорированы" in r.structured_content["note"]
    r2 = asyncio.run(mcp.call_tool("graph", {"mode": "similar", "name": "СокрЛП"}))
    assert "проигнорированы" not in (r2.structured_content.get("note") or "")
    r3 = asyncio.run(mcp.call_tool("graph", {"mode": "neighbors", "name": "ТаблицаЗначений"}))
    assert "125" in r3.structured_content["note"]
    assert "limit" in r3.structured_content["note"]
    searcher.edges = lambda query, limit=20, relation=None: {
        "found": True, "query": query, "edges": [], "total_edges": 0,
    }
    r4 = asyncio.run(mcp.call_tool("graph", {"mode": "edges", "query": "пример", "direction": "in"}))
    assert "проигнорирован" in r4.structured_content["note"]
    r5 = asyncio.run(mcp.call_tool("graph", {"mode": "edges", "query": "пример"}))
    assert "проигнорирован" not in (r5.structured_content.get("note") or "")


def test_stats_resources_annotate_build_time_cache_snapshot() -> None:
    # fb-22370050faf0: manifest.cache is build-time and must be labeled.
    searcher = object.__new__(Searcher)
    searcher.versions = ["8.3.27.2490"]
    searcher.manifest = {"cache": {"hits": 1}}
    searcher.stats = lambda: {"cache": {"hits": 1}, "cards": 2}
    mcp = create_server(searcher)
    data = mcp._resource_manager._resources["help://stats"].fn()
    assert "cache_note" in data and "served_from_cache" in data["cache_note"]
    nested = object.__new__(Searcher)
    nested.versions = ["8.3.27.2490"]
    nested.manifest = {"cache": {"hits": 2}}
    nested.stats = lambda: {"manifest": {"cache": {"hits": 2}}, "cards": 2}
    nested_mcp = create_server(nested)
    nested_data = nested_mcp._resource_manager._resources["help://stats"].fn()
    assert "manifest_cache_note" in nested_data
    vdata = mcp._resource_manager._resources["help://versions"].fn()
    # fb-3568acc90f4b: versions answers only versions — cache telemetry was
    # dropped from this section (it stays labeled in help://stats).
    assert vdata["manifest"] == {}, vdata
    assert "manifest_note" not in vdata


def test_scalar_in_gets_containment_note() -> None:
    # fb-171f839ec5ad: 'x IN ...' is SurrealQL containment in both spellings,
    # and the docstring promises a note for each.
    ok = {"ok": True, "rows": [{"name": "СокрЛП"}], "count": 1, "truncated": False}
    mcp = _server(ok)
    tool = mcp._tool_manager.get_tool("sql")
    scalar = _call(tool, {"query": "SELECT name FROM card WHERE 'СокрЛ' IN 'СокрЛП' LIMIT 1"})
    assert scalar.is_error is False and "Containment" in scalar.structured_content["note"]
    paren = _call(tool, {"query": "SELECT name FROM card WHERE name IN ('СокрЛП') LIMIT 1"})
    assert "Containment" in paren.structured_content["note"]
    plain = _call(tool, {"query": "SELECT name FROM card WHERE kind = 'type' LIMIT 1"})
    assert "Containment" not in (plain.structured_content.get("note") or "")


def test_graph_edges_truncated_gets_note() -> None:
    # fb-631a1a6d5c98: truncated edges must explain the window like neighbors does.
    searcher = object.__new__(Searcher)
    searcher.versions = ["8.3.27.2490"]
    searcher.manifest = {}
    searcher.edges = lambda query, **kw: {
        "ok": True, "found": True, "query": query,
        "edges": [{"relation": "returns_type"}] * 20,
        "total_edges": 255, "truncated": True,
    }
    mcp = create_server(searcher)
    res = _call(
        mcp._tool_manager.get_tool("graph"),
        {"mode": "edges", "query": "возвращает ТаблицаЗначений", "relation": "returns_type"},
    )
    body = res.structured_content
    assert body["truncated"] is True
    assert "255" in body["note"] and "limit" in body["note"]


def test_limit_below_one_rejected_by_search_and_feedback_list(tmp_path: Any) -> None:
    # fb-072a3c1d6354: one convention across tools — structured error, not
    # an empty answer with a hint.
    searcher = object.__new__(Searcher)
    searcher.versions = ["8.3.27.2490"]
    searcher.manifest = {}
    searcher.search = lambda query, **kw: {
        "query": query, "results": [], "versions": ["8.3.27.2490"],
    }
    mcp = create_server(searcher, feedback_path=tmp_path / "fb.jsonl")
    for bad in (0, -2):
        res = _call(mcp._tool_manager.get_tool("search"), {"query": "Массив", "limit": bad})
        assert res.is_error is True and f"limit={bad} недопустим" in res.structured_content["error"]
        res2 = _call(mcp._tool_manager.get_tool("feedback_list"), {"limit": bad})
        assert res2.is_error is True and f"limit={bad} недопустим" in res2.structured_content["error"]
    ok = _call(mcp._tool_manager.get_tool("search"), {"query": "Массив", "limit": 1})
    assert ok.is_error is False

def test_limit_error_envelopes_are_identical() -> None:
    # R60 observation: out-of-range and wrong-type limit answers must have
    # the same envelope keys so callers branch identically.
    searcher = object.__new__(Searcher)
    searcher.versions = ["8.3.27.2490"]
    searcher.manifest = {}
    searcher.search = lambda query, **kw: {
        "query": query, "results": [], "versions": ["8.3.27.2490"],
    }
    mcp = create_server(searcher)
    range_err = _call(mcp._tool_manager.get_tool("search"), {"query": "Массив", "limit": 0})
    type_err = _call(mcp._tool_manager.get_tool("search"), {"query": "Массив", "limit": "5"})
    assert range_err.is_error is True and type_err.is_error is True
    assert {"found", "total", "suggestions"} <= set(range_err.structured_content)
    assert set(range_err.structured_content) == set(type_err.structured_content)


def test_search_contract_explains_rank_vs_score() -> None:
    # fb-b528af4e6e17: tools/list must say the order is rank, not score.
    mcp = _server({"ok": True, "rows": [], "count": 0, "truncated": False})
    description = mcp._tool_manager.get_tool("search").description
    assert "Порядок выдачи задаёт" in description
    assert "rank=2" in description

def test_invalid_jsonrpc_envelope_messages_are_specific() -> None:
    # R65 / low: the -32600 message must describe the actual problem, not
    # drag the batch-array note into a single-object body.
    from platform_help.server import _invalid_jsonrpc_envelope

    batch = _invalid_jsonrpc_envelope(b"[1,2,3]")
    assert batch and batch["error"]["code"] == -32600
    assert "Пакетные массивы" in batch["error"]["message"]

    nomethod = _invalid_jsonrpc_envelope(b'{"jsonrpc":"2.0","id":42}')
    assert nomethod and "строковое поле method" in nomethod["error"]["message"]
    assert "Пакетные" not in nomethod["error"]["message"]
    assert nomethod["id"] == 42

    oldver = _invalid_jsonrpc_envelope(b'{"jsonrpc":"1.0","method":"x","id":7}')
    assert oldver and oldver["error"]["code"] == -32600

    # Valid requests and unparsable bodies must stay on their own paths.
    assert _invalid_jsonrpc_envelope(
        b'{"jsonrpc":"2.0","method":"tools/list","id":1}'
    ) is None
    assert _invalid_jsonrpc_envelope(b"{not json") is None


def test_search_docs_explain_more_results_markers() -> None:
    # R65 / low: more_results/truncated semantics were behavior-only; they now
    # live in the tool description and in help://schema.
    mcp = _server({"ok": True, "rows": [], "count": 0, "truncated": False})
    tool = mcp._tool_manager.get_tool("search")
    doc = tool.description or ""
    assert "more_results" in doc and "truncated" in doc
    assert "капа 50" in doc
    schema = mcp._resource_manager._resources["help://schema"].fn()
    assert any("more_results" in c for c in schema["data_caveats"])


def test_method_not_found_is_localized() -> None:
    # R66 / fb-298f045a1d26: the SDK answers unknown JSON-RPC methods with an
    # English -32601; the transport contract is Russian everywhere else.
    from starlette.applications import Starlette
    from starlette.responses import JSONResponse
    from starlette.routing import Route
    from starlette.testclient import TestClient

    async def method_missing(request: Any) -> JSONResponse:
        return JSONResponse(
            {
                "jsonrpc": "2.0",
                "id": 7,
                "error": {"code": -32601, "message": "Method not found"},
            },
            status_code=200,
        )

    app = Starlette(routes=[Route("/mcp", method_missing, methods=["POST"])])
    app.add_middleware(RussianTransportErrorsMiddleware, path="/mcp")
    client = TestClient(app)
    r = client.post(
        "/mcp",
        content=b'{"jsonrpc":"2.0","id":7,"method":"some/method"}',
        headers={"Content-Type": "application/json", "mcp-session-id": "abc"},
    )
    assert r.status_code == 200
    err = r.json()["error"]
    assert err["code"] == -32601
    assert "some/method" in err["message"]
    assert "не поддерживается" in err["message"]
    assert err["data"]["error_raw"] == "Method not found"


def test_plain_text_content_type_gets_russian_envelope() -> None:
    # R66 / fb-298f045a1d26: a text/plain POST is rejected by the transport as
    # English prose with no envelope; wrap it as -32600 in Russian.
    from starlette.applications import Starlette
    from starlette.responses import PlainTextResponse
    from starlette.routing import Route
    from starlette.testclient import TestClient

    async def bad_content_type(request: Any) -> PlainTextResponse:
        return PlainTextResponse("Invalid Content-Type header", status_code=400)

    app = Starlette(routes=[Route("/mcp", bad_content_type, methods=["POST"])])
    app.add_middleware(RussianTransportErrorsMiddleware, path="/mcp")
    client = TestClient(app)
    r = client.post(
        "/mcp",
        content=b"hello",
        headers={"Content-Type": "text/plain", "mcp-session-id": "abc"},
    )
    assert r.status_code == 400
    doc = r.json()
    assert doc["jsonrpc"] == "2.0"
    assert doc["error"]["code"] == -32600
    assert "application/json" in doc["error"]["message"]
    assert "Invalid Content-Type" in doc["error"]["data"]["error_raw"]


def test_sse_method_not_found_is_localized() -> None:
    # R66 / fb-298f045a1d26: the live SDK answers unknown methods as a single
    # SSE message, not a JSON body; the rewrite must cover the SSE shape too.
    import json as _json

    from starlette.applications import Starlette
    from starlette.responses import StreamingResponse
    from starlette.routing import Route
    from starlette.testclient import TestClient

    payload = (
        'event: message\r\ndata: {"jsonrpc":"2.0","id":9,"error":{"code":-32601,'
        '"message":"Method not found","data":"some/method"}}\n\n'
    )

    async def sse_missing(request: Any) -> StreamingResponse:
        async def gen():
            yield payload.encode("utf-8")

        return StreamingResponse(gen(), media_type="text/event-stream")

    app = Starlette(routes=[Route("/mcp", sse_missing, methods=["POST"])])
    app.add_middleware(RussianTransportErrorsMiddleware, path="/mcp")
    client = TestClient(app)
    r = client.post(
        "/mcp",
        content=b'{"jsonrpc":"2.0","id":9,"method":"some/method"}',
        headers={
            "Content-Type": "application/json",
            "Accept": "application/json, text/event-stream",
            "mcp-session-id": "abc",
        },
    )
    assert r.status_code == 200
    assert "text/event-stream" in r.headers["content-type"]
    line = [ln for ln in r.text.splitlines() if ln.startswith("data:")][0]
    err = _json.loads(line[5:].strip())["error"]
    assert err["code"] == -32601
    assert "не поддерживается" in err["message"]
    assert err["data"]["error_raw"] == "Method not found"


def test_plain_text_rejection_without_content_length_is_wrapped() -> None:
    # R66 / fb-298f045a1d26: the transport's Content-Type rejection may come
    # without any content-length; it must still arrive as a Russian -32600.
    from starlette.applications import Starlette
    from starlette.routing import Mount
    from starlette.testclient import TestClient

    async def raw_plain(scope: Any, receive: Any, send: Any) -> None:
        await send({
            "type": "http.response.start",
            "status": 400,
            "headers": [],  # the live transport sends no content-type at all
        })
        await send({"type": "http.response.body", "body": b"Invalid Content-Type header"})

    app = Starlette(routes=[Mount("/mcp", app=raw_plain)])
    app.add_middleware(RussianTransportErrorsMiddleware, path="/mcp")
    client = TestClient(app)
    r = client.post(
        "/mcp",
        content=b"hello",
        headers={
            "Content-Type": "text/plain",
            "Accept": "application/json, text/event-stream",
            "mcp-session-id": "abc",
        },
    )
    assert r.status_code == 400
    doc = r.json()
    assert doc["error"]["code"] == -32600
    assert "application/json" in doc["error"]["message"]
    assert "Invalid Content-Type" in doc["error"]["data"]["error_raw"]


def test_giant_string_arguments_rejected_before_heavy_work() -> None:
    # R67 / fb-e2ac47961416: a 50k-character search query spent tens of
    # seconds in near-name suggest and starved every other client; string
    # arguments now carry explicit caps that reject before any heavy work.
    mcp = _server({"ok": True, "rows": [], "count": 0, "truncated": False})
    data = _call(
        mcp._tool_manager.get_tool("search"), {"query": "х" * 50000}
    ).structured_content
    assert "слишком длинный" in data["error"], data
    assert "максимум 2000" in data["error"]
    # The rejection is fast and structured, not a hang.
    obj = _call(
        mcp._tool_manager.get_tool("object"), {"name": "Имя" * 300}
    ).structured_content
    assert "слишком длинный" in obj["error"], obj
    sql = _call(
        mcp._tool_manager.get_tool("sql"),
        {"query": "SELECT 1 -- " + "x" * 9000},
    ).structured_content
    assert "слишком длинный" in sql["error"], sql
    # Documented up-front in the schemas, not only in the error.
    tool = mcp._tool_manager.get_tool("search")
    qschema = tool.fn_metadata.arg_model.model_json_schema()["properties"]["query"]
    qdesc = qschema.get("description", "") + json.dumps(qschema.get("anyOf", qschema), ensure_ascii=False)
    assert "2000" in qdesc


def test_search_hard_error_envelopes_carry_completeness_markers() -> None:
    # R67 / fb-3656ce236e5e: hard-error envelopes used to drop the
    # more_results/truncated markers that every other search answer carries.
    mcp = _server({"ok": True})
    tool = mcp._tool_manager.get_tool("search")
    for args in (
        {"query": ""},
        {"query": "Массив", "limit": 0},
        {"query": "Массив", "limit": "пять"},
        {"query": "Массив", "kind": "хрен"},
        {"query": "Массив", "version": ""},
        {"query": "х" * 3000},
    ):
        data = _call(tool, args).structured_content
        assert data.get("more_results") is False, args
        assert data.get("truncated") is False, args


def test_schema_documents_response_markers_and_transport_consistency() -> None:
    # R79 / fb-4c910dab61dc, fb-6b75a7f4ac78, fb-e0e67fefcbbe.
    mcp = _server({"ok": True, "rows": [], "count": 0, "truncated": False})
    schema = mcp._resource_manager._resources["help://schema"].fn()
    markers = schema["response_markers"]
    for key in (
        "low_confidence",
        "confidence_signals",
        "query_correction",
        "near_exact_promoted",
        "concept_promoted",
        "rerank_coverage / rerank_applied / rerank_note",
        "served_from_cache / degraded",
        "identity_gap",
    ):
        assert key in markers, list(schema)
    # fb-f8ae331c57b1: the enum must equal the live closed set — the two
    # owner-context signals were live but missing from the resource.
    for sig in (
        "weak_answer",
        "non_term_words",
        "gibberish",
        "conceptual_intent",
        "unspecified",
        "suspicious_owner",
        "context_mismatch",
    ):
        assert sig in markers["confidence_signals"], sig
    assert "weak / weak_note" in markers
    assert "low_confidence" in markers["weak / weak_note"]
    import json as _json

    text = _json.dumps(schema, ensure_ascii=False)
    assert "обрабатываются последовательно" not in text, "R79 contradiction back"
    notes = schema["transport_notes"]
    caveats = " ".join(schema["data_caveats"])
    assert "включает ожидание этих общих ресурсов" in notes, notes
    assert "включает ожидание общих ресурсов" in caveats, caveats
    assert "Параллельные вызовы" in notes and "максимальному took_ms" in notes


def test_schema_caveats_explain_identity_gap_discovery() -> None:
    # R67: the marker fires (verified live) but there was no documented way
    # to FIND a case; help://schema now names the rule and a concrete object.
    mcp = _server({"ok": True})
    schema = mcp._resource_manager._resources["help://schema"].fn()
    assert any(
        "ДополнительныеДанныеЗапускаПриложенияМобильногоУстройства" in c
        and "covered_versions < 3" in c
        for c in schema["data_caveats"]
    )


def test_length_errors_are_tool_specific() -> None:
    # R68 / fb-5bcc86d805a9: every tool's length rejection reused the search
    # wording, and feedback limits were not declared in the schema.
    mcp = _server({"ok": True})
    fb = _call(mcp._tool_manager.get_tool("feedback"), {"message": "м" * 5023})
    fbdata = fb.structured_content
    assert "слишком длинный" in fbdata["error"] and "максимум 4000" in fbdata["error"]
    assert "Поиск идёт по именам" not in fbdata["error"], fbdata["error"]
    sql = _call(
        mcp._tool_manager.get_tool("sql"), {"query": "SELECT 1 -- " + "x" * 9000}
    ).structured_content
    assert "SurrealQL" in sql["error"], sql["error"]
    search = _call(mcp._tool_manager.get_tool("search"), {"query": "х" * 3000})
    assert "Поиск идёт по именам" in search.structured_content["error"]
    schema = mcp._tool_manager.get_tool("feedback").fn_metadata.arg_model.model_json_schema()
    assert "4000" in schema["properties"]["message"]["description"]
    assert "500" in schema["properties"]["query"]["description"]
    assert "1000" in schema["properties"]["expected"]["description"]
    sql_desc = json.dumps(
        mcp._tool_manager.get_tool("sql").fn_metadata.arg_model.model_json_schema(),
        ensure_ascii=False,
    )
    assert "value_caps" in sql_desc


def test_force_lexical_string_is_rejected_not_coerced() -> None:
    # R69 / fb-30e13d28fa38: force_lexical="yes" silently switched the query
    # to lexical-only while limit="5" was honestly rejected — one contract.
    searcher = object.__new__(Searcher)
    searcher.versions = ["8.3.27.2490"]
    searcher.manifest = {}

    def _search(query: Any, **kw: Any) -> dict[str, Any]:
        assert isinstance(kw.get("force_lexical", False), bool)
        return {
            "query": query, "results": [], "versions": ["8.3.27.2490"],
            "more_results": False, "truncated": False,
        }

    searcher.search = _search
    mcp = create_server(searcher)
    for bad_value in ("yes", "0", "да", 1, ["true"]):
        res = asyncio.run(
            mcp.call_tool("search", {"query": "Массив", "force_lexical": bad_value})
        )
        assert res.is_error is True, bad_value
        assert "force_lexical" in res.structured_content["error"]
        assert "boolean" in res.structured_content["error"]
    for good in (True, False, None):
        ok = asyncio.run(
            mcp.call_tool("search", {"query": "Массив", "force_lexical": good})
        )
        assert ok.is_error is False, good


def test_accept_guard_is_localized() -> None:
    # R69 (very low): the transport's 406 "Not Acceptable" was the last
    # English message on an otherwise Russian contract.
    from starlette.applications import Starlette
    from starlette.routing import Mount
    from starlette.testclient import TestClient

    async def raw_406(scope: Any, receive: Any, send: Any) -> None:
        await send({
            "type": "http.response.start",
            "status": 406,
            "headers": [(b"content-type", b"application/json")],
        })
        await send({
            "type": "http.response.body",
            "body": (
                b'{"jsonrpc":"2.0","id":42,"error":{"code":-32600,"message":'
                b'"Not Acceptable: Client must accept both application/json '
                b'and text/event-stream"}}'
            ),
        })

    app = Starlette(routes=[Mount("/mcp", app=raw_406)])
    app.add_middleware(RussianTransportErrorsMiddleware, path="/mcp")
    r = TestClient(app).post(
        "/mcp",
        content=b'{"jsonrpc":"2.0","id":42,"method":"ping"}',
        headers={
            "Content-Type": "application/json",
            "Accept": "text/plain",
            "mcp-session-id": "abc",
        },
    )
    assert r.status_code == 406
    doc = r.json()
    assert doc["id"] == 42
    assert doc["error"]["code"] == -32600
    assert "Accept" in doc["error"]["message"]
    assert "text/event-stream" in doc["error"]["message"]
    assert "Not Acceptable" in doc["error"]["data"]["error_raw"]


def test_graph_default_mode_is_disclosed() -> None:
    # R70 (cosmetic info): without `mode` the tool silently used neighbors;
    # both success notes and missing-argument errors must say so.
    searcher = object.__new__(Searcher)
    searcher.versions = ["8.3.27.2490"]
    searcher.manifest = {}
    searcher.neighbors = lambda name, **kw: {
        "found": True, "object": {"name": name}, "edges": [], "total": 0,
    }
    mcp = create_server(searcher)
    res = asyncio.run(mcp.call_tool("graph", {"name": "Массив"}))
    assert "по умолчанию neighbors" in (res.structured_content.get("note") or ""), res.structured_content
    res2 = asyncio.run(mcp.call_tool("graph", {"name": "Массив", "mode": "neighbors"}))
    assert "по умолчанию neighbors" not in (res2.structured_content.get("note") or "")
    res3 = asyncio.run(mcp.call_tool("graph", {}))
    assert "по умолчанию neighbors" in res3.structured_content["error"], res3.structured_content


def test_unknown_path_gets_russian_envelope() -> None:
    # R71 / fb-7f04ff30490c: outside /mcp Starlette answered English plain-text
    # "Not Found" although 404 is a documented Russian code.
    from starlette.applications import Starlette
    from starlette.routing import Mount
    from starlette.testclient import TestClient

    async def ok(scope: Any, receive: Any, send: Any) -> None:
        await send({
            "type": "http.response.start",
            "status": 200,
            "headers": [(b"content-type", b"application/json")],
        })
        await send({"type": "http.response.body", "body": b"{}"})

    app = Starlette(routes=[Mount("/mcp", app=ok)])
    app.add_middleware(RussianTransportErrorsMiddleware, path="/mcp")
    client = TestClient(app)
    r = client.post(
        "/wrong",
        json={"jsonrpc": "2.0", "id": 1, "method": "ping"},
        headers={
            "Accept": "application/json, text/event-stream",
            "mcp-session-id": "abc",
        },
    )
    assert r.status_code == 404
    doc = r.json()
    assert doc["error"]["code"] == -32601
    assert "/wrong" in doc["error"]["message"]
    assert "/mcp" in doc["error"]["message"]
    r2 = client.get("/healthz")
    assert r2.status_code == 404
    assert "не существует" in r2.json()["error"]["message"]


def test_get_without_session_explains_call_method() -> None:
    # R71: the 405 body must not talk about a missing session when the real
    # mistake is GET instead of POST.
    from starlette.applications import Starlette
    from starlette.routing import Mount
    from starlette.testclient import TestClient

    async def ok(scope: Any, receive: Any, send: Any) -> None:
        await send({
            "type": "http.response.start",
            "status": 200,
            "headers": [(b"content-type", b"application/json")],
        })
        await send({"type": "http.response.body", "body": b"{}"})

    app = Starlette(routes=[Mount("/mcp", app=ok)])
    app.add_middleware(RussianTransportErrorsMiddleware, path="/mcp")
    r = TestClient(app).get(
        "/mcp", headers={"Accept": "text/event-stream"}
    )
    assert r.status_code == 405
    assert "POST" in r.headers.get("allow", "")
    doc = r.json()
    assert "GET" in doc["error"]["message"]
    assert "POST" in doc["error"]["message"]


def test_graph_echoes_the_effective_mode() -> None:
    # R71: success payloads now carry the mode actually used (including the
    # implicit neighbors default), so callers never infer it from shape.
    searcher = object.__new__(Searcher)
    searcher.versions = ["8.3.27.2490"]
    searcher.manifest = {}
    searcher.neighbors = lambda name, **kw: {
        "found": True, "object": {"name": name}, "edges": [], "total": 0,
    }
    searcher.similar = lambda name, **kw: {
        "found": True, "object": {"name": name}, "similar": [],
    }
    mcp = create_server(searcher)
    default = asyncio.run(mcp.call_tool("graph", {"name": "Массив"}))
    assert default.is_error is False, default
    assert default.structured_content["mode"] == "neighbors"
    sim = asyncio.run(
        mcp.call_tool("graph", {"mode": "similar", "name": "Массив"})
    )
    assert sim.structured_content["mode"] == "similar"


def test_confidence_signal_dictionary_is_complete() -> None:
    # R72 / fb-913a431f6615: the advertised dictionary must cover every value
    # the engine emits (context_mismatch was live but undocumented).
    searcher = object.__new__(Searcher)
    searcher.versions = ["8.3.27.2490"]
    searcher.manifest = {}
    mcp = create_server(searcher)
    res = asyncio.run(mcp.list_tools())
    tools = res.tools if hasattr(res, "tools") else res
    desc = next(
        t.description for t in tools if t.name == "search"
    )
    for token in (
        "gibberish", "non_term_words", "weak_answer", "suspicious_owner",
        "context_mismatch", "conceptual_intent", "unspecified",
    ):
        assert f"`{token}`" in desc, token
    sql_tool = next(t for t in tools if t.name == "sql")
    schema = getattr(sql_tool, "input_schema", None) or sql_tool.inputSchema
    q_desc = schema["properties"]["query"]["description"]
    assert "FROM обязателен" in q_desc, q_desc


def test_graph_path_accepts_max_depth() -> None:
    # R73 / fb-476430afa122: max_depth was echoed in the answer but rejected
    # as an unknown argument — depth control was unreachable.
    calls: dict[str, Any] = {}

    class PathStub:
        versions = ["8.3.27.2490"]
        manifest: dict[str, Any] = {}

        def path(self, source, target, *, direction="both", max_depth=4):
            calls.update(
                source=source, target=target, direction=direction, max_depth=max_depth
            )
            return {
                "found": True, "edges": [], "total": 0,
                "max_depth": max_depth, "direction": direction,
            }

        def neighbors(self, name, **kw):
            return {"found": True, "edges": [], "total": 0}

    mcp = create_server(PathStub())
    tool = mcp._tool_manager.get_tool("graph")
    res = _call(
        tool, {"mode": "path", "source": "Массив", "target": "Сообщить", "max_depth": 2}
    )
    assert res.is_error is not True, res.structured_content
    assert calls["max_depth"] == 2
    assert res.structured_content["max_depth"] == 2
    over = _call(tool, {"mode": "path", "source": "a", "target": "b", "max_depth": 9})
    assert over.is_error is True and "max_depth" in over.structured_content["error"]
    bad = _call(tool, {"mode": "path", "source": "a", "target": "b", "max_depth": "2"})
    assert bad.is_error is True and "max_depth" in bad.structured_content["error"]
    # Outside path mode the passed argument is honestly reported as ignored.
    nb = _call(tool, {"mode": "neighbors", "name": "Массив", "max_depth": 3})
    assert nb.is_error is not True
    assert "max_depth" in str(nb.structured_content.get("note") or "")


def test_feedback_dedup_string_is_rejected(tmp_path: Any) -> None:
    # R73 / fb-baa3d08d3954: dedup='yes' was silently coerced while every
    # other boolean-ish argument is strict.
    path = tmp_path / "feedback.jsonl"
    mcp = _server({}, feedback_path=path)
    fb = mcp._tool_manager.get_tool("feedback")
    bad = _call(fb, {"message": "жалоба R73", "dedup": "yes"})
    assert bad.is_error is True
    assert "dedup" in bad.structured_content["error"]
    assert "boolean" in bad.structured_content["error"]
    assert not path.exists()
    ok = _call(fb, {"message": "жалоба R73"})
    assert ok.structured_content["saved"] is True
    dup = _call(fb, {"message": "жалоба R73"})
    assert dup.structured_content.get("duplicate") is True
    forced = _call(fb, {"message": "жалоба R73", "dedup": False})
    assert forced.structured_content["saved"] is True


def test_method_not_allowed_is_localized_with_allow() -> None:
    # R73 / fb-66e550aa76ef: PUT produced the only English transport message.
    from starlette.applications import Starlette
    from starlette.routing import Mount
    from starlette.testclient import TestClient

    async def raw_405(scope: Any, receive: Any, send: Any) -> None:
        await send({
            "type": "http.response.start",
            "status": 405,
            "headers": [
                (b"content-type", b"application/json"),
                (b"allow", b"GET, POST, DELETE"),
            ],
        })
        await send({
            "type": "http.response.body",
            "body": (
                b'{"jsonrpc":"2.0","id":9,"error":{"code":-32600,'
                b'"message":"Method Not Allowed"}}'
            ),
        })

    app = Starlette(routes=[Mount("/mcp", app=raw_405)])
    app.add_middleware(RussianTransportErrorsMiddleware, path="/mcp")
    r = TestClient(app).put(
        "/mcp",
        content=b'{"jsonrpc":"2.0","id":9,"method":"ping"}',
        headers={
            "Content-Type": "application/json",
            "Accept": "application/json, text/event-stream",
            "mcp-session-id": "abc",
        },
    )
    assert r.status_code == 405
    assert r.headers.get("allow") == "GET, POST, DELETE"
    doc = r.json()
    assert doc["error"]["code"] == -32600
    assert "не поддерживается" in doc["error"]["message"]
    assert "Method Not Allowed" in doc["error"]["data"]["error_raw"]
    # R76 / fb-d0eeba742d8a: the message must name the rejected method.
    assert "PUT" in doc["error"]["message"], doc["error"]["message"]
    r_patch = TestClient(app).patch(
        "/mcp",
        content=b'{"jsonrpc":"2.0","id":10,"method":"ping"}',
        headers={
            "Content-Type": "application/json",
            "Accept": "application/json, text/event-stream",
            "mcp-session-id": "abc",
        },
    )
    assert r_patch.status_code == 405
    assert "PATCH" in r_patch.json()["error"]["message"], r_patch.json()


def test_put_without_session_names_the_method() -> None:
    # The session-less branch hardcoded GET wording; a PUT was told about GET.
    from starlette.applications import Starlette
    from starlette.routing import Mount
    from starlette.testclient import TestClient

    async def never(scope: Any, receive: Any, send: Any) -> None:  # pragma: no cover
        raise AssertionError("must not reach the app without a session")

    app = Starlette(routes=[Mount("/mcp", app=never)])
    app.add_middleware(RussianTransportErrorsMiddleware, path="/mcp")
    r = TestClient(app).put(
        "/mcp",
        content=b'{"jsonrpc":"2.0","id":1,"method":"ping"}',
        headers={
            "Content-Type": "application/json",
            "Accept": "application/json, text/event-stream",
        },
    )
    assert r.status_code == 405
    assert "Метод PUT" in r.json()["error"]["message"]

def test_validation_error_is_localized() -> None:
    # R77 / fb-b67fb9b80f1c: 'params' as an array produced an English pydantic
    # union dump — the RU transport contract must cover -32602 too.
    from starlette.applications import Starlette
    from starlette.responses import JSONResponse
    from starlette.routing import Mount
    from starlette.testclient import TestClient

    def make_dump(input_type: str):
        async def dump(scope: Any, receive: Any, send: Any) -> None:
            await JSONResponse(
                {
                    "jsonrpc": "2.0",
                    "id": None,
                    "error": {
                        "code": -32602,
                        "message": (
                            "Validation error: 4 validation errors for union[JSONRPCRequest,...]"
                            " JSONRPCRequest.params Input should be a valid dictionary"
                            f" [type=dict_type, input_type={input_type}]"
                        ),
                    },
                },
                status_code=400,
            )(scope, receive, send)

        return dump

    for input_type, word in (("list", "массивом"), ("str", "строкой")):
        app = Starlette(routes=[Mount("/mcp", app=make_dump(input_type))])
        app.add_middleware(RussianTransportErrorsMiddleware, path="/mcp")
        r = TestClient(app).post(
            "/mcp",
            json={"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": ["x"]},
            headers={
                "Accept": "application/json, text/event-stream",
                "mcp-session-id": "abc",
            },
        )
        assert r.status_code == 400
        doc = r.json()
        assert doc["error"]["code"] == -32602
        assert "Некорректный запрос" in doc["error"]["message"], doc
        assert "params" in doc["error"]["message"], doc
        # fb-3ab6e832b8b2 verification: the message names the real type.
        assert f"а не {word};" in doc["error"]["message"], doc
        assert "Validation error" in doc["error"]["data"]["error_raw"], doc