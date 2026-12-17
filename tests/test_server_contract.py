"""MCP-level contract: structuredContent for all tools and real is_error for sql."""

from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace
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
    searcher._rerank = lambda *a, **kw: None
    first = searcher.search("ТаблицаЗначений НайтиСтроки", limit=3)
    second = searcher.search("ТаблицаЗначений НайтиСтроки", limit=3)
    assert first["results"] and second == first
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
    searcher._rerank = lambda *a, **kw: None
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
    searcher._rerank = lambda *a, **kw: None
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
    searcher._rerank = lambda *a, **kw: None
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
    searcher._rerank = lambda *a, **kw: None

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

    r = _call(mcp._tool_manager.get_tool("object"), {"name": 12345})
    assert r.is_error is False and r.structured_content["name"] == "12345"

    r = _call(mcp._tool_manager.get_tool("sql"), {"query": 42})
    # A non-SQL scalar is Russian guard error with rows/count, not pydantic text.
    assert r.is_error is True and r.structured_content["rows"] == []
    assert r.structured_content["count"] == 0 and "read-only" in r.structured_content["error"]

    r = _call(mcp._tool_manager.get_tool("graph"), {"mode": "neighbors", "name": 77, "limit": None})
    assert r.is_error is False and r.structured_content is not None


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
        assert any(word in result.structured_content["error"] for word in ("список", "объект")), name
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
    assert props["graph"]["mode"]["enum"] == list(GRAPH_MODES)
    assert props["graph"]["direction"]["enum"] == list(GRAPH_DIRECTIONS)
    assert sorted(EDGE_TABLES) in [v.get("enum") for v in props["graph"]["relation"]["anyOf"]]
    assert list(SEARCH_KINDS) in [v.get("enum") for v in props["search"]["kind"]["anyOf"]]
    assert ["8.3.27.2490"] in [v.get("enum") for v in props["search"]["version"]["anyOf"]]
    assert ["8.3.27.2490"] in [v.get("enum") for v in props["object"]["version"]["anyOf"]]
    # Integer parameters are bounded and defaults match the function signatures.
    assert props["search"]["limit"]["minimum"] == 1
    assert props["search"]["limit"]["maximum"] == 50  # реальный серверный срез
    assert "maximum" not in props["graph"]["limit"]  # жёсткого среза у graph нет
    for pname in ("name", "source", "target", "query"):
        variants = props["graph"][pname]["anyOf"]
        assert {"type": "string"} in variants and {"type": "null"} in variants, pname
    assert props["search"]["limit"]["default"] == 8
    assert props["graph"]["limit"]["default"] == 20
    assert props["graph"]["mode"]["default"] == "neighbors"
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
