"""Regression tests for the R126 audit fixes (read-time)."""

from __future__ import annotations

from platform_help.search import Searcher
from platform_help.server import create_server


def _stub_searcher() -> Searcher:
    s = object.__new__(Searcher)
    s.versions = ["8.3.27.2490"]
    s.manifest = {}
    return s


def test_sql_row_cap_is_not_reported_as_value_caps():
    s = _stub_searcher()
    s._execute = lambda query, params=None: [
        {"name": f"T{i}"} for i in range(250)
    ]
    res = s.sql("SELECT name FROM card")
    assert res["count"] == 200
    assert res["truncated"] is True
    assert "value_caps" not in res
    assert "array::slice" not in str(res.get("warning") or "")


def test_sql_cell_list_cap_still_emits_value_caps_and_marker():
    s = _stub_searcher()
    s._execute = lambda query, params=None: [{"items": ["x"] * 205}]
    res = s.sql("SELECT items FROM card LIMIT 1")
    assert res["value_caps"] == {"lists": 1}
    assert res["rows"][0]["items"][-1] == {"truncated_items": 5}
    assert "array::slice" in str(res.get("warning") or "")


def test_partial_coverage_note_uses_real_field_name():
    import threading
    s = _stub_searcher()
    s._cache_lock = threading.RLock()
    s._db_lock = threading.RLock()
    s._miss_cache = {}
    s._positive_cache = {}
    s._correction_cache = {}
    s._exact = lambda q: False
    s._find_object = lambda q, version=None: []
    s._search_impl = lambda query, **kw: {
        "query": query,
        "results": [{"name": "Добавить", "score": 0.99}],
        "uncovered_query_words": ["массив"],
        "took_ms": {"embedding": 0.0, "collect": 1.0, "rerank": 0.0, "overhead": 0.0, "total": 1.0},
        "versions": s.versions,
        "available_versions": s.versions,
    }
    res = s.search("Массив.Даабвить", limit=5)
    note = str(res.get("partial_coverage_note") or "")
    assert "covered_query_words / uncovered_query_words" in note
    assert "uncover_query_words" not in note


def test_help_schema_documents_r126_contract():
    mcp = create_server(_stub_searcher())
    text = str(mcp._resource_manager._resources["help://schema"].fn())
    assert "ambiguous_preview" in text
    assert "query_keyword_coverage" in text
    assert "ФормаПоиска" in text
    assert "value_caps" in text and "усечение числа строк" in text
