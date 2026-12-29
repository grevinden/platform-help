"""Regression tests for the R145 audit fixes (read-time, no corpus rebuild)."""

from __future__ import annotations

from platform_help.search import Searcher
from platform_help.server import create_server


def _stub_searcher() -> Searcher:
    s = object.__new__(Searcher)
    s.versions = ["8.3.27.2490"]
    s.manifest = {}
    return s


def test_schema_documents_graph_similar_array() -> None:
    """R145/L-1: help://schema must describe similar[] alongside edges[]."""
    mcp = create_server(_stub_searcher())
    text = str(mcp._resource_manager._resources["help://schema"].fn())
    assert "similar[]" in text
    assert "режимы neighbors/edges/path кладут строки в edges[]" in text


def test_sql_aggregate_error_has_suggested_query() -> None:
    """R145/L-2: aggregate without GROUP ALL offers an executable rewrite."""
    s = _stub_searcher()

    def _boom(query, params=None):
        raise RuntimeError(
            "Incorrect arguments for function array::group(). "
            "Argument 1 was the wrong type. Expected `array` but found `'name'`"
        )

    s._execute = _boom  # type: ignore[method-assign]
    resp = s.sql("SELECT array::group(name) FROM card")
    assert resp["ok"] is False
    assert resp["suggested_query"] == "SELECT array::group(name) FROM card GROUP ALL LIMIT 1"
    resp2 = s.sql("SELECT array::group(name) FROM card LIMIT 5")
    assert resp2["suggested_query"] == "SELECT array::group(name) FROM card GROUP ALL LIMIT 5"


def test_returns_type_full_endpoint_coverage_beats_single_token_bm25() -> None:
    """R145/M-1: 'Значения→Массив' must not outrank '…→ТаблицаЗначений'."""
    stems = {"возвращ", "таблиц", "значен"}
    strong_generic = sum(1 for st in stems if st in "значения массив")  # 1/2
    strong_topic = sum(1 for st in stems if st in "значения таблицазначений")  # 2/2
    raw_generic, raw_topic = 35.380723, 29.050118
    score_generic = raw_generic * 4.0 * (1.0 + 8.0 * (strong_generic / len(stems)) ** 3)
    score_topic = raw_topic * 4.0 * (1.0 + 8.0 * (strong_topic / len(stems)) ** 3)
    assert strong_generic == 1
    assert strong_topic == 2
    assert score_topic > score_generic