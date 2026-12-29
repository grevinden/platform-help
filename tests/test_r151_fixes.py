"""Regression tests for R151/D-1, D-2, D-3."""

from __future__ import annotations

from platform_help.search import Searcher


def test_object_bare_typo_correction():
    s = Searcher.__new__(Searcher)
    s._find_object = lambda cand, version=None: [{"name": cand}]  # type: ignore[method-assign]
    corr = s._object_bare_typo("Масссив", ["Массив"], s._find_object)
    assert corr and corr["from"] == "Масссив" and corr["to"] == "Массив"
    corr = s._object_bare_typo("ЗАПИСЬТКЕСТАА", ["ЗаписьТекста", "ЗаписатьТекст"], s._find_object)
    assert corr and corr["to"] == "ЗаписьТекста"
    corr = s._object_bare_typo("Чысло", ["Число"], s._find_object)
    assert corr and corr["to"] == "Число"
    corr = s._object_bare_typo("ЗаписТекста", ["ЗаписьТекста", "ЗаписатьТекст"], s._find_object)
    assert corr and corr["to"] == "ЗаписьТекста"
    assert corr["rejected_close_candidates"] == ["ЗаписатьТекст"]
    # Ordinary lookalike and noise stay suggestions, not corrections.
    assert s._object_bare_typo("Рекурсия", ["Ресурс"], s._find_object) is None
    assert s._object_bare_typo("щщщщ", ["Массив"], s._find_object) is None
    assert s._object_bare_typo("Массив.Дабавить", ["Добавить"], s._find_object) is None


class _StubSQLSearcher:
    versions = ["8.3.27.2490"]

    def __init__(self):
        self.executed = []

    def _execute(self, query, params=None):
        self.executed.append(query)
        if "LIMIT" in query:
            raise RuntimeError("Parse error: Unexpected token `LIMIT`, expected FROM")
        return [[{"name": "n"}]]


def test_sql_pre_cap_does_not_touch_query_without_from():
    stub = _StubSQLSearcher()
    s = Searcher.__new__(Searcher)
    s.versions = stub.versions
    s._execute = stub._execute
    s.sql = Searcher.sql.__get__(s, Searcher)
    r = s.sql("SELECT 1")
    assert stub.executed == ["SELECT 1"], stub.executed
    assert r["query"] == "SELECT 1"
    assert "LIMIT" not in r.get("query_executed", "")
    assert r.get("error_raw") is None or "LIMIT" not in r["error_raw"]