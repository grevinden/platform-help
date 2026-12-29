"""Regression test for R150/D-1 pre-execution SQL row cap."""

from __future__ import annotations

from platform_help.search import Searcher


class _StubSQLSearcher:
    versions = ["8.3.27.2490"]

    def __init__(self):
        self.executed = []

    def _execute(self, query, params=None):
        self.executed.append(query)
        return [[{"name": f"n{i}"} for i in range(200)]]


def test_sql_caps_limit_before_execution():
    stub = _StubSQLSearcher()
    s = Searcher.__new__(Searcher)
    s.versions = stub.versions
    s._execute = stub._execute
    s.sql = Searcher.sql.__get__(s, Searcher)
    r = s.sql("SELECT * FROM card")
    assert stub.executed == ["SELECT * FROM card LIMIT 200"], stub.executed
    assert r["ok"] is True
    assert r["query"] == "SELECT * FROM card"
    assert r["query_executed"] == "SELECT * FROM card LIMIT 200"
    assert r["count"] == 200
    assert r["truncated"] is True
    assert "LIMIT 200" in r["warning"]


def test_sql_return_select_caps_before_execution():
    stub = _StubSQLSearcher()
    s = Searcher.__new__(Searcher)
    s.versions = stub.versions
    s._execute = stub._execute
    s.sql = Searcher.sql.__get__(s, Searcher)
    r = s.sql("RETURN (SELECT * FROM card)")
    assert stub.executed == ["RETURN (SELECT * FROM card LIMIT 200)"], stub.executed
    assert r["query_executed"] == "RETURN (SELECT * FROM card LIMIT 200)"
    assert r["truncated"] is True