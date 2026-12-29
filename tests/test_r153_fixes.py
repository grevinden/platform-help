"""Regression tests for R153/N-4 (graph typo auto-substitution) and N-5 (sql cap)."""

from __future__ import annotations

import json

from platform_help.search import Searcher
from platform_help.server import create_server


class _StubGraphSearcher:
    versions = ["8.3.27.2490"]

    def __init__(self) -> None:
        self.calls: list[tuple[str, tuple, dict]] = []

    @staticmethod
    def _miss(name: str) -> dict:
        return {
            "found": False,
            "ambiguous": False,
            "suggestions": ["Массив"],
            "query_correction": {
                "from": name,
                "to": "Массив",
                "note": "проверьте 'Массив'",
            },
            "hint": "Возможно, вы имели в виду 'Массив'",
        }

    def neighbors(self, name: str, **kw):
        self.calls.append(("neighbors", (name,), kw))
        if name == "Масссив":
            return self._miss(name)
        return {"found": True, "name": name, "edges": [{"from": name}]}

    def similar(self, name: str, **kw):
        self.calls.append(("similar", (name,), kw))
        if name == "Масссив":
            return self._miss(name)
        return {"found": True, "name": name, "similar": [{"name": name}]}


def test_graph_neighbors_and_similar_auto_correct_typo() -> None:
    stub = _StubGraphSearcher()
    mcp = create_server(stub)
    tools = {t.name: t for t in mcp._tool_manager.list_tools()}
    for mode, key in (("neighbors", "edges"), ("similar", "similar")):
        res = tools["graph"].fn(mode=mode, name="Масссив")
        payload = json.loads(res.content[0].text)
        assert payload.get("found") is True
        assert payload.get(key)
        assert payload.get("query_correction", {}).get("to") == "Массив"
        assert "автоматически подставлено" in str(payload.get("note") or "").lower()
    assert [c[:2] for c in stub.calls] == [
        ("neighbors", ("Масссив",)), ("neighbors", ("Массив",)),
        ("similar", ("Масссив",)), ("similar", ("Массив",)),
    ]


class _StubSQLSearcher:
    versions = ["8.3.27.2490"]

    def __init__(self):
        self.executed = []

    def _execute(self, query, params=None):
        self.executed.append(query)
        raise RuntimeError("Parse error: Unexpected end of file, expected multi-line comment to end.")


def test_sql_does_not_inject_limit_into_unterminated_comment() -> None:
    stub = _StubSQLSearcher()
    s = Searcher.__new__(Searcher)
    s.versions = stub.versions
    s._execute = stub._execute
    s.sql = Searcher.sql.__get__(s, Searcher)
    q = "SELECT * FROM card /* unterminated"
    r = s.sql(q)
    assert stub.executed == [q], stub.executed
    assert "LIMIT" not in str(r.get("error_raw") or "")
    assert "multi-line comment" in str(r.get("error_raw") or "")
