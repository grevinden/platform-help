"""Regression tests for the R118 audit fixes (read-time, no corpus rebuild)."""

from __future__ import annotations

from platform_help.search import Searcher
from platform_help.server import create_server


def _stub_searcher() -> Searcher:
    s = object.__new__(Searcher)
    s.versions = ["8.3.27.2490"]
    s.manifest = {}
    return s


def test_cache_hit_is_deep_copied():
    s = _stub_searcher()
    row = {"rank": 1, "name": "ПочтовоеСообщение", "sources": {"rerank": 1.0}}
    cached = {"query": "message", "results": [row], "served_from_cache": False}
    out = s._cache_hit(cached, __import__("time").perf_counter(), "message")
    out["results"][0]["rank"] = 2
    out["results"][0]["sources"]["rerank"] = 0.1
    assert cached["results"][0]["rank"] == 1
    assert cached["results"][0]["sources"]["rerank"] == 1.0


def test_graph_bare_typo_exposes_query_correction():
    s = _stub_searcher()
    miss = {"found": False, "hint": "Укажите точное имя."}
    s._graph_bare_typo(miss, "Масссив", ["Массив"])
    assert miss["query_correction"]["to"] == "Массив"
    assert "query_correction" in miss["hint"]
    # No distant guess
    miss2 = {"found": False, "hint": ""}
    s._graph_bare_typo(miss2, "Рекурсия", ["Ресурс"])
    assert "query_correction" not in miss2
    # Dotted names handled by the dotted branch, not here
    miss3 = {"found": False, "hint": ""}
    s._graph_bare_typo(miss3, "Массив.Дабавить", ["Массив.Добавить"])
    assert "query_correction" not in miss3


def test_help_schema_documents_r118_contracts():
    mcp = create_server(_stub_searcher())
    text = str(mcp._resource_manager._resources["help://schema"].fn())
    assert "term, kind, expansion" in text
    assert "notes (card / object.notes)" in text and "object('Послать')" in text
    assert "в neighbors/path/similar" in text
    assert "в пустых выдачах они не эмитятся" in text
    assert "В graph() query_correction также" in text
