"""Regression tests for the R127 audit fixes (read-time)."""

from __future__ import annotations

from platform_help.search import Searcher
from platform_help.server import create_server


def _stub_searcher() -> Searcher:
    s = object.__new__(Searcher)
    s.versions = ["8.3.27.2490"]
    s.manifest = {}
    return s


def test_graph_bare_typo_candidate_is_conservative():
    assert Searcher._graph_bare_typo_candidate("Масссив", ["Массив"]) == "Массив"
    assert Searcher._graph_bare_typo_candidate("Масссив", ["Массив", "Массивы"]) is None
    assert Searcher._graph_bare_typo_candidate("щщщщ", ["Массив"]) is None


def test_help_schema_documents_r127_contract():
    mcp = create_server(_stub_searcher())
    text = str(mcp._resource_manager._resources["help://schema"].fn())
    assert "graph(mode='path')" in text and "audit R127/F-1" in text
    assert "audit R127/F-2" in text
    assert "audit R127/F-3" in text
    assert "GROUP ALL" in text
