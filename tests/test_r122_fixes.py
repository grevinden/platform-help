"""Regression tests for the R121 audit fixes (read-time, no corpus rebuild)."""

from __future__ import annotations

from platform_help.search import Searcher
from platform_help.server import create_server


def _stub_searcher() -> Searcher:
    s = object.__new__(Searcher)
    s.versions = ["8.3.27.2490"]
    s.manifest = {}
    return s


def test_search_output_schema_declares_r121_fields():
    mcp = create_server(_stub_searcher())
    tools = {t.name: t for t in mcp._tool_manager.list_tools()}
    sp = tools["search"].fn_metadata.output_schema["properties"]
    for key in (
        "conceptual_intent",
        "suggested_clusters",
        "suggested_cluster_details",
        "covered_query_words",
        "uncovered_query_words",
        "partial_coverage_note",
    ):
        assert key in sp


def test_help_schema_documents_r121_contracts():
    mcp = create_server(_stub_searcher())
    text = str(mcp._resource_manager._resources["help://schema"].fn())
    assert "conceptual_intent / suggested_clusters / suggested_cluster_details" in text
    assert "covered_query_words / uncovered_query_words (search)" in text
    assert "partial_coverage_note" in text
    assert "keyword-coverage promotions" not in text  # plain Russian resource
    assert "по смыслу (покрытие ключевых слов" in text
    assert "versions дублирует covered_versions" in text
    assert "окно 150 и полный пул похожих может быть больше (на текущем" in text
    assert "'Массив.Даабвить'" in text


def test_graph_bare_typo_does_not_touch_dotted_names():
    s = _stub_searcher()
    miss = {"found": False, "hint": ""}
    s._graph_bare_typo(miss, "Массив.Даабвить", ["Добавить"])
    assert "query_correction" not in miss
