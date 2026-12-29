"""Regression tests for the R132 audit fixes (read-time, no corpus/sidecar rebuild)."""

from __future__ import annotations

from platform_help.search import Searcher
from platform_help.server import create_server


def test_owner_hay_covers_space_separated_owner_member() -> None:
    row = {"name": "НайтиСтроки", "type_name": "ТаблицаЗначений", "owner": "ТаблицаЗначений"}
    words = ["таблицазначений", "найтистроки"]
    assert "таблицазначений" in Searcher._owner_hay(row, "ТаблицаЗначений НайтиСтроки", words)
    assert Searcher._owner_hay(row, "найти элемент", ["найти", "элемент"]) == ""
    assert Searcher._owner_hay({}, "ТаблицаЗначений.НайтиСтроки", words) == ""


def test_graph_close_candidates_machine_criterion() -> None:
    close, near = Searcher._graph_close_candidates(
        "ЗаписТекста", ["ЗаписьТекста", "ЗаписатьТекст"]
    )
    assert close == ["ЗаписьТекста"]
    assert near == ["ЗаписатьТекст"]
    assert Searcher._graph_bare_typo_candidate("ЗаписТекста", ["ЗаписьТекста", "ЗаписатьТекст"]) == "ЗаписьТекста"


def _stub_searcher() -> Searcher:
    s = object.__new__(Searcher)
    s.versions = ["8.3.27.2490"]
    s.manifest = {}
    return s


def test_help_schema_documents_r132_contracts() -> None:
    mcp = create_server(_stub_searcher())
    text = str(mcp._resource_manager._resources["help://schema"].fn())
    for needle in (
        "audit R132/M-1",
        "audit R132/L-1",
        "audit R132/L-3",
        "audit R132/L-4",
        "rejected_close_candidates",
        "0.85",
    ):
        assert needle in text, needle
