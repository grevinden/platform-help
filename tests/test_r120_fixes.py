"""Regression tests for the R119 audit fixes (read-time, no corpus rebuild)."""

from __future__ import annotations

from platform_help.search import Searcher, _camel_words
from platform_help.server import create_server


def _stub_searcher() -> Searcher:
    s = object.__new__(Searcher)
    s.versions = ["8.3.27.2490"]
    s.manifest = {}
    return s


def test_camel_words_keep_acronyms():
    assert _camel_words("ВСтрокуJSON") == ["В", "Строку", "JSON"]
    assert _camel_words("ЗаписатьXMLВФайл") == ["Записать", "XML", "В", "Файл"]
    assert _camel_words("УстановитьHTTPСоединение") == ["Установить", "HTTP", "Соединение"]
    assert _camel_words("ПреобразоватьВДатуМСК") == ["Преобразовать", "В", "Дату", "МСК"]
    assert _camel_words("ПроведтиДокумент") == ["Проведти", "Документ"]


def test_r120_output_schema_and_help_schema():
    mcp = create_server(_stub_searcher())
    tools = {t.name: t for t in mcp._tool_manager.list_tools()}
    sp = tools["search"].fn_metadata.output_schema["properties"]
    gp = tools["graph"].fn_metadata.output_schema["properties"]
    assert "same_name_note" in sp
    assert "partial_match_note" in gp
    assert "covered_query_words" in gp
    assert "uncovered_query_words" in gp
    text = str(mcp._resource_manager._resources["help://schema"].fn())
    for needle in (
        "notes (card / object.notes)",
        "same_name_siblings / same_name_note",
        "owner.truncated / owner.truncation_note",
        "partial_match_note / covered_query_words / uncovered_query_words",
        "total / truncated / window_capped (graph similar)",
        "scored_results <= 1",
        "'variant'",
    ):
        assert needle in text, needle
