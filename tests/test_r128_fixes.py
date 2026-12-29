"""Regression tests for the R128 audit fixes (read-time, no corpus/sidecar rebuild)."""

from __future__ import annotations

from platform_help.search import Searcher
from platform_help.server import _default_weak_note, create_server


def _stub_searcher() -> Searcher:
    s = object.__new__(Searcher)
    s.versions = ["8.3.27.2490"]
    s.manifest = {}
    return s


def test_object_ambiguous_preview_weak_note_matches_found():
    note = _default_weak_note(
        {
            "low_confidence": True,
            "confidence_signals": ["ambiguous_preview"],
            "chosen_by": "ambiguity_default_preview",
            "alternatives_total": 74,
        },
        "object",
    )
    assert "Результатов нет" not in note
    assert "suggestions" not in note
    assert "preview" in note and "alternatives" in note


def test_search_miss_keeps_results_no_sentence():
    note = _default_weak_note(
        {"results": [], "low_confidence": True, "confidence_signals": ["weak_answer"]},
        "search",
    )
    assert "Результатов нет" in note


def test_stale_low_score_hint_is_removed_on_retraction():
    hint = (
        "Низкая уверенность: лучший score среди обычных карточек 0.29; "
        "в пуле кандидатов до усечения по limit 0.86 (порог 0.90 не пройден) — "
        "совпадение на уровне похожих слов/семантики, а не точных терминов справки. "
        "Уточните запрос термином 1С или начните с object('Тип'). "
        "Карточка «Гистограмма» поднята как точное совпадение по словоформе."
    )
    payload = {"hint": hint}
    Searcher._strip_stale_low_score_hint(payload)
    assert "Низкая уверенность" not in payload["hint"]
    assert "Карточка «Гистограмма»" in payload["hint"]


def test_coverage_dedup_and_dotted_owner_coverage():
    payload = {
        "results": [{"name": "Добавить", "type_name": "Массив", "owner": "Массив"}],
    }
    Searcher._align_coverage_with_query(payload, "Массив Массив Массив")
    # Audit R132/M-1: in 'Владелец Член' through a space, the owner word is
    # covered by rank1's type_name/owner; dedup keeps one 'массив' entry.
    assert payload["covered_query_words"] == ["массив"]
    assert payload["uncovered_query_words"] == []

    dotted = {
        "results": [{"name": "Добавить", "type_name": "Массив", "owner": "Массив"}],
        "score": 0.99,
    }
    Searcher._align_coverage_with_query(dotted, "Массив.Добавить")
    assert dotted["covered_query_words"] == ["массив", "добавить"]
    assert dotted["uncovered_query_words"] == []


def test_help_schema_and_search_docs_document_r128_contracts():
    mcp = create_server(_stub_searcher())
    text = str(mcp._resource_manager._resources["help://schema"].fn())
    assert "audit R128/N-1" in text
    assert "audit R128/N-3, N-4" in text
    assert "audit R128/N-6" in text
    tools = {t.name: t for t in mcp._tool_manager.list_tools()}
    assert "audit R128/N-5" in str(tools["search"].description)