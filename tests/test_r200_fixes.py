"""Regression tests for the R200 D-1 fix (audit R199 zero-hit weak_note)."""

from __future__ import annotations

from platform_help.server import _default_weak_note


def test_empty_suggestions_does_not_reference_suggestions():
    note = _default_weak_note(
        {
            "results": [],
            "suggestions": [],
            "low_confidence": True,
            "confidence_signals": ["gibberish"],
        },
        "search",
    )
    assert "suggestions" not in note
    assert "Результатов нет" in note
    assert "ближайших имён" in note


def test_nonempty_suggestions_keeps_explanatory_sentence():
    note = _default_weak_note(
        {
            "results": [],
            "suggestions": ["ТаблицаЗначений"],
            "low_confidence": True,
            "confidence_signals": ["weak_answer"],
        },
        "search",
    )
    assert "ближайшие имена в suggestions" in note
