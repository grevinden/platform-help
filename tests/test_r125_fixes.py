"""Regression tests for the R125 audit fix (read-time, no corpus rebuild)."""

from __future__ import annotations

from platform_help.search import Searcher
from platform_help.server import create_server


def _stub_searcher() -> Searcher:
    s = object.__new__(Searcher)
    s.versions = ["8.3.27.2490"]
    s.manifest = {}
    return s


def test_correction_drops_only_lone_weak_answer():
    payload = {
        "query": "Массив.Даабвить",
        "query_correction": {"from": "Массив.Даабвить", "to": "Массив.Добавить"},
        "results": [{"name": "Добавить"}],
        "low_confidence": True,
        "weak": True,
        "weak_note": "слабо",
        "confidence_signals": ["weak_answer"],
        "hint": "Точного совпадения нет. Имя верхнего результата «Добавить» не разделяет ни одного содержательного слова запроса — он подобран только семантически. Проверьте альтернативы через object()/graph() и не выполняйте найденные операции (особенно деструктивные) без подтверждения.",
    }
    Searcher._clear_correction_weak(payload)
    assert "low_confidence" not in payload
    assert "weak" not in payload
    assert "weak_note" not in payload
    assert "confidence_signals" not in payload
    assert "подобран только семантически" not in payload["hint"]
    assert "Точного совпадения нет" in payload["hint"]

    other = {"low_confidence": True, "confidence_signals": ["weak_answer", "gibberish"]}
    Searcher._clear_correction_weak(other)
    assert other["low_confidence"] is True
    assert other["confidence_signals"] == ["weak_answer", "gibberish"]


def test_help_schema_documents_r125_contract():
    mcp = create_server(_stub_searcher())
    text = str(mcp._resource_manager._resources["help://schema"].fn())
    assert "Массив.Даабвить" in text
    assert "одиночный weak_answer" in text


def test_help_schema_documents_r125_round2_contract():
    mcp = create_server(_stub_searcher())
    text = str(mcp._resource_manager._resources["help://schema"].fn())
    assert "context_mismatch (поле search)" in text
    assert "rerank_partial_top_unscored" in text
    assert "audit R125/3" in text
    assert "audit R125/4" in text
    assert "write text to file" in text
