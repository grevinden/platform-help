"""Regression tests for the R130 audit fixes (read-time, no corpus/sidecar rebuild)."""

from __future__ import annotations

from platform_help.search import Searcher, _shape_junk_tokens
from platform_help.server import create_server


def _stub_searcher() -> Searcher:
    s = object.__new__(Searcher)
    s.versions = ["8.3.27.2490"]
    s.manifest = {}
    return s


def test_shape_junk_detector_keeps_valid_name_next_to_noise():
    assert _shape_junk_tokens("щщщщ Массив.Даабвить") == ["щщщщ"]
    assert _shape_junk_tokens("щщщщ ТаблицаЗначений") == ["щщщщ"]


def test_clear_correction_weak_keeps_gibberish_signal():
    payload = {
        "low_confidence": True,
        "confidence_signals": ["gibberish"],
        "junk_tokens": ["щщщщ"],
        "hint": "Слова 'щщщщ' не похожи на термины справки 1С.",
    }
    Searcher._clear_correction_weak(payload)
    assert payload["low_confidence"] is True
    assert payload["confidence_signals"] == ["gibberish"]
    assert payload["junk_tokens"] == ["щщщщ"]


def test_help_schema_documents_r130_contracts():
    mcp = create_server(_stub_searcher())
    text = str(mcp._resource_manager._resources["help://schema"].fn())
    assert "audit R130/F-1" in text
    assert "audit R130/F-2" in text
    assert "audit R130/F-3" in text
    assert "1e-6 мс" in text
    assert "to совпадает с query_executed" in text
