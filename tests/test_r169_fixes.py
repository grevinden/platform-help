"""Regression for R169/D-1 (short acronym honesty in search())."""

from __future__ import annotations

from platform_help.search import Searcher


def test_short_abbrev_tokens_excludes_words_and_exact_names() -> None:
    class _Stub(Searcher):
        def __init__(self):
            self._vocab = None
            self._vocab_prefix = None
            self._english_lower = None

        def _exact(self, name: str):
            return "МСК" if name == "МСК" else None

    s = _Stub()
    assert s._short_abbrev_tokens("1С ТЗ") == ["1с", "тз"]
    assert s._short_abbrev_tokens("ЗУП КА ДТ") == ["зуп", "ка", "дт"]
    assert s._short_abbrev_tokens("СКД открыть") == ["скд"]
    assert s._short_abbrev_tokens("получить данные из справочника") == []
    assert s._short_abbrev_tokens("МСК ТЗ") == ["тз"]