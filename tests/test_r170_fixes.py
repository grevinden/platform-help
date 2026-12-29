"""Regression for R169/N-5 (single-abbreviation hint names the typed token)."""

from __future__ import annotations

from platform_help.search import Searcher


def test_short_abbrev_hint_mentions_typed_token() -> None:
    assert Searcher._short_abbrev_hint("скд") == (
        "Короткая аббревиатура 'скд' (например 'ТЗ') не является "
        "алиасом: используйте search() с полным именем или object() "
        "с точным именем."
    )