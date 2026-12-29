"""Regressions for R167/D-1 (mixed-script typo) and R167/D-2 (DROP/MERGE guard)."""

from __future__ import annotations

import pytest

from platform_help.search import Searcher, ensure_read_only


@pytest.mark.parametrize(
    "query",
    [
        "SELECT name FROM card DROP TABLE card",
        "SELECT * FROM card /* x */ MERGE card SET name='y'",
        "RETURN (DROP card)",
        "SELECT * FROM card WHERE name = 'drop'",
        "SELECT * FROM card /* merge nothing */ LIMIT 2",
    ],
)
def test_drop_and_merge_guard_classifies_or_ignores_literals(query: str) -> None:
    if "WHERE name = 'drop'" in query or "/* merge nothing */" in query:
        assert ensure_read_only(query).startswith("SELECT")
    else:
        with pytest.raises(ValueError) as exc:
            ensure_read_only(query)
        assert "read-only" in str(exc.value).lower()


def test_mixed_script_homoglyph_typo_candidate() -> None:
    """R167/D-1: Cyrillic 'М' inside 'Masyive' must not yield a random nearest name."""
    rows = [
        {"id": "card:massiv", "name": "Массив", "type_name": "Массив", "aka": [], "english_name": "Array", "keys": [], "syntax": None},
        {"id": "card:passiv", "name": "Пассивный", "type_name": "ВидСчета", "aka": [], "english_name": None, "keys": [], "syntax": None},
        {"id": "card:chislo", "name": "Число", "type_name": "Число", "aka": [], "english_name": "Number", "keys": [], "syntax": None},
    ]

    class _Stub(Searcher):
        def __init__(self):
            self._vocab = ["массив", "пассивный", "число"]
            self._vocab_prefix = {"м": ["Массив"], "п": ["Пассивный"], "ч": ["Число"]}
            self._english_lower = {"array": ["card:massiv"], "number": ["card:chislo"]}
            self._load_cards = lambda ids: {r["id"]: r for r in rows if r["id"] in ids}

        def _find_object(self, name, *, version=None):
            return [r for r in rows if r["name"] == name]

    s = _Stub()
    assert s._latin_typo_candidate("Мasyive") == "Массив"
    assert s._latin_typo_candidate("Masyive") == "Массив"
    assert s._latin_typo_candidate("Chislo") == "Число"
    assert s._latin_typo_candidate("щщщщ") is None