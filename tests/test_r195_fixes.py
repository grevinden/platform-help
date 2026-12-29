"""Regression tests for the R195 audit fixes (R194/D1 + N-1,N-3)."""

from __future__ import annotations

from platform_help.server import _default_weak_note

META = "Ответ помечен low_confidence=true:"


def test_default_weak_note_has_no_meta_prefix():
    ambiguous = _default_weak_note(
        {"chosen_by": "ambiguity_default_preview", "alternatives_total": 12},
        "object",
    )
    generic = _default_weak_note({"results": []}, "search")
    exact_junk = _default_weak_note(
        {
            "results": [{"name": "Массив", "sources": {"exact": 0.05}}],
            "hint": "лучший ответ — точное совпадение имени объекта из запроса",
        },
        "search",
    )
    for note in (ambiguous, generic, exact_junk):
        assert note and META not in note
    assert "preview одного из 12 владельцев" in ambiguous
    assert "точное совпадение имени из запроса" in exact_junk
    assert "точного совпадения по имени нет" not in exact_junk


def test_sql_hint_names_unsupported_starts_and_regex_operators():
    from platform_help.search import Searcher

    s = object.__new__(Searcher)

    def _parse_error(query, params=None):
        raise RuntimeError("Parse error: Unexpected token")

    s._execute = _parse_error
    for q in (
        "SELECT name FROM card WHERE name STARTS 'Массив' LIMIT 3",
        "SELECT name FROM card WHERE name =~ 'Массив' LIMIT 3",
    ):
        out = s.sql(q)
        assert out["ok"] is False
        assert "STARTS" in out["hint"] and "=~" in out["hint"]
        assert "string::starts_with(name, 'Массив')" in out["hint"]
