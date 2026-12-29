"""Regressions for R168/D-1 (mixed-script search correction) and R168/D-2 (sql note docs)."""

from __future__ import annotations

from platform_help.search import Searcher
from platform_help.server import create_server


def test_mixed_script_layout_tokens_and_homoglyph_probes() -> None:
    assert Searcher._latin_layout_token("Masyive")
    assert Searcher._latin_layout_token("Мasyive")
    assert Searcher._latin_layout_token("Cтрока")
    assert not Searcher._latin_layout_token("1С ТЗ")
    assert not Searcher._latin_layout_token("щщщщ")

    rows = [
        {"id": "card:massiv", "name": "Массив", "type_name": "Массив", "aka": [], "english_name": "Array", "keys": [], "syntax": None},
        {"id": "card:stroka", "name": "Строка", "type_name": "Строка", "aka": [], "english_name": "String", "keys": [], "syntax": None},
    ]

    class _Stub(Searcher):
        def __init__(self):
            self._vocab = ["массив", "строка"]
            self._vocab_prefix = {"м": ["Массив"], "с": ["Строка"]}
            self._english_lower = {"array": ["card:massiv"], "string": ["card:stroka"]}
            self._load_cards = lambda ids: {r["id"]: r for r in rows if r["id"] in ids}

        def _find_object(self, name, *, version=None):
            return [r for r in rows if r["name"] == name]

    s = _Stub()
    assert s._latin_typo_candidate("Мasyive") == "Массив"
    assert s._latin_typo_candidate("Cтрока") == "Строка"
    assert s._latin_typo_candidate("messagebox") is None


def test_help_schema_documents_both_sql_note_classes() -> None:
    class _Stub:
        versions = ["8.3.27.2490"]

    mcp = create_server(_Stub())
    schema = str(mcp._resource_manager._resources["help://schema"].fn())
    assert "авто-переписывание" in schema
    assert "информационная оговорка" in schema
    assert "query_executed" in schema