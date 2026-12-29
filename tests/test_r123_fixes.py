"""Regression tests for the R123 audit fixes (read-time, no corpus rebuild)."""

from __future__ import annotations

from platform_help.search import Searcher, _en_phrase_key, _row_en_exact_keys
from platform_help.server import create_server


def _stub_searcher() -> Searcher:
    s = object.__new__(Searcher)
    s.versions = ["8.3.27.2490"]
    s.manifest = {}
    return s


def test_en_phrase_identity_helpers():
    assert _en_phrase_key("value table") == "valuetable"
    assert _en_phrase_key("сохранить картинку") is None
    assert _en_phrase_key("a") is None
    keys = _row_en_exact_keys({"english_name": "ValueTable", "keys": "ТаблицаЗначений,ValueTable"})
    assert "valuetable" in keys
    assert "таблицазначений" not in keys  # only ASCII identities


def test_help_schema_documents_r123_contracts():
    mcp = create_server(_stub_searcher())
    text = str(mcp._resource_manager._resources["help://schema"].fn())
    assert "'value table'" in text
    assert "логичных слов" not in text
    assert "регистрозависимые" in text
    assert "'НайтиСтроки'" in text
