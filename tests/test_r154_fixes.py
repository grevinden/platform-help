"""Regression tests for R154/N-4 (Latin typo correction) and N-6 (cold object warmup)."""

from __future__ import annotations

from platform_help.search import Searcher
from platform_help.server import create_server


class _LatinTypoStub:
    def __init__(self):
        self._vocab = ["массив", "строка", "число"]
        self._vocab_prefix = {"м": ["Массив"], "с": ["Строка"], "ч": ["Число"]}
        self._english_lower = {
            "array": ["card:array"],
            "valuelist": ["card:valuelist"],
            "string": ["card:string"],
        }
        self._rows = {
            "card:array": {"name": "Массив"},
            "card:valuelist": {"name": "СписокЗначений"},
            "card:string": {"name": "Строка"},
        }

    def _vocab_tokens(self):
        return self._vocab

    def _find_object(self, name, **kw):
        return bool(name)

    def _load_cards(self, ids):
        return {i: self._rows[i] for i in ids if i in self._rows}

    def _latin_typo_candidate(self, name):
        return Searcher._latin_typo_candidate(self, name)

    def _latin_typo_correction(self, name, label):
        return Searcher._latin_typo_correction(self, name, label)


def test_latin_typo_candidates():
    s = _LatinTypoStub()
    assert s._latin_typo_candidate("Masyive") == "Массив"
    assert s._latin_typo_candidate("Arrray") == "Массив"
    assert s._latin_typo_candidate("ValuList") == "СписокЗначений"
    assert s._latin_typo_candidate("Stringg") == "Строка"
    assert s._latin_typo_candidate("щщщщ") is None
    assert s._latin_typo_candidate("messagebox") is None
    corr = s._latin_typo_correction("Masyive", "object()")
    assert corr and corr["from"] == "Masyive" and corr["to"] == "Массив"
    assert "object()" in corr["note"]


def test_warmup_heats_object_path():
    class _Stub:
        def __init__(self):
            self.calls = []

        def search(self, *args, **kwargs):
            self.calls.append(("search", args))

        def object(self, *args, **kwargs):
            self.calls.append(("object", args))
            return {"found": True}

    stub = _Stub()
    s = object.__new__(Searcher)
    s.search = stub.search
    s.object = stub.object
    s.embed = None
    assert s.warmup() == {"embedding": False, "rerank": False}
    assert any(c[0] == "object" and c[1] == ("Число",) for c in stub.calls)


def test_schema_documents_n4_and_n5():
    stub = object.__new__(Searcher)
    stub.versions = ["8.3.27.2490"]
    mcp = create_server(stub)
    text = str(mcp._resource_manager._resources["help://schema"].fn())
    assert "Masyive" in text and "Arrray" in text
    assert "авто-кап LIMIT 200 не вставляется" in text