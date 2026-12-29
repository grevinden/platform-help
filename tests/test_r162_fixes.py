"""Regression for R161/N-6: batched suggestion resolution in object()."""


from __future__ import annotations

from platform_help.search import Searcher
from tests.test_search_api import _seed


def test_object_resolves_simple_suggestions_without_extra_db_scans(tmp_path, monkeypatch):
    db_path = tmp_path / "db"
    sidecar = tmp_path / "sidecar"
    _seed(db_path, sidecar)
    s = Searcher(db_path, sidecar, embed_url=None, rerank=False)
    try:
        scanned: list[str] = []
        orig = s._find_object_uncached

        def counted(name, *args, **kwargs):
            scanned.append(name)
            return orig(name, *args, **kwargs)

        monkeypatch.setattr(s, "_find_object_uncached", counted)
        out = s.object("Скопироват")
        assert out["found"] is False
        assert "Скопировать" in (out.get("suggestions") or []), out
        expected = s._find_object("Скопировать")
        got = out.get("suggestion_objects") or []
        match = [x for x in got if x.get("name") == "Скопировать"]
        assert match, got
        assert len(match) == len(expected)
        assert [r["id"] for r in match] == [r["id"] for r in expected]
        # Exactly one scan for 'Скопировать': from query_correction, not from
        # resolving the suggestion list (which uses one batched _load_cards).
        assert scanned.count("Скопировать") == 1, scanned
        assert "Скопировать" in str(out.get("query_correction") or out.get("hint") or "")
    finally:
        s.close()

def test_warmup_heats_typo_and_dotted_paths():
    class _Stub:
        def __init__(self):
            self.calls = []

        def search(self, *args, **kwargs):
            self.calls.append(("search", args))

        def object(self, *args, **kwargs):
            self.calls.append(("object", args))
            return {"found": True}

        def _parameterized_card_names(self):
            self.calls.append(("parameterized", ()))

        def _suggest(self, query, limit=5):
            self.calls.append(("suggest", (query, limit)))
            return []

        def _correct_dotted_path(self, owner, member):
            self.calls.append(("dotted", (owner, member)))
            return None

    stub = _Stub()
    s = object.__new__(Searcher)
    for name in ("search", "object", "_parameterized_card_names", "_suggest", "_correct_dotted_path"):
        setattr(s, name, getattr(stub, name))
    s.embed = None
    assert s.warmup() == {"embedding": False, "rerank": False}
    assert ("suggest", ("ПолучитьФормуу", 5)) in stub.calls
    assert ("suggest", ("Массив.Дабавить", 5)) in stub.calls
    assert ("dotted", ("Масссив", "Дабавить")) in stub.calls
