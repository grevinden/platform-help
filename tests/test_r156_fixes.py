"""Regression test for R156/D-1: avoid cold full-edge scans in object()."""

from __future__ import annotations

from platform_help.search import Searcher
from platform_help.store import connect, execute, prepare_card
from tests.test_search_api import _seed


def test_parameterized_card_names_cached_and_edge_scans_avoided(tmp_path, monkeypatch):
    db_path = tmp_path / "db"
    sidecar = tmp_path / "sidecar"
    _seed(db_path, sidecar)
    db = connect(db_path)
    execute(db, "CREATE card CONTENT $row", {
        "row": prepare_card({
            "id": "card:empty_owner",
            "kind": "type",
            "name": "ПустойВладелец",
            "versions": ["8.3.27.2490"],
            "version": "8.3.27.2490",
            "canonical_id": "k0000000000000099",
            "keys": ["пустойвладелец"],
            "search_text": "пустой владелец",
            "title_text": "ПустойВладелец",
            "embedding_text": "ПустойВладелец",
            "name_words": "пустой владелец",
        })
    })
    db.close()
    s = Searcher(db_path, sidecar, embed_url=None, rerank=False)
    try:
        seen = []

        def spy(query, params=None):
            seen.append(str(query))
            return s._real_execute(query, params)

        s._real_execute = s._execute
        monkeypatch.setattr(s, "_execute", spy)
        names = s._parameterized_card_names()
        assert isinstance(names, set)
        assert len(seen) == 1
        assert "FROM card WHERE name CONTAINS '<'" in seen[0]
        # Second call is fully cached.
        assert s._parameterized_card_names() == names
        assert len(seen) == 1
        # object() on a card with no members must not trigger the two
        # ~1-2 s cold full-edge starts_with scans.
        seen.clear()
        out = s.object("ПустойВладелец")
        assert out["found"] is True
        assert not any("starts_with(in.name" in q for q in seen)
    finally:
        s.close()