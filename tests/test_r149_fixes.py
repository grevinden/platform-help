"""Regression test for the R149/O-6 similar self-name exclusion."""

from __future__ import annotations

from test_search_api import _seed

from platform_help.search import Searcher


def test_similar_excludes_same_name_other_kind(tmp_path):
    db_path = tmp_path / "db"
    sidecar = tmp_path / "sidecar"
    _seed(db_path, sidecar)
    s = Searcher(db_path, sidecar, embed_url=None, rerank=False)
    try:
        rows = s._execute("SELECT * FROM card LIMIT 1")
        card = dict(rows[0][0])
        card["id"] = "card:test1"
        name = str(card.get("name") or "Массив")
        orig_exec = s._execute
        s._execute = (
            lambda q, p=None: [{"embedding": [0.1] * 4}]
            if "SELECT embedding FROM ONLY" in q else orig_exec(q, p)
        )
        s._find_object = lambda _n: [card]
        s._dense_rows = lambda _f, _v, limit=10: [{"id": "card:x", "distance": 0.1}]
        s._group = lambda hits: [
            {"canonical_id": "kaaaaaaaaaaaaaaa", "name": name, "kind": "constructor",
             "sources": {"dense_similarity": 0.99}},
            {"canonical_id": "kbbbbbbbbbbbbbbb", "name": "Другое", "kind": "type",
             "sources": {"dense_similarity": 0.9}},
        ]
        res = s.similar(name, limit=10)
        assert res["found"] is True
        assert [g["name"] for g in res["similar"]] == ["Другое"], res["similar"]
        assert res["excluded_same_name_states"] == 1
        assert "самореференсных карточек" in res["note"]
    finally:
        s.close()
