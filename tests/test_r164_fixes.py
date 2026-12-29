"""Regression for R164: bigger rerank cap on large limits, stable small-limit pool."""


from __future__ import annotations

from platform_help.search import Hit, Searcher
from tests.test_search_api import _seed


class _FakeEmbed:
    def __init__(self):
        self.sent: list[int] = []

    def rerank(self, query, candidates):
        self.sent.append(len(candidates))
        return {cid: 0.5 for cid, _text in candidates}

    def close(self):
        return None


def test_rerank_cap_extends_for_large_limits_but_keeps_small_pool(tmp_path, monkeypatch):
    db_path = tmp_path / "db"
    sidecar = tmp_path / "sidecar"
    _seed(db_path, sidecar)
    s = Searcher(db_path, sidecar, embed_url=None, rerank=False)
    fake = _FakeEmbed()
    s.embed = fake
    s.rerank_enabled = True
    try:
        hits = {
            f"card:c{i}": Hit(id=f"card:c{i}", score=1.0 - i / 1000, sources={})
            for i in range(60)
        }
        monkeypatch.setattr(
            s,
            "_load_cards",
            lambda ids: {
                str(cid): {
                    "id": str(cid),
                    "name": f"Объект{i}",
                    "canonical_id": f"k{i:016d}",
                    "kind": "type",
                    "version": "8.3.27.2490",
                }
                for i, cid in enumerate(ids)
            },
        )
        assert s._rerank("запрос", hits, limit=40) == "ok"
        assert fake.sent[-1] == 40
        hits = {
            f"card:c{i}": Hit(id=f"card:c{i}", score=1.0 - i / 1000, sources={})
            for i in range(60)
        }
        assert s._rerank("запрос", hits, limit=8) == "ok"
        assert fake.sent[-1] == 10
        assert hits["card:c0"].score == 0.45 + 0.55
    finally:
        s.close()
