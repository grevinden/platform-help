"""Regressions for R165: batched path adjacency and deferred path card loads."""

from __future__ import annotations

from platform_help.search import Searcher


class _FakeAdj:
    def __init__(self, calls: list[int]):
        self.calls = calls

    def __call__(self, records, *, direction="both"):
        self.calls.append(len(records))
        return {
            "card:a": [("card:b", "has_method", "->")],
            "card:b": [("card:c", "returns_type", "->")],
            "card:c": [("card:b", "returns_type", "<-")],
        }


def test_adjacent_edges_many_batches_and_normalizes(monkeypatch):
    s = Searcher.__new__(Searcher)
    calls: list[tuple[str, dict]] = []

    def fake_execute(query, params=None):
        calls.append((query, params or {}))
        node = params["ids"][0]
        if "->has_method->" in query:
            return [[{"id": node, "nodes": ["card:b"]}]]
        return [[{"id": node, "nodes": []}]]

    monkeypatch.setattr(s, "_execute", fake_execute)
    out = s._adjacent_edges_many(["card:a", "card:b"], direction="out")
    assert set(out) == {"card:a", "card:b"}
    assert out["card:a"] == []
    # One query per relation table (10), not 20*2 nodes.
    assert len(calls) == 10
    assert all("<-" not in q for q, _ in calls)


def test_path_defers_card_loads_to_final_path(monkeypatch):
    s = Searcher.__new__(Searcher)
    s._adjacent_edges_many = _FakeAdj([])
    loaded: list[list[str]] = []

    def fake_load(ids):
        loaded.append(list(ids))
        return {
            "card:a": {"id": "card:a", "name": "Источник"},
            "card:b": {"id": "card:b", "name": "Промежуточный"},
            "card:c": {"id": "card:c", "name": "Цель"},
        }

    s._load_cards = fake_load
    s._find_object = lambda name, version=None: [fake_load([name]).get(name)] if name in ("card:a", "card:c") else []
    res = s.path("card:a", "card:c", max_depth=4)
    assert res.get("found") is True
    assert res.get("length") == 2
    assert [n.get("name") for n in res["path"]] == ["Источник", "Промежуточный", "Цель"]
    # Only batched card loads covering path nodes (plus end resolution).
    assert all(len(ids) <= 3 for ids in loaded)