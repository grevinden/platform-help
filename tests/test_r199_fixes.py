""""Regression tests for the R199 minor UX fixes (audit R196 §5)."""

from __future__ import annotations

from platform_help.search import Hit, Searcher


def test_group_scores_are_capped_at_one():
    s = object.__new__(Searcher)
    s.versions = ["8.3.27.2490"]
    s._execute = lambda *a, **k: []
    s._load_cards = lambda ids: {
        "card:x": {
            "id": "card:x", "canonical_id": "kx", "name": "Массив",
            "kind": "type", "english_name": "Array",
        }
    }
    groups = s._group([Hit(id="card:x", score=1.075401, sources={})])
    assert [g["canonical_id"] for g in groups] == ["kx"]
    assert groups[0]["score"] == 1.0


def test_score_note_declares_clamped_scale():
    src = Searcher.__dict__["_search_impl"].__code__.co_consts
    assert any("приведён к шкале 0..1" in str(c) for c in src)
