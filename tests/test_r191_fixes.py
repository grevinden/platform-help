"""Regression tests for the R191 fixes (R190 audit follow-up)."""

from __future__ import annotations

from platform_help.search import _EN_INTENT_VERBS, Searcher
from tests.test_search_api import _seed_r61


def test_en_show_intent_verb_recognizes_english_card_name():
    # R190/N-1: 'show a message to the user' -> rank1 'Показать' (english_name
    # 'Show') must not claim the action 'show' is absent from its name.
    assert "show" in _EN_INTENT_VERBS
    assert "show" in _EN_INTENT_VERBS["show"]


def test_weak_answer_always_has_weak_note(monkeypatch):
    # R190/N-3: weak with confidence_signals=['unspecified'] and no weak_note
    # contradicts help://schema ('иная причина — см. weak_note').
    s = object.__new__(Searcher)
    s._correction_cache = {}
    monkeypatch.setattr(s, "_exact", lambda *a, **kw: [])
    monkeypatch.setattr(
        s,
        "_search_impl",
        lambda *a, **kw: {
            "query": "message box",
            "results": [{"name": "Сообщить", "rank": 1}],
            "weak": True,
            "low_confidence": True,
            "confidence_signals": ["weak_answer", "unspecified"],
            "hint": "Подзапрос 'message' не включил слова запроса: box.",
            "took_ms": {"embedding": 0.0, "collect": 1.0, "rerank": 0.0, "suggest": 0.0, "total": 1.0},
        },
    )
    out = s._search_public("message box")
    assert out["weak"] and out["low_confidence"]
    note = out.get("weak_note") or ""
    # R192/N-8: explanation without duplicating machine fields
    # low_confidence/confidence_signals in the prose.
    assert "box" in note
    assert "confidence_signals" not in note
    assert "low_confidence=true" not in note


def test_cached_stale_weak_payload_has_weak_note():
    # R191/D1 (fb-4093b3f6c10e): a payload cached before the weak_note
    # invariant was introduced must be repaired on cache hit too.
    stale = {
        "query": "message box",
        "results": [{"name": "Сообщить", "rank": 1}],
        "weak": True,
        "low_confidence": True,
        "confidence_signals": ["weak_answer", "unspecified"],
        "hint": "Подзапрос 'message' не включил слова запроса: box.",
        "took_ms": {"embedding": 0.0, "collect": 1.0, "rerank": 0.0, "suggest": 0.0, "total": 1.0},
    }
    out = Searcher._cache_hit(stale, __import__("time").perf_counter())
    assert out["served_from_cache"] is True
    assert out["weak"] and out["low_confidence"]
    assert "box" in out["weak_note"]
    assert "confidence_signals" not in out["weak_note"]
    assert "weak_note" not in stale  # payload copy, cache record untouched


def test_distinct_with_redundant_group_by_suggests_executable_query(tmp_path):
    # R190/N-7: DISTINCT ... GROUP BY ... must still produce an executable
    # suggested_query rather than silently rejecting without guidance.
    s = _seed_r61(tmp_path)
    try:
        bad = s.sql("SELECT DISTINCT * FROM card LIMIT 3")
        assert bad["ok"] is False
        assert bad["suggested_query"] == "SELECT * FROM card LIMIT 3"
        assert s.sql(bad["suggested_query"])["ok"] is True
        # Redundant GROUP BY with DISTINCT is rejected, but the suggestion
        # strips the duplicate clause and executes cleanly (R191).
        redundant = s.sql("SELECT DISTINCT name FROM card GROUP BY name LIMIT 3")
        assert redundant["ok"] is False
        assert redundant["suggested_query"] == "SELECT name FROM card GROUP BY name LIMIT 3"
        assert s.sql(redundant["suggested_query"])["ok"] is True
        # DISTINCT(kind) and ORDER BY after GROUP BY are handled by the shim.
        paren = s.sql("SELECT DISTINCT(kind) FROM card LIMIT 3")
        assert paren["ok"] is True and "GROUP BY kind" in paren["query_executed"]
        ordered = s.sql("SELECT DISTINCT name FROM card ORDER BY name LIMIT 3")
        assert ordered["ok"] is True
        assert ordered["query_executed"].endswith("GROUP BY name ORDER BY name LIMIT 3")
    finally:
        s.close()
