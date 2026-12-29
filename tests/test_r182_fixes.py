"""Regression for R182/D-1 and R182/N-2."""

from __future__ import annotations

from test_r177_fixes import _seed

from platform_help.search import _rank_boost_promotion


def test_exact_name_boost_inversion_is_explained():
    rows = [
        {"name": "Предупреждение", "sources": {"exact": 0.04918, "rerank": 0.0033}},
        {"name": "Отправитель", "sources": {"rerank": 1.0}},
    ]
    promo = _rank_boost_promotion("DoMessageBox", rows)
    assert promo is not None
    assert promo["reason"] == "exact_name_boost_over_cross_encoder"
    assert promo["name"] == "Предупреждение"
    assert promo["previous_top"] == "Отправитель"
    assert promo["rerank"] == 0.0033
    assert promo["previous_top_rerank"] == 1.0


def test_intent_boost_inversion_keeps_existing_reason():
    rows = [
        {"name": "ПолучитьИспользованиеЖурналаРегистрации", "sources": {"rerank": 0.1188}},
        {"name": "РегистрСведенийЗапись", "sources": {"rerank": 1.0}},
    ]
    promo = _rank_boost_promotion("получить все записи регистра", rows)
    assert promo is not None and promo["reason"] == "intent_boost_unscored_at_sort"


def test_no_false_promotion_on_monotonic_rerank():
    rows = [
        {"name": "Содержит", "sources": {"rerank": 0.99}},
        {"name": "НеСодержит", "sources": {"rerank": 0.10}},
    ]
    assert _rank_boost_promotion("строка содержит подстроку", rows) is None


def test_empty_edges_junk_query_has_consistent_weak_note(tmp_path):
    # R182/D-1: junk-only query with no edges must not claim "edges built" or
    # reference junk_terms_in_query/score=1.0 after warning_code became empty_edges_result.
    s = _seed(tmp_path)
    try:
        r = s.edges("щщщщ", relation=None, limit=5)
        assert r["found"] is False
        assert r["warning_code"] == "empty_edges_result"
        assert r["low_confidence"] is True and r["weak"] is True
        assert r["confidence_signals"] == ["gibberish"]
        note = r.get("weak_note") or ""
        assert "построены по остальным словам" not in note
        assert "junk_terms_in_query" not in note
        assert "score=1.0" not in note
        assert "совпадений по тексту связей нет" in note
        assert "щщщщ" in note
    finally:
        s.close()
