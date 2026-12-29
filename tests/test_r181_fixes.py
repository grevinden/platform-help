"""Regression for R181/D-1 (weak invariant) and R180/N-1 (boost reason)."""

from __future__ import annotations

from test_r177_fixes import _seed


def test_low_confidence_weak_answer_restores_weak_flag(tmp_path, monkeypatch):
    s = _seed(tmp_path)
    payload = {
        "query": "получить все записи регистра",
        "results": [{"rank": 1, "name": "ПолучитьИспользованиеЖурналаРегистрации", "score": 0.36, "sources": {}}],
        "low_confidence": True,
        "confidence_signals": ["weak_answer"],
    }
    monkeypatch.setattr(s, "_search_impl", lambda *a, **kw: payload)
    try:
        r = s.search("получить все записи регистра", limit=8)
        assert r["low_confidence"] is True
        assert r["weak"] is True
        assert r["confidence_signals"] == ["weak_answer"]
    finally:
        s.close()


def test_rank_boost_promoted_explains_unscored_intent_lift(tmp_path, monkeypatch):
    s = _seed(tmp_path)
    payload = {
        "query": "получить все записи регистра",
        "results": [
            {"rank": 1, "name": "ПолучитьИспользованиеЖурналаРегистрации", "score": 0.36,
             "sources": {"rerank": 0.1188}},
            {"rank": 2, "name": "РегистрСведенийЗапись", "score": 0.996,
             "sources": {"rerank": 1.0}},
        ],
        "rank_over_score": True,
        "low_confidence": True,
        "weak": True,
        "confidence_signals": ["weak_answer"],
    }
    monkeypatch.setattr(s, "_search_impl", lambda *a, **kw: payload)
    try:
        r = s.search("получить все записи регистра", limit=8)
        flag = r.get("rank_boost_promoted") or {}
        assert flag.get("reason") == "intent_boost_unscored_at_sort", flag
        assert flag.get("previous_top") == "РегистрСведенийЗапись", flag
        assert flag.get("previous_top_rerank") == 1.0, flag
        assert "пост-ранжирования" in flag.get("note", ""), flag
    finally:
        s.close()
