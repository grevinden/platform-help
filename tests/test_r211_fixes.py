"""Audit R211: M-1 weak_answer rule (2) also guards the keyword-coverage
promotion; M-2 partial_coverage_note never coexists with low_confidence;
M-3 owner-name words are credited atomically; the graph path outcome with one
correctable end is documented.
"""

from __future__ import annotations

import threading

from platform_help.search import Searcher
from platform_help.server import create_server


def _stub_searcher() -> Searcher:
    s = object.__new__(Searcher)
    s.versions = ["8.3.27.2490"]
    s.manifest = {}
    return s


# ---------------------------------------------------------------- M-1 rule (2)


def _cp_payload(score: float = 0.85, **extra):
    payload = {
        "results": [{"name": "СообщениеПользователю", "score": score,
                     "sources": {"dense": 0.01}}],
        "concept_promoted": {
            "name": "СообщениеПользователю",
            "reason": "query_keyword_coverage",
            "note": "по совпадению ключевых слов запроса (это не точное имя)",
        },
        "covered_query_words": ["сообщение", "пользователю"],
        "uncovered_query_words": ["output"],
        "hint": " Карточка «СообщениеПользователю» поднята на rank1.",
    }
    payload.update(extra)
    return payload


def test_keyword_coverage_partial_low_score_gets_weak_trio():
    payload = _cp_payload()
    signals: list[str] = []
    Searcher._keyword_coverage_weak_rule(payload, signals)
    assert payload["weak"] is True and payload["low_confidence"] is True
    assert "weak_answer" in payload["confidence_signals"]
    assert signals == ["weak_answer"]
    assert "частичное покрытие" in payload["weak_note"]
    assert "output" in payload["weak_note"]
    assert payload["hint"].endswith(payload["weak_note"])


def test_keyword_coverage_exemptions_hold():
    # score >= 0.90 — rule (2) is a < 0.90 rule
    p = _cp_payload(score=0.93)
    Searcher._keyword_coverage_weak_rule(p, [])
    assert "weak" not in p
    # complete coverage — nothing partial to mark
    p = _cp_payload(uncovered_query_words=[])
    Searcher._keyword_coverage_weak_rule(p, [])
    assert "weak" not in p
    # an explicit correction is its own honesty signal
    p = _cp_payload(query_correction={"from": "x", "to": "y"})
    Searcher._keyword_coverage_weak_rule(p, [])
    assert "weak" not in p
    # rank1 reached through an exact/aka channel is name-protected
    p = _cp_payload()
    p["results"][0]["sources"] = {"exact": 1.0}
    Searcher._keyword_coverage_weak_rule(p, [])
    assert "weak" not in p
    # a promotion of another reason keeps the old behaviour
    p = _cp_payload()
    p["concept_promoted"]["reason"] = "semantic_top"
    Searcher._keyword_coverage_weak_rule(p, [])
    assert "weak" not in p
    # already-armed low_confidence is not double-processed
    p = _cp_payload(low_confidence=True, weak=True,
                    confidence_signals=["gibberish"], weak_note="шум")
    Searcher._keyword_coverage_weak_rule(p, ["gibberish"])
    assert p["confidence_signals"] == ["gibberish"]


# ---------------------------------------------------------------- M-2 pcn ⊥ lc


def test_weak_note_strip_drops_pcn_on_low_confidence():
    payload = {
        "results": [{"name": "Табличная часть", "score": 0.967738}],
        "weak": True,
        "low_confidence": True,
        "confidence_signals": ["weak_answer"],
        "weak_note": "Токен запроса «Документ» совпадает с точным именем…",
        "partial_coverage_note": "Верхний результат «Табличная часть» не покрывает…",
    }
    out = Searcher._ensure_weak_note(payload)
    assert "partial_coverage_note" not in out
    assert out["weak_note"].startswith("Токен запроса")
    # the input object was not mutated
    assert "partial_coverage_note" in payload


def test_pcn_survives_without_low_confidence():
    payload = {
        "results": [{"name": "Очистить", "score": 0.99}],
        "partial_coverage_note": "Верхний результат «Очистить» не покрывает…",
    }
    out = Searcher._ensure_weak_note(payload)
    assert out.get("partial_coverage_note") == payload["partial_coverage_note"]


def test_pcn_stripped_through_search_wrapper():
    s = _stub_searcher()
    s._cache_lock = threading.RLock()
    s._db_lock = threading.RLock()
    s._miss_cache = {}
    s._positive_cache = {}
    s._correction_cache = {}
    s._exact = lambda q: False
    s._find_object = lambda q, version=None: []
    s._search_impl = lambda query, **kw: {
        "query": query,
        "results": [{"name": "Табличная часть", "score": 0.967738}],
        "weak": True,
        "low_confidence": True,
        "confidence_signals": ["weak_answer"],
        "partial_coverage_note": "Верхний результат «Табличная часть»…",
        "versions": s.versions,
        "available_versions": s.versions,
    }
    res = s.search("what is the best way to iterate over all rows", limit=10)
    assert res["weak"] is True
    assert "partial_coverage_note" not in res


# ---------------------------------------------------------------- M-3 owner atom


_TABLEROW = {"name": "Очистить", "type_name": "Табличная часть",
             "owner": "Табличная часть"}


def test_owner_coverage_is_atomic_in_align():
    payload = {"results": [dict(_TABLEROW)], "score": 0.99}
    Searcher._align_coverage_with_query(
        payload, "как обойти все строки табличной части документа"
    )
    cov = payload["covered_query_words"]
    unc = payload["uncovered_query_words"]
    assert "табличной" in cov and "части" in cov, (cov, unc)
    # uncovered never carries a word of the owner whose word is covered
    assert "части" not in unc, unc
    # ordinary words keep their own verdict
    assert "обойти" in unc and "документа" in unc, unc


def test_owner_atom_requires_a_covered_owner_word_first():
    # nothing of the owner was matched -> no atomic credit
    payload = {"results": [dict(_TABLEROW)], "score": 0.99}
    Searcher._align_coverage_with_query(payload, "как обойти все строки документа")
    assert payload["covered_query_words"] == []
    assert "строки" in payload["uncovered_query_words"]


def test_owner_atom_splits_camelcase_and_keeps_r128_parity():
    # 'Владелец Член' parity (R128/M-1) must not regress
    payload = {"results": [{"name": "НайтиСтроки", "type_name": "Массив",
                            "owner": "Массив"}], "score": 0.99}
    Searcher._align_coverage_with_query(payload, "массив найтистроки")
    assert payload["covered_query_words"] == ["массив", "найтистроки"]
    assert payload["uncovered_query_words"] == []
    # CamelCase owner 'ТабличнаяЧасть' splits into words for the same rule
    extra = Searcher._owner_atomic_extra(
        ["табличной", "части", "документа"], ["табличной"],
        {"type_name": "ТабличнаяЧасть"},
    )
    assert extra == ["части"]
    assert Searcher._owner_name_words({"type_english": "TablePart"}) == [
        "table", "part"
    ]


# ---------------------------------------------------------------- schema


def test_schema_wording_r211():
    text = str(
        create_server(_stub_searcher())._resource_manager._resources[
            "help://schema"
        ].fn()
    )
    # M-1: rule (2) names the keyword-coverage branch
    assert "правило действует и на промоцию по ключевым словам" in text
    assert "output сообщение пользователю" in text
    # M-2: late low_confidence removes partial_coverage_note
    assert "снимают partial_coverage_note на финальной сборке" in text
    # M-3: atomic owner coverage
    assert "Покрытие словами владельца" in text
    # observation: path with one correctable end is defined
    assert "в missing_roles остаются" in text
    assert "resolved.source/resolved.target=null" in text