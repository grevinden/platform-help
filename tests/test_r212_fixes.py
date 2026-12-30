"""Audit R212: M-1 makes the score=1.0 promise deterministic for the exact
requested name; M-2 stops crediting english_substr substring hits as covered
query words.
"""

from __future__ import annotations

from platform_help.search import Searcher
from platform_help.server import create_server

# ------------------------------------------------------- identity predicate


def test_identity_top_exact_channel():
    # 'Массив' pattern: exact name channel protects the winner.
    assert Searcher._is_identity_top(
        {"name": "Массив", "sources": {"exact": 1.0, "rerank": 1.0}}, "Массив"
    )
    # 'Записать' pattern: no exact channel, but the name IS the whole query.
    assert Searcher._is_identity_top(
        {"name": "Записать", "sources": {"colbert": 0.5, "rerank": 1.0}}, "Записать"
    )
    # 'Добавить' kept its pre-R212 behaviour too (name==query, no exact).
    assert Searcher._is_identity_top(
        {"name": "Добавить", "sources": {"template_member": 0.9}}, "Добавить"
    )


def test_identity_top_homonym_exclusion():
    # R201/N-2: one token of a long question is not the requested name.
    assert not Searcher._is_identity_top(
        {"name": "Период", "sources": {"dense": 0.4, "rerank": 1.0}},
        "выборка из регистра сведений за период",
    )
    # semantic answers stay outside the identity
    assert not Searcher._is_identity_top(
        {"name": "Очистить", "sources": {"dense": 0.4}},
        "как обойти все строки табличной части документа",
    )


# --------------------------------------------------- deterministic 1.0 grant


def _win_payload(score: float = 0.968662, **extra):
    payload = {
        "query": "Массив",
        "results": [
            {"name": "Массив", "kind": "type", "score": score,
             "sources": {"exact": 1.0, "rerank": 1.0}},
            {"name": "Добавить", "kind": "method", "score": 0.61,
             "sources": {"dense": 0.3}},
        ],
    }
    payload.update(extra)
    return payload


def test_identity_rank1_becomes_exactly_1():
    payload = _win_payload()
    out = Searcher._ensure_weak_note(payload)
    assert out["results"][0]["score"] == 1.0
    # the rest of the window is untouched, no inversion can appear
    assert out["results"][1]["score"] == 0.61
    # copy-on-write: the caller's payload keeps the honest value
    assert payload["results"][0]["score"] == 0.968662


def test_semantic_rank1_keeps_capped_value():
    payload = {
        "query": "как обойти все строки табличной части документа",
        "results": [{"name": "Очистить", "kind": "method", "score": 0.99,
                     "sources": {"dense": 0.4, "rerank": 1.0}}],
    }
    out = Searcher._ensure_weak_note(payload)
    assert out["results"][0]["score"] == 0.99


def test_nested_probe_pass_is_not_forced():
    # Inner probe passes hand their payload to the outer pass, whose
    # score-gated weak branches must still judge the honest value.
    Searcher._answer_depth.value = 2
    try:
        out = Searcher._ensure_weak_note(_win_payload())
        assert out["results"][0]["score"] == 0.968662
    finally:
        Searcher._answer_depth.value = 0


def test_weak_identity_answer_keeps_markers_with_1():
    # coexistence is by design: 1.0 means 'this IS the name you asked for',
    # weak/low_confidence keep telling the confidence story (and pcn stays
    # stripped per R211/M-2).
    payload = _win_payload(
        score=0.111667,
        weak=True,
        low_confidence=True,
        confidence_signals=["weak_answer"],
        weak_note="нет порога",
        partial_coverage_note="не покрывает…",
    )
    out = Searcher._ensure_weak_note(payload)
    assert out["results"][0]["score"] == 1.0
    assert out["weak"] is True and out["low_confidence"] is True
    assert "partial_coverage_note" not in out


# --------------------------------------------------------- M-2 english_substr


_ES_ROW = {"name": "ПоказатьПредупреждение", "english_name": "ShowMessageBox",
           "kind": "global_function",
           "sources": {"english_substr": 0.9, "dense": 0.4}}


def test_substr_channel_words_are_not_covered():
    payload = {"results": [dict(_ES_ROW)], "score": 0.4544}
    Searcher._align_coverage_with_query(payload, "message box")
    assert payload["covered_query_words"] == []
    assert payload["uncovered_query_words"] == ["message", "box"]


def test_full_english_name_still_covers():
    row = {"name": "ПоказатьСообщение", "english_name": "MessageBox",
           "sources": {"english_substr": 0.9}}
    payload = {"results": [row], "score": 0.9}
    Searcher._align_coverage_with_query(payload, "messagebox")
    assert payload["covered_query_words"] == ["messagebox"]
    assert payload["uncovered_query_words"] == []


def test_glued_substring_is_not_covered():
    # bare 'messagebox' vs ShowMessageBox: glued substring only — uncovered,
    # same ruling the bare-token branch gives (R140/L-3 stays true).
    payload = {"results": [dict(_ES_ROW)], "score": 0.4544}
    Searcher._align_coverage_with_query(payload, "messagebox")
    assert payload["covered_query_words"] == []
    assert payload["uncovered_query_words"] == ["messagebox"]


def test_rows_without_the_channel_keep_old_ruling():
    # fb-c62d4d938bf1: English words still match english_name on ordinary
    # answers («current» ⊂ CurrentDate) — the exemption is channel-scoped.
    row = {"name": "ТекущаяДата", "english_name": "CurrentDate",
           "sources": {"dense": 0.3}}
    payload = {"results": [row], "score": 0.5}
    Searcher._align_coverage_with_query(payload, "get current date")
    assert "current" in payload["covered_query_words"]
    assert "date" in payload["covered_query_words"]


def test_russian_coverage_untouched_by_es_rule():
    payload = {"results": [dict(_ES_ROW, name="ПредставлениеСообщения")],
               "score": 0.9}
    Searcher._align_coverage_with_query(payload, "представление сообщения")
    assert payload["covered_query_words"] == ["представление", "сообщения"]
    assert payload["uncovered_query_words"] == []


# ---------------------------------------------------------------- schema


def test_schema_wording_r212():
    s = object.__new__(Searcher)
    s.versions = ["8.3.27.2490"]
    s.manifest = {}
    text = str(
        create_server(s)._resource_manager._resources["help://schema"].fn()
    )
    # M-1: the ceiling rule became bidirectional and deterministic
    assert "С R212/M-1 правило двусторонне" in text
    assert "0.968662" in text
    # M-2: substring coverage leaves covered_query_words
    assert "не идёт и в covered_query_words" in text
    assert "message box" in text