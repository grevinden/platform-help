"""Audit R215 (docs-only): the weak_answer exemption is the protected/identity
name, never word coverage; rank_over_score is recomputed before the
identity-1.0 finalizer grant, so a monotonic shown window can keep the flag;
weak_note score quotes are the honest pre-normalization decision values.
"""

from __future__ import annotations

from platform_help.search import Searcher
from platform_help.server import create_server


def _schema() -> str:
    s = object.__new__(Searcher)
    s.versions = ["8.3.27.2490"]
    s.manifest = {}
    return str(create_server(s)._resource_manager._resources["help://schema"].fn())


def test_m1_coverage_not_exemption_clause() -> None:
    text = _schema()
    assert "Полное покрытие слов освобождает только от правила (2)" in text
    assert "Компонентное/подстрочное покрытие не освобождает" in text
    assert "засчитано CamelCase-компонентом 'Дата' внутри" in text
    assert "конструктора с именем 'Дата' в корпусе нет" in text
    # the old promise 'any coverage == exemption' is gone
    assert "Полное покрытие слов или точное имя из запроса в rank1" not in text


def test_m1_general_ground_and_signal_alignment() -> None:
    text = _schema()
    assert "общий повод — честный score rank1 < 0.90" in text
    assert "покрытие слов, в том числе по CamelCase-компоненту, от этого маркера не спасает" in text
    # the stale R131 double-explanation of the same repro is re-pinned
    assert "деградация меняет лишь частоту прохода порога" in text
    assert "weak_answer может остаться и при полном покрытии слов (repro" not in text


def test_m2_rank_over_score_pre_grant_recompute() -> None:
    text = _schema()
    assert "Пересчёт происходит ДО финализатора" in text
    assert "сделать видимое окно монотонным при сохранённом флаге" in text
    assert "см. rank_boost_promoted" in text
    # old clause claimed the flag tracks only the final order
    assert "выставляется по ИТОГОВОМУ порядку results после всех" not in text


def test_m3_weak_note_quote_point() -> None:
    text = _schema()
    assert "Цифры score в weak_note/hint цитируются по честному" in text
    assert "пред-нормировочному значению стадии решения" in text
    assert "показывается ровно 1.0 — пороговое утверждение в note" in text
    assert "показанный score rank1 " in text or "показанный score rank1" in text