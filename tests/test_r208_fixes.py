"""Audit R208: M-1 pure format masks carry an explicit weak marker with the
format_mask signal (never gibberish) and a note; M-2 help://schema tells the
truth about suggested_query vs query_executed; M-3 the dotted promotion_caveat
must not fire for queries whose dots come from a format mask.
"""

from __future__ import annotations

from typing import Any

from test_r177_fixes import _seed

from platform_help.search import Searcher
from platform_help.server import create_server

MASK_SENT = "маска формата даты/времени"


def _stub() -> Searcher:
    s = object.__new__(Searcher)
    s.versions = ["8.3.27.2490"]
    s.manifest = {}
    return s


# ---------------------------------------------------------------- M-1 unit


def test_pure_format_mask_gets_weak_without_gibberish():
    s = _stub()
    payload: dict[str, Any] = {
        "results": [],
        "suggestions": [],
        "hint": "Запрос не содержит узнаваемых терминов справки 1С.",
    }
    out = s._annotate_format_mask(payload, "yyyy-mm-dd")
    assert out["weak"] is True and out["low_confidence"] is True
    assert out["confidence_signals"] == ["format_mask"]
    assert "gibberish" not in out["confidence_signals"]
    assert MASK_SENT in out["weak_note"]
    assert MASK_SENT in out["hint"]
    # the original payload object was not mutated
    assert "weak" not in payload
    # idempotent on replay (the wrapper may re-run over a cached payload)
    again = s._annotate_format_mask(dict(out), "yyyy-mm-dd")
    assert again["hint"].count(MASK_SENT) == 1


def test_ru_and_latin_masks_parity_and_existing_markers_kept():
    s = _stub()
    for q in ("дд.мм.гггг", "ДД.ММ.ГГГГ", "чч:мм:сс", "dd.mm.yyyy"):
        out = s._annotate_format_mask(
            {"results": [], "suggestions": [], "hint": ""}, q
        )
        assert out.get("weak") is True, q
        assert "format_mask" in out["confidence_signals"], q
    # a mask query that other branches already marked keeps its signals and
    # gains the mask explanation (RU 'дд.мм.гггг' live shape)
    marked = {
        "results": [{"name": "Дата"}],
        "weak": True,
        "low_confidence": True,
        "confidence_signals": ["weak_answer"],
        "weak_note": "Имя верхнего результата «Дата» не разделяет…",
    }
    out = s._annotate_format_mask(marked, "дд.мм.гггг")
    assert out["confidence_signals"] == ["weak_answer", "format_mask"]
    assert MASK_SENT in out["weak_note"]
    assert "«Дата»" in out["weak_note"]


def test_mask_plus_term_and_non_masks_untouched():
    s = _stub()
    for q in (
        "yyyy-mm-dd формат",  # mask + term: the R202/N-3 contract holds
        "дд.мм.гггг формат",
        "yyyy",  # single run: stays with the junk branch, not a mask
        "гггг",
        "2024-12-29",  # a date literal, not a format mask
        "Массив.Добавить",  # a real dotted name must never be masked
    ):
        payload: dict[str, Any] = {"results": [], "suggestions": [], "hint": "x"}
        out = s._annotate_format_mask(payload, q)
        assert out.get("weak") is not True, q
        assert "format_mask" not in (out.get("confidence_signals") or []), q


def test_pure_mask_marks_through_the_wrapper(tmp_path, monkeypatch):
    s = _seed(tmp_path)
    payload = {
        "query": "yyyy-mm-dd",
        "results": [],
        "suggestions": [],
        "hint": "Запрос не содержит узнаваемых терминов справки 1С.",
    }
    monkeypatch.setattr(s, "_search_impl", lambda *a, **kw: dict(payload))
    try:
        r = s.search("yyyy-mm-dd", limit=5)
        assert r["weak"] is True and r["low_confidence"] is True
        assert "format_mask" in r["confidence_signals"]
        assert "gibberish" not in r["confidence_signals"]
        assert MASK_SENT in r.get("weak_note", "")  # weak ⇒ weak_note
    finally:
        s.close()


# ---------------------------------------------------------------- M-3


def _wrapper_search(tmp_path, monkeypatch, query, top):
    s = _seed(tmp_path)
    payload = {
        "query": query,
        "results": [top],
        "suggestions": [],
        "hint": "",
    }
    monkeypatch.setattr(s, "_search_impl", lambda *a, **kw: dict(payload))
    monkeypatch.setattr(s, "_find_object", lambda *a, **kw: [])
    monkeypatch.setattr(s, "_suggest", lambda *a, **kw: [])
    try:
        return s.search(query, limit=5)
    finally:
        s.close()


def test_mask_dots_do_not_trigger_dotted_caveat(tmp_path, monkeypatch):
    r = _wrapper_search(
        tmp_path, monkeypatch, "дд.мм.гггг формат",
        {"rank": 1, "name": "Формат", "score": 0.87, "sources": {"stem": 0.02}},
    )
    assert "promotion_caveat" not in r, r.get("promotion_caveat")


def test_genuine_dotted_query_keeps_caveat(tmp_path, monkeypatch):
    r = _wrapper_search(
        tmp_path, monkeypatch, "Массив.ЧегоНет",
        {"rank": 1, "name": "ЧтоТо", "score": 0.5, "sources": {"dense": 0.01}},
    )
    assert "владелец.член" in r.get("promotion_caveat", ""), r


def test_name_equals_query_stays_silent(tmp_path, monkeypatch):
    # R203/N-3 guard: a top row whose displayed name IS the query carries no
    # «Совпадения по точному имени нет» caveat (bare-name branch untouched).
    r = _wrapper_search(
        tmp_path, monkeypatch, "ТекущаяДата",
        {"rank": 1, "name": "ТекущаяДата", "score": 1.0, "sources": {"dense": 0.01}},
    )
    assert "promotion_caveat" not in r, r.get("promotion_caveat")


# ---------------------------------------------------------------- M-2


def test_schema_wording_r208():
    s = _stub()
    mcp = create_server(s)
    text = str(mcp._resource_manager._resources["help://schema"].fn())
    # M-2: suggested_query belongs to error answers; executed rewrites use
    # query_executed + note
    assert "в ОТВЕТЕ-ОШИБКЕ (ok=false)" in text
    assert "query_executed + note БЕЗ suggested_query" in text
    # M-1: the mask branch and its no-gibberish contract are documented
    assert "format_mask" in text
    assert "маска не шумовой набор" in text