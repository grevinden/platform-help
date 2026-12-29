"""Regression tests for the R201 audit fixes (audit R200/A, R200/B, R200/D)."""

from __future__ import annotations

from test_search_api import _add_card, _seed

from platform_help.search import (
    Hit,
    Searcher,
    _is_picture_lib_row,
    _picture_context,
)


def _stub(rows: dict) -> Searcher:
    s = object.__new__(Searcher)
    s.versions = ["8.3.27.2490"]
    s._execute = lambda *a, **k: []
    s._load_cards = lambda ids: {rid: rows[rid] for rid in ids if rid in rows}
    return s


def test_picture_library_rows_are_detected_in_both_languages():
    assert _is_picture_lib_row({"type_name": "БиблиотекаКартинок"})
    assert _is_picture_lib_row({"type_name": "PictureLib"})
    assert _is_picture_lib_row({"owner": "библиотекакартинок"})
    assert not _is_picture_lib_row({"type_name": "ДокументОбъект"})
    assert not _is_picture_lib_row({})
    assert not _is_picture_lib_row(None)


def test_picture_context_only_allows_picture_queries():
    assert _picture_context("загрузить картинку из файла")
    assert _picture_context("БиблиотекаКартинок.Провести")
    assert _picture_context("PictureLib.Post")
    assert not _picture_context("Провести")
    assert not _picture_context("РегистрНакопления")


def test_group_marks_picture_library_rows_only():
    rows = {
        "card:p": {
            "id": "card:p", "canonical_id": "kp", "name": "Провести",
            "kind": "property", "type_name": "БиблиотекаКартинок",
        },
        "card:t": {
            "id": "card:t", "canonical_id": "kt", "name": "Проведение",
            "kind": "type",
        },
    }
    groups = _stub(rows)._group([
        Hit(id="card:p", score=1.0, sources={}),
        Hit(id="card:t", score=0.5, sources={}),
    ])
    assert [g["name"] for g in groups] == ["Провести", "Проведение"]
    assert groups[0]["picture_library"] is True
    assert "picture_library" not in groups[1]


def test_semantic_ceiling_keeps_only_name_identity_at_one():
    rows = [
        {
            "name": "ОбработчикОткрытияСоединения", "score": 1.0,
            "sources": {"dense": 0.1, "colbert": 1.0, "rerank": 1.0},
        },
        {"name": "Прочее", "score": 0.8, "sources": {}},
    ]
    out = Searcher._cap_semantic_ceiling({"results": rows}, "ПриОткрытии обработчик")
    assert out["results"][0]["score"] == 0.99
    # one factor for the whole answer: order preserved, no new inversion
    assert 0.79 < out["results"][1]["score"] < 0.8
    assert out["results"][0]["score"] > out["results"][1]["score"]
    # the caller's payload is not mutated (cached answers stay intact)
    assert rows[0]["score"] == 1.0 and rows[1]["score"] == 0.8


def test_semantic_ceiling_leaves_exact_and_whole_token_answers_alone():
    exact = Searcher._cap_semantic_ceiling(
        {"results": [{"name": "Текущая", "score": 1.0, "sources": {"exact": 0.05}}]},
        "get current date",
    )
    assert exact["results"][0]["score"] == 1.0
    token = Searcher._cap_semantic_ceiling(
        {"results": [{"name": "Формат", "score": 1.0, "sources": {"stem": 0.03}}]},
        "Формат даты",
    )
    assert token["results"][0]["score"] == 1.0
    below = Searcher._cap_semantic_ceiling(
        {"results": [{"name": "Прочее", "score": 0.95, "sources": {}}]},
        "работа с файлами",
    )
    assert below["results"][0]["score"] == 0.95


def test_annotate_picture_library_names_pictures_and_metadata_twin():
    s = _stub({})
    s._exact = lambda q: ["card:meta"] if q == "ОбъектМетаданных: РегистрНакопления" else []
    payload = {
        "results": [{"name": "РегистрНакопления", "picture_library": True}],
        "hint": "Первое предложение.",
    }
    out = s._annotate_picture_library(payload, "РегистрНакопления")
    assert "БиблиотекаКартинок" in out["hint"]
    assert "object('ОбъектМетаданных: РегистрНакопления')" in out["hint"]
    assert out["hint"].startswith("Первое предложение.")
    # a query about pictures needs no warning
    same = s._annotate_picture_library(payload, "картинка регистра")
    assert "БиблиотекаКартинок" not in str(same.get("hint") or "")
    # the explanation is emitted once
    twice = s._annotate_picture_library(out, "РегистрНакопления")
    assert twice["hint"].count("БиблиотекаКартинок") == 1


def test_bare_picture_name_never_leads_a_non_picture_query(tmp_path):
    db_path = tmp_path / "db"
    sidecar = tmp_path / "sidecar"
    _seed(db_path, sidecar)
    _add_card(db_path, {
        "id": "card_pic", "kind": "property", "name": "Провести",
        "type_name": "БиблиотекаКартинок", "english_name": "Post",
        "versions": ["8.3.27.2490"], "version": "8.3.27.2490",
        "canonical_id": "k0000000000000a01", "keys": ["провести", "post"],
        "search_text": "картинка Провести", "name_words": "провести",
        "title_text": "Провести", "embedding_text": "Провести",
        "description": "Регистрирует проведение.",
    })
    _add_card(db_path, {
        "id": "card_doc", "kind": "method", "name": "Провести",
        "type_name": "ДокументОбъект.<Имя документа>",
        "syntax": "Провести(<Режим>)",
        "versions": ["8.3.27.2490"], "version": "8.3.27.2490",
        "canonical_id": "k0000000000000a02", "keys": ["провести"],
        "search_text": "проводит документ", "name_words": "провести",
        "title_text": "Провести", "embedding_text": "Провести",
        "description": "Выполняет проведение документа.",
    })
    s = Searcher(db_path, sidecar, embed_url=None, rerank=False)
    try:
        r = s.search("Провести", limit=5)
        assert r["results"], r
        assert r["results"][0]["type_name"] == "ДокументОбъект.<Имя документа>"
        pictures = [g for g in r["results"] if g.get("picture_library")]
        assert pictures and pictures[0]["rank"] > 1
        assert "БиблиотекаКартинок" in str(r.get("hint") or "")
    finally:
        s.close()


def test_object_labels_picture_library_in_both_languages(tmp_path):
    db_path = tmp_path / "db"
    sidecar = tmp_path / "sidecar"
    _seed(db_path, sidecar)
    _add_card(db_path, {
        "id": "card_pic2", "kind": "property", "name": "РегистрНакопления",
        "type_name": "БиблиотекаКартинок", "english_name": "AccumulationRegister",
        "versions": ["8.3.27.2490"], "version": "8.3.27.2490",
        "canonical_id": "k0000000000000b01",
        "keys": ["регистрнакопления", "accumulationregister"],
        "search_text": "картинка регистра накопления",
        "name_words": "регистрнакопления", "title_text": "РегистрНакопления",
        "embedding_text": "РегистрНакопления", "description": "Регистр накопления.",
    })
    _add_card(db_path, {
        "id": "card_meta2", "kind": "type", "name": "ОбъектМетаданных: РегистрНакопления",
        "english_name": "MetadataObject: AccumulationRegister",
        "versions": ["8.3.27.2490"], "version": "8.3.27.2490",
        "canonical_id": "k0000000000000b02",
        "keys": ["объектметаданных: регистрнакопления"],
        "search_text": "метаданные регистра накопления",
        "name_words": "объектметаданных регистрнакопления",
        "title_text": "ОбъектМетаданных: РегистрНакопления",
        "embedding_text": "ОбъектМетаданных: РегистрНакопления",
        "description": "Обращение к метаданным регистра накопления.",
    })
    s = Searcher(db_path, sidecar, embed_url=None, rerank=False)
    try:
        for term in ("РегистрНакопления", "AccumulationRegister"):
            o = s.object(term)
            assert o["found"] is True, o
            assert o["picture_library"] is True, (term, o)
            assert "object('ОбъектМетаданных: РегистрНакопления')" in str(o.get("hint") or ""), (
                term,
                o.get("hint"),
            )
    finally:
        s.close()
