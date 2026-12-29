"""Regression tests for the R202 audit fixes (audit R201/N-1..N-5)."""

from __future__ import annotations

from test_search_api import _add_card, _seed

from platform_help.search import Searcher, _shape_junk_tokens


def _stub(rows: dict) -> Searcher:
    s = object.__new__(Searcher)
    s.versions = ["8.3.27.2490"]
    s._execute = lambda *a, **k: []
    s._load_cards = lambda ids: {rid: rows[rid] for rid in ids if rid in rows}
    return s


_PICTURE = {
    "id": "card:pic",
    "canonical_id": "kpic",
    "kind": "property",
    "name": "Печать",
    "english_name": "Print",
    "type_name": "БиблиотекаКартинок",
}
_OTHER_PICTURE = {
    "id": "card:pic2",
    "canonical_id": "kpic2",
    "kind": "property",
    "name": "ПечатьСразу",
    "english_name": "PrintImmediately",
    "type_name": "БиблиотекаКартинок",
}


def test_date_format_masks_are_not_shape_junk():
    # 'гггг'/'yyyy' repeats look like keyboard noise but are date masks.
    assert _shape_junk_tokens("дд.мм.гггг") == []
    assert _shape_junk_tokens("ДД.ММ.ГГГГ чч:мм:сс") == []
    assert _shape_junk_tokens("yyyy-mm-dd") == []
    assert _shape_junk_tokens("dd.mm.yyyy hh:mm:ss") == []
    # real keyboard noise keeps its label, dotted or not
    assert _shape_junk_tokens("щщщщ") == ["щщщщ"]
    assert "qqzz" in _shape_junk_tokens("qqzz")
    # 'qqq' is not a format specifier, so nothing in that text gets the excuse
    assert set(_shape_junk_tokens("qqq.yyyy")) == {"qqq", "yyyy"}


def test_semantic_ceiling_needs_a_name_like_query():
    # One repeated token of a longer question is not the requested name.
    prose = Searcher._cap_semantic_ceiling(
        {"results": [{"name": "Период", "score": 1.0, "sources": {"title": 0.1}}]},
        "выборка из регистра сведений за период",
    )
    assert prose["results"][0]["score"] == 0.99
    # a short name-like query keeps the ceiling
    named = Searcher._cap_semantic_ceiling(
        {"results": [{"name": "НайтиСтроки", "score": 1.0, "sources": {"title": 0.1}}]},
        "ТаблицаЗначений НайтиСтроки",
    )
    assert named["results"][0]["score"] == 1.0
    # exact channel keeps the ceiling whatever the question length
    exact = Searcher._cap_semantic_ceiling(
        {
            "results": [
                {"name": "Период", "score": 1.0, "sources": {"exact": 0.05}},
                {"name": "Прочее", "score": 0.8, "sources": {}},
            ]
        },
        "выборка из регистра сведений за период",
    )
    assert [row["score"] for row in exact["results"]] == [1.0, 0.8]


def test_picture_only_name_is_named_regardless_of_the_visible_window():
    s = _stub({"card:pic": _PICTURE})
    s._exact = lambda q: ["card:pic"] if q == "Печать" else []
    # the requested picture got demoted out of the top of the list, a DIFFERENT
    # picture is visible (audit R201/N-1: 'Печать' at limit<=20)
    payload = {
        "results": [
            {"name": "ПечатьНастраиваемая", "kind": "method"},
            {"name": "ПечатьСразу", "picture_library": True},
        ],
        "hint": "Первое предложение.",
    }
    out = s._annotate_picture_library(payload, "Печать")
    note = str(out["hint"])
    assert "Точное имя «Печать»" in note, note
    assert "object('БиблиотекаКартинок.Печать')" in note, note
    assert "ПечатьСразу" in note, note  # the other visible picture is named too
    assert note.startswith("Первое предложение.")
    # idempotent: the explanation is emitted once per answer
    assert s._annotate_picture_library(out, "Печать")["hint"] == note


def test_picture_only_hint_cites_the_language_of_the_query():
    s = _stub({"card:pic": _PICTURE})
    s._exact = lambda q: ["card:pic"] if q == "Print" else []
    out = s._annotate_picture_library({"results": [], "hint": ""}, "Print")
    note = str(out["hint"])
    assert "«Print» (имя карточки — «Печать»)" in note, note
    # an unknown-but-exact alias form is quoted as typed, never as another name
    s._exact = lambda q: ["card:pic"] if q == "печать" else []
    lowered = s._annotate_picture_library({"results": [], "hint": ""}, "печать")
    assert "Точное имя «Печать»" in str(lowered["hint"]), lowered["hint"]


def test_picture_names_are_listed_from_the_whole_answer():
    # audit R202/N-6: a picture sitting deep in a long answer used to be unnamed
    s = _stub({"card:pic": _PICTURE})
    s._exact = lambda q: ["card:pic"] if q == "Печать" else []
    rows = [{"name": f"Метод{i}", "kind": "method"} for i in range(14)]
    rows.append({"name": "ПечатьСразу", "picture_library": True})
    out = s._annotate_picture_library({"results": rows, "hint": ""}, "Печать")
    note = str(out["hint"])
    assert "ПечатьСразу" in note, note
    assert "Точное имя «Печать»" in note, note


def test_dotted_miss_on_a_picture_owner_labels_the_owner(tmp_path):
    db_path = tmp_path / "db"
    sidecar = tmp_path / "sidecar"
    _seed(db_path, sidecar)
    _add_card(db_path, {
        "id": "card_pic", "kind": "property", "name": "Провести",
        "type_name": "БиблиотекаКартинок", "english_name": "Post",
        "versions": ["8.3.27.2490"], "version": "8.3.27.2490",
        "canonical_id": "k0000000000000c01", "keys": ["провести", "post"],
        "search_text": "картинка Провести", "name_words": "провести",
        "title_text": "Провести", "embedding_text": "Провести",
        "description": "Имя стандартной картинки.",
    })
    s = Searcher(db_path, sidecar, embed_url=None, rerank=False)
    try:
        o = s.object("Провести.ОперацияНет")
        assert o["found"] is False, o
        # audit R201/N-4: the miss is not a picture; its OWNER is
        assert o.get("picture_owner") is True, o
        assert "picture_library" not in o, o
        assert "БиблиотекаКартинок" in str(o.get("hint") or ""), o.get("hint")
    finally:
        s.close()
