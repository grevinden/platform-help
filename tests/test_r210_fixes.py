"""Audit R210: a multi-name query whose picture enumeration is cancelled by a
token without an exact hit must still name the picture-only part of the query
(with copyable object() paths) and the unrecognized tokens — without touching
ranking and without duplicating the strong claim or the pure enumeration.
"""

from __future__ import annotations

from test_r177_fixes import _seed

from platform_help.search import Searcher
from platform_help.server import create_server

_PICS = {
    "p_print": {"id": "p_print", "canonical_id": "k1", "kind": "property",
                "name": "Печать", "type_name": "БиблиотекаКартинок"},
    "p_mark": {"id": "p_mark", "canonical_id": "k2", "kind": "property",
               "name": "ПометитьНаУдаление", "type_name": "БиблиотекаКартинок"},
    "p_del": {"id": "p_del", "canonical_id": "k3", "kind": "property",
              "name": "УдалитьНепосредственно", "type_name": "БиблиотекаКартинок"},
    "p_post": {"id": "p_post", "canonical_id": "k4", "kind": "property",
               "name": "Провести", "type_name": "БиблиотекаКартинок"},
    "api_write": {"id": "api_write", "canonical_id": "k5", "kind": "method",
                  "name": "Записать", "type_name": "ЛюбойОбъект"},
}
_INDEX = {nm.lower().replace("ё", "е"): [pid] for pid, nm in
          ((k, v["name"]) for k, v in _PICS.items())}

PARTIAL = "носят только стандартные картинки"
UNKNOWN = "Нераспознанные токены запроса"


def _stub() -> Searcher:
    s = object.__new__(Searcher)
    s.versions = ["8.3.27.2490"]
    s.manifest = {}
    s._execute = lambda *a, **k: []
    s._load_cards = lambda ids: {i: _PICS[i] for i in ids if i in _PICS}
    s._exact = lambda q: _INDEX.get(str(q).lower().replace("ё", "е"), [])
    return s


Q4 = "НеПроводить ПометитьНаУдаление УдалитьНепосредственно Печать"


# ---------------------------------------------------------------- per-token view


def test_picture_only_tokens_splits_the_query():
    s = _stub()
    names, unknown, total = s._picture_only_tokens(Q4)
    assert names == ("ПометитьНаУдаление", "УдалитьНепосредственно", "Печать")
    assert unknown == ("НеПроводить",)
    assert total == 4
    # an API term belongs to neither list
    names, unknown, total = s._picture_only_tokens("Печать Записать")
    assert names == ("Печать",) and unknown == () and total == 2
    # pure enumeration also classifies per token (superset of its gate)
    names, unknown, total = s._picture_only_tokens("Печать Провести")
    assert names == ("Печать", "Провести") and unknown == ()
    # single-name queries stay owned by the strong-claim branch upstream
    s2 = _stub()
    assert s2._picture_only_tokens("Печать")[2] == 1


# ---------------------------------------------------------------- partial note


def test_repro_partial_note_names_all_and_flags_unknown():
    s = _stub()
    payload = {
        "results": [{"name": "ЧтоТо", "score": 0.5}],
        "hint": "Низкая уверенность: лучший score среди обычных карточек 0.66.",
    }
    note = str(s._annotate_picture_library(payload, Q4)["hint"])
    assert (
        "Имена ПометитьНаУдаление, УдалитьНепосредственно, Печать из запроса "
        in note
    ), note
    assert PARTIAL in note, note
    assert "object('БиблиотекаКартинок.ПометитьНаУдаление')" in note, note
    assert "object('БиблиотекаКартинок.Печать')" in note, note
    assert UNKNOWN + ": НеПроводить." in note, note
    # no false claims about the answer window
    assert "в выдаче" not in note, note
    # the original weak sentence survives
    assert note.startswith("Низкая уверенность:"), note


def test_mixed_picture_and_api_term():
    s = _stub()
    note = str(s._annotate_picture_library(
        {"results": [{"name": "Записать", "score": 0.9}], "hint": ""},
        "Печать Записать",
    )["hint"])
    assert PARTIAL in note and "Имена Печать из запроса" in note, note
    assert "object('БиблиотекаКартинок.Печать')" in note, note
    # 'Записать' is a real term — never called unrecognized
    assert UNKNOWN not in note, note


def test_strong_claim_and_enumeration_are_not_duplicated():
    s = _stub()
    # single exact name -> strong claim only (R201/N-1)
    single = str(s._annotate_picture_library({"results": [], "hint": ""}, "Печать")["hint"])
    assert "носит только стандартная картинка" in single, single
    assert PARTIAL not in single, single
    # pure enumeration -> the R203/C enumeration wording only
    rows = [{"name": "Печать", "picture_library": True},
            {"name": "Провести", "picture_library": True}]
    enum = str(s._annotate_picture_library({"results": rows, "hint": ""},
                                           "Печать Провести")["hint"])
    assert "в выдаче — свойства БиблиотекаКартинок" in enum, enum
    assert PARTIAL not in enum, enum


def test_junk_and_single_token_get_no_note():
    s = _stub()
    # no exact hits at all: nothing picture-only to report
    payload = {"results": [], "hint": "Запрос не содержит узнаваемых терминов."}
    out = s._annotate_picture_library(payload, "unicornflubble wubblex qzcwe")
    assert out["hint"] == payload["hint"]
    # one content token only: the strong-claim branch owns single names,
    # the partial branch needs >=2
    out2 = s._annotate_picture_library({"results": [], "hint": "x"}, "Печать")
    assert PARTIAL not in str(out2["hint"]), out2


def test_partial_note_is_idempotent():
    s = _stub()
    out = s._annotate_picture_library({"results": [], "hint": "Низкая уверенность: а."}, Q4)
    again = s._annotate_picture_library(dict(out), Q4)
    assert again["hint"] == out["hint"]
    assert again["hint"].count(PARTIAL) == 1


# ---------------------------------------------------------------- wrapper wiring


def test_note_reaches_search_wrapper(tmp_path, monkeypatch):
    s = _seed(tmp_path)
    monkeypatch.setattr(s, "_search_impl", lambda *a, **kw: {
        "query": Q4,
        "results": [{"rank": 1, "name": "ЧтоТо", "score": 0.5, "sources": {}}],
        "suggestions": [],
        "hint": "Низкая уверенность: нет точного совпадения.",
    })
    monkeypatch.setattr(s, "_exact", lambda q: _INDEX.get(str(q).lower().replace("ё", "е"), []))
    monkeypatch.setattr(s, "_load_cards", lambda ids: {i: _PICS[i] for i in ids if i in _PICS})
    monkeypatch.setattr(s, "_find_object", lambda *a, **kw: [])
    monkeypatch.setattr(s, "_suggest", lambda *a, **kw: [])
    try:
        r = s.search(Q4, limit=5)
        assert PARTIAL in str(r.get("hint", "")), r.get("hint")
        assert UNKNOWN + ": НеПроводить." in str(r.get("hint", ""))
    finally:
        s.close()


# ---------------------------------------------------------------- schema


def test_schema_wording_r210():
    s = object.__new__(Searcher)
    s.versions = ["8.3.27.2490"]
    s.manifest = {}
    text = str(create_server(s)._resource_manager._resources["help://schema"].fn())
    assert "распознанные picture-only имена" in text
    assert "Нераспознанные токены запроса" in text
    assert "критерий перечисления и понижение не меняются" in text