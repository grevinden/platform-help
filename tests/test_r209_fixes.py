"""Audit R209: M-1 the picture enumeration must not claim window-truncated
names «в выдаче» (honest split wording); M-2 help://schema tells the truth
about LIMIT 200 (warning, not note)."""

from __future__ import annotations

from platform_help.search import Searcher
from platform_help.server import create_server

_PICS = {
    "p1": {"id": "p1", "canonical_id": "k1", "kind": "property",
           "name": "Печать", "type_name": "БиблиотекаКартинок"},
    "p2": {"id": "p2", "canonical_id": "k2", "kind": "property",
           "name": "Провести", "type_name": "БиблиотекаКартинок"},
    "p3": {"id": "p3", "canonical_id": "k3", "kind": "property",
           "name": "ПометитьНаУдаление", "type_name": "БиблиотекаКартинок"},
    "p4": {"id": "p4", "canonical_id": "k4", "kind": "property",
           "name": "УдалитьНепосредственно", "type_name": "БиблиотекаКартинок"},
    "p5": {"id": "p5", "canonical_id": "k5", "kind": "property",
           "name": "РегистрНакопления", "type_name": "БиблиотекаКартинок"},
    "p6": {"id": "p6", "canonical_id": "k6", "kind": "property",
           "name": "ПечатьСразу", "type_name": "БиблиотекаКартинок"},
}
_INDEX = {nm.lower(): [pid] for pid, nm in
          ((k, v["name"]) for k, v in _PICS.items())}


def _stub() -> Searcher:
    s = object.__new__(Searcher)
    s.versions = ["8.3.27.2490"]
    s.manifest = {}
    s._execute = lambda *a, **k: []
    s._load_cards = lambda ids: {i: _PICS[i] for i in ids if i in _PICS}
    s._exact = lambda q: _INDEX.get(str(q).lower().replace("ё", "е"), [])
    return s


Q6 = "Печать Провести ПометитьНаУдаление УдалитьНепосредственно РегистрНакопления ПечатьСразу"
ROWS5 = ["ПометитьНаУдаление", "РегистрНакопления", "ПечатьСразу",
         "УдалитьНепосредственно", "Провести"]


def test_truncated_enumeration_marks_window_honestly():
    # live repro: six requested names, limit=5 window carries five — the hint
    # must name all six AND flag the one that did not fit (no false «в выдаче»)
    s = _stub()
    rows = [{"name": nm, "picture_library": True} for nm in ROWS5]
    note = str(s._annotate_picture_library({"results": rows}, Q6)["hint"])
    assert "Имена картинок из запроса: " + ", ".join(Q6.split()) in note, note
    assert "в выдаче при limit=5: " + ", ".join(ROWS5) in note, note
    assert "не поместились в окно limit: Печать" in note, note
    # the requested names really are not claimed as visible as a whole set
    assert not note.startswith("Имена Печать")


def test_full_window_keeps_the_classic_wording():
    s = _stub()
    rows = [{"name": nm, "picture_library": True} for nm in ROWS5 + ["Печать"]]
    note = str(s._annotate_picture_library({"results": rows}, Q6)["hint"])
    assert (
        "Имена Печать, Провести, ПометитьНаУдаление, УдалитьНепосредственно, "
        "РегистрНакопления, ПечатьСразу в выдаче — свойства" in note
    ), note
    assert "в выдаче — свойства БиблиотекаКартинок" in note, note
    assert "не поместились" not in note, note


def test_extras_counter_and_idempotency_intact():
    s = _stub()
    # classic branch: all requested visible + four extras -> «и ещё 1» kept
    rows = [{"name": "Печать", "picture_library": True}]
    rows += [{"name": f"Extra{i}", "picture_library": True} for i in range(4)]
    note = str(s._annotate_picture_library({"results": rows}, "Печать")["hint"])
    assert "и ещё 1" in note, note
    # split branch is idempotent on replay (no duplicate sentences)
    rows5 = [{"name": nm, "picture_library": True} for nm in ROWS5]
    out = s._annotate_picture_library({"results": rows5}, Q6)
    again = s._annotate_picture_library(dict(out), Q6)
    assert again["hint"] == out["hint"]
    # strong single-name claim branch untouched
    strong = s._annotate_picture_library(
        {"results": [{"name": "ПечатьСразу", "picture_library": True}]}, "Печать"
    )["hint"]
    assert "носит только стандартная картинка" in str(strong), strong


def test_schema_wording_r209():
    s = object.__new__(Searcher)
    s.versions = ["8.3.27.2490"]
    s.manifest = {}
    text = str(create_server(s)._resource_manager._resources["help://schema"].fn())
    # M-1: the R205 promise is scoped to limit >= number of names
    assert "не меньше числа затребованных имён" in text
    assert "не поместились " in text
    # M-2: LIMIT 200 belongs to warning, note keeps the rewrite shims
    assert "GROUP ALL для count(), замена " in text
    assert "добавление GROUP ALL / LIMIT 200" not in text
    assert "Преп-инъекция или уменьшение капа LIMIT 200" in text
    assert "усечение → warning, rewrite → note" in text