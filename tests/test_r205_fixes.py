"""Audit R205: MAJOR-1 (picture enumeration pins requested identities),
N-1 (empty hint never in the envelope), N-2/N-3/known (schema wording canaries).
"""

from __future__ import annotations

import asyncio
import json
from typing import Any

from test_search_api import _add_card, _seed

from platform_help.search import Searcher
from platform_help.server import create_server


def _call(tool: Any, arguments: dict[str, Any]) -> Any:
    return asyncio.run(tool.run(arguments, None, convert_result=True))


# ------------------------------------------------- MAJOR-1a: head pin (offline DB)


def _seed_pictures(db_path):
    # two requested picture names + an ordinary noise card whose name covers
    # the same leading token (the live shape: rerank/fusion noise outran the
    # requested picture and pushed it out of the window)
    _add_card(db_path, {
        "id": "card_pic_print", "kind": "property", "name": "Печать",
        "english_name": "Print", "type_name": "БиблиотекаКартинок",
        "syntax": "Печать", "versions": ["8.3.27.2490"], "version": "8.3.27.2490",
        "canonical_id": "k0000000000000e01",
        "keys": ["печать", "print"], "search_text": "стандартная картинка печать",
        "name_words": "печать", "title_text": "Печать", "embedding_text": "Печать",
        "description": "Стандартная картинка действия Печать.",
    })
    _add_card(db_path, {
        "id": "card_pic_print2", "kind": "property", "name": "ПечатьСразу",
        "english_name": "PrintImmediately", "type_name": "БиблиотекаКартинок",
        "syntax": "ПечатьСразу", "versions": ["8.3.27.2490"], "version": "8.3.27.2490",
        "canonical_id": "k0000000000000e02",
        "keys": ["печатьсразу", "printimmediately"],
        "search_text": "стандартная картинка печать сразу",
        "name_words": "печатьсразу", "title_text": "ПечатьСразу",
        "embedding_text": "ПечатьСразу",
        "description": "Стандартная картинка действия ПечатьСразу.",
    })
    _add_card(db_path, {
        "id": "card_noise_printdoc", "kind": "method", "name": "ПечатьОтчета",
        "type_name": "ОбъектДокумента", "syntax": "ПечатьОтчета(<Макет>)",
        "versions": ["8.3.27.2490"], "version": "8.3.27.2490",
        "canonical_id": "k0000000000000e03",
        "keys": ["печатьотчета"], "search_text": "печать отчета макет документ",
        "name_words": "печать отчета", "title_text": "ПечатьОтчета",
        "embedding_text": "ПечатьОтчета документа по макету",
        "description": "Печатает отчет документа.",
    })


def test_picture_enumeration_pins_requested_names(tmp_path):
    db_path = tmp_path / "db"
    sidecar = tmp_path / "sidecar"
    _seed(db_path, sidecar)
    _seed_pictures(db_path)
    s = Searcher(db_path, sidecar, embed_url=None, rerank=False)
    try:
        r = s.search("Печать ПечатьСразу", limit=10)
        names = [row["name"] for row in r["results"]]
        assert set(names[:2]) == {"Печать", "ПечатьСразу"}, names
        assert all(row.get("picture_library") for row in r["results"][:2]), names
        hint = str(r.get("hint") or "")
        assert "Печать, ПечатьСразу" in hint, hint
        # a non-bare ordinary query keeps the demotion: the noise card leads
        r2 = s.search("печать отчета", limit=10)
        top = r2["results"][0]
        assert top["name"] == "ПечатьОтчета", [row["name"] for row in r2["results"]]
        assert not top.get("picture_library")
    finally:
        s.close()


def test_single_picture_name_strong_claim_untouched(tmp_path):
    db_path = tmp_path / "db"
    sidecar = tmp_path / "sidecar"
    _seed(db_path, sidecar)
    _seed_pictures(db_path)
    s = Searcher(db_path, sidecar, embed_url=None, rerank=False)
    try:
        r = s.search("Печать", limit=10)
        hint = str(r.get("hint") or "")
        assert "носит только стандартная картинка" in hint, hint
        assert "ПечатьСразу" not in hint.split("носит только")[0]
    finally:
        s.close()


# ------------------------------------------------- MAJOR-1b: hint names off-window tokens


def _enum_stub(index: dict, rows: dict) -> Searcher:
    s = object.__new__(Searcher)
    s.versions = ["8.3.27.2490"]
    s.manifest = {}
    s._execute = lambda *a, **k: []
    s._load_cards = lambda ids: {rid: rows[rid] for rid in ids if rid in rows}
    s._exact = lambda q: index.get(str(q).lower(), [])
    return s


_PIC_ROWS = {
    "card:pic_print": {"id": "card:pic_print", "canonical_id": "kp1", "kind": "property",
                       "name": "Печать", "type_name": "БиблиотекаКартинок"},
    "card:pic_print2": {"id": "card:pic_print2", "canonical_id": "kp2", "kind": "property",
                        "name": "ПечатьСразу", "type_name": "БиблиотекаКартинок"},
    "card:pic_post": {"id": "card:pic_post", "canonical_id": "kp3", "kind": "property",
                      "name": "Провести", "type_name": "БиблиотекаКартинок"},
    "card:pic_mark": {"id": "card:pic_mark", "canonical_id": "kp4", "kind": "property",
                      "name": "ПометитьНаУдаление", "type_name": "БиблиотекаКартинок"},
}
_PIC_INDEX = {
    "печать": ["card:pic_print"],
    "печатьсразу": ["card:pic_print2"],
    "провести": ["card:pic_post"],
    "пометитьнаудаление": ["card:pic_mark"],
}


def test_hint_lists_requested_names_outside_the_window():
    s = _enum_stub(_PIC_INDEX, _PIC_ROWS)
    # window carries only two of the three requested pictures
    rows = [{"name": "ПечатьСразу", "picture_library": True},
            {"name": "Провести", "picture_library": True}]
    out = s._annotate_picture_library({"results": rows}, "Печать Провести ПечатьСразу")
    note = str(out["hint"])
    # Audit R209/M-1: the window really carries only two of the names, so the
    # hint now lists all requested ones AND honestly splits request vs window.
    assert "Имена картинок из запроса: Печать, Провести, ПечатьСразу" in note, note
    assert "не поместились в окно limit: Печать" in note, note
    # idempotent and no duplicate marker
    twice = s._annotate_picture_library(out, "Печать Провести ПечатьСразу")
    assert twice["hint"] == note
    # R209/M-1: an extra visible name rides in the window list; the «и ещё N»
    # counter stays reserved for more than three extras (R203/B contract).
    rows2 = rows + [{"name": "ПометитьНаУдаление", "picture_library": True}]
    out2 = s._annotate_picture_library({"results": rows2}, "Печать Провести ПечатьСразу")
    note2 = str(out2["hint"])
    assert (
        "в выдаче при limit=3: ПечатьСразу, Провести, ПометитьНаУдаление" in note2
    ), note2
    assert "не поместились в окно limit: Печать" in note2, note2


def test_hint_spells_out_all_requested_names_and_counts_only_extras():
    # audit R205/MAJOR-1b: every requested token name is spelled out; the
    # three-name cap and «и ещё N» apply to the non-requested extras only
    s = _enum_stub(_PIC_INDEX, _PIC_ROWS)
    rows = [
        {"name": "Провести", "picture_library": True},
        {"name": "ПометитьНаУдаление", "picture_library": True},
        {"name": "ПометкаКартинки", "picture_library": True},
    ]
    out = s._annotate_picture_library(
        {"results": rows}, "Печать ПечатьСразу Провести ПометитьНаУдаление"
    )
    note = str(out["hint"])
    # R209/M-1: the window misses two requested names — honest split wording
    assert (
        "Имена картинок из запроса: Печать, ПечатьСразу, Провести, ПометитьНаУдаление"
        in note
    ), note
    assert "не поместились в окно limit: Печать, ПечатьСразу" in note, note
    assert "ПометкаКартинки" in note, note
    # a picture-context query keeps the annotation switched off entirely
    out2 = s._annotate_picture_library(
        {"results": [
            {"name": "Одно", "picture_library": True},
            {"name": "Два", "picture_library": True},
            {"name": "Три", "picture_library": True},
            {"name": "Четыре", "picture_library": True},
        ]},
        "стандартные картинки библиотеки",
    )
    assert out2.get("hint", "") == ""  # context branch untouched


# ------------------------------------------------- N-1: empty hint never in the envelope


class _PayloadSearcher:
    versions = ["8.3.27.2490"]

    def __init__(self, payload: dict):
        self.payload = payload

    def search(self, query, **kwargs):
        return dict(self.payload)

    def object(self, name, **kwargs):
        return dict(self.payload)


def _envelope(tool_name: str, payload: dict, args: dict):
    mcp = create_server(_PayloadSearcher(payload))  # type: ignore[arg-type]
    result = _call(mcp._tool_manager.get_tool(tool_name), args)
    return result.structured_content, json.loads(result.content[0].text)


def test_empty_hint_key_is_dropped_from_search_envelope():
    payload = {"query": "Х", "results": [], "suggestions": [], "hint": ""}
    sc, text = _envelope("search", payload, {"query": "Х"})
    assert "hint" not in sc, sc
    assert "hint" not in text, text


def test_empty_hint_key_is_dropped_from_object_envelope():
    payload = {"found": True, "object": {"name": "Массив"}, "hint": "   "}
    sc, text = _envelope("object", payload, {"name": "Массив"})
    assert "hint" not in sc, sc
    assert "hint" not in text, text


def test_nonempty_hint_survives_and_absent_hint_stays_absent():
    sc, _ = _envelope("search", {"query": "Х", "results": [], "hint": "Есть что сказать."},
                      {"query": "Х"})
    assert sc.get("hint") == "Есть что сказать.", sc
    sc2, _ = _envelope("search", {"query": "Х", "results": []}, {"query": "Х"})
    assert "hint" not in sc2, sc2


# ------------------------------------------------- schema canaries (N-2/N-3/known/MAJOR-1)


def test_schema_documents_the_new_rules():
    mcp = create_server(_PayloadSearcher({"found": True}))  # type: ignore[arg-type]
    text = str(mcp._resource_manager._resources["help://schema"].fn())
    # N-2: the exact Latin pseudo-word boundary
    assert "латинский всплеск" in text
    assert "'unicorn flubble wubble'" in text and "'asdkjgh qcwe asdqw'" in text
    # N-3: the limit-dependent pool caveat
    assert "Состав пула кандидатов зависит от limit" in text
    # known: empty_edges_result coexists with junk markers
    assert "empty_edges_result" in text and "не гарантирует отсутствия weak-маркеров" in text
    # MAJOR-1: requested picture identities are pinned and enumerated
    assert "закрепляются в начале выдачи" in text
    # N-1: the empty-hint envelope rule
    assert "пустая строка в этот ключ не пишется" in text
