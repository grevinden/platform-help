"""Audit R207: minor-1 — the exact-name exemption from weak_answer must not
depend on promotion/limit, including pure picture enumerations (the R121/2
literal-anchor probe stays for genuine prose); minor-2 — low_confidence
wording says the explanation lives in weak_note/hint.
"""

from __future__ import annotations

from typing import Any

from test_search_api import _add_card, _seed

from platform_help.search import Searcher
from platform_help.server import create_server

PIC_NAMES = ["Печать", "ПечатьСразу", "Провести", "ПометитьНаУдаление"]


def _seed_pictures(tmp_path) -> Searcher:
    db_path, sidecar = tmp_path / "db", tmp_path / "sidecar"
    _seed(db_path, sidecar)
    for i, name in enumerate(PIC_NAMES):
        _add_card(db_path, {
            "id": f"card_pic_{i}", "kind": "property", "name": name,
            "type_name": "БиблиотекаКартинок", "syntax": name,
            "versions": ["8.3.27.2490"], "version": "8.3.27.2490",
            "canonical_id": f"k0000000000000f0{i}",
            "keys": [name.lower()], "search_text": f"картинка {name.lower()}",
            "name_words": name.lower(), "title_text": name,
            "embedding_text": name, "description": "Стандартная картинка.",
        })
    return Searcher(db_path, sidecar, embed_url=None, rerank=False)


def test_enumeration_rank1_exact_name_escapes_weak_at_low_score(tmp_path):
    # live repro shape: rerank left rank1 at 0.886 (<0.95 probe, <0.90 mark);
    # the query is a pure picture enumeration and rank1 is one of the exact
    # requested names -> the documented exemption must hold (no low_confidence,
    # no partial_low_score_note), exactly like the same query at score 1.0.
    s = _seed_pictures(tmp_path)
    try:
        assert s._pure_picture_enumeration(" ".join(PIC_NAMES)) is True
        payload: dict[str, Any] = {
            "results": [
                {"name": "ПометитьНаУдаление", "kind": "property", "rank": 1,
                 "score": 0.886, "picture_library": True},
                {"name": "Печать", "kind": "property", "rank": 2, "score": 0.8,
                 "picture_library": True},
            ],
            "hint": "",
        }
        signals: list[str] = []
        s._promote_concept_cover(payload, " ".join(PIC_NAMES), signals)
        assert "low_confidence" not in payload, payload
        assert "partial_low_score_note" not in payload, payload
        assert signals == []
        assert payload["results"][0]["name"] == "ПометитьНаУдаление"
    finally:
        s.close()


def test_prose_literal_anchor_keeps_partial_marker(tmp_path):
    # control (R121/2 untouched): the same picture name as a literal noun
    # anchor inside genuine prose whose other words stay uncovered — the
    # partial weak branch must still mark the answer.
    s = _seed_pictures(tmp_path)
    try:
        payload: dict[str, Any] = {
            "results": [
                {"name": "ПометитьНаУдаление", "kind": "property", "rank": 1,
                 "score": 0.85},
            ],
            "hint": "",
        }
        signals: list[str] = []
        # a NON-verb literal noun anchor ('ПометитьНаУдаление' ends in -ие) —
        # verb-ending names already have their own documented branch
        s._promote_concept_cover(
            payload, "проверить пометитьнаудаление в файле", signals
        )
        assert payload.get("low_confidence") is True, payload
        assert "partial_low_score_note" in payload
        assert "weak_answer" in signals
    finally:
        s.close()


def test_schema_wording_r207():
    mcp = create_server(create_server and _Dummy({}))  # type: ignore[arg-type]
    text = str(mcp._resource_manager._resources["help://schema"].fn())
    # minor-1: the exemption is unconditional for exact names
    assert "независимо от промоции" in text
    assert "включая члена перечисления имён" in text
    # the prose literal-anchor carve-out is now explicit
    assert "Буквенный якорь-существительное в ПРОЗЕ" in text
    # minor-2: the explanation may live only in weak_note
    assert "пояснение в weak_note/hint" in text
    assert "search('чч:мм:сс')" in text


class _Dummy:
    versions = ["8.3.27.2490"]

    def __init__(self, payload: dict[str, Any]) -> None:
        self.payload = payload

    def search(self, *a: Any, **k: Any) -> dict[str, Any]:
        return dict(self.payload)

    def object(self, *a: Any, **k: Any) -> dict[str, Any]:
        return dict(self.payload)

    def graph(self, *a: Any, **k: Any) -> dict[str, Any]:
        return dict(self.payload)

    def sql(self, *a: Any, **k: Any) -> dict[str, Any]:
        return dict(self.payload)