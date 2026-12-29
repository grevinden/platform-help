"""Regression for audit R176/D-1: HTTP-method constant anchors hijack EN prose."""

from __future__ import annotations

from platform_help.search import Searcher, _en_owner_topic_absent
from platform_help.sidecar import SidecarWriter
from platform_help.store import (
    connect,
    define_indexes,
    define_schema,
    execute,
    prepare_card,
    write_manifest,
    write_relation_meta,
)


def _card(cid: str, name: str, kind: str, keys: list[str], type_name: str = "") -> dict:
    return {
        "id": cid,
        "kind": kind,
        "name": name,
        "type_name": type_name,
        "version": "8.3.27.2490",
        "versions": ["8.3.27.2490"],
        "canonical_id": "c" + cid,
        "keys": keys,
        "search_text": " ".join([name, *keys]).lower(),
        "name_words": name.lower(),
        "title_text": name,
        "embedding_text": name,
    }


def _seed(tmp_path):
    db_path = tmp_path / "db"
    sidecar = tmp_path / "sidecar"
    sw = SidecarWriter(sidecar, dim=4)
    sw.close(manifest={"dim": 4})
    db = connect(db_path)
    define_schema(db)
    write_relation_meta(db)
    cards = [
        _card("card_r177_get", "GET", "property", ["get", "http"], "HTTPМетод"),
        _card("card_r177_now", "ТекущаяДата", "global_function", ["current", "date"]),
    ]
    for c in cards:
        execute(db, "CREATE card CONTENT $row", {"row": prepare_card(c)})
    define_indexes(db)
    write_manifest(
        db,
        {
            "corpus_id": "test", "platform_version": "8.3.27.2490",
            "corpus_sha256": "x", "extractor_version": "test",
            "versions": [{"version": "8.3.27.2490"}],
            "built_at": "now", "tool_version": "test", "model": "none",
            "dimensions": 0, "cards": len(cards), "edges": 0, "synonyms": 0,
            "counts": {}, "relations": [],
        },
    )
    db.close()
    return Searcher(db_path, sidecar, embed_url=None, rerank=False)


def test_http_method_anchor_does_not_hijack_english_prose(tmp_path):
    s = _seed(tmp_path)
    try:
        r = s.search("get current date", limit=5)
        assert r["results"], r
        assert r["results"][0]["name"] == "ТекущаяДата", r["results"][:2]
        assert r.get("query_correction", {}).get("to") != "get", r.get("query_correction")
        # The skipped HTTP constant is still reported as a recognized name.
        assert "get" in (r.get("recognized_names") or []), r.get("recognized_names")
    finally:
        s.close()


class _DescStub:
    def __init__(self, owner_desc: str):
        self._desc = owner_desc

    def _execute(self, query: str, params=None):
        return [{"description": self._desc}]


def test_en_topic_stem_does_not_match_mid_word_substring():
    # 'реда' (stem of 'редактирование') occurs inside 'передачи' — that must
    # not silence the absent 'блокировка' / 'редактирование' topics.
    stub = _DescStub("Предназначен для передачи параметра при открытии формы отчета.")
    top = {
        "kind": "property",
        "name": "Данные",
        "type_name": "ОписаниеОбработкиРасшифровкиКомпоновкиДанных",
        "canonical_id": "card_r177_now",
        "description": "Адрес хранилища, из которого нужно получать данные расшифровки.",
    }
    absent = _en_owner_topic_absent(stub, top, "lock the data before editing")
    assert "блокировка" in absent, absent
