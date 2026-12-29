"""Regression for R175/N-1: 3-letter English 1С names count as anchors."""

from __future__ import annotations

from platform_help.search import Searcher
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


def _seed_r175(tmp_path):
    db_path = tmp_path / "db"
    sidecar = tmp_path / "sidecar"
    sw = SidecarWriter(sidecar, dim=4)
    sw.close(manifest={"dim": 4})
    db = connect(db_path)
    define_schema(db)
    write_relation_meta(db)
    cards = [
        {
            "id": "card_r175_get", "kind": "global_function", "name": "ПолучитьR175",
            "versions": ["8.3.27.2490"], "version": "8.3.27.2490",
            "canonical_id": "kr175get00000001", "keys": ["get", "получитьr175"],
            "search_text": "get r175", "name_words": "получитьr175",
            "title_text": "ПолучитьR175", "embedding_text": "ПолучитьR175",
        },
        {
            "id": "card_r175_current", "kind": "global_function", "name": "ТекущийR175",
            "versions": ["8.3.27.2490"], "version": "8.3.27.2490",
            "canonical_id": "kr175cur00000001", "keys": ["current", "текущийr175"],
            "search_text": "current r175", "name_words": "текущийr175",
            "title_text": "ТекущийR175", "embedding_text": "ТекущийR175",
        },
        {
            "id": "card_r175_date", "kind": "global_function", "name": "ДатаR175",
            "versions": ["8.3.27.2490"], "version": "8.3.27.2490",
            "canonical_id": "kr175date0000001", "keys": ["date", "датаr175"],
            "search_text": "date r175", "name_words": "датаr175",
            "title_text": "ДатаR175", "embedding_text": "ДатаR175",
        },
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
            "dimensions": 0, "cards": 3, "edges": 0, "synonyms": 0,
            "counts": {}, "relations": [],
        },
    )
    db.close()
    return Searcher(db_path, sidecar, embed_url=None, rerank=False)


def test_three_letter_english_anchor_is_recognized(tmp_path):
    s = _seed_r175(tmp_path)
    try:
        res = s.search("get current date")
        assert res.get("results"), res
        qc = res.get("query_correction")
        assert isinstance(qc, dict), res
        assert "get" in qc.get("recognized_names", []), qc
        assert "get" in res.get("recognized_names", []), res
    finally:
        s.close()
