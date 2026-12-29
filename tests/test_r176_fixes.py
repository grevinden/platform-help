"""Regression for R175/N-obs-5 and R175/N-obs-6 (audit R175 soft observations)."""

from __future__ import annotations

from platform_help.search import Searcher
from platform_help.server import create_server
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


class _Stub:
    versions = ["8.3.27.2490"]


def _seed(tmp_path):
    db_path = tmp_path / "db"
    sidecar = tmp_path / "sidecar"
    sw = SidecarWriter(sidecar, dim=4)
    sw.close(manifest={"dim": 4})
    db = connect(db_path)
    define_schema(db)
    write_relation_meta(db)
    cards = [
        {
            "id": "card_r176_type", "kind": "type", "name": "ТипR176",
            "versions": ["8.3.27.2490"], "version": "8.3.27.2490",
            "canonical_id": "kr176type0000001", "keys": ["типр176"],
            "search_text": "типр176", "name_words": "типр176",
            "title_text": "ТипR176", "embedding_text": "ТипR176",
        },
        {
            "id": "card_r176_prop", "kind": "property", "name": "СвязьR176",
            "versions": ["8.3.27.2490"], "version": "8.3.27.2490",
            "canonical_id": "kr176prop0000001", "keys": ["связьr176"],
            "search_text": "связьr176", "name_words": "связьr176",
            "title_text": "СвязьR176", "embedding_text": "СвязьR176",
        },
    ]
    for c in cards:
        execute(db, "CREATE card CONTENT $row", {"row": prepare_card(c)})
    execute(
        db,
        "RELATE card:card_r176_type->has_property->card:card_r176_prop CONTENT $row",
        {
            "row": {
                "weight": 1.0,
                "label": "тип свойство",
                "role": "has_property",
                "evidence": "prose",
                "text": "тип ТипR176 содержит свойство СвязьR176 связь",
                "version": "8.3.27.2490",
                "versions": ["8.3.27.2490"],
                "key": "has_property:card_r176_type:card_r176_prop",
            }
        },
    )
    define_indexes(db)
    write_manifest(
        db,
        {
            "corpus_id": "test", "platform_version": "8.3.27.2490",
            "corpus_sha256": "x", "extractor_version": "test",
            "versions": [{"version": "8.3.27.2490"}],
            "built_at": "now", "tool_version": "test", "model": "none",
            "dimensions": 0, "cards": 2, "edges": 1, "synonyms": 0,
            "counts": {}, "relations": [],
        },
    )
    db.close()
    return Searcher(db_path, sidecar, embed_url=None, rerank=False)


def test_sql_return_from_error_suggests_executable_form(tmp_path):
    s = _seed(tmp_path)
    try:
        r = s.sql("RETURN name FROM card LIMIT 2")
        assert r["ok"] is False, r
        assert "RETURN (SELECT ... FROM ...)" in r.get("error_ru", ""), r
    finally:
        s.close()


def test_edges_junk_query_gets_low_confidence_marker(tmp_path):
    s = _seed(tmp_path)
    try:
        r = s.edges("абракадабра несуществующая связь", limit=5)
        assert r.get("edges"), r
        assert r.get("warning_code") == "junk_terms_in_query", r
        assert r.get("low_confidence") is True, r
        assert r.get("weak") is True, r
        assert r.get("confidence_signals") == ["gibberish"], r
        assert "score=1.0" in r.get("weak_note", ""), r
    finally:
        s.close()


def test_schema_declares_graph_confidence_fields() -> None:
    mcp = create_server(_Stub())
    gp = {t.name: t for t in mcp._tool_manager.list_tools()}["graph"].fn_metadata.output_schema["properties"]
    for key in ("low_confidence", "weak", "weak_note", "confidence_signals"):
        assert key in gp, key
    schema = str(mcp._resource_manager._resources["help://schema"].fn())
    assert "low_confidence / weak / weak_note / confidence_signals (graph edges)" in schema