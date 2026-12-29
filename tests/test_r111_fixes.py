"""Regression tests for the R111 audit fixes (read-time, no rebuild)."""

from __future__ import annotations

import asyncio
import json
import time

from platform_help.search import Hit, Searcher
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


def _seed(db_path, sidecar_path):
    sw = SidecarWriter(sidecar_path, dim=4)
    sw.close(manifest={"dim": 4})
    db = connect(db_path)
    define_schema(db)
    write_relation_meta(db)
    cards = [
        {
            "id": "card_old",
            "kind": "type",
            "name": "ЖирныйТестR111",
            "versions": ["8.3.10.2772"],
            "version": "8.3.10.2772",
            "canonical_id": "kr111test0000001",
            "keys": ["жирныйтестr111"],
            "search_text": "жирный тест r111",
            "name_words": "жирный тест r111",
            "title_text": "ЖирныйТестR111",
            "embedding_text": "ЖирныйТестR111",
        },
        {
            "id": "card_new",
            "kind": "type",
            "name": "ПолужирныйТестR111",
            "aka": ["ЖирныйТестR111"],
            "versions": ["8.3.18.1959", "8.3.27.2490"],
            "version": "8.3.18.1959",
            "canonical_id": "kr111test0000001",
            "keys": ["полужирныйтестr111"],
            "search_text": "полужирный тест r111",
            "name_words": "полужирный тест r111",
            "title_text": "ПолужирныйТестR111",
            "embedding_text": "ПолужирныйТестR111",
        },
    ]
    for c in cards:
        execute(db, "CREATE card CONTENT $row", {"row": prepare_card(c)})
    define_indexes(db)
    write_manifest(
        db,
        {
            "corpus_id": "test",
            "platform_version": "8.3.27.2490",
            "corpus_sha256": "x",
            "extractor_version": "test",
            "versions": [
                {"version": "8.3.10.2772"},
                {"version": "8.3.18.1959"},
                {"version": "8.3.27.2490"},
            ],
            "built_at": "now",
            "tool_version": "test",
            "model": "none",
            "dimensions": 0,
            "cards": len(cards),
            "edges": 0,
            "synonyms": 0,
            "counts": {},
            "relations": [],
        },
    )
    db.close()


def _searcher(db_path, sidecar_path):
    return Searcher(db_path, sidecar_path, embed_url=None, rerank=False)


def test_search_version_mismatch_keeps_server_versions_on_top_level(tmp_path):
    # R111/1: help://schema documents available_versions as the SERVER list;
    # the identity's own versions belong to version_note (like object()).
    db_path = tmp_path / "db"
    sidecar = tmp_path / "sidecar"
    _seed(db_path, sidecar)
    s = _searcher(db_path, sidecar)
    try:
        r = s.search("ПолужирныйТестR111", limit=5, version="8.3.10.2772")
        assert r["available_versions"] == ["8.3.10.2772", "8.3.18.1959", "8.3.27.2490"]
        note = r["version_note"]
        assert note["available_versions"] == ["8.3.10.2772", "8.3.18.1959", "8.3.27.2490"]
        assert note["name_in_requested_version"] == "ЖирныйТестR111"
    finally:
        s.close()


def _seed_member(db_path, sidecar_path):
    _seed(db_path, sidecar_path)
    db = connect(db_path)
    cards = [
        {
            "id": "card_owner_r111",
            "kind": "type",
            "name": "ВладелецТестR111",
            "versions": ["8.3.27.2490"],
            "version": "8.3.27.2490",
            "canonical_id": "kownertest00000111",
            "keys": ["владелецтестr111"],
            "search_text": "владелец тест r111",
            "name_words": "владелец тест r111",
            "title_text": "ВладелецТестR111",
            "embedding_text": "ВладелецТестR111",
        },
        {
            "id": "card_member_r111",
            "kind": "method",
            "name": "ЧленТестR111",
            "type_name": "ВладелецТестR111",
            "parent_id": "card_owner_r111",
            "versions": ["8.3.27.2490"],
            "version": "8.3.27.2490",
            "canonical_id": "kmembertest0000111",
            "keys": ["члентестr111", "владелецтестr111.члентестr111"],
            "search_text": "член тест r111",
            "name_words": "член тест r111",
            "title_text": "ЧленТестR111",
            "embedding_text": "ЧленТестR111",
        },
    ]
    for c in cards:
        execute(db, "CREATE card CONTENT $row", {"row": prepare_card(c)})
    db.close()


def test_correction_time_is_reported_as_suggest_phase(tmp_path, monkeypatch):
    # R111/2: the documented phase for near-name work is 'suggest'; on the
    # successful correction branch that time used to hide inside 'overhead'.
    db_path = tmp_path / "db"
    sidecar = tmp_path / "sidecar"
    _seed_member(db_path, sidecar)
    s = _searcher(db_path, sidecar)
    try:
        real_suggest = s._suggest

        def slow_suggest(query, limit=5):
            time.sleep(0.05)
            return real_suggest(query, limit)

        monkeypatch.setattr(s, "_suggest", slow_suggest)
        r = s.search("ВладелецТестR111.ЧленТестR111Оп", limit=5)
        assert (r.get("query_correction") or {}).get("to") == "ВладелецТестR111.ЧленТестR111"
        took = r["took_ms"]
        assert took.get("suggest", 0.0) >= 40.0
        assert took["total"] >= took["suggest"]
    finally:
        s.close()


def test_split_advice_for_two_hump_merge(tmp_path):
    # R111/3: short merged typos need the same split advice as long ones.
    db_path = tmp_path / "db"
    sidecar = tmp_path / "sidecar"
    _seed(db_path, sidecar)
    s = _searcher(db_path, sidecar)
    try:
        r = s.search("ПроведтиДокумент", limit=5)
        hint = str(r.get("hint") or "")
        assert "разбейте его на слова" in hint
        assert "проведти документ" in hint
    finally:
        s.close()


def test_force_lexical_explains_skipped_rerank(tmp_path, monkeypatch):
    # R111/5: attempted=false must always carry rerank_note.
    db_path = tmp_path / "db"
    sidecar = tmp_path / "sidecar"
    _seed(db_path, sidecar)
    s = _searcher(db_path, sidecar)
    try:
        def fake_collect(query, *, version=None, force_lexical=False):
            return {"card_old": Hit("card_old", score=0.9, sources={"words": 0.9})}, {
                "_ms": 1.0,
                "_collect_detail": {},
            }

        monkeypatch.setattr(s, "_collect", fake_collect)
        monkeypatch.setattr(s, "_load_cards", lambda ids: {
            "card_old": {
                "id": "card_old", "name": "ЖирныйТестR111", "kind": "type",
                "canonical_id": "kr111test0000001", "version": "8.3.10.2772",
                "versions": ["8.3.10.2772"],
            }
        })
        monkeypatch.setattr(s, "_graph_boost", lambda *a, **kw: None)
        monkeypatch.setattr(s, "_rerank", lambda *a, **kw: True)
        monkeypatch.setattr(s, "_word_similarity", lambda *a, **kw: 0.9)
        r = s.search("ЖирныйТестR111", limit=3, force_lexical=True)
        assert r["rerank_coverage"]["attempted"] is False
        assert "force_lexical" in str(r.get("rerank_note") or "")
    finally:
        s.close()


def test_keepalive_probe_reports_every_phase(tmp_path):
    # R111/N-5: the keep-warm probe must report each phase separately (one
    # overwritten error made the reported cause wrong) and count failures.
    db_path = tmp_path / "db"
    sidecar = tmp_path / "sidecar"
    _seed(db_path, sidecar)
    s = _searcher(db_path, sidecar)

    class DeadEmbed:
        def encode_hybrid(self, texts, *, batch_size=1):
            raise RuntimeError("encode down")

        def rerank(self, query, candidates):
            raise RuntimeError("rerank down")

    try:
        s.embed = DeadEmbed()
        s.rerank_enabled = True
        s._keepalive_probe()
        state = s.keepalive_state or {}
        assert state["embedding_ok"] is False
        assert state["rerank_ok"] is False
        assert "encode down" in state["embedding_error"]
        assert "rerank down" in state["rerank_error"]
        assert "embedding_ms" in state and "rerank_ms" in state
        assert state["failures"] == 2
    finally:
        s.embed = None
        s.close()


def test_stats_resource_reports_keepalive_live(tmp_path):
    searcher = object.__new__(Searcher)
    searcher.versions = ["8.3.27.2490"]
    searcher.manifest = {}
    searcher.stats = lambda: {"cards": {"type": 1}}
    searcher.keepalive_state = {"checks": 3, "embedding_ok": True, "rerank_ok": False}
    mcp = create_server(searcher)
    contents = asyncio.run(mcp.read_resource("help://stats"))
    data = json.loads(contents[0].content)
    assert data["backend_keepalive"]["checks"] == 3
    assert "note" in data["backend_keepalive"]
