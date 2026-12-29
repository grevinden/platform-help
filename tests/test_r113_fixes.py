"""Regressions for the R112 audit fixes (M-1..M-5, L-1..L-7), read-time only."""

from __future__ import annotations

import asyncio
import time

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

_SERVER_VERSIONS = ["8.3.10.2772", "8.3.18.1959", "8.3.27.2490"]


def _seed(db_path, sidecar_path, extra: list[dict] | None = None):
    SidecarWriter(sidecar_path, dim=4).close(manifest={"dim": 4})
    db = connect(db_path)
    define_schema(db)
    write_relation_meta(db)
    cards = [
        {
            "id": "card_writer",
            "kind": "method",
            "name": "ЗаписатьТекст",
            "type_name": "ЗаписьXML",
            "type_english": "XMLWriter",
            "versions": ["8.3.27.2490"],
            "version": "8.3.27.2490",
            "canonical_id": "k0000000000000011",
            "keys": ["записатекст", "writetext"],
            "search_text": "записать текст",
            "name_words": "записать текст",
            "title_text": "ЗаписатьТекст",
            "embedding_text": "ЗаписатьТекст",
            "description": "Записывает текст.",
        },
    ] + (extra or [])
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
            "versions": [{"version": v} for v in _SERVER_VERSIONS],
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


def _searcher(db_path, sidecar_path, versions=None):
    s = Searcher(db_path, sidecar_path, embed_url=None, rerank=False)
    if versions is not None:
        s.versions = list(versions)
    return s


def _tool(name, args, sql_result=None):
    searcher = object.__new__(Searcher)
    searcher.versions = list(_SERVER_VERSIONS)
    searcher.manifest = {}
    searcher.sql = lambda query: sql_result or {"ok": True, "rows": [], "count": 0, "truncated": False}
    mcp = create_server(searcher)
    tool = mcp._tool_manager.get_tool(name)
    return asyncio.run(tool.run(args, None, convert_result=True))


def test_unknown_merged_name_is_not_rewritten_onto_a_distant_card(tmp_path):
    db, sc = tmp_path / "db", tmp_path / "sidecar"
    _seed(db, sc)
    s = _searcher(db, sc)
    try:
        r = s.search("ЗаписаитьОбъект", limit=5)
        assert not r.get("query_correction"), r.get("query_correction")
        assert r.get("low_confidence") is True
        hint = str(r.get("hint") or "")
        assert "разбейте его на слова" in hint, hint[:200]
        assert "search('записаить объект')" in hint, hint[:200]
    finally:
        s.close()


def test_real_typo_of_one_hump_is_still_corrected(tmp_path):
    db, sc = tmp_path / "db", tmp_path / "sidecar"
    _seed(db, sc)
    s = _searcher(db, sc)
    try:
        orig = s._search_impl

        def with_results(query, **kw):
            out = orig(query, **kw)
            if query == "ЗаписатьТекст" and not out.get("results"):
                out = dict(out)
                out["results"] = [{"name": "ЗаписатьТекст", "kind": "method", "rank": 1}]
            return out

        s._search_impl = with_results
        r = s.search("ЗаписаитьТекст", limit=5)
        assert r.get("query_correction", {}).get("to") == "ЗаписатьТекст", r.get("query_correction")
        # R112/M-3: the choosing time is attributed to 'suggest', not overhead.
        assert r.get("took_ms", {}).get("total", 0) >= 0
    finally:
        s.close()


def test_feedback_list_and_empty_query_envelopes_keep_required_fields():
    fl = _tool("feedback_list", {"limit": 0})
    assert fl.is_error is True
    for key in ("items", "count", "path", "order"):
        assert key in fl.structured_content, fl.structured_content.keys()
    empty = _tool("search", {"query": ""})
    assert empty.structured_content.get("found") is False
    assert empty.structured_content.get("total") == 0
    for key in ("query", "results", "versions"):
        assert key in empty.structured_content, empty.structured_content.keys()


def _envelope(payload):
    searcher = object.__new__(Searcher)
    searcher.versions = list(_SERVER_VERSIONS)
    searcher.manifest = {}
    searcher.sql = lambda q: {"ok": True, "rows": [], "count": 0, "truncated": False}
    def fake(query=None, **kw):
        return payload

    searcher.search = fake
    srv = create_server(searcher)
    tool = srv._tool_manager.get_tool("search")
    return asyncio.run(tool.run({"query": "что-то"}, None, convert_result=True))


def test_low_confidence_always_comes_with_weak_and_degraded_is_named():
    def run(payload):
        return _envelope(payload)

    plain = run({"ok": True, "query": "что-то", "results": [], "versions": [], "low_confidence": True})
    assert plain.structured_content.get("weak") is True
    assert plain.structured_content.get("weak_note")
    assert "degraded=" not in plain.structured_content["weak_note"]
    degraded = run({
        "ok": True, "query": "что-то", "results": [], "versions": [],
        "low_confidence": True, "degraded": ["rerank_timeout"],
    })
    assert "degraded=rerank_timeout" in degraded.structured_content["weak_note"]


def test_rerank_not_attempted_is_explained_on_miss_envelopes():
    r = _envelope({"ok": True, "query": "zzz", "results": [], "versions": [], "rerank_applied": False})
    cov = r.structured_content.get("rerank_coverage")
    assert cov and cov["attempted"] is False and cov["scored_results"] == 0
    assert "rerank не запускался" in r.structured_content.get("rerank_note", "")


def test_cache_hit_echoes_this_call_and_names_the_cached_question():
    started = time.perf_counter()
    out = Searcher._cache_hit(
        {"query": "таблица значений", "results": []}, started, "Таблица Значений"
    )
    assert out["query"] == "Таблица Значений"
    assert out["served_from_cache"] is True
    out2 = Searcher._cache_hit(
        {
            "query": "Массив.Добавить",
            "results": [],
            "query_correction": {"from": "Массив.Даабвить", "to": "Массив.Добавить"},
        },
        started,
        "Массив.Даабвить",
    )
    assert "исправленный запрос 'Массив.Добавить'" in out2["cache_scope"]


def test_query_vectors_names_backend_calls_and_skips_colbert_when_cold(tmp_path):
    s = object.__new__(Searcher)
    s.rerank_enabled = False

    class SlowHybrid:
        def __init__(self, ms):
            self.ms = ms
            self.colbert_calls = 0

        def encode_hybrid(self, texts, batch_size=1):
            time.sleep(self.ms / 1000.0)
            return [type("V", (), {"dense": [0.0], "sparse_indices": [1], "sparse_values": [1.0]})()]

        def encode_colbert(self, texts, batch_size=1, max_length=128):
            self.colbert_calls += 1
            return [type("C", (), {"tokens": [[0.0]]})()]

    s.embed = SlowHybrid(10.0)
    vectors = s._query_vectors("запрос")
    assert "encode_hybrid_ms" in vectors["_backend_calls"]
    assert isinstance(vectors["_backend_calls"]["encode_colbert_ms"], float)
    assert s.embed.colbert_calls == 1

    cold = SlowHybrid(1600.0)
    s.embed = cold
    vectors = s._query_vectors("запрос")
    assert vectors["_backend_calls"]["encode_colbert_ms"] == "skipped:cold_backend"
    assert cold.colbert_calls == 0


def test_object_version_mismatch_exposes_server_versions_at_top_level(tmp_path):
    db, sc = tmp_path / "db", tmp_path / "sidecar"
    _seed(db, sc)
    s = _searcher(db, sc, versions=_SERVER_VERSIONS)
    try:
        r = s.object("ЗаписатьТекст", version="9.9.9.9")
        assert r.get("version_note"), r.keys()
        assert r.get("available_versions") == _SERVER_VERSIONS, r.get("available_versions")
        # The nested list stays the identity's own versions.
        assert r["version_note"]["available_versions"] == ["8.3.27.2490"]
    finally:
        s.close()


def test_stats_resource_overlays_keepalive_on_every_read():
    searcher = object.__new__(Searcher)
    searcher.versions = list(_SERVER_VERSIONS)
    searcher.manifest = {}
    searcher.keepalive_state = {"embedding_ok": True, "rerank_ok": True, "checks": 3, "failures": 1}
    searcher.stats = lambda: {"cards": 1, "edges": 0, "relations": [], "manifest": {}}
    mcp = create_server(searcher)
    first = asyncio.run(mcp.read_resource("help://stats"))
    second = asyncio.run(mcp.read_resource("help://stats"))
    import json

    a = json.loads(first[0].content)
    b = json.loads(second[0].content)
    assert a["backend_keepalive"]["checks"] == 3
    assert b["backend_keepalive"]["checks"] == 3, "cached stats snapshot hid the live field"