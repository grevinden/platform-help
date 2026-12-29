"""Regression tests for the R113 audit fixes (read-time, no rebuild)."""

from __future__ import annotations

import asyncio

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


def _seed(db_path, sidecar_path, extra: list[dict] | None = None):
    sw = SidecarWriter(sidecar_path, dim=4)
    sw.close(manifest={"dim": 4})
    db = connect(db_path)
    define_schema(db)
    write_relation_meta(db)
    cards = [
        {
            "id": "card_type1",
            "kind": "type",
            "name": "ТаблицаЗначений",
            "english_name": "ValueTable",
            "versions": ["8.3.27.2490"],
            "version": "8.3.27.2490",
            "canonical_id": "k0000000000000001",
            "keys": ["таблицазначений", "valuetable"],
            "search_text": "таблица значений",
            "name_words": "таблица значений",
            "title_text": "ТаблицаЗначений",
            "embedding_text": "ТаблицаЗначений",
        },
        {
            "id": "card_method1",
            "kind": "method",
            "name": "СкопироватьКолонки",
            "english_name": "CopyColumns",
            "type_name": "ТаблицаЗначений",
            "type_english": "ValueTable",
            "parent_id": "card_type1",
            "versions": ["8.3.27.2490"],
            "version": "8.3.27.2490",
            "canonical_id": "k0000000000000002",
            "keys": ["скопироватьколонки", "copycolumns"],
            "search_text": "скопировать колонки",
            "name_words": "скопировать колонки",
            "title_text": "СкопироватьКолонки",
            "embedding_text": "СкопироватьКолонки",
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
            "versions": [{"version": "8.3.27.2490"}],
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


def _call(tool, args):
    return asyncio.run(tool.run(args, None, convert_result=True))


def test_feedback_list_type_error_keeps_required_fields():
    searcher = object.__new__(Searcher)
    searcher.versions = ["8.3.27.2490"]
    mcp = create_server(searcher)
    r = _call(mcp._tool_manager.get_tool("feedback_list"), {"limit": "abc"})
    sc = r.structured_content
    assert r.is_error is True
    for field in ("items", "count", "path", "order"):
        assert field in sc, field


def test_search_template_card_matches_object_shape(tmp_path):
    db_path = tmp_path / "db"
    sidecar = tmp_path / "sidecar"
    _seed(db_path, sidecar, [
        {
            "id": "card_parent_tpl",
            "kind": "type",
            "name": "СправочникСсылка",
            "versions": ["8.3.27.2490"],
            "version": "8.3.27.2490",
            "canonical_id": "k0000000000000005",
            "keys": ["справочникссылка"],
            "search_text": "справочник ссылка",
            "name_words": "справочник ссылка",
            "title_text": "СправочникСсылка",
            "embedding_text": "СправочникСсылка",
        },
        {
            "id": "card_tpl",
            "kind": "type",
            "name": "СправочникСсылка.<Имя справочника>",
            "versions": ["8.3.27.2490"],
            "version": "8.3.27.2490",
            "canonical_id": "k0000000000000003",
            "keys": ["справочникссылка"],
            "search_text": "справочник ссылка",
            "name_words": "справочник ссылка",
            "title_text": "СправочникСсылка.<Имя справочника>",
            "embedding_text": "СправочникСсылка.<Имя справочника>",
        },
    ])
    s = _searcher(db_path, sidecar)
    try:
        r = s.search("СправочникСсылка.Номенклатура", limit=5)
        tpl = r.get("template_card")
        assert isinstance(tpl, dict), tpl
        assert tpl.get("name") == "СправочникСсылка.<Имя справочника>"
        assert tpl.get("literal_placeholder") is True
    finally:
        s.close()


def test_corrected_answer_attributes_time_to_suggest(tmp_path, monkeypatch):
    db_path = tmp_path / "db"
    sidecar = tmp_path / "sidecar"
    _seed(db_path, sidecar)
    s = _searcher(db_path, sidecar)
    try:
        import time as _time

        orig = s._suggest

        def slow_suggest(query, limit=5):
            _time.sleep(0.25)
            return orig(query, limit)

        monkeypatch.setattr(s, "_suggest", slow_suggest)
        r = s.search("ТаблицаЗнатий.СкопироватьКолонкы", limit=5)
        assert r.get("query_correction", {}).get("to") == "ТаблицаЗначений.СкопироватьКолонки"
        took = r.get("took_ms") or {}
        assert float(took.get("suggest") or 0.0) >= 200.0, took
        # The wrapper's own time must not be hidden in 'overhead' (R113/F3).
        assert float(took.get("overhead") or 0.0) < 200.0, took
    finally:
        s.close()


def test_parameterized_member_hint_avoids_full_scan(tmp_path, monkeypatch):
    db_path = tmp_path / "db"
    sidecar = tmp_path / "sidecar"
    _seed(db_path, sidecar)
    s = _searcher(db_path, sidecar)
    try:
        scans: list[str] = []
        orig = s._execute

        def spy(sql, params=None, *a, **kw):
            if "starts_with(in.name" in str(sql):
                scans.append(str(sql))
            return orig(sql, params, *a, **kw)

        monkeypatch.setattr(s, "_execute", spy)
        monkeypatch.setattr(s, "_members", lambda *a, **kw: {"methods": [], "properties": []})
        monkeypatch.setattr(
            s, "_template_cards",
            lambda parent: [{"name": f"{parent}.<Имя>", "kind": "type"}],
        )
        r = s.object("ТаблицаЗначений")
        assert "параметризованных формах" in str(r.get("hint") or "")
        assert scans == [], scans
    finally:
        s.close()


def test_latin_member_miss_names_real_owner(tmp_path):
    db_path = tmp_path / "db"
    sidecar = tmp_path / "sidecar"
    _seed(db_path, sidecar, [
        {
            "id": "card_prop",
            "kind": "property",
            "name": "Таблица",
            "type_name": "ПолеФормы",
            "versions": ["8.3.27.2490"],
            "version": "8.3.27.2490",
            "canonical_id": "k0000000000000004",
            "keys": ["таблица", "table"],
            "search_text": "таблица",
            "name_words": "таблица",
            "title_text": "Таблица",
            "embedding_text": "Таблица",
        },
    ])
    s = _searcher(db_path, sidecar)
    try:
        r = s.object("Table.CopyColumns")
        assert r.get("found") is False
        owners = {
            (c.get("name"), c.get("owner"))
            for c in (r.get("member_suggestions") or [])
            if isinstance(c, dict)
        }
        assert ("СкопироватьКолонки", "ТаблицаЗначений") in owners, r.get("member_suggestions")
        assert "ТаблицаЗначений.СкопироватьКолонки" in str(r.get("hint") or "")
    finally:
        s.close()