"""Regression tests for the R109 audit fixes (read-time, no rebuild)."""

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
            "description": "Коллекция значений.",
        },
        {
            "id": "card_method1",
            "kind": "method",
            "name": "Скопировать",
            "type_name": "ТаблицаЗначений",
            "type_english": "ValueTable",
            "parent_id": "card_type1",
            "syntax": "Скопировать(<Колонки>)",
            "versions": ["8.3.27.2490"],
            "version": "8.3.27.2490",
            "canonical_id": "k0000000000000002",
            "keys": ["скопировать", "копироватьколонки", "таблицазначений.скопироватьколонки"],
            "search_text": "скопировать таблицу значений",
            "name_words": "скопировать",
            "title_text": "Скопировать",
            "embedding_text": "Скопировать",
            "description": "Копирует таблицу значений.",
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


def test_template_card_hint_for_parameterized_owner(tmp_path):
    db_path = tmp_path / "db"
    sidecar = tmp_path / "sidecar"
    _seed(db_path, sidecar, [
        {
            "id": "card_parent",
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
            "keys": ["справочникссылка", "имя справочника"],
            "search_text": "справочник ссылка",
            "name_words": "справочник ссылка",
            "title_text": "СправочникСсылка.<Имя справочника>",
            "embedding_text": "СправочникСсылка.<Имя справочника>",
        },
    ])
    s = _searcher(db_path, sidecar)
    try:
        r = s.object("СправочникСсылка.Номенклатура")
        assert r.get("found") is False
        assert r.get("template_card", {}).get("name") == "СправочникСсылка.<Имя справочника>"
        assert "плейсхолдер" in str(r.get("hint"))
        assert "object('СправочникСсылка') для списка членов" not in str(r.get("hint"))
    finally:
        s.close()


def test_dotted_typo_correction_does_not_run_full_trial_searches(tmp_path, monkeypatch):
    db_path = tmp_path / "db"
    sidecar = tmp_path / "sidecar"
    _seed(db_path, sidecar, [
        {
            "id": "card_member",
            "kind": "method",
            "name": "СкопироватьКолонки",
            "type_name": "ТаблицаЗначений",
            "parent_id": "card_type1",
            "versions": ["8.3.27.2490"],
            "version": "8.3.27.2490",
            "canonical_id": "k0000000000000004",
            "keys": ["скопироватьколонки", "таблицазначений.скопироватьколонки"],
            "search_text": "скопировать колонки",
            "name_words": "скопировать колонки",
            "title_text": "СкопироватьКолонки",
            "embedding_text": "СкопироватьКолонки",
        },
    ])
    s = _searcher(db_path, sidecar)
    try:
        orig = s._search_impl
        calls = []

        def counted(query, **kw):
            calls.append(query)
            return orig(query, **kw)

        monkeypatch.setattr(s, "_search_impl", counted)
        r = s.search("ТаблицаЗнатий.СкопироватьКолонкы", limit=5)
        assert r.get("query_correction", {}).get("to") == "ТаблицаЗначений.СкопироватьКолонки"
        # Only the initial query + the single chosen correction get a full
        # scoring pass; candidate probes are cheap exact-card checks.
        assert len(calls) == 2
    finally:
        s.close()


def test_dotted_hint_uses_actual_parent_kind(tmp_path):
    db_path = tmp_path / "db"
    sidecar = tmp_path / "sidecar"
    _seed(db_path, sidecar, [
        {
            "id": "card_prop",
            "kind": "property",
            "name": "Колонка",
            "type_name": "КолонкаРезультатаМоделиПрогноза",
            "versions": ["8.3.27.2490"],
            "version": "8.3.27.2490",
            "canonical_id": "k0000000000000006",
            "keys": ["колонка"],
            "search_text": "колонка",
            "name_words": "колонка",
            "title_text": "Колонка",
            "embedding_text": "Колонка",
        },
    ])
    s = _searcher(db_path, sidecar)
    try:
        r = s.search("Колонка.Значение", limit=5)
        hint = str(r.get("hint") or "")
        assert "Объект 'Колонка' найден как property" in hint
        assert "Тип 'Колонка' найден" not in hint
    finally:
        s.close()


def test_long_camelcase_miss_advises_splitting(tmp_path):
    db_path = tmp_path / "db"
    sidecar = tmp_path / "sidecar"
    _seed(db_path, sidecar)
    s = _searcher(db_path, sidecar)
    try:
        r = s.search("ПереместитьСтрокуТаблицыЗначенй", limit=5)
        assert "разбейте его на слова" in str(r.get("hint") or "")
    finally:
        s.close()


def _call(tool, args):
    import asyncio

    return asyncio.run(tool.run(args, None, convert_result=True))


def test_took_ms_present_on_graph_path_miss_and_argument_error():
    searcher = object.__new__(Searcher)
    searcher.versions = ["8.3.27.2490"]
    searcher.path = lambda *a, **kw: {"found": False, "path": [], "error": "нет пути"}
    mcp = create_server(searcher)
    r_miss = _call(mcp._tool_manager.get_tool("graph"), {"mode": "path", "source": "Массив", "target": "НетТакого"})
    assert "took_ms" in r_miss.structured_content
    r_err = _call(mcp._tool_manager.get_tool("graph"), {"mode": "bogus"})
    assert "took_ms" in r_err.structured_content
    assert r_err.is_error is True
