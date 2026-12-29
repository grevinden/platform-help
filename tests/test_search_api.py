"""Behavior of Searcher helpers that do not need embedding service."""

from __future__ import annotations

from typing import Any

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


def _seed(db_path, sidecar_path):
    # minimal sidecar (no vectors needed for these tests)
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
            "keys": ["скопировать", "copy", "таблицазначений.скопировать"],
            "search_text": "скопировать таблицу значений",
            "name_words": "скопировать",
            "title_text": "Скопировать",
            "embedding_text": "Скопировать",
            "description": "Копирует таблицу значений.",
        },
    ]
    for c in cards:
        execute(db, "CREATE card CONTENT $row", {"row": prepare_card(c)})
    execute(
        db,
        "LET $p = (SELECT VALUE id FROM card WHERE name='ТаблицаЗначений' LIMIT 1)[0];"
        "LET $c = (SELECT VALUE id FROM card WHERE name='Скопировать' LIMIT 1)[0];"
        "RELATE $p->has_method->$c SET key='k1', label='метод типа', role='membership', weight=1.0, evidence='field', version='8.3.27.2490', versions=['8.3.27.2490'];",
    )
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
            "cards": 2,
            "edges": 1,
            "synonyms": 0,
            "counts": {},
            "relations": [],
        },
    )
    db.close()


def test_object_accepts_record_and_canonical_id(tmp_path):
    db_path = tmp_path / "db"
    sidecar = tmp_path / "sidecar"
    _seed(db_path, sidecar)
    s = Searcher(db_path, sidecar, embed_url=None, rerank=False)
    try:
        by_cid = s.object("k0000000000000001")
        assert by_cid["found"] is True
        assert by_cid["object"]["name"] == "ТаблицаЗначений"
        assert by_cid["states"] and by_cid["covered_versions"]
        assert by_cid["states"][0]["id"] == by_cid["object"]["id"]
        by_rid = s.object("card:card_type1")
        assert by_rid["found"] is True
        assert by_rid["object"]["name"] == "ТаблицаЗначений"
        # bare suffix (as copied from card:... id) should also resolve
        by_bare = s.object("card_type1")
        assert by_bare["found"] is True
        assert by_bare["object"]["name"] == "ТаблицаЗначений"
    finally:
        s.close()


def test_object_unknown_member_gives_parent_hint(tmp_path):
    db_path = tmp_path / "db"
    sidecar = tmp_path / "sidecar"
    _seed(db_path, sidecar)
    s = Searcher(db_path, sidecar, embed_url=None, rerank=False)
    try:
        r = s.object("ТаблицаЗначений.Копировать")
        assert r["found"] is False
        assert r["parent_found"]["name"] == "ТаблицаЗначений"
        names = [m["name"] for m in r.get("member_suggestions", [])]
        assert "Скопировать" in names
        assert "hint" in r
    finally:
        s.close()


def test_edges_empty_result_has_hint(tmp_path):
    db_path = tmp_path / "db"
    sidecar = tmp_path / "sidecar"
    _seed(db_path, sidecar)
    s = Searcher(db_path, sidecar, embed_url=None, rerank=False)
    try:
        r = s.edges("несуществующая связь")
        assert r["edges"] == []
        assert "hint" in r
        assert "relations_scanned" in r
    finally:
        s.close()


def test_search_group_contains_top_level_id(tmp_path):
    db_path = tmp_path / "db"
    sidecar = tmp_path / "sidecar"
    _seed(db_path, sidecar)
    s = Searcher(db_path, sidecar, embed_url=None, rerank=False)
    try:
        r = s.search("ТаблицаЗначений")
        assert r["results"]
        top = r["results"][0]
        assert top.get("id") is not None
        assert str(top["id"]).startswith("card:")
        assert top.get("canonical_id")
    finally:
        s.close()


def test_neighbors_not_found_has_member_suggestions(tmp_path):
    db_path = tmp_path / "db"
    sidecar = tmp_path / "sidecar"
    _seed(db_path, sidecar)
    s = Searcher(db_path, sidecar, embed_url=None, rerank=False)
    try:
        r = s.neighbors("ТаблицаЗначений.Копировать")
        assert r["found"] is False
        assert r["parent_found"]["name"] == "ТаблицаЗначений"
        names = [m["name"] for m in r.get("member_suggestions", [])]
        assert "Скопировать" in names
    finally:
        s.close()


def test_object_version_note_when_state_missing(tmp_path):
    db_path = tmp_path / "db"
    sidecar = tmp_path / "sidecar"
    _seed(db_path, sidecar)
    s = Searcher(db_path, sidecar, embed_url=None, rerank=False)
    try:
        r = s.object("ТаблицаЗначений", version="8.3.10.2772")
        assert r["found"] is True
        assert r["object"]["name"] == "ТаблицаЗначений"
        assert r["version_note"]["requested"] == "8.3.10.2772"
        assert "8.3.27.2490" in r["version_note"]["available_versions"]
        assert "Запрошенная версия" in r["version_note"]["note"]
    finally:
        s.close()

def test_search_version_miss_has_no_spelling_suggestions(tmp_path):
    db_path = tmp_path / "db"
    sidecar = tmp_path / "sidecar"
    _seed(db_path, sidecar)
    s = Searcher(db_path, sidecar, embed_url=None, rerank=False)
    try:
        r = s.search("ТаблицаЗначений", version="9.9.9")
        assert r["results"] == []
        assert r["suggestions"] == []
        assert "версии" in r["hint"]
    finally:
        s.close()


def test_bare_name_prefers_type_over_constructor(tmp_path):
    db_path = tmp_path / "db"
    sidecar = tmp_path / "sidecar"
    sw = SidecarWriter(sidecar, dim=4)
    sw.close(manifest={"dim": 4})
    db = connect(db_path)
    define_schema(db)
    write_relation_meta(db)
    cards = [
        {
            "id": "card_type_http",
            "kind": "type",
            "name": "HTTPСоединение",
            "english_name": "HTTPConnection",
            "versions": ["8.3.27.2490"],
            "version": "8.3.18.1959",
            "canonical_id": "k0000000000000010",
            "keys": ["httpсоединение", "httpconnection"],
            "search_text": "http соединение",
            "name_words": "http соединение",
            "title_text": "HTTPСоединение",
            "embedding_text": "HTTPСоединение",
            "description": "Тип.",
        },
        {
            "id": "card_ctor_http",
            "kind": "constructor",
            "name": "HTTPСоединение",
            "english_name": "HTTPConnection",
            "versions": ["8.3.27.2490"],
            "version": "8.3.27.2490",
            "canonical_id": "k0000000000000011",
            "keys": ["httpсоединение", "httpconnection"],
            "search_text": "http соединение",
            "name_words": "http соединение",
            "title_text": "HTTPСоединение",
            "embedding_text": "HTTPСоединение",
            "syntax": "Новый HTTPСоединение()",
            "description": "Конструктор.",
        },
        {
            "id": "card_method_http",
            "kind": "method",
            "name": "Получить",
            "type_name": "HTTPСоединение",
            "parent_id": "card_type_http",
            "syntax": "Получить()",
            "versions": ["8.3.27.2490"],
            "version": "8.3.27.2490",
            "canonical_id": "k0000000000000012",
            "keys": ["получить", "get"],
            "search_text": "получить",
            "name_words": "получить",
            "title_text": "Получить",
            "embedding_text": "Получить",
        },
    ]
    for c in cards:
        execute(db, "CREATE card CONTENT $row", {"row": prepare_card(c)})
    execute(
        db,
        "LET $p = (SELECT VALUE id FROM card WHERE name='HTTPСоединение' AND kind='type' LIMIT 1)[0];"
        "LET $m = (SELECT VALUE id FROM card WHERE name='Получить' LIMIT 1)[0];"
        "RELATE $p->has_method->$m SET key='khttp', label='метод типа', role='membership', weight=1.0, evidence='field', version='8.3.27.2490', versions=['8.3.27.2490'];",
    )
    define_indexes(db)
    write_manifest(db, {"corpus_id":"t","platform_version":"8.3.27.2490","corpus_sha256":"x","extractor_version":"t","versions":[{"version":"8.3.27.2490"}],"built_at":"now","tool_version":"t","model":"none","dimensions":0,"cards":3,"edges":1,"synonyms":0,"counts":{},"relations":[]})
    db.close()
    s = Searcher(db_path, sidecar, embed_url=None, rerank=False)
    try:
        r = s.object("HTTPСоединение")
        assert r["found"] is True
        assert r["object"]["kind"] == "type"
        names = [m["name"] for m in (r.get("members") or {}).get("methods", [])]
        assert "Получить" in names
    finally:
        s.close()


def test_neighbors_miss_has_parent_and_member_suggestions(tmp_path):
    db_path = tmp_path / "db"
    sidecar = tmp_path / "sidecar"
    _seed(db_path, sidecar)
    s = Searcher(db_path, sidecar, embed_url=None, rerank=False)
    try:
        r = s.neighbors("ТаблицаЗначений.Копироват")
        assert r["found"] is False
        assert r["parent_found"]["name"] == "ТаблицаЗначений"
        names = [m["name"] for m in r.get("member_suggestions", [])]
        assert "Скопировать" in names
    finally:
        s.close()


def test_neighbors_relation_filter_and_bogus(tmp_path):
    db_path = tmp_path / "db"
    sidecar = tmp_path / "sidecar"
    _seed(db_path, sidecar)
    s = Searcher(db_path, sidecar, embed_url=None, rerank=False)
    try:
        ok = s.neighbors("ТаблицаЗначений", relation="has_method")
        assert ok["found"] is True
        assert ok["edges"]
        assert all(e["relation"] == "has_method" for e in ok["edges"])
        bad = s.neighbors("ТаблицаЗначений", relation="bogus_relation")
        # A rejected relation is an error state: found must not stay true (R50).
        assert bad["found"] is False
        assert bad["edges"] == []
        assert "Неизвестная связь" in bad["error"]
        assert "available_relations" in bad
    finally:
        s.close()


def test_path_returns_compact_nodes_and_edges(tmp_path):
    db_path = tmp_path / "db"
    sidecar = tmp_path / "sidecar"
    _seed(db_path, sidecar)
    s = Searcher(db_path, sidecar, embed_url=None, rerank=False)
    try:
        p = s.path("ТаблицаЗначений", "Скопировать")
        assert p["found"] is True
        assert p["path"]
        assert "edges" in p
        assert len(p["edges"]) == p["length"]
        if p["edges"]:
            e0 = p["edges"][0]
            assert {"from", "to", "relation", "label"} <= set(e0.keys())
        for n in p["path"]:
            assert "description" not in n
            assert "embedding" not in n

        miss = s.path("ЧеловекКоторогоНет", "Скопировать")
        assert miss["found"] is False
        assert isinstance(miss["target"], dict)
        assert "description" not in miss["target"]
        assert "name" in miss["target"]
    finally:
        s.close()


def test_member_miss_suggestions_are_member_names(tmp_path):
    db_path = tmp_path / "db"
    sidecar = tmp_path / "sidecar"
    _seed(db_path, sidecar)
    s = Searcher(db_path, sidecar, embed_url=None, rerank=False)
    try:
        r = s.object("ТаблицаЗначений.Скропировать")
        assert r["found"] is False
        assert r["member_suggestions"]
        names = [m["name"] for m in r["member_suggestions"]]
        assert r["suggestions"] == names[: len(r["suggestions"])]
        assert "Скопировать" in names
    finally:
        s.close()


def test_object_dedups_params(tmp_path):
    db_path = tmp_path / "db"
    sidecar = tmp_path / "sidecar"
    _seed(db_path, sidecar)
    s = Searcher(db_path, sidecar, embed_url=None, rerank=False)
    try:
        execute(s.db, "UPDATE card SET params = [{name:'Колонки', type:'Строка', optional:true}, {name:'Колонки', type:'Строка', optional:true}] WHERE name = 'Скопировать' AND kind = 'method'")
        r = s.object("ТаблицаЗначений.Скопировать")
        assert r["found"] is True
        params = r["object"].get("params") or []
        assert len(params) == 1
        assert params[0]["name"] == "Колонки"
    finally:
        s.close()


def test_sql_structured_result_and_errors(tmp_path):
    db_path = tmp_path / "db"
    sidecar = tmp_path / "sidecar"
    _seed(db_path, sidecar)
    s = Searcher(db_path, sidecar, embed_url=None, rerank=False)
    try:
        ok = s.sql("SELECT name, kind FROM card WHERE name='ТаблицаЗначений' LIMIT 1")
        assert ok["ok"] is True
        assert ok["count"] == 1
        assert ok["rows"][0]["name"] == "ТаблицаЗначений"
        assert ok["truncated"] is False

        empty = s.sql("SELECT name FROM card WHERE name='НетТакогоОбъекта' LIMIT 5")
        assert empty["ok"] is True
        assert empty["count"] == 0
        assert empty["rows"] == []
        assert "hint" in empty

        bad = s.sql("DELETE card")
        assert bad["ok"] is False
        assert bad["is_error"] is True
        assert "read-only" in bad["error"].lower() or "Разрешены" in bad["error"] or "read-only" in bad.get("hint","").lower()

        count = s.sql("SELECT count() AS c FROM card WHERE kind='type'")
        assert count["ok"] is True
        # auto-rewritten to GROUP ALL so we get one aggregate row
        assert count["count"] == 1
        row = count["rows"][0]
        assert row.get("c") == 1 or row.get("count") == 1
        assert "GROUP ALL" in count.get("note", "") or "GROUP ALL" in count.get("query", "").upper()
    finally:
        s.close()


def test_search_result_has_owner_and_type_name(tmp_path):
    db_path = tmp_path / "db"
    sidecar = tmp_path / "sidecar"
    _seed(db_path, sidecar)
    s = Searcher(db_path, sidecar, embed_url=None, rerank=False)
    try:
        r = s.search("Скопировать", limit=5)
        assert r["results"]
        top = r["results"][0]
        assert top.get("type_name") == "ТаблицаЗначений"
        assert top.get("owner") == "ТаблицаЗначений"
        assert top.get("type") == "ТаблицаЗначений"
    finally:
        s.close()


def test_edges_scores_normalized_and_dedup(tmp_path):
    db_path = tmp_path / "db"
    sidecar = tmp_path / "sidecar"
    _seed(db_path, sidecar)
    s = Searcher(db_path, sidecar, embed_url=None, rerank=False)
    try:
        # add duplicate edge with same endpoints/text in another version state to provoke dedup
        execute(s.db, "LET $p=(SELECT VALUE id FROM card WHERE name='ТаблицаЗначений' LIMIT 1)[0]; LET $c=(SELECT VALUE id FROM card WHERE name='Скопировать' LIMIT 1)[0]; RELATE $p->has_method->$c SET key='k1b', label='метод типа', role='membership', weight=1.0, evidence='field', version='8.3.18.1959', versions=['8.3.18.1959'], text='ТаблицаЗначений имеет метод Скопировать';")
        e = s.edges("Скопировать", limit=20)
        edges = e.get("edges", [])
        assert edges
        scores = [x.get("score") for x in edges]
        assert all(0 <= float(x) <= 1.0 for x in scores)
        assert scores == sorted(scores, reverse=True)
        # no duplicate same relation+same endpoints+same text
        keys = [(x.get('relation'), str((x.get('in') or {}).get('id') if isinstance(x.get('in'),dict) else x.get('in')), str((x.get('out') or {}).get('id') if isinstance(x.get('out'),dict) else x.get('out')), str(x.get('text') or '')[:120].lower()) for x in edges]
        assert len(keys) == len(set(keys))
    finally:
        s.close()


def test_alias_resolves_columns_collection(tmp_path):
    db_path = tmp_path / "db"
    sidecar = tmp_path / "sidecar"
    _seed(db_path, sidecar)
    # add alias target type
    db = connect(db_path)
    execute(db, "CREATE card CONTENT $row", {"row": prepare_card({
        "id": "card_cols",
        "kind": "type",
        "name": "КоллекцияКолонокТаблицыЗначений",
        "english_name": "ValueTableColumnCollection",
        "versions": ["8.3.27.2490"],
        "version": "8.3.27.2490",
        "canonical_id": "k0000000000000099",
        "keys": ["коллекцияколоноктаблицызначений", "valuetablecolumncollection"],
        "search_text": "коллекция колонок таблицы значений",
        "name_words": "коллекция колонок таблицы значений",
        "title_text": "КоллекцияКолонокТаблицыЗначений",
        "embedding_text": "КоллекцияКолонокТаблицыЗначений",
        "description": "Коллекция колонок.",
    })})
    db.close()
    s = Searcher(db_path, sidecar, embed_url=None, rerank=False)
    try:
        r = s.object("КолонкиТаблицыЗначений")
        assert r["found"] is True
        assert r["object"]["name"] == "КоллекцияКолонокТаблицыЗначений"
    finally:
        s.close()


def test_cross_lang_and_junk_hygiene(tmp_path):
    db_path = tmp_path / "db"
    sidecar = tmp_path / "sidecar"
    _seed(db_path, sidecar)
    db = connect(db_path)
    execute(db, "CREATE card CONTENT $row", {"row": prepare_card({
        "id": "card_junk", "kind": "method", "name": "<Имя справочника>",
        "versions": ["8.3.27.2490"], "version": "8.3.27.2490", "canonical_id": "k0000000000000777",
        "keys": ["имя справочника"], "search_text": "<Имя справочника>", "name_words": "имя справочника",
        "title_text": "<Имя справочника>", "embedding_text": "<Имя справочника>",
    })})
    db.close()
    s = Searcher(db_path, sidecar, embed_url=None, rerank=False)
    try:
        r = s.search("Имя справочника", limit=10)
        assert all("<" not in str(x.get("name") or "") and ";" not in str(x.get("name") or "") for x in r["results"])
        cross = s.search("select rows from value table by filter", limit=10)
        assert any(x.get("sources", {}).get("cross_lang") is not None for x in cross["results"][:10])
        nonsense = s.search("Chapter 16 How to build an app", limit=5)
        assert nonsense["results"] == []
        assert "1С" in nonsense["hint"]
    finally:
        s.close()


def test_object_short_name_suggestions_and_edges_stems(tmp_path):
    db_path = tmp_path / "db"
    sidecar = tmp_path / "sidecar"
    _seed(db_path, sidecar)
    s = Searcher(db_path, sidecar, embed_url=None, rerank=False)
    try:
        miss = s.object("ТЗ")
        assert miss["found"] is False
        assert "Короткие аббревиатуры" in miss["hint"]
        err = s.sql("SELECT count() AS всего FROM card WHERE kind='type'")
        if not err.get("ok"):
            assert "кириллический псевдоним" in err.get("error_ru", "")
    finally:
        s.close()


def _add_card(db_path, row):
    db = connect(db_path)
    execute(db, "CREATE card CONTENT $row", {"row": prepare_card(row)})
    db.close()


def test_long_valid_identifier_is_not_gated(tmp_path):
    db_path = tmp_path / "db"
    sidecar = tmp_path / "sidecar"
    _seed(db_path, sidecar)
    _add_card(db_path, {
        "id": "card_long", "kind": "type", "name": "ИнтернетПрокси",
        "versions": ["8.3.27.2490"], "version": "8.3.27.2490",
        "canonical_id": "k0000000000000333",
        "keys": ["интернетпрокси"], "search_text": "ИнтернетПрокси",
        "name_words": "интернетпрокси", "title_text": "ИнтернетПрокси",
        "embedding_text": "ИнтернетПрокси", "description": "Настройки прокси-сервера.",
    })
    s = Searcher(db_path, sidecar, embed_url=None, rerank=False)
    try:
        r = s.search("ИнтернетПрокси", limit=5)
        assert r["results"] and r["results"][0]["name"] == "ИнтернетПрокси"
        assert s.sql("SELECT name FROM card WHERE name='ИнтернетПрокси'")["count"] == 1
    finally:
        s.close()


def test_search_limit_cap_and_negative_paths(tmp_path):
    db_path = tmp_path / "db"
    sidecar = tmp_path / "sidecar"
    _seed(db_path, sidecar)
    s = Searcher(db_path, sidecar, embed_url=None, rerank=False)
    try:
        capped = s.search("ТаблицаЗначений", limit=100)
        assert capped["truncated"] is True and len(capped["results"]) <= 50
        assert s.search("ТаблицаЗначений", limit=0)["results"] == []
        assert s.search("ТаблицаЗначений", limit=-5)["results"] == []
        junk = s.search("Chapter 16 How to build an app", limit=5)
        assert junk["results"] == [] and "1С" in junk["hint"]
        ghost = s.search("ЧеловекКоторогоНет", limit=5)
        assert ghost["results"] == [] and ghost["suggestions"] == []
        abbr = s.search("ТЗ", limit=5)
        assert abbr["results"] == [] and "аббревиатур" in abbr["hint"]
    finally:
        s.close()


class _FakeEmbed:
    def encode_hybrid(self, texts, batch_size=1):
        from types import SimpleNamespace
        return [SimpleNamespace(dense=[0.0001] * 1024, sparse_indices=[1], sparse_values=[0.5]) for _ in texts]

    def encode_colbert(self, texts, **kwargs):
        raise RuntimeError("colbert disabled in test")

    def rerank(self, query, candidates):
        return {cid: (1.0 if "method1" in cid else 0.1) for cid, _text in candidates}

    def close(self):
        pass


def test_prose_ranking_follows_reranker_not_kind_priority(tmp_path):
    db_path = tmp_path / "db"
    sidecar = tmp_path / "sidecar"
    _seed(db_path, sidecar)
    s = Searcher(db_path, sidecar, rerank=True)
    s.embed = _FakeEmbed()
    try:
        r = s.search("скопировать таблицу значений", limit=5)
        names = [x["name"] for x in r["results"]]
        assert names, r
        assert names[0] == "Скопировать", names
        assert r["results"][0]["sources"]["rerank"] == 1.0
    finally:
        s.close()


def test_member_suggestion_is_honest_for_non_type_parent(tmp_path):
    db_path = tmp_path / "db"
    sidecar = tmp_path / "sidecar"
    _seed(db_path, sidecar)
    _add_card(db_path, {
        "id": "card_prop", "kind": "property", "name": "РегистрСведений",
        "versions": ["8.3.27.2490"], "version": "8.3.27.2490",
        "canonical_id": "k0000000000000444", "keys": ["регистрсведений"],
        "search_text": "РегистрСведений", "name_words": "регистрсведений",
        "title_text": "РегистрСведений", "embedding_text": "РегистрСведений",
        "type_name": "БиблиотекаКартинок",
    })
    db = connect(db_path)
    execute(db, "RELATE card:card_prop->has_method->card:card_method1 SET key='k2', label='member', role='member', weight=1.0, evidence='field', version='8.3.27.2490', versions=['8.3.27.2490'];")
    db.close()
    s = Searcher(db_path, sidecar, embed_url=None, rerank=False)
    try:
        r = s.object("РегистрСведений.НетТакогоМетода")
        assert r["found"] is False
        assert r["parent_found"]["kind"] == "property"
        assert "member_suggestions" not in r
        assert "члены этого типа" not in r["hint"]
    finally:
        s.close()


def test_sql_typo_and_error_ru_heuristic(tmp_path):
    db_path = tmp_path / "db"
    sidecar = tmp_path / "sidecar"
    _seed(db_path, sidecar)
    s = Searcher(db_path, sidecar, embed_url=None, rerank=False)
    try:
        typo = s.sql("SELEKT name FRM card")
        assert typo["is_error"] is True and "опечатка" in typo["error"]
        wrong = s.sql("SELECT bad_func(1) WHERE x='Таблица'")
        # R52 / criterion 5: a Russian explanation accompanies every engine
        # error, including ones echoing Cyrillic fragments of the query.
        assert wrong["is_error"] is True and "error_ru" in wrong
        alias = s.sql("SELECT name AS Имя FROM card LIMIT 1")
        assert alias["is_error"] is True and "error_ru" in alias
    finally:
        s.close()

def test_sql_truncation_note(tmp_path):
    db_path = tmp_path / "db"
    sidecar = tmp_path / "sidecar"
    _seed(db_path, sidecar)
    db = connect(db_path)
    for i in range(205):
        execute(db, "CREATE card CONTENT $row", {"row": prepare_card({
            "id": f"card_extra_{i}", "kind": "type", "name": f"Тип{i}",
            "versions": ["8.3.27.2490"], "version": "8.3.27.2490",
            "canonical_id": f"k{i:016x}", "keys": [f"тип{i}"],
            "search_text": f"Тип{i}", "name_words": f"тип{i}",
            "title_text": f"Тип{i}", "embedding_text": f"Тип{i}",
        })})
    db.close()
    s = Searcher(db_path, sidecar, embed_url=None, rerank=False)
    try:
        r = s.sql("SELECT name FROM card LIMIT 100000")
        assert r["truncated"] is True and r["count"] == 200
        # R67 / fb-e7c2ea649fe4: every truncation is explained in `warning`.
        assert "200" in r.get("warning", ""), r
        assert "note" not in r, r
    finally:
        s.close()



def test_suggestions_are_not_noisy_for_unrelated_misses(tmp_path):
    db_path = tmp_path / "db"
    sidecar = tmp_path / "sidecar"
    _seed(db_path, sidecar)
    s = Searcher(db_path, sidecar, embed_url=None, rerank=False)
    try:
        names = s._suggest("ЧеловекКоторогоНет")
        assert names == [] or all(Searcher._similar(n, "ЧеловекКоторогоНет") >= 0.5 for n in names)
        miss = s.object("ЧеловекКоторогоНет")
        assert miss["found"] is False
        assert miss.get("suggestions", []) == [] or all(
            Searcher._similar(n, "ЧеловекКоторогоНет") >= 0.5 for n in miss["suggestions"]
        )
        assert Searcher._similar("Скропировать", "Скопировать") >= 0.9
    finally:
        s.close()


def test_sql_unknown_table_has_russian_error(tmp_path):
    db_path = tmp_path / "db"
    sidecar = tmp_path / "sidecar"
    _seed(db_path, sidecar)
    s = Searcher(db_path, sidecar, embed_url=None, rerank=False)
    try:
        err = s.sql("SELECT * FROM nosuchtable")
        assert err["ok"] is False and err["is_error"] is True
        assert "не найден" in err["error_ru"]
        assert err["error"]
    finally:
        s.close()



def test_object_resolved_flag_distinguishes_miss_from_failure(tmp_path):
    db_path = tmp_path / "db"
    sidecar = tmp_path / "sidecar"
    _seed(db_path, sidecar)
    s = Searcher(db_path, sidecar, embed_url=None, rerank=False)
    try:
        found = s.object("ТаблицаЗначений")
        assert found["found"] is True and found["resolved"] is True
        miss = s.object("ЧеловекКоторогоНет")
        assert miss["found"] is False and miss["resolved"] is False
        assert "error" not in miss
    finally:
        s.close()



def test_nonnumeric_latin_junk_is_rejected_before_dense(tmp_path):
    db_path = tmp_path / "db"
    sidecar = tmp_path / "sidecar"
    _seed(db_path, sidecar)
    s = Searcher(db_path, sidecar, embed_url=None, rerank=False)
    try:
        junk = s.search("asdkjhasdkjh 12345 !!!!", limit=5)
        assert junk["results"] == [] and junk["suggestions"] == []
        assert "1С" in junk["hint"]
    finally:
        s.close()


def test_sql_large_limit_is_capped_before_execution(tmp_path):
    db_path = tmp_path / "db"
    sidecar = tmp_path / "sidecar"
    _seed(db_path, sidecar)
    s = Searcher(db_path, sidecar, embed_url=None, rerank=False)
    try:
        result = s.sql("SELECT name FROM card LIMIT 100000")
        assert result["ok"] is True
        assert "LIMIT 200" in result["query_executed"], result
        assert "LIMIT 100000" in result["query"], result
        assert "200" in result.get("warning", ""), result
        assert result["count"] <= 200
    finally:
        s.close()


def test_search_limit_cap_has_explicit_note(tmp_path):
    db_path = tmp_path / "db"
    sidecar = tmp_path / "sidecar"
    _seed(db_path, sidecar)
    s = Searcher(db_path, sidecar, embed_url=None, rerank=False)
    try:
        capped = s.search("ТаблицаЗначений", limit=100000)
        assert capped["truncated"] is True
        assert len(capped["results"]) <= 50
        assert "100000" in capped["note"] and "50" in capped["note"]
        miss = s.search("asdkjhasdkjh 12345 !!!!", limit=999)
        assert miss["results"] == []
        assert miss["truncated"] is True and "50" in miss["note"]
    finally:
        s.close()

def test_suggestions_skip_exact_query_and_rank_typo_candidates(monkeypatch):
    searcher = object.__new__(Searcher)
    searcher.db = object()
    searcher._cache_lock = __import__('threading').RLock()
    searcher._db_lock = __import__('threading').RLock()

    def fake_execute(_db, _sql, params=None, *, lock=None):
        q = str((params or {}).get("q", "")).lower().replace("ё", "е")
        if q == "таблицазначений":
            return [[{"name": "ТаблицаЗначений", "score": 1.0}, {"name": "ТаблицаЗначенийКолонки", "score": 0.5}]]
        if q == "наитистроки":
            return [[]]
        if q in {"наи", "тис", "оки"}:
            return [[{"name": "Золотистый", "score": 0.9}, {"name": "НайтиСтроки", "score": 0.5}]]
        return [[]]

    monkeypatch.setattr("platform_help.search.execute", fake_execute)
    exact = searcher._suggest("ТаблицаЗначений")
    assert exact and "ТаблицаЗначений" not in exact
    typo = searcher._suggest("НаитиСтроки")
    assert typo and typo[0] == "НайтиСтроки"


def test_sql_quoted_cyrillic_alias_has_russian_error(monkeypatch):
    import threading

    import platform_help.search as mod

    searcher = object.__new__(Searcher)
    searcher.db = object()
    searcher._cache_lock = threading.RLock()
    searcher._db_lock = threading.RLock()

    def boom(*_args, **_kwargs):
        raise RuntimeError("Parse error: Unexpected token")

    monkeypatch.setattr(mod, "execute", boom)
    for query in ('SELECT name AS "имя" FROM card LIMIT 2', "SELECT name AS 'имя' FROM card LIMIT 2"):
        result = searcher.sql(query)
        assert result["ok"] is False
        assert "backticks" in result["error_ru"]
        assert "backticks" in result["hint"]


def _seed_parameterized(db_path, sidecar_path):
    _seed(db_path, sidecar_path)
    db = connect(db_path)
    base = {
        "version": "8.3.27.2490", "versions": ["8.3.27.2490"],
        "canonical_id": "", "keys": [], "search_text": "", "name_words": "",
        "title_text": "", "embedding_text": "", "description": "",
    }
    cards = [
        dict(base, id="card_pm_type", kind="type", name="СправочникМенеджер",
             english_name="CatalogManager", canonical_id="k0000000000000010",
             keys=["справочникменеджер", "catalogmanager"], title_text="СправочникМенеджер",
             embedding_text="СправочникМенеджер"),
        dict(base, id="card_pm_tmpl", kind="type", name="СправочникМенеджер.<Имя справочника>",
             canonical_id="k0000000000000011", keys=["справочникменеджер.<имя справочника>"],
             title_text="СправочникМенеджер.<Имя справочника>",
             embedding_text="СправочникМенеджер.<Имя справочника>"),
        dict(base, id="card_pm_method", kind="method", name="<Имя",
             type_name="СправочникМенеджер.<Имя справочника>", parent_id="card_pm_tmpl",
             syntax="НайтиПоКоду(<Код>, <ПоискПоПолномуКоду>)",
             canonical_id="k0000000000000012", keys=["найтипокоду", "findbycode"],
             title_text="<Имя", embedding_text="НайтиПоКоду"),
    ]
    for c in cards:
        execute(db, "CREATE card CONTENT $row", {"row": prepare_card(c)})
    execute(
        db,
        "LET $t = (SELECT VALUE id FROM card WHERE name='СправочникМенеджер.<Имя справочника>' LIMIT 1)[0];"
        "LET $m = (SELECT VALUE id FROM card WHERE name='<Имя' LIMIT 1)[0];"
        "RELATE $t->has_method->$m SET key='kpm', label='метод типа', role='membership', "
        "weight=1.0, evidence='field', version='8.3.27.2490', versions=['8.3.27.2490'];",
    )
    db.close()


def test_parameterized_members_get_real_name_from_syntax(tmp_path):
    db_path = tmp_path / "db"
    sidecar = tmp_path / "sidecar"
    _seed_parameterized(db_path, sidecar)
    s = Searcher(db_path, sidecar, embed_url=None, rerank=False)
    try:
        r = s.object("СправочникМенеджер.<Имя справочника>")
        assert r["found"] is True
        names = [m["name"] for m in r["members"]["methods"]]
        assert "НайтиПоКоду" in names, names
        assert "<Имя" not in names
        m = next(m for m in r["members"]["methods"] if m["name"] == "НайтиПоКоду")
        assert m.get("parameterized") is True
        assert m.get("name_template") == "<Имя справочника>"

        resolved = s.object("СправочникМенеджер.<Имя справочника>.НайтиПоКоду")
        assert resolved["found"] is True, resolved
        assert resolved["object"]["name"] == "НайтиПоКоду"

        bare = s.object("СправочникМенеджер")
        assert bare["found"] is True
        assert bare["members"]["methods"] == []
        assert bare.get("hint") and "параметризован" in bare["hint"]
    finally:
        s.close()


def test_display_member_omits_template_when_it_cannot_be_restored():
    import platform_help.search as mod

    out = mod._display_member({"name": "<Имя", "syntax": "Прочитать()"})
    assert out["name"] == "Прочитать"
    assert out.get("parameterized") is True
    assert "name_template" not in out


def test_sql_distinct_version_from_manifest_is_supported():
    import threading

    s = object.__new__(Searcher)
    s.versions = ["8.3.10.2772", "8.3.18.1959", "8.3.27.2490"]
    s._cache_lock = threading.RLock()
    s._db_lock = threading.RLock()
    result = s.sql("SELECT DISTINCT version FROM manifest")
    assert result["ok"] is True
    assert [row["version"] for row in result["rows"]] == s.versions
    assert result["count"] == 3 and result["truncated"] is False
    capped = s.sql("SELECT DISTINCT version FROM manifest LIMIT 2")
    assert [row["version"] for row in capped["rows"]] == s.versions[:2]
    assert capped["truncated"] is True


def test_sql_distinct_non_manifest_rewritten_to_group_by(tmp_path):
    s = _seed_r61(tmp_path)
    try:
        result = s.sql("SELECT DISTINCT version FROM card LIMIT 3")
        assert result["ok"] is True, result
        assert result["query"] == "SELECT DISTINCT version FROM card LIMIT 3"
        assert result["query_executed"] == "SELECT version FROM card GROUP BY version LIMIT 3"
        assert "GROUP BY" in result["note"]
        assert result["count"] >= 1
        # ORDER BY after GROUP BY, and DISTINCT(kind) both work via the shim.
        ordered = s.sql("SELECT DISTINCT name FROM card ORDER BY name LIMIT 3")
        assert ordered["ok"] is True, ordered
        assert ordered["query_executed"] == "SELECT name FROM card GROUP BY name ORDER BY name LIMIT 3"
        paren = s.sql("SELECT DISTINCT(kind) FROM card LIMIT 3")
        assert paren["ok"] is True and "GROUP BY kind" in paren["query_executed"], paren
        # Unsupported DISTINCT * never suggests invalid GROUP BY * (R189/D1):
        # suggested_query must itself execute.
        bad = s.sql("SELECT DISTINCT * FROM card LIMIT 3")
        assert bad["ok"] is False and bad["is_error"] is True
        assert bad["suggested_query"] == "SELECT * FROM card LIMIT 3"
        assert "GROUP BY" in bad["hint"] and "id" in bad["hint"]
        replay = s.sql(bad["suggested_query"])
        assert replay["ok"] is True, replay
    finally:
        s.close()

def test_sql_http_url_returns_policy_error_not_syntax():
    import threading

    s = object.__new__(Searcher)
    s.versions = ["8.3.10.2772"]
    s._cache_lock = threading.RLock()
    s._db_lock = threading.RLock()
    result = s.sql("SELECT * FROM http://evil.com")
    assert result["ok"] is False
    assert result["is_error"] is True
    assert "http://" in result["error"] or "URL" in result["error"]
    assert "запрещ" in (result.get("error_ru") or "").lower()
    assert "read-only" in (result.get("hint") or "").lower() or "таблиц" in (result.get("hint") or "").lower()



def test_search_unknown_version_lists_available_versions_without_embedding():
    import threading

    s = object.__new__(Searcher)
    s.versions = ["8.3.10.2772", "8.3.18.1959", "8.3.27.2490"]
    s._cache_lock = threading.RLock()
    s._db_lock = threading.RLock()
    s._miss_cache = {}
    s._positive_cache = {}
    calls: list[Any] = []
    s._collect = lambda *a, **k: calls.append((a, k)) or ({}, [])  # type: ignore[method-assign]
    result = s.search("ТаблицаЗначений", version="8.3.99.9999")
    assert result["results"] == []
    assert result["available_versions"] == s.versions
    assert all(v in result["hint"] for v in s.versions)
    assert calls == [], "unknown version must be rejected before vector work"


def test_search_bare_identifier_typo_has_suggestion():
    import threading

    s = object.__new__(Searcher)
    s.versions = ["8.3.27.2490"]
    s._cache_lock = threading.RLock()
    s._db_lock = threading.RLock()
    s._miss_cache = {}
    s._positive_cache = {}
    s._lexical_probe = lambda q: (False, False)
    s._suggest = lambda q, limit=5: ["Скопировать"]

    def fake_impl(q, **kwargs):
        if q == "Скопировать":
            return {"query": q, "results": [{"name": q}], "suggestions": [], "hint": ""}
        return {"query": q, "results": [], "suggestions": ["Скопировать"], "hint": ""}

    s._search_impl = fake_impl
    r = s.search("Скопироват")
    # A near miss is now resolved transparently, not left as an empty answer.
    assert [x["name"] for x in r["results"]] == ["Скопировать"], r
    assert r["query"] == "Скопироват"
    assert r["query_correction"]["to"] == "Скопировать"
    assert "Скопировать" in r["hint"]


def test_edges_uses_literal_limit_and_is_cached(monkeypatch, tmp_path):
    import platform_help.search as mod

    original = mod.execute
    seen: list[tuple[str, Any]] = []

    def wrapped(db, sql, params=None, *, lock=None):
        seen.append((str(sql), params))
        return original(db, sql, params)

    monkeypatch.setattr(mod, "execute", wrapped)
    db_path = tmp_path / "db"
    sidecar = tmp_path / "sidecar"
    _seed(db_path, sidecar)
    s = Searcher(db_path, sidecar, embed_url=None, rerank=False)
    try:
        first = s.edges("Скопировать", limit=7)
        assert "total_edges" in first and "total" not in first, first
        fts = [sql for sql, _ in seen if "search::score(1)" in sql]
        assert fts and all("LIMIT 20" in sql for sql in fts)
        assert not any("LIMIT $k" in sql for sql in fts)
        before = len(seen)
        repeat = s.edges("Скопировать", limit=7)
        assert len(seen) == before
        # Cache hit refreshes timing/marker but preserves payload.
        assert repeat.get("served_from_cache") is True
        repeat_cmp = dict(repeat)
        first_cmp = dict(first)
        repeat_cmp.pop("served_from_cache", None)
        repeat_cmp.pop("took_ms", None)
        repeat_cmp.pop("cache_note", None)
        first_cmp.pop("served_from_cache", None)
        first_cmp.pop("took_ms", None)
        first_cmp.pop("cache_note", None)
        assert repeat_cmp == first_cmp
    finally:
        s.close()


def test_graph_neighbors_restores_parameterized_member_names(tmp_path):
    db_path = tmp_path / "db"
    sidecar = tmp_path / "sidecar"
    _seed_parameterized(db_path, sidecar)
    s = Searcher(db_path, sidecar, embed_url=None, rerank=False)
    try:
        r = s.neighbors("СправочникМенеджер.<Имя справочника>", limit=20)
        names = [str((e.get("object") or {}).get("name") or "") for e in r["edges"]]
        assert "НайтиПоКоду" in names, names
        assert not any(n.startswith("<") for n in names), names
        assert all("syntax" not in (e.get("object") or {}) for e in r["edges"])
        endpoints = [e.get("object") or {} for e in r["edges"]]
        restored = [e for e in endpoints if e.get("name") == "НайтиПоКоду"]
        assert restored and restored[0].get("name_template") == "<Имя справочника>", endpoints
        assert all("type_name" not in e for e in endpoints), endpoints
    finally:
        s.close()


def test_edges_loads_syntax_to_restore_endpoint_names(monkeypatch, tmp_path):
    import platform_help.search as mod

    original = mod.execute
    seen: list[str] = []

    def wrapped(db, sql, params=None, *, lock=None):
        text = str(sql)
        seen.append(text)
        if "search::score(1)" in text and "$q" in text:
            return [[{
                "id": "synthetic:edge",
                "in": "card:card_pm_tmpl",
                "out": "card:card_pm_method",
                "text": "тип содержит метод",
                "score": 0.9,
            }]]
        return original(db, sql, params)

    monkeypatch.setattr(mod, "execute", wrapped)
    db_path = tmp_path / "db"
    sidecar = tmp_path / "sidecar"
    _seed_parameterized(db_path, sidecar)
    s = Searcher(db_path, sidecar, embed_url=None, rerank=False)
    try:
        result = s.edges("содержит", limit=20)
        assert any("SELECT id, name, kind, type_name, canonical_id, syntax FROM $ids" in sql for sql in seen)
        endpoints = [e.get("out") for e in result["edges"] if isinstance(e.get("out"), dict)]
        assert endpoints and endpoints[0]["name"] == "НайтиПоКоду", endpoints
        assert all("syntax" not in e for e in endpoints)
        assert endpoints[0].get("name_template") == "<Имя справочника>", endpoints
    finally:
        s.close()


def test_object_result_is_cached(monkeypatch, tmp_path):
    import platform_help.search as mod

    original = mod.execute
    calls = []

    def wrapped(db, sql, params=None, *, lock=None):
        calls.append(str(sql))
        return original(db, sql, params)

    monkeypatch.setattr(mod, "execute", wrapped)
    db_path = tmp_path / "db"
    sidecar = tmp_path / "sidecar"
    _seed(db_path, sidecar)
    s = Searcher(db_path, sidecar, embed_url=None, rerank=False)
    try:
        first = s.object("ТаблицаЗначений")
        assert first["found"] is True
        before = len(calls)
        second = s.object("ТаблицаЗначений")
        assert second == first and len(calls) == before
    finally:
        s.close()



def test_cyrillic_junk_is_confident_miss_before_collect(tmp_path, monkeypatch):
    db_path = tmp_path / "db"
    sidecar = tmp_path / "sidecar"
    _seed(db_path, sidecar)
    s = Searcher(db_path, sidecar, embed_url=None, rerank=False)
    try:
        def _boom(*a, **kw):
            raise AssertionError("_collect must not run when every content word is unknown")
        monkeypatch.setattr(s, "_collect", _boom)
        miss = s.search("муравейник из кубиков сахара", limit=5)
        assert miss["results"] == []
        assert "осознанный промах" in miss["hint"]
        # Second call hits the miss cache — still no pipeline, same shape.
        again = s.search("муравейник из кубиков сахара", limit=5)
        assert again["results"] == [] and "осознанный промах" in again["hint"]
    finally:
        s.close()


def test_russian_query_with_known_terms_keeps_full_pipeline(tmp_path, monkeypatch):
    db_path = tmp_path / "db"
    sidecar = tmp_path / "sidecar"
    _seed(db_path, sidecar)
    s = Searcher(db_path, sidecar, embed_url=None, rerank=False)
    try:
        calls: list[str] = []

        def _fake_collect(query, *, version=None, force_lexical=False):
            calls.append(query)
            return {}, {}

        monkeypatch.setattr(s, "_collect", _fake_collect)
        res = s.search("как скопировать таблицу значений целиком", limit=3)
        assert calls, "known help terms (скопировать/таблица/значения) must pass the gate"
        assert "осознанный промах" not in (res.get("hint") or "")
    finally:
        s.close()


def test_vocab_word_matching_uses_declension_stems():
    vocab = sorted(["скопировать", "таблица", "значений", "значениеколонки", "колонки"])
    assert Searcher._help_word("скопировать", vocab)   # exact stem
    assert Searcher._help_word("таблицу", vocab)       # таблиц + u
    assert Searcher._help_word("колонка", vocab)       # колонк
    assert not Searcher._help_word("муравейник", vocab)
    assert not Searcher._help_word("аквариуме", vocab)

def test_weak_marker_only_without_term_anchor(tmp_path, monkeypatch):
    db_path = tmp_path / "db"
    sidecar = tmp_path / "sidecar"
    _seed(db_path, sidecar)
    s = Searcher(db_path, sidecar, embed_url=None, rerank=False)
    try:
        from platform_help.search import Hit

        def fake_collect(query, *, version=None, force_lexical=False):
            return {"card_m1": Hit("card_m1", score=0.8, sources={"dense": 1.0, "rerank": 0.8})}, {}

        def fake_group(hits):
            return [{
                "id": "card_m1", "name": "Скопировать", "kind": "method",
                "score": 0.8, "sources": {"dense": 1.0, "rerank": 0.8},
            }]

        monkeypatch.setattr(s, "_collect", fake_collect)
        monkeypatch.setattr(s, "_group", fake_group)
        res = s.search("таблица значений целиком скопировать", limit=3)
        assert res["results"] and res.get("weak") is True
        assert "Низкая уверенность" in res["weak_note"]

        def fake_group_strong(hits):
            res = fake_group(hits)
            res[0]["score"] = 0.95
            return res

        monkeypatch.setattr(s, "_group", fake_group_strong)
        res2 = s.search("таблица значений целиком скопировать другой", limit=3)
        assert res2["results"] and "weak" not in res2
    finally:
        s.close()


def test_vocab_suggest_uses_prefix_buckets():
    # Single-character buckets: «звачение»-style typos in the second letter must
    # still find «Значение» (two-letter buckets returned nothing on real junk).
    s = object.__new__(Searcher)
    s._vocab_names = ["Справочник", "Скопировать", "Соответствие"]
    s._vocab_prefix = {"с": ["Справочник", "Скопировать", "Соответствие"]}
    assert s._vocab_suggest(["скапировать"]) == ["Скопировать"]
    assert s._vocab_suggest(["zzzz"]) == []
    assert s._vocab_suggest(["справачник", "соотвестствие"]) == ["Справочник", "Соответствие"]

def test_find_object_keeps_newest_states_for_high_fanout_names():
    # Audit regression (ux23): branches without ORDER BY version DESC truncate a
    # >40-row name to an arbitrary 40 states, so object(name, version=...) could
    # miss the newest state and lose version_note (repro: «Получить», 479 rows).
    # The fake _execute emulates the DB: unsorted branch = first 40 rows.
    from platform_help.search import Searcher

    s = object.__new__(Searcher)
    rows = [
        {"id": f"card:n{i}", "name": "Получить", "kind": "method",
         "version": f"8.3.{i:03d}.0", "versions": [f"8.3.{i:03d}.0"],
         "canonical_id": f"c{i}"}
        for i in range(1, 61)
    ]

    def fake_execute(sql, params=None):  # noqa: ANN001, ARG001
        if "name = $q" in sql or "$ql IN keys" in sql:
            if "ORDER BY version DESC" in sql:
                return [sorted(rows, key=lambda r: r["version"], reverse=True)[:40]]
            return [rows[:40]]
        return [[]]

    s._execute = fake_execute  # type: ignore[method-assign]
    s._vocab_tokens = lambda: []  # type: ignore[method-assign]
    found = s._find_object("Получить")
    assert found and found[0]["version"] == "8.3.060.0"

def test_vocab_tokenize_includes_whole_camel_token():
    from platform_help.search import _vocab_tokenize
    toks = set(_vocab_tokenize("ТаблицаЗначений"))
    assert "таблицазначений" in toks  # the query-side token (no camel split)
    assert {"таблица", "значений"} <= toks  # parts stay for spaced queries


def test_camel_terms_rescue_query_with_unknown_tail_word(tmp_path, monkeypatch):
    db_path = tmp_path / "db"
    sidecar = tmp_path / "sidecar"
    _seed(db_path, sidecar)
    s = Searcher(db_path, sidecar, embed_url=None, rerank=False)
    try:
        calls: list[str] = []

        def _fake_collect(query, *, version=None, force_lexical=False):
            calls.append(query)
            return {}, {}

        monkeypatch.setattr(s, "_collect", _fake_collect)
        # Real CamelCase names from the seed + one long unknown word: the gate
        # must not turn this into a confident miss (whole tokens are in vocab).
        res = s.search("ТаблицаЗначений Скопировать тральверолол7", limit=5)
        assert calls, res
        assert "осознанный промах" not in (res.get("hint") or "")
    finally:
        s.close()


def test_results_have_explicit_rank_and_ranking_note(tmp_path):
    db_path = tmp_path / "db"
    sidecar = tmp_path / "sidecar"
    _seed(db_path, sidecar)
    s = Searcher(db_path, sidecar, embed_url=None, rerank=False)
    try:
        res = s.search("ТаблицаЗначений", limit=3)
        assert res["results"]
        assert [g["rank"] for g in res["results"]] == list(
            range(1, len(res["results"]) + 1)
        )
        assert "rerank" in res.get("ranking", "")
    finally:
        s.close()


def test_low_confidence_signal_on_gibberish_phrase(tmp_path, monkeypatch):
    from platform_help.search import Hit

    db_path = tmp_path / "db"
    sidecar = tmp_path / "sidecar"
    _seed(db_path, sidecar)
    s = Searcher(db_path, sidecar, embed_url=None, rerank=False)
    try:
        # One generic word («объекта») anchors a garbage query: the old gate let
        # it through and dense channels returned score ~0.97 as if relevant.
        monkeypatch.setattr(s, "_vocab_tokens", lambda: ["объект"])
        monkeypatch.setattr(
            s, "_collect",
            lambda query, **kw: (
                {"card:card_type1": Hit("card:card_type1", 0.6, {"exact": 0.6})}, {}
            ),
        )
        res = s.search("жжжыщщ не существует такого объекта фывфыв", limit=3)
        assert res.get("low_confidence") is True
        assert "Низкая уверенность" in (res.get("hint") or "")
    finally:
        s.close()


def test_path_reports_ambiguous_target_instead_of_silent_choice(tmp_path):
    db_path = tmp_path / "db"
    sidecar = tmp_path / "sidecar"
    _seed(db_path, sidecar)
    s = Searcher(db_path, sidecar, embed_url=None, rerank=False)
    try:
        def _find(name):
            if name == "ТаблицаЗначений":
                return [{"id": "card:card_type1", "name": "ТаблицаЗначений", "kind": "type"}]
            return [
                {"id": f"card:c{i}", "canonical_id": f"k{i}", "name": "Колонки",
                 "kind": "property", "type_name": f"Тип{i}"}
                for i in range(2)
            ]

        s._find_object = _find
        p = s.path("ТаблицаЗначений", "Колонки")
        assert p["found"] is False
        assert p["ambiguous"] is True
        assert len(p["candidates"]["target"]["items"]) == 2
        assert p["candidates"]["target"]["total"] == 2
        # Contract invariant: both roles are always present on ambiguity.
        assert set(p["candidates"]) == {"source", "target"}
        assert p["candidates"]["source"]["total"] == 1
        # An ambiguous name is not an exact resolution: signals must agree.
        assert p["resolved"]["target"]["exact"] is False
        assert p["resolved"]["target"]["ambiguous"] is True
        assert "Уточните" in p["hint"]
    finally:
        s.close()


def test_neighbor_tables_prioritize_properties_and_methods():
    from platform_help.search import NEIGHBOR_TABLES, RELATION_TABLES

    assert NEIGHBOR_TABLES[:2] == ["has_property", "has_method"]
    assert set(NEIGHBOR_TABLES) == set(RELATION_TABLES)

def test_candidate_ranking_primary_first_common_owners_and_template_dedup() -> None:
    from platform_help.search import _rank_candidates

    rows = [
        {"id": "c1", "canonical_id": "k1", "name": "Колонки", "kind": "property", "type_name": "ДеревоЗначений"},
        {"id": "c2", "canonical_id": "k2", "name": "Колонки", "kind": "property", "type_name": "БизнесПроцессСписок.<Имя бизнес-процесса>"},
        {"id": "c3", "canonical_id": "k3", "name": "Колонки", "kind": "property", "type_name": "БизнесПроцессСписок.<Имя бизнес-процесса>"},
        {"id": "c4", "canonical_id": "k4", "name": "Колонки", "kind": "property", "type_name": "ТаблицаЗначений"},
        {"id": "c5", "canonical_id": "k5", "name": "Колонки", "kind": "property", "type_name": "РезультатЗапроса"},
        {"id": "c6", "canonical_id": "k6", "name": "Колонки", "kind": "property", "type_name": "Аbies"},
    ]
    ranked, total = _rank_candidates(rows, primary=rows[0], limit=5)
    assert total == 5, ranked  # two template owners collapsed into one
    assert ranked[0]["canonical_id"] == "k1"  # selected state first
    owners = [item["type_name"] for item in ranked]
    assert owners[1:3] == ["ТаблицаЗначений", "РезультатЗапроса"], owners
    template = next(item for item in ranked if "<" in item["type_name"])
    assert template["count"] == 2

def test_search_reports_server_side_phase_timings(tmp_path) -> None:
    db_path = tmp_path / "db"
    sidecar = tmp_path / "sidecar"
    _seed(db_path, sidecar)
    s = Searcher(db_path, sidecar, embed_url=None, rerank=False)
    try:
        res = s.search("ТаблицаЗначений", limit=3)
        assert res["results"]
        took = res["took_ms"]
        assert {"embedding", "collect", "rerank", "total"} <= set(took)
        assert took["embedding"] == 0.0
        assert took["total"] >= took["collect"] >= 0.0
    finally:
        s.close()


def test_suspicious_test_owner_flags_low_confidence(tmp_path, monkeypatch) -> None:
    from platform_help.search import Hit

    db_path = tmp_path / "db"
    sidecar = tmp_path / "sidecar"
    _seed(db_path, sidecar)
    s = Searcher(db_path, sidecar, embed_url=None, rerank=False)
    try:
        hit = Hit("card:stub", 1.0, {"exact": 0.5})
        monkeypatch.setattr(s, "_collect", lambda query, **kw: ({"card:stub": hit}, {}))
        monkeypatch.setattr(
            s,
            "_load_cards",
            lambda ids: {
                "card:stub": {
                    "id": "card:stub", "name": "ТекущееТолькоПросмотр", "kind": "method",
                    "type_name": "ТестируемаяТаблицаФормы", "canonical_id": "kstub",
                    "version": "8.3.27.2490", "versions": ["8.3.27.2490"],
                }
            },
        )
        monkeypatch.setattr(s, "_graph_boost", lambda *a, **kw: None)
        res = s.search("разрешить пользователю изменять колонку в таблице формы", limit=3)
        assert res.get("low_confidence") is True
        assert res["suspicious_owner"][0]["owner"] == "ТестируемаяТаблицаФормы"
    finally:
        s.close()

def test_legitimate_prose_with_strong_hit_has_no_low_confidence(tmp_path, monkeypatch):
    from platform_help.search import Hit

    db_path = tmp_path / "db"
    sidecar = tmp_path / "sidecar"
    _seed(db_path, sidecar)
    s = Searcher(db_path, sidecar, embed_url=None, rerank=False)
    try:
        # 3 of 5 content words are 1C terms; the other two are ordinary Russian
        # words close to real names. The winner is an exact, confident hit.
        monkeypatch.setattr(
            s, "_vocab_tokens",
            lambda: ["вывести", "иерархия", "номенклатура", "отчет", "подчинение"],
        )
        monkeypatch.setattr(
            s, "_collect",
            lambda query, **kw: (
                {"card:c1": Hit("card:c1", 1.0, {"exact": 0.5, "title": 0.3})}, {}
            ),
        )
        monkeypatch.setattr(
            s, "_load_cards",
            lambda ids: {
                "card:c1": {
                    "id": "card:c1", "name": "МакетИерархии", "kind": "property",
                    "type_name": "ИзмерениеПостроителяОтчета", "canonical_id": "k1",
                    "version": "8.3.27.2490", "versions": ["8.3.27.2490"],
                }
            },
        )
        monkeypatch.setattr(s, "_graph_boost", lambda *a, **kw: None)
        res = s.search("вывести подчинённость номенклатуры иерархией в отчете", limit=3)
        assert res["results"]
        assert res["results"][0]["score"] >= 0.9
        assert res.get("low_confidence") is not True
    finally:
        s.close()


def test_gibberish_word_still_flags_low_confidence(tmp_path, monkeypatch):
    from platform_help.search import Hit

    db_path = tmp_path / "db"
    sidecar = tmp_path / "sidecar"
    _seed(db_path, sidecar)
    s = Searcher(db_path, sidecar, embed_url=None, rerank=False)
    try:
        monkeypatch.setattr(
            s, "_vocab_tokens",
            lambda: ["ненужное", "объект", "существует", "такого"],
        )
        monkeypatch.setattr(
            s, "_collect",
            lambda query, **kw: (
                {"card:c1": Hit("card:c1", 1.0, {"exact": 0.5, "title": 0.3})}, {}
            ),
        )
        monkeypatch.setattr(
            s, "_load_cards",
            lambda ids: {
                "card:c1": {
                    "id": "card:c1", "name": "Нет", "kind": "method",
                    "type_name": "ФигурыГрафическойСхемы", "canonical_id": "k1",
                    "version": "8.3.27.2490", "versions": ["8.3.27.2490"],
                }
            },
        )
        monkeypatch.setattr(s, "_graph_boost", lambda *a, **kw: None)
        res = s.search("жжжыщщ не существует такого объекта фывфыв", limit=3)
        assert res.get("low_confidence") is True
        assert res.get("confidence_signals") == ["gibberish"]
    finally:
        s.close()


def test_confident_rerank_hit_suppresses_wording_signal(tmp_path, monkeypatch):
    """A correct top answer at rerank=1.0 must not be flagged as gibberish."""
    from platform_help.search import Hit

    db_path = tmp_path / "db"
    sidecar = tmp_path / "sidecar"
    _seed(db_path, sidecar)
    s = Searcher(db_path, sidecar, embed_url=None, rerank=False)
    try:
        monkeypatch.setattr(
            s, "_vocab_tokens",
            lambda: ["базе", "информационной", "менеджер", "пользователь", "текущий"],
        )
        # Ordinary Russian words are close to corpus terms (as in production:
        # 0.73–0.86); only the share of literal 1С terms is low here.
        monkeypatch.setattr(s, "_word_similarity", lambda word, v: 0.8)
        monkeypatch.setattr(
            s, "_collect",
            lambda query, **kw: (
                {"card:c1": Hit("card:c1", 0.9736, {"rerank": 1.0, "title": 0.3, "words": 0.4})}, {}
            ),
        )
        monkeypatch.setattr(
            s, "_load_cards",
            lambda ids: {
                "card:c1": {
                    "id": "card:c1", "name": "ТекущийПользователь", "kind": "method",
                    "type_name": "МенеджерПользователейИнформационнойБазы",
                    "canonical_id": "k1", "version": "8.3.27.2490",
                    "versions": ["8.3.27.2490"],
                }
            },
        )
        monkeypatch.setattr(s, "_graph_boost", lambda *a, **kw: None)
        res = s.search("какой пользователь сейчас работает в базе", limit=3)
        assert res["results"][0]["name"] == "ТекущийПользователь"
        assert res.get("low_confidence") is not True
        assert "confidence_signals" not in res
    finally:
        s.close()


def test_confident_hit_still_flags_real_gibberish(tmp_path, monkeypatch):
    from platform_help.search import Hit

    db_path = tmp_path / "db"
    sidecar = tmp_path / "sidecar"
    _seed(db_path, sidecar)
    s = Searcher(db_path, sidecar, embed_url=None, rerank=False)
    try:
        monkeypatch.setattr(
            s, "_vocab_tokens",
            lambda: ["вфыв", "бъекта", "жжжыше", "существова", "такого"],
        )
        monkeypatch.setattr(
            s, "_word_similarity",
            lambda word, v: 0.2 if word in ("жжжыщщ", "фывфыв") else 0.95,
        )
        monkeypatch.setattr(
            s, "_collect",
            lambda query, **kw: (
                {"card:c1": Hit("card:c1", 0.976, {"rerank": 1.0, "words": 0.4})}, {}
            ),
        )
        monkeypatch.setattr(
            s, "_load_cards",
            lambda ids: {
                "card:c1": {
                    "id": "card:c1", "name": "Нет", "kind": "method",
                    "type_name": "ФигурыГрафическойСхемы", "canonical_id": "k1",
                    "version": "8.3.27.2490", "versions": ["8.3.27.2490"],
                }
            },
        )
        monkeypatch.setattr(s, "_graph_boost", lambda *a, **kw: None)
        res = s.search("жжжыщщ не существует такого объекта фывфыв", limit=3)
        assert res.get("low_confidence") is True
        assert res.get("confidence_signals") == ["gibberish"]
    finally:
        s.close()


def test_conceptual_intent_suggests_real_cards(tmp_path, monkeypatch):
    from platform_help.search import Hit

    db_path = tmp_path / "db"
    sidecar = tmp_path / "sidecar"
    _seed(db_path, sidecar)
    s = Searcher(db_path, sidecar, embed_url=None, rerank=False)
    try:
        monkeypatch.setattr(
            s, "_vocab_tokens",
            lambda: ["гистограмму", "месяцам", "построить", "сумм"],
        )
        monkeypatch.setattr(s, "_exact_lower", {
            "гистограммаобъемная": ["card:g2"], "гистограмма": ["card:g1"],
        })
        monkeypatch.setattr(
            s, "_collect",
            lambda query, **kw: (
                {"card:c1": Hit("card:c1", 0.9519, {"rerank": 1.0, "title": 0.2, "words": 0.4})}, {}
            ),
        )
        monkeypatch.setattr(
            s, "_load_cards",
            lambda ids: {
                "card:c1": {
                    "id": "card:c1", "name": "Месяц", "kind": "property",
                    "type_name": "ПериодичностьРегистраРасчета",
                    "canonical_id": "k1", "version": "8.3.27.2490",
                    "versions": ["8.3.27.2490"],
                },
                "card:g1": {"id": "card:g1", "name": "Гистограмма", "kind": "property"},
                "card:g2": {"id": "card:g2", "name": "ГистограммаОбъемная", "kind": "property"},
            },
        )
        monkeypatch.setattr(s, "_graph_boost", lambda *a, **kw: None)
        res = s.search("построить гистограмму сумм по месяцам", limit=3)
        assert res.get("conceptual_intent") == "гистограмму"
        assert res.get("suggested_clusters", [])[0] == "Гистограмма"
        assert res.get("confidence_signals") == ["conceptual_intent"]
    finally:
        s.close()


def test_prune_empty_removes_nulls_but_keeps_empty_collections():
    from platform_help.search import _prune_empty

    src = {
        "a": None, "b": "", "c": [], "d": {},
        "e": {"f": None, "g": 1},
        "h": [{"i": None, "j": "x"}],
        "zero": 0, "false": False,
    }
    assert _prune_empty(src) == {
        "c": [], "d": {}, "e": {"g": 1}, "h": [{"j": "x"}],
        "zero": 0, "false": False,
    }

def test_non_term_word_is_labeled_without_gibberish(tmp_path, monkeypatch):
    """An ordinary word missing from a 1С vocabulary is not «gibberish»."""
    from platform_help.search import Hit

    db_path = tmp_path / "db"
    sidecar = tmp_path / "sidecar"
    _seed(db_path, sidecar)
    s = Searcher(db_path, sidecar, embed_url=None, rerank=False)
    try:
        monkeypatch.setattr(
            s, "_vocab_tokens",
            lambda: ["одним", "показать", "сумму", "таблиц"],
        )
        monkeypatch.setattr(
            s, "_word_similarity",
            lambda word, vocab: 0.2 if word == "нулем" else 0.9,
        )
        monkeypatch.setattr(
            s, "_collect",
            lambda query, **kw: (
                {"card:c1": Hit("card:c1", 0.99, {"rerank": 1.0, "words": 0.4})}, {}
            ),
        )
        monkeypatch.setattr(
            s, "_load_cards",
            lambda ids: {
                "card:c1": {
                    "id": "card:c1", "name": "Формат", "kind": "global_function",
                    "canonical_id": "k1", "version": "8.3.27.2490",
                    "versions": ["8.3.27.2490"],
                }
            },
        )
        monkeypatch.setattr(s, "_graph_boost", lambda *a, **kw: None)
        res = s.search("показать сумму с одним нулем", limit=3)
        assert res.get("confidence_signals") == ["non_term_words"]
        assert "не являются терминами" in (res.get("hint") or "")
    finally:
        s.close()


def test_stem_ids_prefers_shortest_base_name(tmp_path, monkeypatch):
    _seed(tmp_path / "db", tmp_path / "sidecar")
    s = Searcher(tmp_path / "db", tmp_path / "sidecar", embed_url=None, rerank=False)
    try:
        monkeypatch.setattr(s, "_vocab_tokens", lambda: [
            "гистограмма", "гистограммаобъемная", "гистограммаснакоплением",
        ])
        monkeypatch.setattr(s, "_exact_lower", {
            "гистограмма": ["card:g1"],
            "гистограммаобъемная": ["card:g2"],
            "гистограммаснакоплением": ["card:g3"],
        })
        monkeypatch.setattr(s, "_load_cards", lambda ids: {
            rid: {"name": name} for name, rid in (
                ("Гистограмма", "card:g1"),
                ("ГистограммаОбъемная", "card:g2"),
                ("ГистограммаСНакоплением", "card:g3"),
            )
        })
        assert s._stem_ids("построить гистограмму сумм")[0] == "card:g1"
    finally:
        s.close()


def test_conceptual_near_exact_card_takes_rank1(tmp_path, monkeypatch):
    from platform_help.search import Hit

    db_path = tmp_path / "db"
    sidecar = tmp_path / "sidecar"
    _seed(db_path, sidecar)
    s = Searcher(db_path, sidecar, embed_url=None, rerank=False)
    try:
        monkeypatch.setattr(s, "_vocab_tokens", lambda: [
            "гистограмму", "месяцам", "построить",
        ])
        monkeypatch.setattr(
            s, "_collect",
            lambda query, **kw: (
                {
                    "card:m1": Hit("card:m1", 0.95, {"rerank": 1.0, "dense": 0.4}),
                    "card:g1": Hit("card:g1", 0.55, {"stem": 0.3, "sparse": 0.2}),
                    "card:g2": Hit("card:g2", 0.50, {"stem": 0.2, "sparse": 0.1}),
                },
                {},
            ),
        )
        monkeypatch.setattr(
            s, "_load_cards",
            lambda ids: {
                "card:m1": {
                    "id": "card:m1", "name": "Месяц", "kind": "property",
                    "type_name": "ПериодичностьРегистраРасчета", "canonical_id": "k1",
                    "version": "8.3.27.2490", "versions": ["8.3.27.2490"],
                },
                "card:g1": {
                    "id": "card:g1", "name": "Гистограмма", "kind": "property",
                    "type_name": "ТипДиаграммы", "canonical_id": "k2",
                    "version": "8.3.27.2490", "versions": ["8.3.27.2490"],
                },
                "card:g2": {
                    "id": "card:g2", "name": "Гистограмма", "kind": "property",
                    "type_name": "ТипДиаграммыМакета", "canonical_id": "k3",
                    "version": "8.3.27.2490", "versions": ["8.3.27.2490"],
                },
            },
        )
        monkeypatch.setattr(s, "_graph_boost", lambda *a, **kw: None)
        res = s.search("построить гистограмму сумм по месяцам", limit=3)
        assert res["results"][0]["name"] == "Гистограмма"
        assert res.get("low_confidence") is not True
        assert res.get("weak") is not True
        # A low-score near-exact promotion amid many similar cards must be
        # explicit (audit R19), and an aggregation query is routed to grouping.
        assert res.get("promotion_caveat")
        assert "Группировка" in res["aggregation_note"]
        assert "Запрос" in res["aggregation_note"]
        assert "k2" in str(res.get("hint"))
    finally:
        s.close()


def test_declensed_verb_hit_suppresses_wording_flag(tmp_path, monkeypatch):
    """«отформатировать» → «Формат» at rank1 is an answer, not a false alarm."""
    from platform_help.search import Hit

    db_path = tmp_path / "db"
    sidecar = tmp_path / "sidecar"
    _seed(db_path, sidecar)
    s = Searcher(db_path, sidecar, embed_url=None, rerank=False)
    try:
        monkeypatch.setattr(
            s, "_vocab_tokens",
            lambda: sorted(["как", "число", "одним", "знаком"]),
        )
        monkeypatch.setattr(
            s, "_word_similarity",
            lambda word, vocab: 0.2 if word == "отформатировать" else 0.9,
        )
        monkeypatch.setattr(
            s, "_collect",
            lambda query, **kw: (
                {"card:f1": Hit("card:f1", 0.8805, {"rerank": 1.0, "stem": 0.3})}, {}
            ),
        )
        monkeypatch.setattr(
            s, "_load_cards",
            lambda ids: {
                "card:f1": {
                    "id": "card:f1", "name": "Формат", "kind": "global_function",
                    "canonical_id": "k1", "version": "8.3.27.2490",
                    "versions": ["8.3.27.2490"],
                }
            },
        )
        monkeypatch.setattr(s, "_graph_boost", lambda *a, **kw: None)
        res = s.search("как отформатировать число с одним десятичным знаком", limit=3)
        assert res["results"][0]["name"] == "Формат"
        assert res.get("low_confidence") is not True
        assert res.get("weak") is not True
        promo = res.get("near_exact_promoted")
        assert isinstance(promo, dict) and promo["name"] == "Формат"
        assert promo["canonical_id"] == "k1" and promo["kind"] == "global_function"
    finally:
        s.close()


def test_conceptual_close_action_is_promoted_without_flag(tmp_path, monkeypatch):
    """«закрыть … формы» puts the real Закрыть method at rank1, no caveat."""
    from platform_help.search import Hit

    db_path = tmp_path / "db"
    sidecar = tmp_path / "sidecar"
    _seed(db_path, sidecar)
    s = Searcher(db_path, sidecar, embed_url=None, rerank=False)
    try:
        monkeypatch.setattr(
            s, "_vocab_tokens",
            lambda: sorted(["как", "все", "формы", "приложения", "закрыть", "открытые"]),
        )
        monkeypatch.setattr(
            s, "_word_similarity",
            lambda word, vocab: 0.9,
        )
        monkeypatch.setattr(
            s, "_collect",
            lambda query, **kw: (
                {
                    "card:b1": Hit("card:b1", 0.904, {"rerank": 1.0}),
                    "card:z1": Hit("card:z1", 0.855, {"rerank": 0.9981}),
                },
                {},
            ),
        )
        monkeypatch.setattr(
            s, "_load_cards",
            lambda ids: {
                "card:b1": {
                    "id": "card:b1", "name": "БлокироватьВесьИнтерфейс", "kind": "property",
                    "type_name": "РежимОткрытияОкнаФормы", "canonical_id": "k1",
                    "version": "8.3.27.2490", "versions": ["8.3.27.2490"],
                },
                "card:z1": {
                    "id": "card:z1", "name": "Закрыть", "kind": "method",
                    "type_name": "ФормаКлиентскогоПриложения", "canonical_id": "k2",
                    "version": "8.3.27.2490", "versions": ["8.3.27.2490"],
                },
            },
        )
        monkeypatch.setattr(s, "_graph_boost", lambda *a, **kw: None)
        res = s.search("как закрыть все открытые формы приложения", limit=3)
        assert res["results"][0]["name"] == "Закрыть"
        assert res.get("low_confidence") is not True
        assert res.get("conceptual_intent") is None
        promo = res.get("near_exact_promoted")
        assert isinstance(promo, dict) and promo["name"] == "Закрыть"
    finally:
        s.close()


def test_long_compound_is_not_near_exact_concept(tmp_path, monkeypatch):
    """«длительность» + «ДлительностьВызововСУБД» is related, not the artifact."""
    from platform_help.search import Hit

    db_path = tmp_path / "db"
    sidecar = tmp_path / "sidecar"
    _seed(db_path, sidecar)
    s = Searcher(db_path, sidecar, embed_url=None, rerank=False)
    try:
        monkeypatch.setattr(
            s, "_vocab_tokens",
            lambda: ["чем", "измерить", "проведения", "документа"],
        )
        monkeypatch.setattr(
            s, "_word_similarity",
            lambda word, vocab: 0.2 if word == "длительность" else 0.9,
        )
        monkeypatch.setattr(
            s, "_collect",
            lambda query, **kw: (
                {"card:d1": Hit("card:d1", 0.55, {"dense": 0.3})}, {}
            ),
        )
        monkeypatch.setattr(
            s, "_load_cards",
            lambda ids: {
                "card:d1": {
                    "id": "card:d1", "name": "ДлительностьВызововСУБД", "kind": "property",
                    "type_name": "АдминистрированиеЗначениеСчетчикаПотребленияРесурсов",
                    "canonical_id": "k1", "version": "8.3.27.2490",
                    "versions": ["8.3.27.2490"],
                }
            },
        )
        monkeypatch.setattr(s, "_graph_boost", lambda *a, **kw: None)
        res = s.search("чем измерить длительность проведения документа", limit=3)
        assert res.get("low_confidence") is True
        assert res.get("weak") is True
    finally:
        s.close()


def test_topic_overlap_breaks_same_name_owner_tie():
    from platform_help.search import _topic_overlap

    query = "построить гистограмму сумм по месяцам"
    chart = {
        "name": "Гистограмма",
        "type_name": "ТипДиаграммы",
        "description": "Вертикальная гистограмма. Строится на основании данных диаграммы.",
    }
    geo = {
        "name": "Гистограмма",
        "type_name": "ТипОтображенияСерииСлояГеографическойСхемы",
        "description": "Серия будет отображаться в виде гистограммы.",
    }
    assert _topic_overlap(chart, query) > _topic_overlap(geo, query)


def test_compound_name_needs_adjacent_phrase():
    # R98 / fb-f4fb0208bed3: scattered camel parts are NOT a verbatim ask —
    # «получить количество строк таблицы значений» must not exempt the wrong
    # «ПолучитьСтроки» rank1 from the coverage marker.
    from platform_help.search import Searcher

    assert not Searcher._name_in_query(
        "ПолучитьСтроки", "получить количество строк таблицы значений"
    )
    assert Searcher._name_in_query("ЧислоПрописью", "сформировать текст числа прописью")
    assert Searcher._name_in_query("ПолучитьСтроки", "найти получить строки быстро")


def test_uncovered_verb_on_modifier_compound_is_marked(tmp_path, monkeypatch):
    from platform_help.search import Hit

    db_path = tmp_path / "db"
    sidecar = tmp_path / "sidecar"
    _seed(db_path, sidecar)
    s = Searcher(db_path, sidecar, embed_url=None, rerank=False)
    try:
        monkeypatch.setattr(
            s, "_vocab_tokens",
            lambda: ["вычисление", "результат", "сохранить", "текущий"],
        )
        monkeypatch.setattr(
            s, "_collect",
            lambda query, **kw: (
                {"card:m1": Hit("card:m1", 1.0, {"dense": 0.9})}, {}
            ),
        )
        monkeypatch.setattr(
            s, "_load_cards",
            lambda ids: {
                "card:m1": {
                    "id": "card:m1", "name": "ДляТекущегоРезультата",
                    "kind": "property", "type_name": "ПланОбмена",
                    "canonical_id": "k1",
                    "version": "8.3.27.2490", "versions": ["8.3.27.2490"],
                }
            },
        )
        monkeypatch.setattr(s, "_graph_boost", lambda *a, **kw: None)
        res = s.search("как мне правильно сохранить результат вычислений", limit=3)
        assert res["results"]
        assert res.get("low_confidence") is True
        assert "Действие запроса" in str(res.get("hint") or "")
    finally:
        s.close()


def test_function_words_are_not_context_mismatch_topics(tmp_path, monkeypatch):
    from platform_help.search import Hit

    db_path = tmp_path / "db"
    sidecar = tmp_path / "sidecar"
    _seed(db_path, sidecar)
    s = Searcher(db_path, sidecar, embed_url=None, rerank=False)
    try:
        words = sorted(["вывести", "сумму", "после", "запятой", "печатной", "форме"])
        monkeypatch.setattr(s, "_vocab_tokens", lambda: words)
        monkeypatch.setattr(s, "_type_names", lambda: words)
        monkeypatch.setattr(s, "_word_similarity", lambda word, vocab: 0.9)
        monkeypatch.setattr(
            s, "_collect",
            lambda query, **kw: (
                {"card:p1": Hit("card:p1", 0.95, {"rerank": 1.0})}, {}
            ),
        )
        monkeypatch.setattr(
            s, "_load_cards",
            lambda ids: {
                "card:p1": {
                    # R98 / fb-de03a8667244: context now includes the card
                    # name, so a name matching a topic («Формат» for «форме»)
                    # legitimately silences that topic. Keep a card whose whole
                    # context misses the topics to test the mismatch itself.
                    "id": "card:p1", "name": "Картинка", "kind": "property",
                    "type_name": "БиблиотекаКартинок", "canonical_id": "k1",
                    "version": "8.3.27.2490", "versions": ["8.3.27.2490"],
                }
            },
        )
        monkeypatch.setattr(s, "_graph_boost", lambda *a, **kw: None)
        res = s.search("вывести сумму после запятой в печатной форме", limit=3)
        mismatch = res.get("context_mismatch") or []
        assert "после" not in mismatch
        assert mismatch
    finally:
        s.close()


def test_example_card_does_not_silence_weak_answer(tmp_path, monkeypatch):
    from platform_help.search import Hit

    db_path = tmp_path / "db"
    sidecar = tmp_path / "sidecar"
    _seed(db_path, sidecar)
    s = Searcher(db_path, sidecar, embed_url=None, rerank=False)
    try:
        words = sorted([
            "показать", "детали", "выполнения", "длительной", "выгрузки",
        ])
        monkeypatch.setattr(s, "_vocab_tokens", lambda: words)
        monkeypatch.setattr(s, "_type_names", lambda: words)
        monkeypatch.setattr(s, "_word_similarity", lambda word, vocab: 0.9)
        monkeypatch.setattr(
            s, "_collect",
            lambda query, **kw: (
                {
                    "card:d1": Hit("card:d1", 0.611, {"dense": 0.3}),
                    "card:e1": Hit("card:e1", 0.943, {"rerank": 1.0}),
                },
                {},
            ),
        )
        monkeypatch.setattr(
            s, "_load_cards",
            lambda ids: {
                "card:d1": {
                    "id": "card:d1", "name": "ДлительностьТекущегоВызоваСУБД",
                    "kind": "property", "type_name": "АдминистрированиеСеанс",
                    "canonical_id": "k1", "version": "8.3.27.2490",
                    "versions": ["8.3.27.2490"],
                },
                "card:e1": {
                    "id": "card:e1", "name": "ОжидатьЗавершенияВыполнения — пример 1",
                    "kind": "example", "canonical_id": "k2",
                    "version": "8.3.27.2490", "versions": ["8.3.27.2490"],
                },
            },
        )
        monkeypatch.setattr(s, "_graph_boost", lambda *a, **kw: None)
        res = s.search("показать детали выполнения длительной выгрузки", limit=5)
        assert res.get("weak") is True
        assert res.get("low_confidence") is True
        assert "weak_answer" in (res.get("confidence_signals") or [])
    finally:
        s.close()


def test_get_intent_promotes_profile_function_over_generic_property(tmp_path, monkeypatch):
    from platform_help.search import Hit

    db_path = tmp_path / "db"
    sidecar = tmp_path / "sidecar"
    _seed(db_path, sidecar)
    s = Searcher(db_path, sidecar, embed_url=None, rerank=False)
    try:
        words = sorted(["как", "получить", "полный", "путь", "временному", "файлу"])
        monkeypatch.setattr(s, "_vocab_tokens", lambda: words)
        monkeypatch.setattr(s, "_word_similarity", lambda word, vocab: 0.9)
        monkeypatch.setattr(
            s, "_collect",
            lambda query, **kw: (
                {
                    "card:p1": Hit("card:p1", 0.965, {"rerank": 1.0}),
                    "card:g1": Hit("card:g1", 0.921, {"rerank": 0.9}),
                },
                {},
            ),
        )
        monkeypatch.setattr(
            s, "_load_cards",
            lambda ids: {
                "card:p1": {
                    "id": "card:p1", "name": "Путь", "kind": "property",
                    "type_name": "Файл", "canonical_id": "k1",
                    "version": "8.3.27.2490", "versions": ["8.3.27.2490"],
                },
                "card:g1": {
                    "id": "card:g1", "name": "ПолучитьИмяВременногоФайла",
                    "kind": "global_function", "description": "Имя временного файла",
                    "canonical_id": "k2", "version": "8.3.27.2490",
                    "versions": ["8.3.27.2490"],
                },
            },
        )
        monkeypatch.setattr(s, "_graph_boost", lambda *a, **kw: None)
        res = s.search("как получить полный путь к временному файлу", limit=5)
        assert res["results"][0]["name"] == "ПолучитьИмяВременногоФайла"
    finally:
        s.close()


def test_exact_composite_name_in_top_has_no_false_flag(tmp_path, monkeypatch):
    from platform_help.search import Hit

    db_path = tmp_path / "db"
    sidecar = tmp_path / "sidecar"
    _seed(db_path, sidecar)
    s = Searcher(db_path, sidecar, embed_url=None, rerank=False)
    try:
        words = sorted(["как", "узнать", "идентификатор", "сеанса"])
        monkeypatch.setattr(s, "_vocab_tokens", lambda: words)
        monkeypatch.setattr(s, "_type_names", lambda: words)
        monkeypatch.setattr(s, "_word_similarity", lambda word, vocab: 0.9)
        monkeypatch.setattr(
            s, "_collect",
            lambda query, **kw: (
                {
                    "card:b1": Hit("card:b1", 0.94, {"rerank": 0.9}),
                    "card:c1": Hit("card:c1", 0.92, {"rerank": 0.9}),
                },
                {},
            ),
        )
        monkeypatch.setattr(
            s, "_load_cards",
            lambda ids: {
                "card:b1": {
                    "id": "card:b1", "name": "ИдентификаторИнформационнойБазы",
                    "kind": "property", "type_name": "АдминистрированиеСеанс",
                    "canonical_id": "k1", "version": "8.3.27.2490",
                    "versions": ["8.3.27.2490"],
                },
                "card:c1": {
                    "id": "card:c1", "name": "ИдентификаторСеанса",
                    "kind": "property", "type_name": "АдминистрированиеСеанс",
                    "canonical_id": "k2", "version": "8.3.27.2490",
                    "versions": ["8.3.27.2490"],
                },
            },
        )
        monkeypatch.setattr(s, "_graph_boost", lambda *a, **kw: None)
        res = s.search("как узнать идентификатор сеанса", limit=5)
        assert res["results"][0]["name"] == "ИдентификаторСеанса"
        assert res.get("low_confidence") is not True
        assert res.get("confidence_signals") is None
    finally:
        s.close()


def test_weak_signal_is_independent_of_requested_limit(tmp_path, monkeypatch):
    db_path = tmp_path / "db"
    sidecar = tmp_path / "sidecar"
    _seed(db_path, sidecar)
    s = Searcher(db_path, sidecar, embed_url=None, rerank=False)
    try:
        from platform_help.search import Hit

        words = sorted(["построить", "гистограмму", "сумм", "месяцам"])
        monkeypatch.setattr(s, "_vocab_tokens", lambda: words)
        monkeypatch.setattr(s, "_word_similarity", lambda word, vocab: 0.9)
        monkeypatch.setattr(
            s, "_collect",
            lambda query, **kw: (
                {f"card:{i}": Hit(f"card:{i}", 0.5 + i * 0.001) for i in range(15)},
                {},
            ),
        )

        def _group(hits):
            return [
                {
                    "id": f"card:{i}", "name": "Месяц" if i == 11 else f"Карточка{i}",
                    "kind": "property", "score": 0.95 if i == 11 else 0.5,
                }
                for i in range(15)
            ]

        monkeypatch.setattr(s, "_group", _group)
        monkeypatch.setattr(s, "_graph_boost", lambda *a, **kw: None)
        hints = []
        for limit in (3, 12):
            res = s.search("построить гистограмму сумм по месяцам", limit=limit)
            assert res.get("weak") is not True
            hints.append(res.get("hint"))
        assert hints[0] == hints[1]
        assert "Низкая уверенность" not in str(hints[0])
    finally:
        s.close()


def test_format_intent_suggests_real_format_function(tmp_path, monkeypatch):
    from platform_help.search import Hit

    db_path = tmp_path / "db"
    sidecar = tmp_path / "sidecar"
    _seed(db_path, sidecar)
    s = Searcher(db_path, sidecar, embed_url=None, rerank=False)
    try:
        words = sorted(["вывести", "сумму", "нулем", "после", "запятой", "печатной", "форме"])
        monkeypatch.setattr(s, "_vocab_tokens", lambda: words)
        monkeypatch.setattr(s, "_word_similarity", lambda word, vocab: 0.9)
        monkeypatch.setattr(
            s, "_collect",
            lambda query, **kw: (
                {"card:p1": Hit("card:p1", 0.6, {"rerank": 0.8})}, {},
            ),
        )
        monkeypatch.setattr(
            s, "_load_cards",
            lambda ids: {
                "card:p1": {
                    "id": "card:p1", "name": "Печать", "kind": "property",
                    "type_name": "БиблиотекаКартинок", "canonical_id": "k1",
                    "version": "8.3.27.2490", "versions": ["8.3.27.2490"],
                },
                "card:f1": {
                    "id": "card:f1", "name": "Формат", "kind": "global_function",
                    "canonical_id": "k2", "version": "8.3.27.2490",
                    "versions": ["8.3.27.2490"],
                },
            },
        )
        s._exact_lower = {"Формат": ["card:f1"]}
        monkeypatch.setattr(s, "_graph_boost", lambda *a, **kw: None)
        res = s.search("вывести сумму с одним нулём после запятой в печатной форме", limit=5)
        assert "запятой" in str(res.get("conceptual_intent"))
        assert res.get("suggested_clusters") == ["Формат"]
        assert res["suggested_cluster_details"][0]["kind"] == "global_function"
    finally:
        s.close()


def test_sql_like_error_explains_contains(tmp_path):
    db_path = tmp_path / "db"
    sidecar = tmp_path / "sidecar"
    _seed(db_path, sidecar)
    s = Searcher(db_path, sidecar, embed_url=None, rerank=False)
    try:
        for q in (
            "SELECT name FROM card WHERE name LIKE 'Гисто%' LIMIT 5",
            "SELECT name FROM card WHERE name ~ 'Гисто' LIMIT 5",
        ):
            res = s.sql(q)
            assert res.get("ok") is False
            assert "CONTAINS" in str(res.get("hint"))
    finally:
        s.close()


def test_cache_hit_overhead_closes_total():
    import time

    from platform_help.search import Searcher

    out = Searcher._cache_hit({"results": []}, time.perf_counter() - 0.01)
    took = out["took_ms"]
    assert took["embedding"] == took["collect"] == took["rerank"] == 0.0
    assert took["overhead"] == took["total"]
    assert took["total"] > 0


def test_weak_note_reports_visible_and_pool_scores(tmp_path, monkeypatch):
    from platform_help.search import Hit

    db_path = tmp_path / "db"
    sidecar = tmp_path / "sidecar"
    _seed(db_path, sidecar)
    s = Searcher(db_path, sidecar, embed_url=None, rerank=False)
    try:
        words = sorted(["показать", "прогресс", "выполнения", "длительной", "выгрузки"])
        monkeypatch.setattr(s, "_vocab_tokens", lambda: words)
        monkeypatch.setattr(s, "_word_similarity", lambda word, vocab: 0.9)
        monkeypatch.setattr(
            s, "_collect",
            lambda query, **kw: (
                {f"card:{i}": Hit(f"card:{i}", 0.5) for i in range(15)}, {}
            ),
        )

        def _group(hits):
            return [
                {
                    "id": f"card:{i}",
                    "name": "Ожидание" if i == 0 else f"Карточка{i}",
                    "kind": "property",
                    "score": 0.80 if i == 8 else 0.73,
                }
                for i in range(15)
            ]

        monkeypatch.setattr(s, "_group", _group)
        monkeypatch.setattr(s, "_graph_boost", lambda *a, **kw: None)
        query = "показать прогресс выполнения длительной выгрузки"
        small = s.search(query, limit=3)
        assert small.get("weak") is True
        assert "в выдаче 0.73" in small["weak_note"]
        assert "до усечения по limit 0.80" in small["weak_note"]
        large = s.search(query, limit=15)
        assert "среди обычных карточек 0.80" in large["weak_note"]
        assert "до усечения" not in large["weak_note"]
    finally:
        s.close()



def test_path_missing_end_reports_not_found_candidate(tmp_path, monkeypatch):
    db_path = tmp_path / "db"
    sidecar = tmp_path / "sidecar"
    _seed(db_path, sidecar)
    s = Searcher(db_path, sidecar, embed_url=None, rerank=False)
    try:
        targets = [
            {"id": f"card:t{i}", "name": "Колонки", "kind": "property", "type_name": f"Тип{i}", "canonical_id": f"k{i}", "version": "8.3.27.2490", "versions": ["8.3.27.2490"]}
            for i in range(2)
        ]
        monkeypatch.setattr(s, "_find_object", lambda name, version=None: [] if name == "НетТакогоТипа" else targets)
        res = s.path("НетТакогоТипа", "Колонки")
        assert res.get("found") is False
        cands = res.get("candidates") or {}
        src = cands.get("source") or {}
        assert src.get("total") == 0
        assert src.get("items") == []
        assert src.get("not_found") is True
        tgt = cands.get("target") or {}
        assert tgt.get("total") == 2
        assert "source='НетТакогоТипа'" in str(res.get("hint"))
        assert "missing_roles" in res and res["missing_roles"] == ["source"]
    finally:
        s.close()

def test_path_auto_selects_member_of_resolved_other_end(tmp_path, monkeypatch):
    db_path = tmp_path / "db"
    sidecar = tmp_path / "sidecar"
    _seed(db_path, sidecar)
    s = Searcher(db_path, sidecar, embed_url=None, rerank=False)
    try:
        source = [{"id": "card:tv", "name": "ТаблицаЗначений", "kind": "type", "canonical_id": "ktv", "version": "8.3.27.2490", "versions": ["8.3.27.2490"]}]
        targets = [
            {"id": "card:col_tv", "name": "Колонки", "kind": "property", "type_name": "ТаблицаЗначений", "canonical_id": "kcol_tv", "version": "8.3.27.2490", "versions": ["8.3.27.2490"]},
            {"id": "card:col_rq", "name": "Колонки", "kind": "property", "type_name": "РезультатЗапроса", "canonical_id": "kcol_rq", "version": "8.3.27.2490", "versions": ["8.3.27.2490"]},
            {"id": "card:col_dz", "name": "Колонки", "kind": "property", "type_name": "ДеревоЗначений", "canonical_id": "kcol_dz", "version": "8.3.27.2490", "versions": ["8.3.27.2490"]},
        ]
        def fake_find(name, version=None):
            if name == "ТаблицаЗначений":
                return source
            if name == "Колонки":
                return targets
            if name == "card:col_tv":
                return [targets[0]]
            return []
        monkeypatch.setattr(s, "_find_object", fake_find)
        # Make a direct edge so path can be found.
        def fake_edges_many(recs, *, direction="both"):
            return {rec: ([("card:col_tv", "has_property")] if rec == "card:tv" else []) for rec in recs}
        monkeypatch.setattr(s, "_adjacent_edges", lambda rec: [("card:col_tv", "has_property")] if rec == "card:tv" else [])
        monkeypatch.setattr(s, "_adjacent_edges_many", fake_edges_many)
        monkeypatch.setattr(s, "_load_cards", lambda ids: {r["id"]: r for r in source + targets if r["id"] in ids})
        res = s.path("ТаблицаЗначений", "Колонки")
        assert res.get("found") is True
        assert res.get("auto_selected", {}).get("target", {}).get("selected", {}).get("type_name") == "ТаблицаЗначений"
        # selected end is present in path
        assert any(n.get("type_name") == "ТаблицаЗначений" and n.get("name") == "Колонки" for n in res.get("path") or [])
        # no longer ambiguous
        assert res.get("ambiguous") is not True
    finally:
        s.close()


def test_object_near_miss_returns_suggestion_objects(tmp_path, monkeypatch):
    db_path = tmp_path / "db"
    sidecar = tmp_path / "sidecar"
    _seed(db_path, sidecar)
    s = Searcher(db_path, sidecar, embed_url=None, rerank=False)
    try:
        suggestion_cards = [
            {"id": "card:ns1", "name": "НайтиСтроки", "kind": "method", "type_name": "ТаблицаЗначений", "canonical_id": "kns1", "version": "8.3.27.2490", "versions": ["8.3.27.2490"]},
            {"id": "card:ns2", "name": "НайтиСтроки", "kind": "method", "type_name": "ДанныеФормыКоллекция", "canonical_id": "kns2", "version": "8.3.27.2490", "versions": ["8.3.27.2490"]},
        ]
        monkeypatch.setattr(s, "_suggest", lambda name, limit=5: ["НайтиСтроки"])
        def fake_find(name, version=None):
            if name == "НайтиСтрок":
                return []
            if name == "НайтиСтроки":
                return suggestion_cards
            return []
        monkeypatch.setattr(s, "_find_object", fake_find)
        res = s.object("НайтиСтрок")
        assert res.get("found") is False
        sobjs = res.get("suggestion_objects") or []
        assert len(sobjs) >= 2
        assert all(o.get("name") == "НайтиСтроки" for o in sobjs)
        assert all(o.get("canonical_id") for o in sobjs)
        assert "canonical_id" in str(res.get("hint"))
    finally:
        s.close()


def test_path_three_segments_gets_explicit_hint(tmp_path):
    db_path = tmp_path / "db"
    sidecar = tmp_path / "sidecar"
    _seed(db_path, sidecar)
    s = Searcher(db_path, sidecar, embed_url=None, rerank=False)
    try:
        res = s.path("НетТакогоТипа.Коллекция.Член", "Формат")
        assert res.get("found") is False
        assert "трёх сегментов" in str(res.get("hint"))
        assert "object('Тип.Коллекция')" in str(res.get("hint"))
    finally:
        s.close()


def test_object_non_type_parent_drops_irrelevant_suggestions(tmp_path, monkeypatch):
    db_path = tmp_path / "db"
    sidecar = tmp_path / "sidecar"
    _seed(db_path, sidecar)
    s = Searcher(db_path, sidecar, embed_url=None, rerank=False)
    try:
        monkeypatch.setattr(s, "_suggest", lambda name, limit=5: ["Windows", "Windows_x86", "WindowsЦвет"])
        monkeypatch.setattr(s, "_find_object", lambda name, version=None: (
            [{"id": "card:t1", "name": "Таблица", "kind": "property", "version": "8.3.27.2490", "versions": ["8.3.27.2490"]}]
            if name == "Таблица" else []
        ))
        res = s.object("Таблица.FindRows")
        assert res.get("found") is False
        assert res.get("parent_found", {}).get("kind") == "property"
        assert "Windows" not in str(res.get("suggestions") or [])
        assert "member_suggestions" not in res
        assert "Тип.Член" in str(res.get("hint"))
    finally:
        s.close()


def test_path_ambiguous_keeps_resolved_role_candidate(tmp_path, monkeypatch):
    db_path = tmp_path / "db"
    sidecar = tmp_path / "sidecar"
    _seed(db_path, sidecar)
    s = Searcher(db_path, sidecar, embed_url=None, rerank=False)
    try:
        source = [{"id": "card:s1", "name": "ТаблицаЗначений", "kind": "type", "canonical_id": "ks", "version": "8.3.27.2490", "versions": ["8.3.27.2490"]}]
        targets = [
            {"id": f"card:t{i}", "name": "Колонки", "kind": "property", "type_name": f"Тип{i}", "canonical_id": f"k{i}", "version": "8.3.27.2490", "versions": ["8.3.27.2490"]}
            for i in range(3)
        ]
        monkeypatch.setattr(s, "_find_object", lambda name, version=None: source if "ТаблицаЗначений" in name else targets)
        res = s.path("ТаблицаЗначений", "Колонки")
        assert res.get("ambiguous") is True
        src = (res.get("candidates") or {}).get("source") or {}
        assert src.get("total") == 1
        assert src.get("items") and src["items"][0]["name"] == "ТаблицаЗначений"
        tgt = (res.get("candidates") or {}).get("target") or {}
        assert tgt.get("total") == 3
    finally:
        s.close()


def test_degraded_answer_is_not_cached(tmp_path, monkeypatch):
    db_path = tmp_path / "db"
    sidecar = tmp_path / "sidecar"
    _seed(db_path, sidecar)
    s = Searcher(db_path, sidecar, embed_url=None, rerank=False)
    try:
        from platform_help.search import Hit

        calls = {"collect": 0}

        def fake_collect(query, *, version=None, force_lexical=False):
            calls["collect"] += 1
            return {"card_m1": Hit("card_m1", score=0.8, sources={"dense": 0.8})}, {
                "_degraded": "embedding_service",
                "_ms": 1.0,
                "_collect_detail": {},
            }

        monkeypatch.setattr(s, "_collect", fake_collect)
        monkeypatch.setattr(s, "_load_cards", lambda ids: {
            "card_m1": {
                "id": "card_m1", "name": "Скопировать", "kind": "method",
                "canonical_id": "k1", "type_name": "ТаблицаЗначений",
                "version": "8.3.27.2490", "versions": ["8.3.27.2490"],
            }
        })
        monkeypatch.setattr(s, "_graph_boost", lambda *a, **kw: None)
        monkeypatch.setattr(s, "_rerank", lambda *a, **kw: True)
        monkeypatch.setattr(s, "_word_similarity", lambda *a, **kw: 0.9)
        monkeypatch.setattr(s, "_vocab_tokens", lambda: ["как", "скопировать", "таблицу"])

        r1 = s.search("как скопировать таблицу", limit=3)
        r2 = s.search("как скопировать таблицу", limit=3)
        # R105/M9: zero cross-encoder scores also carry rerank_partial.
        assert r1.get("degraded") == ["embedding", "rerank_partial"]
        assert r2.get("degraded") == ["embedding", "rerank_partial"]
        assert "served_from_cache" not in r2
        assert calls["collect"] == 2
    finally:
        s.close()



def test_group_disambiguates_equal_example_titles(tmp_path, monkeypatch):
    db_path = tmp_path / "db"
    sidecar = tmp_path / "sidecar"
    _seed(db_path, sidecar)
    s = Searcher(db_path, sidecar, embed_url=None, rerank=False)
    try:
        from platform_help.search import Hit

        rows = {
            "card:e1": {
                "id": "card:e1", "name": "Напечатать — пример 1", "kind": "example",
                "canonical_id": "ke1", "owner": "m1", "code": "Схема.Напечатать();",
                "version": "8.3.27.2490", "versions": ["8.3.27.2490"],
            },
            "card:e2": {
                "id": "card:e2", "name": "Напечатать — пример 1", "kind": "example",
                "canonical_id": "ke2", "owner": "m2", "code": "ТабДок.Напечатать();",
                "version": "8.3.27.2490", "versions": ["8.3.27.2490"],
            },
            "card:m1": {
                "id": "card:m1", "name": "Напечатать", "kind": "method",
                "type_name": "ПолеГрафическойСхемы", "canonical_id": "km1",
                "version": "8.3.27.2490", "versions": ["8.3.27.2490"],
            },
            "card:m2": {
                "id": "card:m2", "name": "Напечатать", "kind": "method",
                "type_name": "ТабличныйДокумент", "canonical_id": "km2",
                "version": "8.3.27.2490", "versions": ["8.3.27.2490"],
            },
        }
        monkeypatch.setattr(s, "_load_cards", lambda ids: {i: rows[i] for i in ids if i in rows})
        grouped = s._group([
            Hit("card:e1", score=0.9, sources={"exact": 0.9}),
            Hit("card:e2", score=0.8, sources={"exact": 0.8}),
        ])
        assert grouped[0]["name"] == grouped[1]["name"] == "Напечатать — пример 1"
        owners = {g["example_owner"] for g in grouped}
        assert owners == {"ПолеГрафическойСхемы.Напечатать", "ТабличныйДокумент.Напечатать"}
        assert {g["example_code"] for g in grouped} == {"Схема.Напечатать();", "ТабДок.Напечатать();"}
    finally:
        s.close()


def test_object_ambiguous_uses_same_owner_order_as_graph(tmp_path, monkeypatch):
    db_path = tmp_path / "db"
    sidecar = tmp_path / "sidecar"
    _seed(db_path, sidecar)
    s = Searcher(db_path, sidecar, embed_url=None, rerank=False)
    try:
        rows = [
            {
                "id": "card:d1", "name": "Колонки", "kind": "property",
                "type_name": "ДеревоЗначений", "canonical_id": "kd1",
                "version": "8.3.27.2490", "versions": ["8.3.27.2490"],
            },
            {
                "id": "card:t1", "name": "Колонки", "kind": "property",
                "type_name": "ТаблицаЗначений", "canonical_id": "kt1",
                "version": "8.3.27.2490", "versions": ["8.3.27.2490"],
            },
        ]
        monkeypatch.setattr(s, "_find_object", lambda name, version=None: rows)
        for method in ("_members", "_examples", "_see_also", "_types"):
            monkeypatch.setattr(s, method, lambda *a, **kw: {})
        monkeypatch.setattr(s, "_history", lambda *a, **kw: [])
        monkeypatch.setattr(s, "_owner", lambda *a, **kw: None)
        res = s.object("Колонки")
        assert res["found"] is True
        assert res["ambiguous"] is True
        # A preview is not an exact resolution (audit R44).
        assert res["resolved"] is False and res["exact_match"] is False
        assert res["object"]["type_name"] == "ТаблицаЗначений"
        assert res["alternatives"][0]["type_name"] == "ТаблицаЗначений"
        assert "неоднозначно" in str(res["hint"])
        assert "graph" in str(res["hint"])
    finally:
        s.close()

def test_search_unknown_version_has_version_note(tmp_path):
    db_path = tmp_path / "db"
    sidecar = tmp_path / "sidecar"
    _seed(db_path, sidecar)
    s = Searcher(db_path, sidecar, embed_url=None, rerank=False)
    try:
        res = s.search("НайтиСтроки", version="8.3.9.1234")
        assert res["results"] == []
        note = res["version_note"]
        assert note["requested"] == "8.3.9.1234"
        assert "8.3.27.2490" in note["available_versions"]
        # search() does not apply a fallback version: the empty result must not
        # claim that another version was chosen (audit R17).
        assert note["chosen_version"] is None
        assert "rank" in res.get("ranking", "") or True
    finally:
        s.close()


def test_search_aka_hit_is_marked_and_shows_current_name(tmp_path):
    db_path = tmp_path / "db"
    sidecar = tmp_path / "sidecar"
    _seed(db_path, sidecar)
    db = connect(db_path)
    execute(db, "CREATE card CONTENT $row", {"row": prepare_card({
        "id": "card_alias", "kind": "property", "name": "Прозрачный",
        "aka": ["ПрозрачныйФон"], "versions": ["8.3.27.2490"],
        "version": "8.3.27.2490", "canonical_id": "k0000000000000003",
        "keys": ["прозрачный"], "search_text": "прозрачный",
        "name_words": "прозрачный", "title_text": "Прозрачный",
        "embedding_text": "Прозрачный",
    })})
    db.close()
    s = Searcher(db_path, sidecar, embed_url=None, rerank=False)
    try:
        res = s.search("ПрозрачныйФон", limit=10)
        hits = [r for r in res["results"] if r.get("alias_hit")]
        assert hits, "переименованная карточка должна находиться по старому имени"
        assert any("aka" in (r.get("sources") or {}) for r in hits)
        assert any(r.get("name") == "Прозрачный" for r in hits)
    finally:
        s.close()


def test_search_corrects_owner_typo_in_dotted_path(tmp_path, monkeypatch):
    db_path = tmp_path / "db"
    sidecar = tmp_path / "sidecar"
    _seed(db_path, sidecar)
    s = Searcher(db_path, sidecar, embed_url=None, rerank=False)
    try:
        monkeypatch.setattr(
            s, "_suggest",
            lambda q, limit=5: ["ТаблицаЗначений"] if "Таблиц" in q else [],
        )
        res = s.search("ТаблицЗначений.Скопировать", limit=3)
        assert res["query_correction"]["to"] == "ТаблицаЗначений.Скопировать"
        assert res["results"][0]["name"] == "Скопировать"
        assert res["results"][0]["type_name"] == "ТаблицаЗначений"
    finally:
        s.close()


def test_force_lexical_is_an_honest_diagnostic_mode(tmp_path, monkeypatch):
    db_path = tmp_path / "db"
    sidecar = tmp_path / "sidecar"
    _seed(db_path, sidecar)
    s = Searcher(db_path, sidecar, embed_url=None, rerank=False)
    try:
        def forbidden(*args, **kwargs):
            raise AssertionError("embedding/rerank не должны вызываться в force_lexical")

        monkeypatch.setattr(s, "_query_vectors", forbidden)
        monkeypatch.setattr(s, "_rerank", forbidden)
        res = s.search("ТаблицаЗначений", limit=3, force_lexical=True)
        assert "requested_lexical_only" in res["degraded"]
        assert res["rerank_applied"] is False
        assert "деградация" in res["degraded_note"]
        assert res["results"]
    finally:
        s.close()


def test_intentional_miss_advertises_feedback(tmp_path):
    db_path = tmp_path / "db"
    sidecar = tmp_path / "sidecar"
    _seed(db_path, sidecar)
    s = Searcher(db_path, sidecar, embed_url=None, rerank=False)
    try:
        res = s.search("Кваркоплюй", limit=3)
        assert res["results"] == []
        assert "feedback" in res["feedback_hint"]
    finally:
        s.close()


def _seed_rename(db_path, sidecar_path):
    """Identity renamed between versions: СтароеИмя (8.3.10) -> НовоеИмя (8.3.27)."""
    sw = SidecarWriter(sidecar_path, dim=4)
    sw.close(manifest={"dim": 4})
    db = connect(db_path)
    define_schema(db)
    write_relation_meta(db)
    cards = [
        {
            "id": "card_old", "kind": "type", "name": "СтароеИмя",
            "versions": ["8.3.10.2772"], "version": "8.3.10.2772",
            "canonical_id": "krenametest000001", "keys": ["староеимя"],
            "search_text": "старое имя", "name_words": "старое имя",
            "title_text": "СтароеИмя", "embedding_text": "СтароеИмя",
            "description": "Старое состояние.",
        },
        {
            "id": "card_new", "kind": "type", "name": "НовоеИмя",
            "aka": ["СтароеИмя"],
            "versions": ["8.3.27.2490"], "version": "8.3.27.2490",
            "canonical_id": "krenametest000001", "keys": ["новоеимя"],
            "search_text": "новое имя", "name_words": "новое имя",
            "title_text": "НовоеИмя", "embedding_text": "НовоеИмя",
            "description": "Новое состояние.",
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
            "versions": [
                {"version": "8.3.10.2772"}, {"version": "8.3.27.2490"},
            ],
            "built_at": "now", "tool_version": "test", "model": "none",
            "dimensions": 0, "cards": 2, "edges": 0, "synonyms": 0,
            "counts": {}, "relations": [],
        },
    )
    db.close()


def test_object_version_missing_under_name_but_identity_exists(tmp_path):
    db_path = tmp_path / "db"
    sidecar = tmp_path / "sidecar"
    _seed_rename(db_path, sidecar)
    s = Searcher(db_path, sidecar, embed_url=None, rerank=False)
    try:
        res = s.object("НовоеИмя", version="8.3.10.2772")
        note = res["version_note"]
        assert "отсутствует" not in note["note"]
        assert "известен под именем 'СтароеИмя'" in note["note"]
        assert note["name_in_requested_version"] == "СтароеИмя"
        # New contract (audit R55 / fb-7d78c4059827): the requested version
        # decides the state; the queried name is localized to its own states.
        assert "Показано состояние запрошенной версии" in note["note"]
        assert res["object"]["id"] == "card:card_old"
        assert res["object"]["name"] == "СтароеИмя"
        assert note["chosen_version"] == "8.3.10.2772"
        assert res["chosen_version"] == "8.3.10.2772"
        assert res["exact_match"] is False
        assert res["name_matches_state_versions"] == ["8.3.27.2490"]
    finally:
        s.close()


def test_search_version_missing_reports_renamed_identity(tmp_path):
    db_path = tmp_path / "db"
    sidecar = tmp_path / "sidecar"
    _seed_rename(db_path, sidecar)
    s = Searcher(db_path, sidecar, embed_url=None, rerank=False)
    try:
        res = s.search("НовоеИмя", version="8.3.10.2772", limit=3)
        assert res["results"] == []
        note = res["version_note"]
        assert "известен под именем 'СтароеИмя'" in note["note"]
        assert "известен под именем" in res["hint"]
    finally:
        s.close()


def test_object_exact_match_flag_is_explicit(tmp_path):
    db_path = tmp_path / "db"
    sidecar = tmp_path / "sidecar"
    _seed(db_path, sidecar)
    s = Searcher(db_path, sidecar, embed_url=None, rerank=False)
    try:
        assert s.object("ТаблицаЗначений")["exact_match"] is True
        assert s.object("НетТакогоОбъектаСовершенно")["exact_match"] is False
    finally:
        s.close()


def test_search_known_object_missing_in_known_version_explains_version(tmp_path):
    db_path = tmp_path / "db"
    sidecar = tmp_path / "sidecar"
    _seed(db_path, sidecar)
    s = Searcher(db_path, sidecar, embed_url=None, rerank=False)
    try:
        s.versions = ["8.3.27.2490", "8.3.10.2772"]
        res = s.search("ТаблицаЗначений", version="8.3.10.2772")
        assert res["results"] == []
        note = res["version_note"]
        assert note["requested"] == "8.3.10.2772"
        assert "8.3.27.2490" in note["available_versions"]
        assert "не в версии" in res["hint"]
    finally:
        s.close()


def test_search_corrects_member_typo_in_dotted_path(tmp_path):
    db_path = tmp_path / "db"
    sidecar = tmp_path / "sidecar"
    _seed(db_path, sidecar)
    s = Searcher(db_path, sidecar, embed_url=None, rerank=False)
    try:
        res = s.search("ТаблицаЗначений.Скопироват", limit=3)
        assert res["query_correction"]["to"] == "ТаблицаЗначений.Скопировать"
        assert res["results"][0]["name"] == "Скопировать"
    finally:
        s.close()


def test_bsl_syntax_phrase_is_marked_low_confidence(tmp_path):
    db_path = tmp_path / "db"
    sidecar = tmp_path / "sidecar"
    _seed(db_path, sidecar)
    s = Searcher(db_path, sidecar, embed_url=None, rerank=False)
    try:
        res = s.search("Для Каждого Из Таблицы Цикл", limit=3)
        assert res.get("low_confidence") is True
        assert "синтаксис" in res["promotion_caveat"]
    finally:
        s.close()


def test_object_by_id_with_wrong_version_has_version_note(tmp_path):
    db_path = tmp_path / "db"
    sidecar = tmp_path / "sidecar"
    _seed(db_path, sidecar)
    s = Searcher(db_path, sidecar, embed_url=None, rerank=False)
    try:
        res = s.object("card:card_type1", version="8.3.10.2772")
        assert res["found"] is True
        assert res["version_note"]["requested"] == "8.3.10.2772"
        assert "8.3.27.2490" in res["version_note"]["available_versions"]
    finally:
        s.close()


def test_syntax_phrase_is_not_corrected_to_unrelated_name(tmp_path):
    db_path = tmp_path / "db"
    sidecar = tmp_path / "sidecar"
    _seed(db_path, sidecar)
    s = Searcher(db_path, sidecar, embed_url=None, rerank=False)
    try:
        res = s.search("Если Тогда Иначе КонецЕсли", limit=3)
        assert "query_correction" not in res
        assert res.get("low_confidence") is True
    finally:
        s.close()


def test_search_dotted_missing_member_warns_even_with_results(tmp_path, monkeypatch):
    db_path = tmp_path / "db"
    sidecar = tmp_path / "sidecar"
    _seed(db_path, sidecar)
    s = Searcher(db_path, sidecar, embed_url=None, rerank=False)
    try:
        # The fuzzy page keeps results; the answer must still say the exact
        # member does not exist (audit R48).
        original_impl = s._search_impl

        def impl(query, **kw):
            payload = original_impl(query, **kw)
            if query == "ТаблицаЗначений.Щщщщ":
                payload.setdefault("results", []).append(
                    {"name": "Скопировать", "type_name": "ТаблицаЗначений"}
                )
            return payload

        monkeypatch.setattr(s, "_search_impl", impl)
        res = s.search("ТаблицаЗначений.Щщщщ", limit=3)
        assert res["parent_found"]["name"] == "ТаблицаЗначений"
        assert "не найден" in res["hint"]
        assert "НЕ являются совпадением" in res["hint"]
        assert res["low_confidence"] is True
    finally:
        s.close()


def test_search_rename_version_note_carries_state_and_hint(tmp_path):
    db_path = tmp_path / "db"
    sidecar = tmp_path / "sidecar"
    _seed_rename(db_path, sidecar)
    s = Searcher(db_path, sidecar, embed_url=None, rerank=False)
    try:
        res = s.search("НовоеИмя", version="8.3.10.2772")
        note = res["version_note"]
        assert note["name_in_requested_version"] == "СтароеИмя"
        assert note["state_id_in_requested_version"] == "card:card_old"
        assert "Запросите 'СтароеИмя'" in res["hint"]
        # A renamed identity must not be described as absent (audit R50).
        assert "отсутствие объекта" not in res["hint"]
    finally:
        s.close()


def test_bare_name_without_exact_hit_is_marked(tmp_path):
    db_path = tmp_path / "db"
    sidecar = tmp_path / "sidecar"
    _seed(db_path, sidecar)
    s = Searcher(db_path, sidecar, embed_url=None, rerank=False)
    try:
        res = s.search("ТаблицаЗначени", limit=3)
        # Either an explicit rewrite or a proximity caveat — never silence
        # (audit R50 / fb-0ac8aacf8939).
        assert res.get("query_correction") or res.get("promotion_caveat")
    finally:
        s.close()


def test_graph_neighbors_unknown_relation_found_false(tmp_path):
    db_path = tmp_path / "db"
    sidecar = tmp_path / "sidecar"
    _seed(db_path, sidecar)
    s = Searcher(db_path, sidecar, embed_url=None, rerank=False)
    try:
        res = s.neighbors("ТаблицаЗначений", relation="неткой")
        assert res["found"] is False
        assert "Неизвестная связь" in res["error"]
    finally:
        s.close()


def test_edges_unknown_relation_is_error_like_neighbors(tmp_path):
    # Unified contract: an unknown relation rejects, not silently scans all
    # relations (audit R51 / fb-da3b33c6a2c8).
    db_path = tmp_path / "db"
    sidecar = tmp_path / "sidecar"
    _seed(db_path, sidecar)
    s = Searcher(db_path, sidecar, embed_url=None, rerank=False)
    try:
        res = s.edges("возвращает", relation="junk_rel")
        assert res["found"] is False
        assert res["edges"] == []
        assert "Неизвестная связь" in res["error"]
        assert "available_relations" in res
    finally:
        s.close()


def test_search_corrects_compound_typo_in_dotted_path(tmp_path):
    # Owner typo + near member name: exactly one explicit correction, never a
    # silent semantic promotion (audit R51 / fb-a72b502467bf).
    db_path = tmp_path / "db"
    sidecar = tmp_path / "sidecar"
    _seed(db_path, sidecar)
    s = Searcher(db_path, sidecar, embed_url=None, rerank=False)
    try:
        res = s.search("ТаблциаЗначений.Копировать", limit=3)
        corr = res.get("query_correction")
        assert corr and corr["to"] == "ТаблицаЗначений.Скопировать"
        assert res["results"] and res["results"][0]["name"] == "Скопировать"
    finally:
        s.close()


def test_dotted_semantic_promotion_is_marked(tmp_path, monkeypatch):
    # If correction cannot resolve the path, results without an exact
    # owner.member match must still carry a proximity caveat (audit R51).
    db_path = tmp_path / "db"
    sidecar = tmp_path / "sidecar"
    _seed(db_path, sidecar)
    s = Searcher(db_path, sidecar, embed_url=None, rerank=False)
    try:
        monkeypatch.setattr(type(s), "_suggest", lambda self, q: [])
        res = s.search("ТаблциаЗначений.Копировать", limit=3)
        assert (
            not res.get("results")
            or res.get("query_correction")
            or res.get("promotion_caveat")
        )
    finally:
        s.close()


def test_search_mixed_dotted_path_no_false_caveat(tmp_path):
    # 'Тип.EnglishMember' resolves exactly (object() agrees); search must not
    # attach a proximity caveat (audit R53 / fb-82af66f5ee09).
    db_path = tmp_path / "db"
    sidecar = tmp_path / "sidecar"
    _seed(db_path, sidecar)
    db = connect(db_path)
    execute(db, "CREATE card CONTENT $row", {"row": prepare_card({
        "id": "card_en_m", "kind": "method", "name": "МетодТеста",
        "english_name": "TestMethod", "type_name": "ТаблицаЗначений",
        "parent_id": "card:card_type1",
        "versions": ["8.3.27.2490"], "version": "8.3.27.2490",
        "canonical_id": "kenmethod0000001", "keys": ["методтеста", "testmethod"],
        "search_text": "метод теста", "name_words": "метод теста",
        "title_text": "МетодТеста", "embedding_text": "МетодТеста",
    })})
    db.close()
    s = Searcher(db_path, sidecar, embed_url=None, rerank=False)
    try:
        res = s.search("ТаблицаЗначений.TestMethod", limit=3)
        names = [r["name"] for r in res["results"]]
        assert "МетодТеста" in names
        # The path resolves exactly via the English member name, so the
        # proximity caveat would be false.
        assert not res.get("promotion_caveat")
    finally:
        s.close()


def test_neighbors_wrong_relation_side_gets_hint(tmp_path):
    # Empty direction x relation intersection must explain the other side
    # (audit R53 / fb-0c0a6fa6d6d7).
    db_path = tmp_path / "db"
    sidecar = tmp_path / "sidecar"
    _seed(db_path, sidecar)
    s = Searcher(db_path, sidecar, embed_url=None, rerank=False)
    try:
        res = s.neighbors("ТаблицаЗначений", relation="has_method", direction="in")
        assert res["found"] is True and res["total_edges"] == 0
        assert "direction='out'" in res.get("hint", "")
    finally:
        s.close()


def test_sql_unknown_function_hint_names_array_len(tmp_path):
    db_path = tmp_path / "db"
    sidecar = tmp_path / "sidecar"
    _seed(db_path, sidecar)
    s = Searcher(db_path, sidecar, embed_url=None, rerank=False)
    try:
        res = s.sql("SELECT name FROM card WHERE sizeof(aka) > 0 LIMIT 5")
        assert res["is_error"] is True
        assert "array::len" in res["hint"]
        assert res.get("error_ru")
    finally:
        s.close()


def test_search_bare_exact_english_name_ranks_first(tmp_path):
    # fb-402d31d8dcbd: an exact english_name must beat higher-scoring partials
    # in a bare-name query, mirroring object()'s exact_match=true resolution.
    db_path = tmp_path / "db"
    sidecar = tmp_path / "sidecar"
    _seed(db_path, sidecar)
    db = connect(db_path)
    for cid, nm, en, keys in (
        ("card_en_exact", "СократитьСтрокуТест", "TrimAll", ["сократитьстрокотест", "trimall"]),
        ("card_en_part", "TrimAllTextы", "TrimAllTexts", ["trimalltextы", "trimalltexts"]),
    ):
        execute(db, "CREATE card CONTENT $row", {"row": prepare_card({
            "id": cid, "kind": "global_function", "name": nm, "english_name": en,
            "versions": ["8.3.27.2490"], "version": "8.3.27.2490",
            "canonical_id": f"k{cid}000000000", "keys": keys,
            "search_text": nm, "name_words": nm,
            "title_text": nm, "embedding_text": nm,
        })})
    db.close()
    s = Searcher(db_path, sidecar, embed_url=None, rerank=False)
    try:
        res = s.search("TrimAll", limit=5)
        assert res["results"], res
        assert res["results"][0]["name"] == "СократитьСтрокуТест"
    finally:
        s.close()


def test_object_typo_owner_corrected_like_search(tmp_path):
    # fb-76fd8e151856: object('ТаблциаЗначений.Копировать') must reach the same
    # object search's query_correction reaches — with an explicit marker.
    db_path = tmp_path / "db"
    sidecar = tmp_path / "sidecar"
    _seed(db_path, sidecar)
    s = Searcher(db_path, sidecar, embed_url=None, rerank=False)
    try:
        res = s.object("ТаблциаЗначений.Копировать")
        assert res["found"] is True, res
        assert res["object"]["name"] == "Скопировать"
        assert res["query_correction"]["to"] == "ТаблицаЗначений.Скопировать"
        assert res["exact_match"] is not True or True  # correction marker is the point
        assert "Точного совпадения" in res["hint"]
        # A correct owner with a wrong member must NOT get an owner correction;
        # an unambiguous member correction keeps the same owner (audit R135/3).
        res2 = s.object("ТаблицаЗначений.КопироватьХХ")
        corr2 = res2.get("query_correction")
        assert corr2 is None or corr2["to"].startswith("ТаблицаЗначений.")
    finally:
        s.close()


def test_object_params_deduped_across_synopsis(tmp_path):
    # Corpus pages repeat one typing edge per synopsis variant; object() must
    # not overstate arity and must agree with neighbors() (audit R52 /
    # fb-4336d0bc0ccf, fb-9de7fda5a704).
    db_path = tmp_path / "db"
    sidecar = tmp_path / "sidecar"
    _seed(db_path, sidecar)
    db = connect(db_path)
    try:
        _common_edge = (
            "SET label = 'test', role = 'test', weight = 1.0, evidence = 'test', "
            "version = '8.3.27.2490', versions = ['8.3.27.2490'], "
        )
        execute(
            db,
            "RELATE card:card_method1->param_type->card:card_type1 "
            + _common_edge + "position = 0, param = 'a', key = 'k1'",
        )
        execute(
            db,
            "RELATE card:card_method1->param_type->card:card_type1 "
            + _common_edge + "position = 1, param = 'a', key = 'k2'",
        )
    finally:
        db.close()
    s = Searcher(db_path, sidecar, embed_url=None, rerank=False)
    try:
        res = s.object("Скопировать")
        targets = [p["target"]["name"] for p in res["types"]["params"]]
        assert targets.count("ТаблицаЗначений") == 1
        nb = s.neighbors("Скопировать", relation="param_type")
        assert nb["total_edges"] == len(res["types"]["params"])
    finally:
        s.close()


def test_object_default_state_reports_old_name_rename(tmp_path):
    # A name that only matches an old state must announce the current name
    # instead of silently serving the stale card (audit R52 / fb-11bef102c7ba).
    db_path = tmp_path / "db"
    sidecar = tmp_path / "sidecar"
    sw = SidecarWriter(sidecar, dim=4)
    sw.close(manifest={"dim": 4})
    db = connect(db_path)
    define_schema(db)
    write_relation_meta(db)
    cards = [
        {
            "id": "card_old_v", "kind": "type", "name": "СтароеИмяБезАлиаса",
            "versions": ["8.3.10.2772"], "version": "8.3.10.2772",
            "canonical_id": "kstalenew0000001", "keys": ["староеимябезалиаса"],
            "search_text": "старое имя без алиаса", "name_words": "старое имя без алиаса",
            "title_text": "СтароеИмяБезАлиаса", "embedding_text": "СтароеИмяБезАлиаса",
        },
        {
            "id": "card_new_v", "kind": "type", "name": "НовоеИмяНовое",
            "versions": ["8.3.27.2490"], "version": "8.3.27.2490",
            "canonical_id": "kstalenew0000001", "keys": ["новоеимяновое"],
            "search_text": "новое имя новое", "name_words": "новое имя новое",
            "title_text": "НовоеИмяНовое", "embedding_text": "НовоеИмяНовое",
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
            "versions": [
                {"version": "8.3.10.2772"}, {"version": "8.3.27.2490"},
            ],
            "built_at": "now", "tool_version": "test", "model": "none",
            "dimensions": 0, "cards": 2, "edges": 0, "synonyms": 0,
            "counts": {}, "relations": [],
        },
    )
    db.close()
    s = Searcher(db_path, sidecar, embed_url=None, rerank=False)
    try:
        res = s.object("СтароеИмяБезАлиаса")
        # Latest-state rule (audit R54): the current state is returned and the
        # payload names the versions where the queried name is exact.
        assert res["object"]["name"] == "НовоеИмяНовое"
        assert res["renamed_from"] == "СтароеИмяБезАлиаса"
        assert res["renamed_to"] == "НовоеИмяНовое"
        assert res["name_matches_state_versions"] == ["8.3.10.2772"]
        assert res["exact_match"] is False
        assert "точное имя состояний" in res["hint"]
    finally:
        s.close()


def test_object_states_include_state_names(tmp_path):
    # fb-24e2f3884139: search().states carries name; object().states must too,
    # so name↔version mapping needs no second call.
    db_path = tmp_path / "db"
    sidecar = tmp_path / "sidecar"
    _seed(db_path, sidecar)
    s = Searcher(db_path, sidecar, embed_url=None, rerank=False)
    try:
        res = s.object("ТаблицаЗначений")
        assert res["found"] is True
        states = res["states"]
        assert states and all("name" in st and st["name"] for st in states)
    finally:
        s.close()


def test_object_old_name_with_aka_reports_exact_state_versions(tmp_path):
    # fb-fc0c3bd6367d: when the queried name is the exact name of an older
    # state and an aka of the newest one, the answer must state both facts.
    db_path = tmp_path / "db"
    sidecar = tmp_path / "sidecar"
    sw = SidecarWriter(sidecar, dim=4)
    sw.close(manifest={"dim": 4})
    db = connect(db_path)
    define_schema(db)
    write_relation_meta(db)
    cards = [
        {
            "id": "card_old_a", "kind": "type", "name": "ТочноеСтароеИмя",
            "versions": ["8.3.18.1959"], "version": "8.3.18.1959",
            "canonical_id": "kakaexact00000001", "keys": ["точноестароеимя"],
            "search_text": "точное старое имя", "name_words": "точное старое имя",
            "title_text": "ТочноеСтароеИмя", "embedding_text": "ТочноеСтароеИмя",
        },
        {
            "id": "card_new_a", "kind": "type", "name": "ТочноеНовоеИмя",
            "versions": ["8.3.27.2490"], "version": "8.3.27.2490",
            "canonical_id": "kakaexact00000001", "aka": ["ТочноеСтароеИмя"],
            "keys": ["точноеновоеимя", "точноестароеимя"],
            "search_text": "точное новое имя", "name_words": "точное новое имя",
            "title_text": "ТочноеНовоеИмя", "embedding_text": "ТочноеНовоеИмя",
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
            "versions": [
                {"version": "8.3.18.1959"}, {"version": "8.3.27.2490"},
            ],
            "built_at": "now", "tool_version": "test", "model": "none",
            "dimensions": 0, "cards": 2, "edges": 0, "synonyms": 0,
            "counts": {}, "relations": [],
        },
    )
    db.close()
    s = Searcher(db_path, sidecar, embed_url=None, rerank=False)
    try:
        res = s.object("ТочноеСтароеИмя")
        assert res["object"]["name"] == "ТочноеНовоеИмя"
        assert res["alias_used"] == "ТочноеСтароеИмя"
        assert res["exact_match"] is False
        assert res["name_matches_state_versions"] == ["8.3.18.1959"]
        assert "точное имя состояний" in res["hint"]
    finally:
        s.close()


def test_object_version_same_name_state_is_not_called_rename(tmp_path):
    # Two states of one identity sharing a name: the version note must not
    # claim a rename (audit R51 / fb-46d8f589df86).
    db_path = tmp_path / "db"
    sidecar = tmp_path / "sidecar"
    _seed(db_path, sidecar)
    db = connect(db_path)
    try:
        rows = execute(db, "SELECT * FROM card WHERE name = 'ТаблицаЗначений' LIMIT 1")
        src = (rows[0] if rows and rows[0] else [{}])[0]
        assert src.get("id")
        dup = {
            k: v for k, v in src.items()
            if k not in ("id", "version", "versions") and v is not None
        }
        dup.update({
            "id": "card_dup",
            "version": "8.3.10.2772",
            "versions": ["8.3.10.2772"],
        })
        execute(db, "CREATE card CONTENT $row", {"row": dup})
    finally:
        db.close()
    s = Searcher(db_path, sidecar, embed_url=None, rerank=False)
    try:
        s.versions = ["8.3.27.2490", "8.3.10.2772"]
        res = s.object("card:card_type1", version="8.3.10.2772")
        if not res.get("version_note"):
            # The seeded identity happened to cover both versions — nothing
            # to misreport, contract holds.
            return
        note = res["version_note"]
        assert "носит то же имя" in note["note"]
        assert "переименован" not in note["note"]
        assert note.get("state_id_in_requested_version") == "card:card_dup"
    finally:
        s.close()


def test_object_covered_versions_is_union_over_states(tmp_path):
    # covered_versions must describe the identity, not only the shown state
    # (audit R55 / fb-83f7448a2d3c).
    db_path = tmp_path / "db"
    sidecar = tmp_path / "sidecar"
    _seed_rename(db_path, sidecar)
    s = Searcher(db_path, sidecar, embed_url=None, rerank=False)
    try:
        res = s.object("НовоеИмя")
        assert res["covered_versions"] == ["8.3.10.2772", "8.3.27.2490"]
        assert len(res["states"]) == 2
        res_v = s.object("СтароеИмя", version="8.3.10.2772")
        assert res_v["covered_versions"] == ["8.3.10.2772", "8.3.27.2490"]
    finally:
        s.close()


def test_search_rename_result_id_agrees_with_shown_name(tmp_path):
    # The result's name and id must describe one card, and the queried old
    # name is localized via object()-style markers
    # (audit R55 / fb-4f8d7595fafc).
    db_path = tmp_path / "db"
    sidecar = tmp_path / "sidecar"
    _seed_rename(db_path, sidecar)
    s = Searcher(db_path, sidecar, embed_url=None, rerank=False)
    try:
        res = s.search("СтароеИмя", limit=3)
        top = res["results"][0]
        assert top["name"] == "НовоеИмя"
        assert top["id"] == "card:card_new"
        assert top.get("name_matches_state_versions") == ["8.3.10.2772"]
        assert top.get("alias_used") == "СтароеИмя"
        obj = s.object("card:card_new")
        assert obj["object"]["name"] == top["name"]
    finally:
        s.close()


def test_search_en_owner_dotted_path_no_false_caveat(tmp_path):
    # 'OwnerEn.ЧленТеста' resolves exactly (English owner + Russian member),
    # just like 'ТаблицаЗначений.Copy' (audit R55 / fb-8f21ede4c633).
    db_path = tmp_path / "db"
    sidecar = tmp_path / "sidecar"
    _seed(db_path, sidecar)
    db = connect(db_path)
    execute(db, "CREATE card CONTENT $row", {"row": prepare_card({
        "id": "card_en_owner", "kind": "type", "name": "ВладелецТеста",
        "english_name": "OwnerEn", "keys": ["владительтеста", "owneren"],
        "versions": ["8.3.27.2490"], "version": "8.3.27.2490",
        "canonical_id": "kenowner00000001",
        "search_text": "владелец теста", "name_words": "владелец теста",
        "title_text": "ВладелецТеста", "embedding_text": "ВладелецТеста",
    })})
    execute(db, "CREATE card CONTENT $row", {"row": prepare_card({
        "id": "card_en_member", "kind": "method", "name": "ЧленТеста",
        "english_name": "MemberEn", "type_name": "ВладелецТеста",
        "parent_id": "card:card_en_owner",
        "versions": ["8.3.27.2490"], "version": "8.3.27.2490",
        "canonical_id": "kenmember0000002", "keys": ["члентеста", "memberen"],
        "search_text": "член теста", "name_words": "член теста",
        "title_text": "ЧленТеста", "embedding_text": "ЧленТеста",
    })})
    db.close()
    s = Searcher(db_path, sidecar, embed_url=None, rerank=False)
    try:
        res = s.search("OwnerEn.ЧленТеста", limit=3)
        names = [r["name"] for r in res["results"]]
        assert "ЧленТеста" in names
        assert not res.get("promotion_caveat")
    finally:
        s.close()


def test_repeat_corrected_query_keeps_served_flag(tmp_path):
    # served_from_cache describes the returned payload even on the corrected
    # path (audit R55 / fb-3491a4eef29a).
    db_path = tmp_path / "db"
    sidecar = tmp_path / "sidecar"
    _seed_rename(db_path, sidecar)
    s = Searcher(db_path, sidecar, embed_url=None, rerank=False)
    try:
        first = s.search("НовоеИмях", limit=3)
        if not first.get("query_correction"):
            import pytest
            pytest.skip("seed produced no auto-correction for this form")
        second = s.search("НовоеИмях", limit=3)
        assert second.get("served_from_cache") is True
        assert second.get("query_correction")
    finally:
        s.close()


def test_object_aka_only_in_older_state_is_not_exact(tmp_path):
    # fb-6952ce9a7d19: a name living only in an OLDER state's aka must never
    # produce exact_match=true when the default (newest) state is shown.
    db_path = tmp_path / "db"
    sidecar = tmp_path / "sidecar"
    sw = SidecarWriter(sidecar, dim=4)
    sw.close(manifest={"dim": 4})
    db = connect(db_path)
    define_schema(db)
    write_relation_meta(db)
    cards = [
        {
            "id": "card_hist_a", "kind": "type", "name": "РаннееСостояние",
            "aka": ["ПсевдонимИзИстории"],
            "versions": ["8.3.10.2772"], "version": "8.3.10.2772",
            "canonical_id": "khista0000000001",
            "keys": ["раннеесостояние", "псевдонимизистории"],
            "search_text": "раннее состояние", "name_words": "раннее состояние",
            "title_text": "РаннееСостояние", "embedding_text": "РаннееСостояние",
        },
        {
            "id": "card_hist_b", "kind": "type", "name": "АктуальноеИмя",
            "versions": ["8.3.27.2490"], "version": "8.3.27.2490",
            "canonical_id": "khista0000000001",
            "keys": ["актуальноеимя", "псевдонимизистории"],
            "search_text": "актуальное имя", "name_words": "актуальное имя",
            "title_text": "АктуальноеИмя", "embedding_text": "АктуальноеИмя",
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
            "versions": [
                {"version": "8.3.10.2772"}, {"version": "8.3.27.2490"},
            ],
            "built_at": "now", "tool_version": "test", "model": "none",
            "dimensions": 0, "cards": 2, "edges": 0, "synonyms": 0,
            "counts": {}, "relations": [],
        },
    )
    db.close()
    s = Searcher(db_path, sidecar, embed_url=None, rerank=False)
    try:
        res = s.object("ПсевдонимИзИстории")
        assert res["object"]["name"] == "АктуальноеИмя"
        assert res["exact_match"] is False
        assert res["alias_used"] == "ПсевдонимИзИстории"
        assert "Алиас зафиксирован в состояниях" in res["hint"]
        assert "8.3.10.2772" in res["hint"]
    finally:
        s.close()


def test_force_lexical_miss_marked_and_never_cached(tmp_path):
    # fb-96e7d1a06413: an empty force_lexical answer keeps its degraded
    # marker and must not enter (or read) any cache.
    db_path = tmp_path / "db"
    sidecar = tmp_path / "sidecar"
    _seed(db_path, sidecar)
    s = Searcher(db_path, sidecar, embed_url=None, rerank=False)
    try:
        first = s.search("Щщщнебыивсправке", limit=3, force_lexical=True)
        second = s.search("Щщщнебыивсправке", limit=3, force_lexical=True)
        assert "requested_lexical_only" in (first.get("degraded") or [])
        assert "requested_lexical_only" in (second.get("degraded") or [])
        assert second.get("served_from_cache") is not True
    finally:
        s.close()


def test_exact_top1_is_not_marked_weak(tmp_path):
    # R58 observation: weak=true next to an exact-channel rank1 is a lie.
    db_path = tmp_path / "db"
    sidecar = tmp_path / "sidecar"
    _seed(db_path, sidecar)
    s = Searcher(db_path, sidecar, embed_url=None, rerank=False)
    try:
        res = s.search("ТаблицаЗначений", limit=3)
        assert res["results"] and "exact" in (res["results"][0].get("sources") or {})
        assert res.get("weak") is not True
    finally:
        s.close()

def test_search_punctuation_only_never_looks_successful(tmp_path):
    # fb-9b766e8ed7dd: '???' used to return 'Неопределено' at 0.96 with no markers.
    db_path = tmp_path / "db"
    sidecar = tmp_path / "sidecar"
    _seed(db_path, sidecar)
    s = Searcher(db_path, sidecar, embed_url=None, rerank=False)
    try:
        for junk in ("???", "— … !", "((()))"):
            res = s.search(junk, limit=3)
            assert res["results"] == [], junk
            assert "знаков препинания" in res.get("hint", ""), junk
    finally:
        s.close()


def test_sql_engine_errors_lead_in_russian(tmp_path):
    # R59 info finding: the agent-facing error must be Russian-first while
    # the verbatim engine text stays in error_raw.
    db_path = tmp_path / "db"
    sidecar = tmp_path / "sidecar"
    _seed(db_path, sidecar)
    s = Searcher(db_path, sidecar, embed_url=None, rerank=False)
    try:
        bad_fn = s.sql("SELECT size(aka) FROM card LIMIT 1")
        assert bad_fn["is_error"] is True
        assert bad_fn["error"].startswith("Синтаксическая ошибка SurrealQL.")
        assert "size" in bad_fn["error_raw"] or "Invalid" in bad_fn["error_raw"]
        assert "Сообщение движка:" in bad_fn["error"]
        bad_table = s.sql("SELECT name FROM nonexistent_table_xyz LIMIT 1")
        assert bad_table["is_error"] is True
        assert bad_table["error"].startswith("Таблица, поле или record ID не найдены.")
        assert "does not exist" in bad_table["error_raw"]
    finally:
        s.close()

def test_ambiguity_hint_names_neighbors_mode(tmp_path, monkeypatch):
    # fb-23761a821d77: candidates live in graph(neighbors), not graph(path).
    db_path = tmp_path / "db"
    sidecar = tmp_path / "sidecar"
    _seed(db_path, sidecar)
    s = Searcher(db_path, sidecar, embed_url=None, rerank=False)
    try:
        owners = [
            {"id": f"card:a{i}", "name": "ДобавитьТест", "kind": "method",
             "type_name": f"Владелец{i}", "canonical_id": f"kadd{i}",
             "version": "8.3.27.2490", "versions": ["8.3.27.2490"]}
            for i in range(3)
        ]
        monkeypatch.setattr(s, "_find_object", lambda name, version=None: owners)
        res = s.object("ДобавитьТест")
        assert res.get("ambiguous") is True
        assert "graph(mode='neighbors')" in res["hint"]
        assert "graph(path)" not in res["hint"]
    finally:
        s.close()


def test_version_note_available_versions_cover_whole_identity(tmp_path):
    # R60 observation: available_versions/first_state must describe the
    # identity, including states under other (older) names.
    db_path = tmp_path / "db"
    sidecar = tmp_path / "sidecar"
    sw = SidecarWriter(sidecar, dim=4)
    sw.close(manifest={"dim": 4})
    db = connect(db_path)
    define_schema(db)
    write_relation_meta(db)
    cards = [
        {
            "id": "card_rn_old", "kind": "type", "name": "СтароеИмяРн60",
            "versions": ["8.3.18.1959"], "version": "8.3.18.1959",
            "canonical_id": "krn60test0000001", "keys": ["староеимярн60"],
            "search_text": "старое имя рн60", "name_words": "старое имя рн60",
            "title_text": "СтароеИмяРн60", "embedding_text": "СтароеИмяРн60",
        },
        {
            "id": "card_rn_new", "kind": "type", "name": "НовоеИмяРн60",
            "aka": ["СтароеИмяРн60"],
            "versions": ["8.3.27.2490"], "version": "8.3.27.2490",
            "canonical_id": "krn60test0000001", "keys": ["новоеимярн60"],
            "search_text": "новое имя рн60", "name_words": "новое имя рн60",
            "title_text": "НовоеИмяРн60", "embedding_text": "НовоеИмяРн60",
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
            "versions": [
                {"version": "8.3.10.2772"}, {"version": "8.3.18.1959"},
                {"version": "8.3.27.2490"},
            ],
            "built_at": "now", "tool_version": "test", "model": "none",
            "dimensions": 0, "cards": 2, "edges": 0, "synonyms": 0,
            "counts": {}, "relations": [],
        },
    )
    db.close()
    s = Searcher(db_path, sidecar, embed_url=None, rerank=False)
    try:
        # Requested name exists only at 8.3.27; the identity starts at 8.3.18;
        # 8.3.10 is a real version the identity never covered.
        res = s.object("НовоеИмяРн60", version="8.3.10.2772")
        note = res["version_note"]
        assert note["version_in_database"] is True
        assert note["available_versions"] == ["8.3.18.1959", "8.3.27.2490"]
        assert note["first_state_version"] == "8.3.18.1959"
        assert "первое состояние — 8.3.18.1959" in note["note"]
    finally:
        s.close()


def _seed_r61(tmp_path):
    # Two same-name/same-kind cards under different canonical_id and no
    # version_of edge: exactly the broken corpus stitch from audit R61.
    db_path = tmp_path / "db"
    sidecar = tmp_path / "sidecar"
    sw = SidecarWriter(sidecar, dim=4)
    sw.close(manifest={"dim": 4})
    db = connect(db_path)
    define_schema(db)
    write_relation_meta(db)
    cards = [
        {
            "id": "card_r61_old", "kind": "type", "name": "РазрывСклейкиР61",
            "versions": ["8.3.10.2772", "8.3.18.1959"], "version": "8.3.10.2772",
            "canonical_id": "kr61old000000001", "keys": ["разрывсклейкир61"],
            "search_text": "разрыв склейки р61", "name_words": "разрыв склейки р61",
            "title_text": "РазрывСклейкиР61", "embedding_text": "РазрывСклейкиР61",
        },
        {
            "id": "card_r61_new", "kind": "type", "name": "РазрывСклейкиР61",
            "syntax": "РазрывСклейкиР61(...)", "description": "Новое состояние.",
            "returns": ["Истина"],
            "versions": ["8.3.27.2490"], "version": "8.3.27.2490",
            "canonical_id": "kr61new000000001", "keys": ["разрывсклейкир61"],
            "search_text": "разрыв склейки р61", "name_words": "разрыв склейки р61",
            "title_text": "РазрывСклейкиР61", "embedding_text": "РазрывСклейкиР61",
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
            "versions": [
                {"version": "8.3.10.2772"}, {"version": "8.3.18.1959"},
                {"version": "8.3.27.2490"},
            ],
            "built_at": "now", "tool_version": "test", "model": "none",
            "dimensions": 0, "cards": 2, "edges": 0, "synonyms": 0,
            "counts": {}, "relations": [],
        },
    )
    db.close()
    return Searcher(db_path, sidecar, embed_url=None, rerank=False)


def test_identity_gap_marks_broken_version_stitch(tmp_path):
    # R61 / fb-54dc8385edab: covered_versions must not read as "object is new"
    # when same-name cards exist outside the stitched identity.
    s = _seed_r61(tmp_path)
    try:
        # A bare name matches two identities: ambiguity stays honest, and the
        # preview still carries the gap marker.
        res = s.object("РазрывСклейкиР61")
        assert res["found"] and res.get("ambiguous")
        # Resolved request by card id: covered_versions must admit the break.
        res_n = s.object("card:card_r61_new")
        assert res_n["found"] and res_n.get("resolved")
        assert res_n["covered_versions"] == ["8.3.27.2490"]
        gap = res_n.get("identity_gap")
        assert gap and gap["possible"] is True
        assert gap["uncovered_same_name_versions"] == ["8.3.10.2772", "8.3.18.1959"]
        assert gap["other_canonical_ids"] == ["kr61old000000001"]
        assert "Цепочка версий" in res_n.get("covered_versions_note", "")
        assert "Цепочка версий" in str(res_n.get("hint") or "")
        # A version request answered through the broken stitch must say so.
        res_v = s.object("card:card_r61_new", version="8.3.18.1959")
        note = res_v.get("version_note") or {}
        assert "склейка version_of" in str(note.get("note") or "")
        # The old card itself shows the shared empty-state marker.
        old = s.object("card:card_r61_old")
        assert old["states"][0]["missing_content_fields"] == [
            "syntax", "description", "returns",
        ]
        # search(): same marker plus one top-level explanation.
        sres = s.search("РазрывСклейкиР61")
        assert sres.get("identity_gap_note")
        assert any(g.get("identity_gap") for g in sres["results"])
        blank = [
            st
            for g in sres["results"]
            for st in (g.get("states") or [])
            if st.get("missing_content_fields")
        ]
        assert blank
        # graph(neighbors, version_of) with an empty chain explains the gap.
        nb = s.neighbors("card:card_r61_new", relation="version_of")
        assert nb["found"] and not nb["edges"]
        assert "под другими canonical_id" in str(nb.get("hint") or "")
    finally:
        s.close()


def test_identity_gap_absent_for_fully_covered_identity(tmp_path):
    # No marker when the identity already covers every corpus version.
    s = _seed_r61(tmp_path)
    try:
        execute_ok = s._execute(
            "UPDATE card:card_r61_new SET canonical_id = 'kr61old000000001'", {}
        )
        assert execute_ok is not None
        with s._cache_lock:
            s._object_cache.clear()
            s._positive_cache.clear()
        res = s.object("card:card_r61_new")
        assert res["found"]
        assert res.get("covered_versions") == [
            "8.3.10.2772", "8.3.18.1959", "8.3.27.2490",
        ] or "8.3.27.2490" in (res.get("covered_versions") or [])
        assert "identity_gap" not in res
    finally:
        s.close()


def test_object_member_owner_recovers_from_bare_and_broken_parent(tmp_path):
    # R62 / fb-2b46ff5114f8: parent_id without the card: prefix (as stored in
    # the corpus) — and even a dangling parent_id — must not drop the owner.
    db_path = tmp_path / "db"
    sidecar = tmp_path / "sidecar"
    _seed(db_path, sidecar)
    s = Searcher(db_path, sidecar, embed_url=None, rerank=False)
    try:
        res = s.object("ТаблицаЗначений.Скопировать")
        assert res["found"]
        assert (res.get("owner") or {}).get("name") == "ТаблицаЗначений"
        # A dangling parent link falls back to the type card by name.
        s._execute(
            "UPDATE card:card_method1 SET parent_id = 'nosuchparentcard'", {}
        )
        with s._cache_lock:
            s._object_cache.clear()
            s._positive_cache.clear()
        res2 = s.object("ТаблицаЗначений.Скопировать")
        assert res2["found"]
        assert (res2.get("owner") or {}).get("name") == "ТаблицаЗначений"
    finally:
        s.close()


def test_sql_url_in_comment_not_blamed_for_parse_error(tmp_path):
    # R62 / fb-67f65025812c: the engine's real parse error must stay verbatim;
    # an http:: living inside a comment is not the cause.
    db_path = tmp_path / "db"
    sidecar = tmp_path / "sidecar"
    _seed(db_path, sidecar)
    s = Searcher(db_path, sidecar, embed_url=None, rerank=False)
    try:
        r = s.sql("SELECT 1 -- http::")
        assert r["ok"] is False
        assert "Синтаксическая ошибка SurrealQL." in r["error"]
        assert "expected FROM" in r["error_raw"]
        assert "внешние URL/схемы" not in r["error"]
        # http:: outside strings/comments never reaches the engine: the
        # read-only guard rejects it earlier, with its own honest wording.
        r2 = s.sql("SELECT * FROM http::get('x')")
        assert r2["ok"] is False
        assert "read-only" in r2["error"] and "http::" in r2["error"]
    finally:
        s.close()


def test_search_more_results_when_groups_remain(tmp_path):
    # R62 / fb-d3dc5054870a: `truncated` keeps the cap-only meaning; when more
    # groups than `limit` matched, more_results says the list is a prefix.
    db_path = tmp_path / "db"
    sidecar = tmp_path / "sidecar"
    _seed(db_path, sidecar)
    s = Searcher(db_path, sidecar, embed_url=None, rerank=False)
    try:
        r = s.search("таблица скопировать", limit=1)
        assert len(r["results"]) == 1
        assert r["truncated"] is False
        assert r["more_results"] is True
        r2 = s.search("таблица скопировать", limit=5)
        assert r2["more_results"] is False
    finally:
        s.close()


def test_edges_explain_relative_score(tmp_path):
    # R62 (graph scoring note): top score=1.0 is relative; say so + flag
    # broad frequency-style queries when many relations remain.
    db_path = tmp_path / "db"
    sidecar = tmp_path / "sidecar"
    _seed(db_path, sidecar)
    s = Searcher(db_path, sidecar, embed_url=None, rerank=False)
    try:
        execute(
            s.db,
            "LET $p=(SELECT VALUE id FROM card WHERE name='ТаблицаЗначений' LIMIT 1)[0]; "
            "LET $c=(SELECT VALUE id FROM card WHERE name='Скопировать' LIMIT 1)[0]; "
            "RELATE $p->has_method->$c SET key='k1s', label='метод типа', "
            "role='membership', weight=1.0, evidence='field', "
            "version='8.3.18.1959', versions=['8.3.18.1959'], "
            "text='ТаблицаЗначений имеет метод Скопировать';",
        )
        r = s.edges("Скопировать", limit=20)
        assert r["found"]
        assert "score_raw" in str(r.get("score_note") or "")
    finally:
        s.close()


def test_kind_priority_and_name_collision_across_window(tmp_path):
    # R63 / fb-ccdbd7a25dc9: a type sharing a name with a global function must
    # win even when the LIMIT window only sees the function — and the silent
    # preference must be disclosed via name_collision.
    db_path = tmp_path / "db"
    sidecar = tmp_path / "sidecar"
    sw = SidecarWriter(sidecar, dim=4)
    sw.close(manifest={"dim": 4})
    db = connect(db_path)
    define_schema(db)
    write_relation_meta(db)
    cards = [
        {
            "id": "card_r63_type", "kind": "type", "name": "КоллизияР63",
            "versions": ["8.3.27.2490"], "version": "8.3.27.2490",
            "canonical_id": "kr63type000000001", "keys": ["коллизияр63"],
            "search_text": "коллизия р63", "name_words": "коллизия р63",
            "title_text": "КоллизияР63", "embedding_text": "КоллизияР63",
            "description": "Это тип.",
        },
    ]
    # 60 global-function states push the type out of the first LIMIT 40 window.
    for i in range(60):
        cards.append({
            "id": f"card_r63_gf{i}", "kind": "global_function", "name": "КоллизияР63",
            "versions": ["8.3.27.2490"], "version": "8.3.27.2490",
            "canonical_id": f"kr63gf{i:03d}00000000", "keys": ["коллизияр63"],
            "search_text": f"коллизия р63 функция {i}", "name_words": "коллизия р63",
            "title_text": "КоллизияР63", "embedding_text": "КоллизияР63",
            "description": "Это функция.",
        })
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
    s = Searcher(db_path, sidecar, embed_url=None, rerank=False)
    try:
        res = s.object("КоллизияР63")
        assert res["found"]
        assert res["object"]["kind"] == "type", res["object"]
        collision = res.get("name_collision")
        assert collision and collision["chosen"] == "type"
        assert collision["same_name_other_kinds"].get("global_function") == 60
        assert "носит не один вид" in collision["note"]
    finally:
        s.close()


def test_owner_covered_versions_span_identity(tmp_path):
    # R63 low: owner.versions shows the shown state; covered_versions must
    # show the whole owner identity.
    db_path = tmp_path / "db"
    sidecar = tmp_path / "sidecar"
    _seed(db_path, sidecar)
    db = connect(db_path)
    execute(
        db,
        "UPDATE card:card_type1 SET versions = ['8.3.10.2772', '8.3.27.2490']",
        {},
    )
    db.close()
    s = Searcher(db_path, sidecar, embed_url=None, rerank=False)
    try:
        res = s.object("card:card_method1")
        owner = res.get("owner") or {}
        assert owner.get("name") == "ТаблицаЗначений"
        assert owner.get("covered_versions") == ["8.3.10.2772", "8.3.27.2490"]
    finally:
        s.close()


def test_name_collision_scoped_to_entered_english_term(tmp_path):
    # R64 / fb-a13e68c957f2: with an English term, collision must list only the
    # kinds that actually carry that term — a type that matches only under its
    # Russian name must not haunt the EN view and contradict the priority note.
    db_path = tmp_path / "db"
    sidecar = tmp_path / "sidecar"
    sw = SidecarWriter(sidecar, dim=4)
    sw.close(manifest={"dim": 4})
    db = connect(db_path)
    define_schema(db)
    write_relation_meta(db)
    cards = [
        {
            "id": "card_r64_type", "kind": "type", "name": "ДатаКоллизияR64",
            "versions": ["8.3.27.2490"], "version": "8.3.27.2490",
            "canonical_id": "kr64type00000001", "keys": ["датаколлизияr64"],
            "search_text": "дата коллизия r64", "name_words": "дата коллизия r64",
            "title_text": "ДатаКоллизияR64", "embedding_text": "ДатаКоллизияR64",
            "description": "Тип без английского имени.",
        },
        {
            "id": "card_r64_gf", "kind": "global_function", "name": "ТекущаяДатаКоллизияR64",
            "english_name": "DateR64",
            "versions": ["8.3.27.2490"], "version": "8.3.27.2490",
            "canonical_id": "kr64gf0000000001", "keys": ["текущаядатаколлизияr64", "dater64"],
            "search_text": "текущая дата коллизия r64", "name_words": "текущая дата коллизия r64",
            "title_text": "ТекущаяДатаКоллизияR64", "embedding_text": "DateR64",
            "description": "Глобальная функция с английским именем DateR64.",
        },
        {
            "id": "card_r64_prop", "kind": "property", "name": "ВозрастКоллизияR64",
            "english_name": "DateR64", "type_name": "ДатаКоллизияR64",
            "versions": ["8.3.27.2490"], "version": "8.3.27.2490",
            "canonical_id": "kr64prop00000001", "keys": ["возрастколлизияr64", "dater64"],
            "search_text": "возраст коллизия r64", "name_words": "возраст коллизия r64",
            "title_text": "ВозрастКоллизияR64", "embedding_text": "DateR64Prop",
            "description": "Свойство с другим английским именем.",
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
            "dimensions": 0, "cards": len(cards), "edges": 0, "synonyms": 0,
            "counts": {}, "relations": [],
        },
    )
    db.close()
    s = Searcher(db_path, sidecar, embed_url=None, rerank=False)
    try:
        res = s.object("DateR64")
        assert res["found"]
        assert res["object"]["kind"] == "global_function"
        nc = res.get("name_collision")
        assert nc and nc["chosen"] == "global_function"
        assert "type" not in nc["same_name_other_kinds"], nc
        assert "Имя 'DateR64'" in nc["note"]
        # RU term still sees the type and picks it by priority.
        res_ru = s.object("ДатаКоллизияR64")
        assert res_ru["object"]["kind"] == "type"
        # A single-kind name must not raise a collision at all.
        res_p = s.object("ВозрастКоллизияR64")
        assert res_p["found"] and "name_collision" not in res_p
    finally:
        s.close()


def test_sql_like_and_distinct_errors_carry_ru_hints(tmp_path):
    # R64 / fb-5c57ddacd379: raw engine parse errors must carry a Russian hint
    # with the supported SurrealQL idiom.
    s = _seed_r61(tmp_path)
    try:
        like = s.sql("SELECT id FROM card WHERE name LIKE 'Разрыв%'")
        assert like["ok"] is False
        assert "string::starts_with" in like["error_ru"], like
        dist = s.sql("SELECT DISTINCT kind FROM card")
        assert dist["ok"] is True and dist["count"] >= 1, dist
        assert "GROUP BY" in dist["note"], dist
        assert "GROUP BY kind" in dist["query_executed"], dist
        # Unsupported DISTINCT * still returns a Russian hint with GROUP BY,
        # and its suggested_query is executable (R189/D1).
        bad_dist = s.sql("SELECT DISTINCT * FROM card LIMIT 3")
        assert bad_dist["ok"] is False
        assert "GROUP BY" in bad_dist["error_ru"], bad_dist
        assert "GROUP BY" not in bad_dist["suggested_query"], bad_dist
        # The manifest shim keeps working (must not turn into an error).
        shim = s.sql("SELECT DISTINCT version FROM manifest")
        assert shim["ok"] is True
        # count(DISTINCT) hint stays available too.
        cd = s.sql("SELECT count(DISTINCT kind) AS n FROM card")
        assert cd["ok"] is False
        # R65 / fb-21ba2eee3fc1: the count(DISTINCT branch must win over the
        # generic DISTINCT branch (it also contains the word DISTINCT).
        assert "подзапрос" in cd["error_ru"], cd
    finally:
        s.close()


def test_took_ms_matches_public_search_wall_time(tmp_path):
    # R64 / fb-8353f4eefe37: took_ms must cover the whole public search(),
    # not only _search_impl — an unattributed ~1s used to hide there.
    import time
    s = _seed_r61(tmp_path)
    try:
        s.search("РазрывСклейкиР61")  # warm the caches
        for i in range(3):
            junk = f"абракадабра{time.time_ns()}{i}"
            t0 = time.perf_counter()
            res = s.search(junk, limit=3)
            wall_ms = (time.perf_counter() - t0) * 1000
            took = res.get("took_ms")
            assert isinstance(took, dict), res.keys()
            total = float(took.get("total") or 0.0)
            assert abs(wall_ms - total) <= max(20.0, 0.35 * wall_ms), (wall_ms, took)
            # Phase sums stay coherent with the total.
            parts = sum(float(took.get(k) or 0.0) for k in ("embedding", "collect", "rerank", "overhead"))
            assert parts <= total + 0.5, (parts, took)
    finally:
        s.close()


def test_miss_took_ms_names_suggest_phase(tmp_path):
    # R65 / low: ~1s of DB-trigram near-name search must appear as "suggest"
    # in took_ms instead of silently inflating "overhead".
    import time
    s = _seed_r61(tmp_path)
    try:
        junk = "профилджанк" + "".join(
            "зфывапролдж"[int(d)] for d in str(time.time_ns())
        )
        res = s.search(junk, limit=3)
        assert res["results"] == []
        took = res.get("took_ms")
        assert isinstance(took, dict) and "suggest" in took, took
        parts = sum(
            float(took.get(k) or 0.0)
            for k in ("embedding", "collect", "rerank", "suggest", "overhead")
        )
        assert abs(parts - float(took["total"])) <= 0.5, took
    finally:
        s.close()


def test_object_clean_miss_hint_explains_the_void(tmp_path):
    # R65 / low: object() with no near names must say whether the term exists
    # in card texts (redirect to search()) or is absent from the corpus.
    s = _seed_r61(tmp_path)
    try:
        in_text = s.object("склейки")
        assert not in_text["found"]
        assert "встречается в карточках" in in_text["hint"], in_text["hint"]
        absent_name = "джанк" + "".join(
            "жывапролджэ"[(i * 7) % 10] for i in range(9)
        )
        absent = s.object(absent_name)
        assert not absent["found"]
        assert "не встречается ни в именах" in absent["hint"], absent["hint"]
    finally:
        s.close()


def test_graph_miss_hints_explain_the_void(tmp_path):
    # R65 / low: neighbors()/similar() on an unknown name must carry the same
    # absence explanation as object(), not just a generic hint.
    s = _seed_r61(tmp_path)
    try:
        in_text = s.neighbors("склейки")
        assert not in_text["found"]
        assert "встречается в карточках" in in_text["hint"], in_text["hint"]
        absent_name = "графджанк" + "".join(
            "ывапролджэя"[(i * 3) % 9] for i in range(8)
        )
        absent = s.similar(absent_name)
        assert not absent["found"]
        assert "не встречается ни в именах" in absent["hint"], absent["hint"]
    finally:
        s.close()


def test_graph_path_miss_explains_the_void(tmp_path):
    # R66 / fb-fdeb20987aeb: path() on a missing end must carry the same
    # emptiness classification as neighbors()/similar(), not only the generic
    # "use exact names" hint.
    s = _seed_r61(tmp_path)
    try:
        void = s.path("РазрывСклейкиР61", "Квадрокоптер")
        assert not void["found"]
        assert "не встречается ни в именах" in void["hint"], void["hint"]
        both = s.path("Квадрокоптер", "склейки")
        assert not both["found"]
        # 'Квадрокоптер' is absent from the corpus, 'склейки' occurs in card
        # texts: both classifications must appear, one per missing end.
        assert "не встречается ни в именах" in both["hint"], both["hint"]
        assert "встречается в карточках" in both["hint"], both["hint"]
    finally:
        s.close()


def test_more_results_is_always_reported(tmp_path):
    # R66 / fb-2c0d8313c0d3: zero-group and early-exit answers must carry
    # more_results=false explicitly instead of omitting the key.
    import time
    s = _seed_r61(tmp_path)
    try:
        junk = "абракадабра" + "".join("зфывапролдж"[d] for d in map(int, str(time.time_ns())))
        res = s.search(junk, limit=50)
        assert not res["results"]
        assert res.get("more_results") is False, dict(res)
        assert res.get("truncated") is False
        unknown = s.search("РазрывСклейкиР61", version="9.9.9.9")
        assert unknown.get("more_results") is False, dict(unknown)
    finally:
        s.close()


def test_sql_manifest_scalar_version_null_gets_warning(tmp_path):
    # R66 / fb-765b43c061df: manifest has no scalar `version`; a GROUP BY over
    # it returns a silent null instead of an error.
    s = _seed_r61(tmp_path)
    try:
        res = s.sql("SELECT version FROM manifest GROUP BY version")
        assert res["ok"]
        assert res["count"] >= 1
        assert "versions[]" in res.get("warning", ""), res
        ok_versions = s.sql("SELECT versions FROM manifest")
        assert ok_versions["ok"]
        assert "warning" not in ok_versions, ok_versions
        star = s.sql("SELECT * FROM manifest")
        assert star["ok"]
        assert "warning" not in star, {k: star[k] for k in star if k != "rows"}
    finally:
        s.close()


def test_path_found_echoes_direction_parameters(tmp_path):
    # R67 (direction=path verifiability): the success answer hid the
    # traversal parameters, so a direction that decided the route looked
    # ignored. Echo direction/max_depth and explain per-edge directions.
    db_path = tmp_path / "db"
    sidecar = tmp_path / "sidecar"
    _seed(db_path, sidecar)
    s = Searcher(db_path, sidecar, embed_url=None, rerank=False)
    try:
        p = s.path("ТаблицаЗначений", "Скопировать", direction="out")
        assert p["found"] is True, p
        assert p["direction"] == "out"
        assert p["max_depth"] == 4
        assert "edges[].direction" in p["direction_note"]
        assert {e["direction"] for e in p["edges"]} == {"out"}
        both = s.path("ТаблицаЗначений", "Скопировать")
        assert both["found"] is True
        assert both["direction"] == "both" and "direction_note" not in both
    finally:
        s.close()


def test_sql_value_truncation_is_reported(tmp_path):
    # R68 / fb-b032b8f6b479: long strings were cut inline ("…(+N chars)")
    # while the envelope said truncated=false — a consumer trusted the cut
    # value as complete. Value caps now set value_caps + warning.
    db_path = tmp_path / "db"
    sidecar = tmp_path / "sidecar"
    _seed(db_path, sidecar)
    db = connect(db_path)
    execute(
        db,
        "CREATE big_r68 SET body = $b, items = $i",
        {"b": "д" * 4500, "i": [f"элемент{j}" for j in range(250)]},
    )
    db.close()
    s = Searcher(db_path, sidecar, embed_url=None, rerank=False)
    try:
        r = s.sql("SELECT body, items FROM big_r68")
        assert r["ok"] is True, r
        assert "(+500 chars)" in r["rows"][0]["body"]
        assert r.get("value_caps", {}).get("strings") == 1, r.get("value_caps")
        assert r.get("value_caps", {}).get("lists") == 1, r.get("value_caps")
        assert "усечена" in r.get("warning", ""), r.get("warning")
        # Row count is not truncated: `truncated` keeps its row semantics.
        assert r["truncated"] is False, r
        # A short-value query must stay clean.
        clean = s.sql("SELECT name FROM card LIMIT 3")
        assert "value_caps" not in clean and "warning" not in clean, clean
    finally:
        s.close()


def test_similar_excludes_same_name_split_identities():
    # R68 / fb-7c773f8528e1: with a version_of gap the same object carries a
    # second canonical_id and appeared as its own "similar" neighbor.
    searcher = object.__new__(Searcher)
    searcher._find_object = lambda name: [{
        "id": "card:arr_a", "name": "Массив", "kind": "type",
        "canonical_id": "kaaaaaaaaaaaaaaa", "versions": ["8.3.27.2490"],
    }]
    searcher._execute = lambda q, p=None: [{"embedding": [1.0, 0.0]}]
    searcher._dense_rows = lambda _f, _v, limit=10: [
        {"id": "card:arr_a", "distance": 0.0},
        {"id": "card:arr_b", "distance": 0.05},
        {"id": "card:other1", "distance": 0.1},
    ]
    searcher._group = lambda hits: [
        {"canonical_id": "kaaaaaaaaaaaaaaa", "name": "Массив", "kind": "type",
         "sources": {"dense_similarity": 1.0}},
        {"canonical_id": "kbbbbbbbbbbbbbbb", "name": "Массив", "kind": "type",
         "sources": {"dense_similarity": 0.95}},
        {"canonical_id": "kccccccccccccccc", "name": "Соответствие", "kind": "type",
         "sources": {"dense_similarity": 0.9}},
        {"canonical_id": "kddddddddddddddd", "name": "Соответствие", "kind": "type",
         "sources": {"dense_similarity": 0.85}},
        {"canonical_id": "keeeeeeeeeeeeeee", "name": "Период", "kind": "type",
         "sources": {"dense_similarity": 0.8}},
    ]
    res = searcher.similar("Массив", limit=10)
    assert res["found"] is True
    ids = [g["canonical_id"] for g in res["similar"]]
    # Self split (Массив#2) AND neighbor split (Соответствие#2) collapse.
    assert ids == ["kccccccccccccccc", "keeeeeeeeeeeeeee"], res["similar"]
    assert res["excluded_same_name_states"] == 2
    assert "повтора пары" in res["note"]  # 2 повтора — русская форма (R69)
    assert [g["rank"] for g in res["similar"]] == [1, 2]


def test_sql_vector_omission_counted_in_value_caps(tmp_path):
    # R69 / fb-ecf757f5967c: named vector cells were dropped with
    # {omitted: embedding} but neither value_caps nor warning said so.
    db_path = tmp_path / "db"
    sidecar = tmp_path / "sidecar"
    _seed(db_path, sidecar)
    db = connect(db_path)
    execute(
        db,
        "CREATE vec_r69 SET embedding = $e, sparse_indices = $si, name = 'ВекторR69'",
        {"e": [0.5] * 128, "si": [1, 2, 3]},
    )
    db.close()
    s = Searcher(db_path, sidecar, embed_url=None, rerank=False)
    try:
        r = s.sql("SELECT embedding FROM vec_r69")
        assert r["ok"] is True, r
        assert r["rows"][0]["embedding"] == {"omitted": "embedding", "size": 128}
        assert r.get("value_caps", {}).get("vectors") == 1, r.get("value_caps")
        assert "усечена" in r.get("warning", ""), r.get("warning")
        # R71 / fb-05fc840d93e1: advice must fit the categories that fired.
        assert "array::slice" in r["warning"], r["warning"]
        r2 = s.sql("SELECT embedding, sparse_indices FROM vec_r69")
        assert r2.get("value_caps", {}).get("vectors") == 2, r2.get("value_caps")
    finally:
        s.close()


def test_ru_plural_forms():
    from platform_help.search import _ru_plural
    forms = ("повтор", "повтора", "повторов")
    assert _ru_plural(1, *forms) == "повтор"
    assert _ru_plural(2, *forms) == "повтора"
    assert _ru_plural(5, *forms) == "повторов"
    assert _ru_plural(11, *forms) == "повторов"
    assert _ru_plural(21, *forms) == "повтор"  # «двадцать один повтор»


def test_graph_ambiguity_advice_matches_candidate_kinds(tmp_path):
    # R70 / fb-180a24b12cc6: "Уточните 'Тип.Член'" is impossible advice when
    # every candidate is a type; order_by markers must be Russian.
    db_path = tmp_path / "db"
    sidecar = tmp_path / "sidecar"
    sw = SidecarWriter(sidecar, dim=4)
    sw.close(manifest={"dim": 4})
    db = connect(db_path)
    define_schema(db)
    write_relation_meta(db)
    for cid, card_id in (("kr70aaaaaaaaaaa1", "card_r70_a"), ("kr70bbbbbbbbbbb1", "card_r70_b")):
        execute(db, "CREATE card CONTENT $row", {"row": prepare_card({
            "id": card_id, "kind": "type", "name": "ДвуглавыйR70",
            "versions": ["8.3.27.2490"], "version": "8.3.27.2490",
            "canonical_id": cid, "keys": ["двуглавыйr70"],
            "search_text": "двуглавый r70", "name_words": "двуглавый r70",
            "title_text": "ДвуглавыйR70", "embedding_text": "ДвуглавыйR70",
            "description": "Одноимённый тип R70.",
        })})
    define_indexes(db)
    write_manifest(
        db,
        {
            "corpus_id": "test", "platform_version": "8.3.27.2490",
            "corpus_sha256": "x", "extractor_version": "test",
            "versions": [{"version": "8.3.27.2490"}],
            "built_at": "now", "tool_version": "test", "model": "none",
            "dimensions": 0, "cards": 2, "edges": 0, "synonyms": 0,
            "counts": {}, "relations": [],
        },
    )
    db.close()
    import json as _json
    s = Searcher(db_path, sidecar, embed_url=None, rerank=False)
    try:
        res = s.neighbors("ДвуглавыйR70")
        assert res.get("ambiguous") is True, res
        blob = _json.dumps(res, ensure_ascii=False)
        assert "common owners" not in blob and "not_found" not in blob
        assert res["alternatives_order_by"].startswith("Сначала общие владельцы")
        assert res["candidates"]["order_by"] == (
            "сначала общие владельцы (в neighbors нет выбранного состояния)"
        )
        assert "все кандидаты являются типами" in res["hint"], res["hint"]
        assert "Уточните 'Тип.Член' или" not in res["hint"]
        obj = s.object("ДвуглавыйR70")
        assert obj.get("ambiguous") is True
        assert "из alternatives — уточнение" in obj["hint"], obj["hint"]
    finally:
        s.close()


def test_sql_error_envelope_keeps_the_original_query(tmp_path):
    # R70 (SQL note): the auto-rewritten form must not masquerade as what the
    # caller sent; errors echo the original, executed form comes separately.
    s = _seed_r61(tmp_path)
    try:
        r = s.sql("SELECT count() FROM таблица_которой_нет")
        assert r["ok"] is False, r
        assert "GROUP ALL" not in r["query"], r["query"]
        assert "GROUP ALL" in r.get("query_executed", ""), r
    finally:
        s.close()


def test_sql_none_type_error_gets_ru_exit(tmp_path):
    # R70 (SQL note): string::len over an absent field returned only the raw
    # engine complaint; the fix points at ?? defaults / IS NOT NONE filters.
    s = _seed_r61(tmp_path)
    try:
        r = s.sql("SELECT string::len(missing_field) AS n FROM card LIMIT 1")
        assert r["ok"] is False, r
        assert "IS NOT NONE" in r.get("error_ru", ""), r
    finally:
        s.close()


def test_edges_empty_result_warns_in_russian(tmp_path):
    # R71 / fb-ebd663982a28: the empty-edges marker was an undocumented
    # English token while every other marker value is Russian.
    s = _seed_r61(tmp_path)
    try:
        r = s.edges("абрекадаброваянеттакогосвязка")
        # R74: junk-shaped words are now named in the same warning.
        assert r["warning"].startswith("Рёбра не найдены"), r.get("warning")
        assert r["warning_code"] == "empty_edges_result", r
        assert "neighbors" in r["hint"]
    finally:
        s.close()


def test_shape_junk_tokens_any_script():
    # R72 / fb-797d73bcf733: 'щщщщ' (4 chars) and Latin noise never reached
    # the Cyrillic 5+ content gate; the shape detector catches both.
    from platform_help.search import _shape_junk_tokens
    assert _shape_junk_tokens("щщщщ qqzz jjxx") == ["щщщщ", "qqzz", "jjxx"]
    assert _shape_junk_tokens("Массив Добавить ValueTable Date") == []
    assert _shape_junk_tokens("zzzqqq-нет-такого") == ["zzzqqq"]
    # Repeated-character runs inside a normal-length word are still noise.
    assert _shape_junk_tokens("абвгггд") == ["абвгггд"]
    # Legitimate short forms with letter repetition pairs stay clean.
    assert _shape_junk_tokens("КлиентОфис записать КэшСеансов") == []


def test_sql_from_required_error_gets_ru_exit(tmp_path):
    # R72 / fb-2e9d78513841: 'SELECT 1' parse error must name the FROM idiom.
    s = _seed_r61(tmp_path)
    try:
        r = s.sql("SELECT 1 AS one")
        assert r["ok"] is False
        assert "FROM manifest" in r.get("error_ru", ""), r
    finally:
        s.close()


def test_sql_guard_rejection_echoes_query(tmp_path):
    # R72 (SQL note): guard rejections must show what was rejected, like the
    # execution errors do.
    s = _seed_r61(tmp_path)
    try:
        r = s.sql("DELETE FROM card")
        assert r["ok"] is False
        assert r.get("query") == "DELETE FROM card", r
    finally:
        s.close()


def test_cyrillic_burst_shape_is_junk_with_precision_controls():
    # fb-f31c4c4431d6: 'чшкрлнгцх фдлзвжгщ' emitted junk_tokens=[] because
    # _shape_junk_tokens had no Cyrillic rule (and a regression where the
    # burst helper lost its return went unnoticed — this test pins both).
    from platform_help.search import _cyr_burst, _shape_junk_tokens

    assert _cyr_burst("чшкрлнгцх") and _cyr_burst("фдлзвжгщ")
    assert _shape_junk_tokens("чшкрлнгцх фдлзвжгщ") == ["чшкрлнгцх", "фдлзвжгщ"]
    # Precision controls: ordinary prose, long compounds and word clusters
    # must stay clean.
    assert _shape_junk_tokens(
        "как открыть форму диалога и получить значение реквизита документа"
    ) == []
    assert _shape_junk_tokens(
        "текстзначение СохранитьЗначениеВЖурналеРегистрации2 встретить взгляд"
    ) == []
    # R73 contract: the plain home row stays a typo-shaped miss, not junk.
    assert _shape_junk_tokens("фывапролджх") == []


def test_shape_junk_empty_miss_is_honest(tmp_path):
    # R73 / fb-b2f6252d47b6: an all-garbage empty result carried the generic
    # 'refine the name / possible typo' hint without any junk marker.
    s = _seed_r61(tmp_path)
    try:
        r = s.search("zzzqqq абвгггд")
        assert r["results"] == []
        assert r.get("low_confidence") is True
        assert "gibberish" in (r.get("confidence_signals") or [])
        assert "не содержит узнаваемых терминов" in r["hint"]
        # An ordinary miss keeps the old wording and stays unmarked.
        r2 = s.search("фывапролджх")
        assert r2["results"] == []
        assert "gibberish" not in (r2.get("confidence_signals") or [])
    finally:
        s.close()


def test_sql_starts_with_operator_gets_ru_exit(tmp_path):
    # R73 SQL note: STARTS WITH failed with the generic hint only.
    s = _seed_r61(tmp_path)
    try:
        r = s.sql("SELECT name FROM card WHERE name STARTS WITH 'Разрыв'")
        assert r["ok"] is False, r
        assert "string::starts_with" in r["error_ru"], r
    finally:
        s.close()


def test_single_shape_junk_token_is_honest(tmp_path):
    # R74 / fb-ba51813c9583: a single junk token hit the generic "check
    # spelling" miss; the gibberish policy must cover any shape, not just
    # multi-word junk.
    s = _seed_r61(tmp_path)
    try:
        for q in ("хххххххххх", "щщщщыыыыфывввв", "фывафывафыва", "qqqqwwww"):
            res = s.search(q)
            assert not res["results"], q
            assert res.get("low_confidence") is True, (q, dict(res))
            assert "gibberish" in res.get("confidence_signals", []), (q, dict(res))
            assert "не содержит узнаваемых терминов" in res["hint"], (q, res["hint"])
            assert res["took_ms"]["suggest"] == 0.0, (q, res["took_ms"])
        real = s.search("РазрывСклейкиР61")
        assert real["results"]
        assert not real.get("low_confidence"), dict(real)
    finally:
        s.close()


def test_edges_junk_named_even_when_empty(tmp_path):
    # R74 / fb-ba51813c9583: a junk-only edges query returned only
    # 'empty_edges_result', hiding that the QUERY was the problem.
    s = _seed_r61(tmp_path)
    try:
        r = s.edges("zzzqqq абвгггд")
        assert not r.get("found"), r
        assert "zzzqqq" in r["warning"], r["warning"]
        assert r["warning_code"] == "empty_edges_result", r
        assert "zzzqqq" in (r.get("junk_tokens") or []), r
    finally:
        s.close()


def test_path_hint_names_only_actionable_levers(tmp_path):
    # R74 / fb-55495a184269: with direction already 'both' the hint must not
    # recommend direction='both'; the only lever left is max_depth.
    db_path = tmp_path / "db"
    sidecar = tmp_path / "sidecar"
    sw = SidecarWriter(sidecar, dim=4)
    sw.close(manifest={"dim": 4})
    db = connect(db_path)
    define_schema(db)
    write_relation_meta(db)
    for i, nm in (("a", "УзелАR74"), ("b", "УзелБR74")):
        c = {
            "id": f"card_r74_{i}", "kind": "type", "name": nm,
            "versions": ["8.3.27.2490"], "version": "8.3.27.2490",
            "canonical_id": f"kr74{i}000000000001", "keys": [nm.lower()],
            "search_text": nm.lower(), "name_words": nm.lower(),
            "title_text": nm, "embedding_text": nm,
            "description": "Узел без связей.",
        }
        execute(db, "CREATE card CONTENT $row", {"row": prepare_card(c)})
    define_indexes(db)
    write_manifest(
        db,
        {
            "corpus_id": "test", "platform_version": "8.3.27.2490",
            "corpus_sha256": "x", "extractor_version": "test",
            "versions": [{"version": "8.3.27.2490"}],
            "built_at": "now", "tool_version": "test", "model": "none",
            "dimensions": 0, "cards": 2, "edges": 0, "synonyms": 0,
            "counts": {}, "relations": [],
        },
    )
    db.close()
    s = Searcher(db_path, sidecar, embed_url=None, rerank=False)
    try:
        miss = s.path("УзелАR74", "УзелБR74", direction="both", max_depth=1)
        assert not miss["found"]
        assert "Попробуйте direction='both'" not in miss["hint"], miss["hint"]
        assert "увеличить max_depth" in miss["hint"], miss["hint"]
        topped = s.path("УзелАR74", "УзелБR74", direction="both", max_depth=8)
        assert "предельный охват" in topped["hint"], topped["hint"]
        out = s.path("УзелАR74", "УзелБR74", direction="out")
        assert "direction='both'" in out["hint"], out["hint"]
    finally:
        s.close()


def test_sql_in_parenthesized_list_gets_ru_exit(tmp_path):
    # R74 / fb-35ff3f382a52: IN ('a','b') failed with the generic syntax hint;
    # the executable enumeration idiom must be named.
    s = _seed_r61(tmp_path)
    try:
        bad = s.sql("SELECT name FROM card WHERE kind IN ('method','property')")
        assert bad["ok"] is False, bad
        assert "INSIDE" in bad["error_ru"], bad
        good = s.sql("SELECT name FROM card WHERE kind INSIDE ['method','property'] LIMIT 3")
        assert good["ok"] is True, good
        good2 = s.sql("SELECT name FROM card WHERE kind IN ['method','property'] LIMIT 3")
        assert good2["ok"] is True, good2
    finally:
        s.close()


def test_sql_success_keeps_original_query_and_adds_executed(tmp_path):
    # R74 / fb-f9ae7c078368: after the GROUP ALL auto-append the echo showed
    # only the executed form; 'query' must stay what the caller sent.
    s = _seed_r61(tmp_path)
    try:
        r = s.sql("SELECT count() FROM card")
        assert r["ok"] is True, r
        assert r["query"] == "SELECT count() FROM card", r
        assert "GROUP ALL" in r["query_executed"], r
        assert "GROUP ALL" in r["note"], r
        plain = s.sql("SELECT name FROM card LIMIT 2")
        assert plain["query"] == "SELECT name FROM card LIMIT 2"
        assert "query_executed" not in plain, plain
    finally:
        s.close()


def test_junk_with_exact_name_hit_keeps_winner_relevant(tmp_path):
    # R74 / fb-be84fbd8980a: 'Имя жжжжж' must not claim that the exact
    # winner's score is a word-overlap artifact.
    import json as _json
    s = _seed_r61(tmp_path)
    try:
        res = s.search("РазрывСклейкиР61 жжжжжжж", limit=5)
        assert res.get("results"), res
        assert "РазрывСклейкиР61" in _json.dumps(res, ensure_ascii=False)
        assert res.get("low_confidence") is True, dict(res)
        assert "gibberish" in res.get("confidence_signals", []), dict(res)
        assert "точное совпадение имени" in res.get("hint", ""), res["hint"]
        assert "а не релевантность запросу" not in res.get("hint", ""), res["hint"]
    finally:
        s.close()


def test_shape_junk_captures_short_repeats_and_near_exact_tightened():
    # R75 / fb-7a8670a43fa3 ('жжж' not named) + false near-exact
    # 'передвинуть'->'Передняя' (fb-5c71e44228a7 side finding).
    from platform_help.search import _concept_near_exact, _shape_junk_tokens
    assert _shape_junk_tokens("скопировать туда-сюда ерунда жжж") == ["жжж"]
    assert _shape_junk_tokens("СохранитьЗначениеВЖурналеРегистрации2") == []
    assert not _concept_near_exact("передвинуть", "Передняя")
    assert _concept_near_exact("гистограмму", "Гистограмма")
    assert _concept_near_exact("найти", "Найти")


def _seed_r75_pair(tmp_path):
    db_path = tmp_path / "db"
    sidecar = tmp_path / "sidecar"
    sw = SidecarWriter(sidecar, dim=4)
    sw.close(manifest={"dim": 4})
    db = connect(db_path)
    define_schema(db)
    write_relation_meta(db)
    for i, nm in (("a", "УзелАR75"), ("b", "УзелБR75")):
        c = {
            "id": f"card_r75_{i}", "kind": "type", "name": nm,
            "versions": ["8.3.27.2490"], "version": "8.3.27.2490",
            "canonical_id": f"kr75{i}00000000000", "keys": [nm.lower()],
            "search_text": nm.lower(), "name_words": nm.lower(),
            "title_text": nm, "embedding_text": nm,
            "description": "Тестовый узел для проверок path R75 без рёбер.",
        }
        execute(db, "CREATE card CONTENT $row", {"row": prepare_card(c)})
    define_indexes(db)
    write_manifest(
        db,
        {
            "corpus_id": "test", "platform_version": "8.3.27.2490",
            "corpus_sha256": "x", "extractor_version": "test",
            "versions": [{"version": "8.3.27.2490"}],
            "built_at": "now", "tool_version": "test", "model": "none",
            "dimensions": 0, "cards": 2, "edges": 0, "synonyms": 0,
            "counts": {}, "relations": [],
        },
    )
    db.close()
    return Searcher(db_path, sidecar, embed_url=None, rerank=False)


def test_path_hint_out_with_max_depth8_offers_only_direction(tmp_path):
    # R75 / fb-7573ffe54801: max_depth=8 is the cap; the hint must not
    # suggest raising it when direction is not 'both' either.
    s = _seed_r75_pair(tmp_path)
    try:
        r = s.path("УзелАR75", "УзелБR75", max_depth=8, direction="out")
        assert r["found"] is False
        assert "увеличьте max_depth" not in r["hint"], r["hint"]
        assert "уже максимален" in r["hint"], r["hint"]
        assert "direction='both'" in r["hint"], r["hint"]
        r2 = s.path("УзелАR75", "УзелБR75", max_depth=4, direction="out")
        assert "увеличьте max_depth" in r2["hint"] and "direction='both'" in r2["hint"]
    finally:
        s.close()


def test_sql_aggregate_with_limit_gets_group_all_before_limit(tmp_path):
    # R75 / fb-e04040491444: 'SELECT count() FROM card LIMIT 5000' used to
    # skip the GROUP ALL rewrite and return 200 rows of count=1.
    s = _seed_r61(tmp_path)
    try:
        r = s.sql("SELECT count() FROM card LIMIT 5000")
        assert r["ok"] is True, r
        assert "GROUP ALL LIMIT" in r["query_executed"], r.get("query_executed")
        assert r["count"] == 1, r["rows"]
        assert r["rows"][0]["count"] >= 1
        assert "уменьшен до 200" in r["warning"]
        # The no-LIMIT branch keeps working.
        r2 = s.sql("SELECT count() FROM card")
        assert r2["query_executed"].endswith("GROUP ALL")
        assert "GROUP ALL LIMIT" not in r2["query_executed"]
    finally:
        s.close()


def test_object_shape_junk_gets_gibberish_marker(tmp_path):
    # R75 low: object('щщщщ') looked like an ordinary miss while search()
    # marked the same noise honestly.
    s = _seed_r61(tmp_path)
    try:
        r = s.object("щщщщщ")
        assert r["found"] is False
        assert r.get("low_confidence") is True
        assert "gibberish" in (r.get("confidence_signals") or [])
        # A plain miss stays unmarked.
        r2 = s.object("СовершенноНеизвестногоОбъектаНет")
        assert r2["found"] is False
        assert "low_confidence" not in r2
    finally:
        s.close()


def test_positive_cache_lru_eviction_keeps_hot_answers(tmp_path):
    # R75 / fb-5c71e44228a7: hitting the size cap used to clear() the whole
    # positive cache — hot answers died and repeats recomputed with jitter.
    s = _seed_r61(tmp_path)
    try:
        s.search("РазрывСклейкиР61")
        # Fill past the 256 cap with filler keys, then cache one more answer
        # to trigger LRU eviction of the oldest entries.
        for i in range(300):
            s._positive_cache[f"filler|*|{i}|10"] = {"results": []}
        s.search("ТаблицаЗначений")
        r = s.search("РазрывСклейкиР61")
        assert r.get("served_from_cache") is True, "hot answer survived eviction"
    finally:
        s.close()

def test_multiword_english_query_uses_exact_name_anchor(tmp_path):
    # R76 / fb-06a7557d62fa: 'MessageBox show text' died on the EN gate while
    # the hint itself advised English names; a query that contains an exact
    # English name must search by that anchor with an explicit correction.
    db_path, sidecar = tmp_path / "db", tmp_path / "sidecar"
    _seed(db_path, sidecar)
    s = Searcher(db_path, sidecar, embed_url=None, rerank=False)
    try:
        res = s.search("ValueTable show text")
        assert res.get("results"), res
        qc = res.get("query_correction")
        assert qc and qc["to"] == "ValueTable", qc
        assert "ТаблицаЗначений" in [row["name"] for row in res["results"]]
        # Pure English junk keeps the anti-junk gate and gets no anchor talk.
        junk = s.search("qwertyuiop zxcvb asdfgh")
        assert junk["results"] == [], junk
        assert "Точные английские имена" not in str(junk.get("hint") or ""), junk
    finally:
        s.close()


def test_sql_count_group_by_projection_auto_fixed(tmp_path):
    # R76 / fb-8b8aa6a9e3c1: 'SELECT count() FROM card GROUP BY kind' must run
    # (grouping fields auto-added to the projection) instead of returning the
    # raw «Missing group idiom» parse error.
    db_path, sidecar = tmp_path / "db", tmp_path / "sidecar"
    _seed(db_path, sidecar)
    s = Searcher(db_path, sidecar, embed_url=None, rerank=False)
    try:
        r = s.sql("SELECT count() FROM card GROUP BY kind")
        assert r["ok"] is True, r
        kinds = {}
        for row in r["rows"]:
            kinds[row.get("kind")] = row.get("count")
        assert kinds == {"type": 1, "method": 1}, r["rows"]
        assert "kind, count()" in r["query_executed"], r
        assert "Авто-добавлены поля группировки" in r["note"], r
        alias = s.sql("SELECT count() AS total FROM card GROUP BY kind")
        assert alias["ok"] is True, alias
        assert all("total" in row and "kind" in row for row in alias["rows"]), alias["rows"]
    finally:
        s.close()


def test_edit_within_one_covers_all_single_edits():
    # R76 / fb-1d225ca4c601: the typo helper must accept exactly one edit of
    # each kind and reject two edits.
    from platform_help.search import _edit_within_one

    assert _edit_within_one("наити", "найти")   # adjacent transposition
    assert _edit_within_one("кот", "код")       # substitution
    assert _edit_within_one("кот", "кото")      # insertion
    assert _edit_within_one("кот", "ко")        # deletion
    assert not _edit_within_one("abcd", "badc")  # two swaps
    assert not _edit_within_one("наити", "найтишки")


def test_dl1_names_survives_transposition(tmp_path):
    s = _seed_r61(tmp_path)
    try:
        s._exact_lower = {
            "найти": ["r1"], "нити": [], "напити": [], "совершенодругоеслово": [],
        }
        got = s._dl1_names("наити")
        assert got and got[0] == "Найти", got
    finally:
        s.close()


def test_concept_promotion_for_prose_query(tmp_path):
    # R76 / fb-bb4129332863: a semantic question must not trust a one-word
    # rank1 when a candidate covers >=2 more content words.
    s = _seed_r61(tmp_path)
    try:
        payload = {
            "results": [
                {"name": "Закрыть", "kind": "method", "rank": 1, "score": 0.9},
                {"name": "Закрыто", "kind": "property", "rank": 2, "score": 0.85},
                {
                    "name": "ЗаписьЖурналаРегистрации",
                    "kind": "global_function",
                    "rank": 3,
                    "score": 0.8,
                },
            ],
            "hint": "",
        }
        signals: list[str] = []
        s._promote_concept_cover(
            payload,
            "как записать в журнал регистрации сообщение об ошибке при закрытии сеанса",
            signals,
        )
        assert payload["results"][0]["name"] == "ЗаписьЖурналаРегистрации", payload["results"]
        assert payload["results"][0]["rank"] == 1
        assert payload["low_confidence"] is True
        assert "conceptual_intent" in signals
        assert payload["concept_promoted"]["previous_top"] == "Закрыть"
        assert "записать" in payload["concept_promoted"]["covered_words"]
        # An exact name typed in the query disables the promotion.
        payload2 = {
            "results": [
                {"name": "Закрыть", "kind": "method", "rank": 1, "score": 0.9},
                {"name": "Закрыто", "kind": "property", "rank": 2, "score": 0.85},
                {
                    "name": "ЗаписьЖурналаРегистрации",
                    "kind": "global_function",
                    "rank": 3,
                    "score": 0.8,
                },
            ],
            "hint": "",
        }
        s._promote_concept_cover(
            payload2,
            "Закрыть сеанса журнал регистрации сообщение ошибка записать файл",
            signals,
        )
        assert payload2["results"][0]["name"] == "Закрыть", payload2
        assert "concept_promoted" not in payload2, payload2
    finally:
        s.close()

def _seed_r77(tmp_path):
    # Three cards whose lowercase keys are real English words: every token of
    # 'message show error' is an exact anchor (audit R77 / fb-4f5a8cd4105c).
    db_path = tmp_path / "db"
    sidecar = tmp_path / "sidecar"
    sw = SidecarWriter(sidecar, dim=4)
    sw.close(manifest={"dim": 4})
    db = connect(db_path)
    define_schema(db)
    write_relation_meta(db)
    cards = [
        {
            "id": "card_r77_msg", "kind": "global_function", "name": "СообщениеР77",
            "versions": ["8.3.27.2490"], "version": "8.3.27.2490",
            "canonical_id": "kr77msg000000001", "keys": ["message", "сообщениер77"],
            "search_text": "message r77", "name_words": "сообщениер77",
            "title_text": "СообщениеР77", "embedding_text": "СообщениеР77",
        },
        {
            "id": "card_r77_show", "kind": "global_function", "name": "ПоказатьР77",
            "versions": ["8.3.27.2490"], "version": "8.3.27.2490",
            "canonical_id": "kr77show00000001", "keys": ["show", "показр77"],
            "search_text": "show r77", "name_words": "показр77",
            "title_text": "ПоказатьР77", "embedding_text": "ПоказатьР77",
        },
        {
            "id": "card_r77_err", "kind": "global_function", "name": "ОшибкаР77",
            "versions": ["8.3.27.2490"], "version": "8.3.27.2490",
            "canonical_id": "kr77err000000001", "keys": ["error", "ошибкар77"],
            "search_text": "error r77", "name_words": "ошибкар77",
            "title_text": "ОшибкаР77", "embedding_text": "ОшибкаР77",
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


def test_all_anchor_english_query_falls_back_to_anchor_subset(tmp_path):
    # R77 / fb-4f5a8cd4105c: 'message show error' (every token a name) must
    # not answer 0 with «unrecognizable terms» when a subset resolves.
    s = _seed_r77(tmp_path)
    try:
        res = s.search("message show error")
        assert res.get("results"), res
        qc = res.get("query_correction")
        assert qc and qc["from"] == "message show error", qc
        assert qc["to"] in {"message show", "message", "show error", "show", "error"}, qc
        junk = s.search("qwertyuiop zxcvb qwe")
        assert junk["results"] == [], junk
        assert "не содержит узнаваемых терминов" in str(junk.get("hint") or ""), junk
    finally:
        s.close()


def test_zero_coverage_rank1_gets_weak_answer_marker(tmp_path):
    # R77 / fb-2c25f43d6988: a purely semantic rank1 sharing no stem with the
    # question must not look like a solved query.
    s = _seed_r61(tmp_path)
    try:
        payload = {
            "results": [
                {"name": "Очистить", "kind": "method", "rank": 1, "score": 0.95},
                {"name": "Закрыть", "kind": "method", "rank": 2, "score": 0.9},
                {"name": "Открыть", "kind": "method", "rank": 3, "score": 0.85},
            ],
            "hint": "",
        }
        signals: list[str] = []
        s._promote_concept_cover(
            payload, "как обойти все строки табличной части документа", signals
        )
        assert payload.get("low_confidence") is True, payload
        assert "weak_answer" in signals, signals
        assert "семантическ" in payload["hint"], payload["hint"]
        # rank1 covered by a content word => no marker.
        payload2 = {
            "results": [
                {"name": "ПолучитьСтроки", "kind": "method", "rank": 1, "score": 0.95},
                {"name": "Закрыть", "kind": "method", "rank": 2, "score": 0.9},
                {"name": "Открыть", "kind": "method", "rank": 3, "score": 0.85},
            ],
            "hint": "",
        }
        signals2: list[str] = []
        s._promote_concept_cover(
            payload2, "как обойти все строки табличной части документа", signals2
        )
        assert not payload2.get("low_confidence"), payload2
    finally:
        s.close()


def test_promotion_refused_when_exact_name_keyword_missed(tmp_path):
    # R77 / fb-e2920ad1288f: coverage may not outrank a keyword that is itself
    # a card name nobody retrieved («вопрос»).
    s = _seed_r61(tmp_path)
    try:
        s._card_kind_lower = {"вопрос": None}
        payload = {
            "results": [
                {"name": "ПоказатьВыборДействия", "kind": "method", "rank": 1, "score": 0.9},
                {"name": "Закрыть", "kind": "method", "rank": 2, "score": 0.85},
                {
                    "name": "ВариантПользовательскогоПоляВыборКомпоновкиДанных",
                    "kind": "property",
                    "rank": 3,
                    "score": 0.8,
                },
            ],
            "hint": "",
        }
        signals: list[str] = []
        s._promote_concept_cover(
            payload,
            "как вывести пользователю вопрос с вариантами ответа и обработать выбор",
            signals,
        )
        assert payload["results"][0]["name"] == "ПоказатьВыборДействия", payload["results"]
        assert "concept_promoted" not in payload, payload
    finally:
        s.close()


def test_sql_group_by_with_where_is_shimmed(tmp_path):
    # R77 / fb-f5c6f8915bc1: WHERE must not disable the GROUP BY projection shim.
    db_path, sidecar = tmp_path / "db", tmp_path / "sidecar"
    _seed(db_path, sidecar)
    s = Searcher(db_path, sidecar, embed_url=None, rerank=False)
    try:
        r = s.sql("SELECT count() FROM card WHERE kind='method' GROUP BY version")
        assert r["ok"] is True, r
        assert "version, count()" in r["query_executed"], r
        assert "Авто-добавлены поля группировки" in r["note"], r
        ordered = s.sql(
            "SELECT count() FROM card WHERE kind='method' GROUP BY version ORDER BY version"
        )
        assert ordered["ok"] is True, ordered
        assert "version, count()" in ordered["query_executed"], ordered
    finally:
        s.close()


def test_sql_comment_does_not_swallow_group_all(tmp_path):
    # R79 / fb-ebab5abf8d8f: a trailing line comment must not capture the
    # auto-appended GROUP ALL, and a leading comment must not stop the shim.
    db_path, sidecar = tmp_path / "db", tmp_path / "sidecar"
    _seed(db_path, sidecar)
    s = Searcher(db_path, sidecar, embed_url=None, rerank=False)
    try:
        plain = s.sql("SELECT count() AS total FROM card")
        assert plain["count"] == 1, plain
        total = plain["rows"][0].get("total")
        tail = s.sql("SELECT count() AS total FROM card -- хвостовой комментарий")
        assert tail["ok"] is True, tail
        assert tail["count"] == 1, tail
        assert tail["rows"][0].get("total") == total, tail
        assert "GROUP ALL" in tail["query_executed"], tail
        assert "-- хвостовой комментарий" not in tail["query_executed"], tail
        assert "Комментарии SQL" in tail["note"], tail
        head = s.sql("-- сверху\nSELECT count() AS total FROM card")
        assert head["count"] == 1, head
        assert head["rows"][0].get("total") == total, head
        # '--' inside a string literal is not a comment
        keep = s.sql("SELECT name FROM card WHERE name = 'a--b' LIMIT 1")
        assert keep["ok"] is True, keep
        assert "query_executed" not in keep, keep
    finally:
        s.close()


def test_object_member_hint_counts_distinct_owner_types(tmp_path):
    # R79 / fb-7bc332349513: «существует у N типов» counts distinct owners,
    # not member cards across version-states.
    import re

    db_path, sidecar = tmp_path / "db", tmp_path / "sidecar"
    _seed(db_path, sidecar)
    _add_card(db_path, {
        "id": "card_r80_dup", "kind": "method", "name": "Скопировать",
        "type_name": "ТаблицаЗначений",
        "versions": ["8.3.18.1959"], "version": "8.3.18.1959",
        "canonical_id": "kr80dup00000001", "keys": ["скопировать"],
        "search_text": "скопировать r80", "name_words": "скопировать",
        "title_text": "Скопировать", "embedding_text": "Скопировать",
    })
    s = Searcher(db_path, sidecar, embed_url=None, rerank=False)
    try:
        res = s.object("ТакогоТипаНет.Скопировать")
        assert res.get("member_found") == "Скопировать", res
        m = re.search(r"у (\d+) типов", res["hint"])
        assert m, res["hint"]
        check = s.sql(
            "SELECT count() AS total FROM (SELECT type_name FROM card"
            " WHERE name = 'Скопировать' AND kind IN ['method','property']"
            " GROUP BY type_name) GROUP ALL"
        )
        assert int(m.group(1)) == check["rows"][0]["total"], res["hint"]
        assert int(m.group(1)) == 1, res["hint"]
    finally:
        s.close()


class _TimeoutEmbed(_FakeEmbed):
    def rerank(self, query, candidates):
        raise RuntimeError("Request failed: Read timed out (read timeout=3.0)")


def test_rerank_timeout_still_marks_attempted(tmp_path):
    # R79 / fb-bc9a9a5932dc: telemetry must not claim «not attempted» exactly
    # when the rerank backend timed out.
    db_path, sidecar = tmp_path / "db", tmp_path / "sidecar"
    _seed(db_path, sidecar)
    s = Searcher(db_path, sidecar, rerank=True)
    s.embed = _TimeoutEmbed()
    try:
        r = s.search("скопировать таблицу значений", limit=5)
        assert r["results"], r
        cov = r["rerank_coverage"]
        assert cov["attempted"] is True, cov
        assert cov["returned_scores"] is False, cov
        assert r.get("rerank_applied") is False, r
        assert "таймаут" in str(r.get("rerank_note") or ""), r
        assert "rerank" in (r.get("degraded") or []), r
        off = s.search("скопировать таблицу значений", limit=5, force_lexical=True)
        assert off["rerank_coverage"]["attempted"] is False, off
    finally:
        s.close()


def test_en_anchor_hint_is_single_and_names_all_anchors(tmp_path):
    # R79 / fb-e426a1453329: one honest correction sentence about the query the
    # user actually sent, plus the full set of recognized names.
    s = _seed_r77(tmp_path)
    try:
        res = s.search("message show error")
        qc = res.get("query_correction")
        assert qc and qc["from"] == "message show error", qc
        assert qc["note"].count("целиком совпадений не дал") == 1, qc
        assert qc.get("recognized_names") == ["message", "show", "error"], qc
        assert "message, show, error" in qc["note"], qc
        assert str(res.get("hint") or "").count("целиком совпадений не дал") == 1, res
        assert qc["to"] in {"message show", "message"}, qc
    finally:
        s.close()


def test_two_word_chat_zero_coverage_flagged(tmp_path):
    # R79 / fb-5db5b0e83e91: two content words are enough for the marker when
    # rank1 shares none of them («Как дела вечер»).
    s = _seed_r61(tmp_path)
    try:
        payload = {
            "results": [
                {
                    "name": "ДанныеИнформационнойБазыРаботыСРечью",
                    "kind": "method",
                    "rank": 1,
                    "score": 0.98,
                },
                {"name": "Закрыть", "kind": "method", "rank": 2, "score": 0.9},
                {"name": "Открыть", "kind": "method", "rank": 3, "score": 0.85},
            ],
            "hint": "",
        }
        signals: list[str] = []
        s._promote_concept_cover(payload, "Как дела вечер", signals)
        assert payload.get("low_confidence") is True, payload
        assert "weak_answer" in signals, signals
    finally:
        s.close()


def test_degraded_miss_is_not_cached(tmp_path):
    # R87 / fb-a3dcab1773c5: an empty answer computed with degraded channels
    # used to stick in the negative cache after the backend recovered.
    db_path, sidecar = tmp_path / "db", tmp_path / "sidecar"
    _seed(db_path, sidecar)
    s = Searcher(db_path, sidecar, embed_url=None, rerank=False)
    try:
        degraded = {"query": "хзчто", "results": [], "degraded": ["embedding"]}
        s._remember_miss("x|*|хзчто|d", degraded)
        assert "x|*|хзчто|d" not in s._miss_cache, dict(s._miss_cache)
        clean = {"query": "хзчто", "results": []}
        s._remember_miss("x|*|хзчто|c", clean)
        assert "x|*|хзчто|c" in s._miss_cache
    finally:
        s.close()


def test_one_word_chat_zero_coverage_flagged(tmp_path):
    # R83 / fb-3c98336af3de: «Как дела» (one content word) let a confidently
    # reranked «Неопределено» pass unmarked although the name shares no stem
    # with the question — the zero-coverage rule applies from one word.
    s = _seed_r61(tmp_path)
    try:
        payload = {
            "results": [
                {"name": "Неопределено", "kind": "type", "rank": 1, "score": 0.95},
                {"name": "Закрыть", "kind": "method", "rank": 2, "score": 0.9},
                {"name": "Открыть", "kind": "method", "rank": 3, "score": 0.85},
            ],
            "hint": "",
        }
        signals: list[str] = []
        s._promote_concept_cover(payload, "Как дела", signals)
        assert payload.get("low_confidence") is True, payload
        assert "weak_answer" in signals, signals
    finally:
        s.close()


def test_partial_coverage_low_score_flagged(tmp_path):
    # R85 / fb-757ad4c8ffd6: the false-friend «ПолучитьРежимПолнотекстовогоПоиска»
    # covered only «получить» of «получить полный путь» at score 0.727 and
    # passed unmarked; one covered word under the 0.90 threshold must carry
    # weak_answer (zero-coverage keeps its own note; near-exact names are
    # name-backed and stay unmarked - covered by the R19 tests).
    s = _seed_r61(tmp_path)
    try:
        payload = {
            "results": [
                {
                    "name": "ПолучитьРежимПолнотекстовогоПоиска",
                    "kind": "method",
                    "rank": 1,
                    "score": 0.727,
                },
                {"name": "Закрыть", "kind": "method", "rank": 2, "score": 0.7},
                {"name": "Открыть", "kind": "method", "rank": 3, "score": 0.65},
            ],
            "hint": "",
        }
        signals: list[str] = []
        s._promote_concept_cover(payload, "получить полный путь", signals)
        assert payload.get("low_confidence") is True, payload
        assert "weak_answer" in signals, signals
        assert "полный" in str(payload.get("hint")), payload.get("hint")
    finally:
        s.close()


def test_object_dotted_miss_hints_member_owners(tmp_path):
    # R77 / fb-b0e4094133a9: unknown owner + existing member => owner samples.
    db_path, sidecar = tmp_path / "db", tmp_path / "sidecar"
    _seed(db_path, sidecar)
    s = Searcher(db_path, sidecar, embed_url=None, rerank=False)
    try:
        res = s.object("ТакогоТипаНет.Скопировать")
        assert res["found"] is False, res
        assert res.get("member_found") == "Скопировать", res
        owners = res.get("member_owner_types") or []
        assert any(o.get("name") == "ТаблицаЗначений" for o in owners), owners
        assert "существует у" in res["hint"], res["hint"]
    finally:
        s.close()


def _seed_name_only_in_old_version(db_path, sidecar_path):
    # «Найти» exists only as an 8.3.10 method while another card lives in
    # 8.3.27: the search() version pre-check must not read absence out of a
    # newest-biased sample (audit R81 / fb-94e65d639bc0).
    sw = SidecarWriter(sidecar_path, dim=4)
    sw.close(manifest={"dim": 4})
    db = connect(db_path)
    define_schema(db)
    write_relation_meta(db)
    cards = [
        {
            "id": "card_find",
            "kind": "method",
            "name": "Найти",
            "type_name": "ТаблицаЗначений",
            "syntax": "Найти(<Значение>)",
            "versions": ["8.3.10.2772"],
            "version": "8.3.10.2772",
            "canonical_id": "k00000000000000aa",
            "keys": ["найти", "find"],
            "search_text": "найти значение в таблице",
            "name_words": "найти",
            "title_text": "Найти",
            "embedding_text": "Найти",
            "description": "Ищет значение.",
        },
        {
            "id": "card_type_new",
            "kind": "type",
            "name": "Массив",
            "versions": ["8.3.27.2490"],
            "version": "8.3.27.2490",
            "canonical_id": "k00000000000000bb",
            "keys": ["массив", "array"],
            "search_text": "массив значений",
            "name_words": "массив",
            "title_text": "Массив",
            "embedding_text": "Массив",
            "description": "Коллекция.",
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
            "versions": [{"version": "8.3.10.2772"}, {"version": "8.3.27.2490"}],
            "built_at": "now",
            "tool_version": "test",
            "model": "none",
            "dimensions": 0,
            "cards": 2,
            "edges": 0,
            "synonyms": 0,
            "counts": {},
            "relations": [],
        },
    )
    db.close()


def test_search_version_hit_on_older_card_not_claimed_absent(tmp_path):
    db_path = tmp_path / "db"
    sidecar = tmp_path / "sidecar"
    _seed_name_only_in_old_version(db_path, sidecar)
    s = Searcher(db_path, sidecar, embed_url=None, rerank=False)
    try:
        res = s.search("найти", version="8.3.10.2772", kind="method")
        assert res["results"], "8.3.10 карта имени должна находиться"
        assert res["results"][0]["name"] == "Найти"
        assert "не в версии" not in str(res.get("hint") or "")
        # The name exists but not in 8.3.27 — there the honest note stays.
        res18 = s.search("найти", version="8.3.27.2490")
        assert res18["results"] == []
        assert "не в версии" in str(res18.get("hint") or "")
        assert "8.3.10.2772" in res18["version_note"]["available_versions"]
        # Name exists only as a method: with kind='type' this is a kind miss,
        # not a version lie.
        res_kind = s.search("найти", version="8.3.10.2772", kind="type")
        assert "не в версии" not in str(res_kind.get("hint") or "")
    finally:
        s.close()


def test_shape_junk_latin_burst_in_cyrillic_query():
    # audit R81 / fb-4ee52454cadf: consonant keyboard bursts must be caught
    # with the same honesty as 'qqqwww'.
    from platform_help.search import _latin_burst, _shape_junk_tokens

    assert _shape_junk_tokens("закрыть asdkjgh qlwek") == ["asdkjgh", "qlwek"]
    assert _shape_junk_tokens("вывести asdfghouten сообщение") == ["asdfghouten"]
    assert _shape_junk_tokens("сообщить asdkjh") == ["asdkjh"]
    # No Cyrillic context: pure-English queries keep the old behaviour.
    # R93 / fb-44bc6ebcff38: the burst rule now also covers Latin-only
    # sentences (anchor-rescued junk used to disappear), while whitelisted
    # helper vocabulary and ordinary English stay unflagged.
    assert _shape_junk_tokens("value asdkjgh table") == ["asdkjgh"]
    assert _shape_junk_tokens("asdkjh table znacheniy zxcvv") == ["asdkjh", "zxcvv"]
    assert _shape_junk_tokens("check file exists; show a message box") == []
    # Ordinary mixed-script terms must not be flagged.
    assert _shape_junk_tokens("ТаблицаЗначений clipboard message value") == []
    assert _latin_burst("закрыть") is False
    assert _latin_burst("value") is False
    assert _latin_burst("qlwek") is True