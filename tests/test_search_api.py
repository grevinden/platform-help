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
        assert bad["found"] is True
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
        assert wrong["is_error"] is True and "error_ru" not in wrong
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
        assert "200" in r.get("note", "")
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
        assert "LIMIT 200" in result["query"]
        assert "200" in result["note"]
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
    r = s.search("Скопироват")
    assert r["results"] == []
    assert "Скопировать" in (r.get("suggestions") or []), r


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
        fts = [sql for sql, _ in seen if "search::score(1)" in sql]
        assert fts and all("LIMIT 20" in sql for sql in fts)
        assert not any("LIMIT $k" in sql for sql in fts)
        before = len(seen)
        repeat = s.edges("Скопировать", limit=7)
        assert len(seen) == before and repeat == first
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

        def _fake_collect(query, *, version=None):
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

        def fake_collect(query, *, version=None):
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

        def _fake_collect(query, *, version=None):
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

