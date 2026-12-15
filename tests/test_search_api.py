"""Behavior of Searcher helpers that do not need embedding service."""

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
