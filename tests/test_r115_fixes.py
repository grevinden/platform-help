"""Regression tests for the R114 audit fixes (read-time, no corpus rebuild)."""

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


def _card(cid, name, kind="type", **extra):
    row = {
        "id": cid,
        "kind": kind,
        "name": name,
        "versions": ["8.3.27.2490"],
        "version": "8.3.27.2490",
        "canonical_id": extra.pop("canonical_id", f"k{cid}00000000000000"),
        "keys": [name.lower()],
        "search_text": name.lower(),
        "name_words": name.lower(),
        "title_text": name,
        "embedding_text": name,
    }
    row.update(extra)
    return row


def _seed(db_path, sidecar_path, extra: list[dict] | None = None):
    sw = SidecarWriter(sidecar_path, dim=4)
    sw.close(manifest={"dim": 4})
    db = connect(db_path)
    define_schema(db)
    write_relation_meta(db)
    cards = [
        _card("card_type1", "ТаблицаЗначений"),
        _card(
            "card_method1",
            "СкопироватьКолонки",
            kind="method",
            type_name="ТаблицаЗначений",
            parent_id="card_type1",
        ),
        _card("card_family1", "ОбъектМетаданных: Форма"),
        _card("card_family2", "ОбъектМетаданных: Роль"),
        _card("card_family3", "ОбъектМетаданных: Планировщик"),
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


def test_object_explains_family_of_prefixed_cards(tmp_path):
    db_path = tmp_path / "db"
    sidecar = tmp_path / "sidecar"
    _seed(db_path, sidecar)
    s = _searcher(db_path, sidecar)
    try:
        r = s.object("ОбъектМетаданных")
        assert r["found"] is False
        hint = str(r.get("hint") or "")
        assert "семейством карточек" in hint
        assert "object('ОбъектМетаданных:" in hint
        # the family card the hint offers must resolve directly
        offered = hint.split("object('")[-1].split("')")[0]
        assert s.object(offered)["found"] is True
    finally:
        s.close()


def test_object_plain_miss_has_no_family_wording(tmp_path):
    db_path = tmp_path / "db"
    sidecar = tmp_path / "sidecar"
    _seed(db_path, sidecar)
    s = _searcher(db_path, sidecar)
    try:
        r = s.object("Квадрокоптер")
        assert "семейством" not in str(r.get("hint") or "")
    finally:
        s.close()


def test_digits_query_gets_its_own_wording(tmp_path):
    db_path = tmp_path / "db"
    sidecar = tmp_path / "sidecar"
    _seed(db_path, sidecar)
    s = _searcher(db_path, sidecar)
    try:
        r = s.search("123", limit=5)
        assert "только из цифр" in str(r.get("hint") or "")
        o = s.object("42")
        assert "Цифровое имя" in str(o.get("hint") or "")
        # a short Latin/Cyrillic abbreviation keeps the abbreviation wording
        a = s.search("ТЗ", limit=3)
        hint = str(a.get("hint") or "")
        assert "аббревиатур" in hint and "цифр" not in hint
    finally:
        s.close()


def test_graph_similar_miss_marks_keyboard_noise(tmp_path):
    db_path = tmp_path / "db"
    sidecar = tmp_path / "sidecar"
    _seed(db_path, sidecar)
    s = _searcher(db_path, sidecar)
    try:
        r = s.similar("щщщщщщщ")
        assert r["found"] is False
        assert r.get("junk_tokens") == ["щщщщщщщ"]
        assert "случайный набор клавиш" in str(r.get("hint") or "")
        # documented boundary: a single-row slide stays a typo-shaped miss
        plain = s.similar("ывафывапролджх")
        assert "junk_tokens" not in plain
    finally:
        s.close()


def test_echo_and_timing_fields_are_declared_in_output_schemas():
    searcher = object.__new__(Searcher)
    searcher.versions = ["8.3.27.2490"]
    searcher.manifest = {}
    searcher.sql = lambda query: {"ok": True, "rows": [], "count": 0, "truncated": False}
    mcp = create_server(searcher)
    tools = {t.name: t for t in mcp._tool_manager.list_tools()}
    graph_props = tools["graph"].fn_metadata.output_schema["properties"]
    assert "relation" in graph_props
    feedback_props = tools["feedback"].fn_metadata.output_schema["properties"]
    assert "took_ms" in feedback_props