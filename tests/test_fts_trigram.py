"""Regression: the trigram channel needs a field of its own.

SurrealDB does not select the ngram index when two FULLTEXT indexes cover the
same field: the word index wins and partial names stop matching.  The "keys"
array is therefore paired with "keys_trigram", and this test pins that down.
"""

from __future__ import annotations

from platform_help.store import (
    connect,
    define_indexes,
    define_schema,
    execute,
    prepare_card,
)


def _db(tmp_path):
    db = connect(tmp_path / "db")
    define_schema(db)
    row = prepare_card(
        {
            "id": "x1",
            "kind": "type",
            "name": "ТаблицаФормы",
            "version": "8.3.27.2490",
            "versions": ["8.3.27.2490"],
            "keys": ["таблицаформы", "formtable"],
            "search_text": "таблица формы",
            "name_words": "таблица формы",
            "title_text": "ТаблицаФормы",
            "embedding_text": "ТаблицаФормы таблица формы",
            "canonical_id": "k1",
        }
    )
    execute(db, "CREATE card CONTENT $row", {"row": row})
    define_indexes(db)
    return db


def _count(db, field: str, query: str) -> int:
    rows = execute(
        db,
        f"SELECT count() AS c FROM card WHERE {field} @1@ $q GROUP ALL",
        {"q": query},
    )
    return rows[0][0]["c"] if rows and rows[0] else 0


def test_trigram_field_matches_partial_names(tmp_path) -> None:
    db = _db(tmp_path)
    try:
        assert _count(db, "keys_trigram", "таблица") == 1
        assert _count(db, "keys_trigram", "таблиц") == 1
        assert _count(db, "keys_trigram", "formtable") == 1
        # The word index still matches whole tokens only.
        assert _count(db, "keys", "таблицаформы") == 1
        assert _count(db, "keys_trigram", "совершенно другое") == 0
    finally:
        db.close()


def test_prepare_card_derives_keys_trigram() -> None:
    row = prepare_card({"id": "x2", "keys": ["Ключ", "second key"], "version": "8.3.27.2490"})
    assert row["keys_trigram"] == "Ключ second key"
