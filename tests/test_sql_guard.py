"""The ``sql`` MCP tool must stay read-only no matter how the query is written."""

from __future__ import annotations

import pytest

from platform_help.search import ensure_read_only


@pytest.mark.parametrize(
    "query",
    [
        "SELECT * FROM card LIMIT 1",
        "select name from card;",
        "  SELECT ->?->? AS out FROM card  ",
        "INFO FOR DB",
        "SHOW TABLES",
        "RETURN 1",
        "SELECT * FROM card WHERE name = 'delete'",
        "SELECT * FROM card -- delete everything",
        "SELECT * FROM card /* update nothing */ LIMIT 2",
        'SELECT * FROM card WHERE name = "http://example.com"',
    ],
)
def test_read_only_queries_pass(query: str) -> None:
    assert ensure_read_only(query).strip()


@pytest.mark.parametrize(
    "query",
    [
        "DELETE card",
        "delete from card",
        "CREATE card SET name = 'x'",
        "UPDATE card SET name = 'x'",
        "UPSERT card SET name = 'x'",
        "DEFINE TABLE x",
        "REMOVE TABLE card",
        "RELATE a->b->c",
        "KILL 'query'",
        "BEGIN TRANSACTION",
        "USE NS other",
        "SELECT * FROM card; DELETE card",
        "SELECT * FROM (DELETE card)",
        "RETURN (CREATE card SET name = 'x')",
        "SELECT * FROM card WHERE name = 'x' -- ;\nDELETE card",
        "RETURN http::get('http://example.com')",
        "SELECT surreal::version()",
        "SELECT surreal:table('card')",
        "LET $x = 1",
        "LIVE SELECT * FROM card",
        "",
        "   ",
    ],
)
def test_mutating_queries_are_rejected(query: str) -> None:
    with pytest.raises(ValueError):
        ensure_read_only(query)


def test_delete_reports_mutation_not_typo() -> None:
    # R141/F-2: DELETE is a real mutation, not a typo for SELECT.
    with pytest.raises(ValueError) as exc:
        ensure_read_only("DELETE card")
    msg = str(exc.value)
    assert "запрещена" in msg.lower() or "read-only" in msg.lower()
    assert "опечатка" not in msg.lower()


def test_update_reports_mutation() -> None:
    with pytest.raises(ValueError) as exc:
        ensure_read_only("UPDATE card SET name='x'")
    assert "запрещена" in str(exc.value).lower()


def test_hash_comments_match_engine_semantics():
    # R72 / fb-f1050df83b50: the engine accepts '#'-comments, so the guard
    # strips them like '--'; hiding forbidden words behind '#' must NOT trip,
    # but real mutations after ';' still must.
    from platform_help.search import ensure_read_only

    ok = ensure_read_only("SELECT name FROM card LIMIT 1 # DELETE FROM card")
    assert ok.startswith("SELECT")
    with pytest.raises(ValueError):
        ensure_read_only("SELECT name FROM card; DELETE FROM card # x")
