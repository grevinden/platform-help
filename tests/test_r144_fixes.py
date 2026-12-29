"""Регрессии аудита R144: SQL block comments, typo rescue, schema docs."""

from __future__ import annotations

import json

import pytest
from test_server_contract import _server

from platform_help.search import (
    Searcher,
    _blank_sql_comments,
    _shape_junk_tokens,
    _strip_literals,
    ensure_read_only,
)


@pytest.mark.parametrize(
    "comment",
    [
        "/* http://ok.example/x */",
        "/* a//b */",
        "/* // */",
        "/* -- */",
        "/* # */",
    ],
)
def test_block_comment_line_markers_do_not_eat_rest_of_query(comment: str) -> None:
    """R144/H-1: '//', '--', '#' inside /* */ must not truncate WHERE/LIMIT."""
    q = f"SELECT name FROM card {comment} WHERE kind = 'global_function' LIMIT 3"
    blanked, changed = _blank_sql_comments(q)
    assert changed is True
    assert "WHERE kind = 'global_function' LIMIT 3" in blanked
    stripped = _strip_literals(q)
    assert "where" in stripped and "limit" in stripped and "global_function" not in stripped
    # The guard must still see mutations after a block comment containing '//'.
    with pytest.raises(ValueError):
        ensure_read_only(f"{q}; UPDATE card SET name = 'x'")


def test_shape_junk_typo_rescue_candidate() -> None:
    """R144/M-1: 'Масссив' has a single close vocabulary name 'Массив'.

    The shape-junk detector still flags the doubled letter, but a correction
    candidate that is an unambiguous close typo must suppress the false
    'did not participate in correction' gibberish branch.
    """
    assert "масссив" in _shape_junk_tokens("Масссив")
    assert Searcher._graph_close_candidates("масссив", ["Массив"]) == (["Массив"], [])
    assert Searcher._graph_close_candidates("Масссив", ["Массив"]) == (["Массив"], [])
    assert Searcher._graph_close_candidates("щщщщ", []) == ([], [])


def test_sql_rewrite_and_cache_fields_documented_in_schema() -> None:
    """R144/L-1, R143/N-2, N-3: emitted fields appear in help://schema."""
    mcp = _server({"ok": True, "rows": [], "count": 0, "truncated": False})
    text = json.dumps(mcp._resource_manager._resources["help://schema"].fn(), ensure_ascii=False)
    assert "suggested_query" in text
    assert "query_executed" in text
    assert "cache_note" in text
    assert "served_from_cache" in text
