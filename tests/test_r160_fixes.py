"""Regression for R160/N-9: error on rewritten query explains the engine quote."""


from __future__ import annotations

from platform_help.search import Searcher
from tests.test_search_api import _seed


def test_sql_error_note_explains_rewritten_query(tmp_path):
    db_path = tmp_path / "db"
    sidecar = tmp_path / "sidecar"
    _seed(db_path, sidecar)
    s = Searcher(db_path, sidecar, embed_url=None, rerank=False)
    try:
        original = "SELECT name, count() FROM card ORDER BY count() DESC LIMIT 5"
        out = s.sql(original)
        assert out["ok"] is False
        assert out["query"] == original
        assert out.get("query_executed") != original
        assert "GROUP ALL" in str(out.get("query_executed"))
        note = str(out.get("note") or "")
        assert "query_executed" in note and "query" in note
        assert str(out.get("error_raw"))  # verbatim engine text is preserved
    finally:
        s.close()
