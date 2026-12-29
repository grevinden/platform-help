"""Regression test for R157/D-1: LIKE rewrite example must strip '%' wildcards."""

from __future__ import annotations

from platform_help.search import Searcher
from tests.test_search_api import _seed


def test_sql_like_error_example_is_executable(tmp_path):
    db_path = tmp_path / "db"
    sidecar = tmp_path / "sidecar"
    _seed(db_path, sidecar)
    s = Searcher(db_path, sidecar, embed_url=None, rerank=False)
    try:
        for q in (
            "SELECT name FROM card WHERE name LIKE '%Таблиц%' LIMIT 3",
            "SELECT name FROM card WHERE name ILIKE 'Таблиц%' LIMIT 3",
        ):
            bad = s.sql(q)
            assert bad["ok"] is False
            assert "CONTAINS" in str(bad.get("error_ru") or "")
            example = str(bad["error_ru"]).split("например: ", 1)[1].split(". Сообщение движка", 1)[0]
            assert "%" not in example
            good = s.sql(example)
            assert good["ok"] is True
            assert good["rows"]
    finally:
        s.close()