"""Regression for R159/N-6: LIKE error example uses the anchored form."""


from __future__ import annotations

import pytest

from platform_help.search import Searcher
from tests.test_search_api import _seed


@pytest.mark.parametrize(
    ("like_query", "expected_fragment"),
    [
        ("SELECT name FROM card WHERE name LIKE 'Таблиц%' LIMIT 3", "string::starts_with(name, 'Таблиц')"),
        ("SELECT name FROM card WHERE name LIKE '%Значений' LIMIT 3", "string::ends_with(name, 'Значений')"),
        ("SELECT name FROM card WHERE name LIKE '%Таблиц%' LIMIT 3", "name CONTAINS 'Таблиц'"),
    ],
)
def test_sql_like_error_example_matches_pattern(tmp_path, like_query, expected_fragment):
    db_path = tmp_path / "db"
    sidecar = tmp_path / "sidecar"
    _seed(db_path, sidecar)
    s = Searcher(db_path, sidecar, embed_url=None, rerank=False)
    try:
        bad = s.sql(like_query)
        assert bad["ok"] is False
        err = str(bad.get("error_ru") or "")
        assert "string::starts_with" in err and "string::ends_with" in err
        example = err.split("например: ", 1)[1].split(". Сообщение движка", 1)[0]
        assert expected_fragment in example
        assert "%" not in example
        good = s.sql(example)
        assert good["ok"] is True
        assert good["rows"]
    finally:
        s.close()
