"""Regression tests for R155/M-1, N-4, L-1 and N-10."""

from __future__ import annotations

from platform_help.search import Searcher
from tests.test_search_api import _seed


def _searcher(tmp_path):
    db_path = tmp_path / "db"
    sidecar = tmp_path / "sidecar"
    _seed(db_path, sidecar)
    return Searcher(db_path, sidecar, embed_url=None, rerank=False)


def test_ordinary_english_token_is_not_gibberish(tmp_path):
    s = _searcher(tmp_path)
    try:
        for q in ("kangaroo", "philosophy"):
            r = s.search(q, limit=3)
            assert r["results"] == []
            assert "gibberish" not in (r.get("confidence_signals") or [])
            assert not r.get("junk_tokens")
            assert "без гласных: ''" not in str(r.get("hint") or "")
    finally:
        s.close()


def test_real_keyboard_noise_still_gibberish(tmp_path):
    s = _searcher(tmp_path)
    try:
        r = s.search("щщщщ", limit=3)
        assert r["results"] == []
        assert "gibberish" in (r.get("confidence_signals") or [])
        assert "щщщщ" in (r.get("junk_tokens") or [])
    finally:
        s.close()


def test_sql_suggested_query_from_return_is_executable(tmp_path):
    s = _searcher(tmp_path)
    try:
        bad = s.sql("RETURN count() AS c FROM card")
        assert bad["ok"] is False
        assert bad["suggested_query"] == "SELECT count() AS c FROM card GROUP ALL LIMIT 1"
        good = s.sql(bad["suggested_query"])
        assert good["ok"] is True
        assert good["rows"][0]["c"] == 2
    finally:
        s.close()


def test_sql_like_error_names_contains(tmp_path):
    s = _searcher(tmp_path)
    try:
        bad = s.sql("SELECT name FROM card WHERE name LIKE 'Таблиц'")
        assert bad["ok"] is False
        assert "CONTAINS" in str(bad.get("error_ru") or "")
        good = s.sql("SELECT name FROM card WHERE name CONTAINS 'Таблиц' LIMIT 3")
        assert good["ok"] is True
        assert good["rows"]
    finally:
        s.close()