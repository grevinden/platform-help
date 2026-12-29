"""Regression for R178/N-1 (split EN name glue) and R178/N-2 (backend budget)."""

from __future__ import annotations

from platform_help.embed import EmbeddingService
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


def _card(cid: str, name: str, kind: str, keys: list[str], english_name: str = "", type_name: str = "") -> dict:
    return {
        "id": cid,
        "kind": kind,
        "name": name,
        "english_name": english_name,
        "type_name": type_name,
        "version": "8.3.27.2490",
        "versions": ["8.3.27.2490"],
        "canonical_id": "c" + cid,
        "keys": keys,
        "search_text": " ".join([name, english_name, *keys]).lower(),
        "name_words": name.lower(),
        "title_text": name,
        "embedding_text": name,
    }


def _seed(tmp_path):
    db_path = tmp_path / "db"
    sidecar = tmp_path / "sidecar"
    sw = SidecarWriter(sidecar, dim=4)
    sw.close(manifest={"dim": 4})
    db = connect(db_path)
    define_schema(db)
    write_relation_meta(db)
    cards = [
        _card("card_r178_get", "GET", "property", ["get", "http"], "Get", "HTTPМетод"),
        _card("card_r178_now", "ТекущаяДата", "global_function", ["current", "date", "currentdate"], "CurrentDate"),
        _card("card_r178_user", "ТекущийПользователь", "method", ["current", "user", "currentuser"], "CurrentUser"),
    ]
    for c in cards:
        execute(db, "CREATE card CONTENT $row", {"row": prepare_card(c)})
    define_indexes(db)
    write_manifest(
        db,
        {
            "corpus_id": "test", "platform_version": "8.3.27.2490",
            "corpus_sha256": "x", "extractor_version": "test",
            "versions": [{"version": "8.3.27.2490"}],
            "built_at": "now", "tool_version": "test", "model": "none",
            "dimensions": 0, "cards": len(cards), "edges": 0, "synonyms": 0,
            "counts": {}, "relations": [],
        },
    )
    db.close()
    return Searcher(db_path, sidecar, embed_url=None, rerank=False)


def test_split_english_words_match_glued_english_name(tmp_path):
    s = _seed(tmp_path)
    try:
        r = s.search("current user", limit=5)
        assert r["results"], r
        assert r["results"][0]["name"] == "ТекущийПользователь", r["results"][:2]
        assert r.get("query_correction", {}).get("to") == "currentuser", r.get("query_correction")
        assert r.get("recognized_names") == ["current", "user"], r.get("recognized_names")
    finally:
        s.close()


def test_glued_english_hit_keeps_honest_weak_markers(tmp_path):
    s = _seed(tmp_path)
    try:
        r = s.search("get current date", limit=5)
        assert r["results"], r
        assert r["results"][0]["name"] == "ТекущаяДата", r["results"][:2]
        assert r.get("low_confidence") is True, r
        assert r.get("weak") is True, r
        assert "weak_answer" in (r.get("confidence_signals") or []), r.get("confidence_signals")
    finally:
        s.close()


def test_backend_request_budget_is_reentrant_and_fails_fast():
    svc = EmbeddingService("http://127.0.0.1:1", timeout=4.0, retries=1)
    try:
        assert svc.budget_left() is None
        svc.begin_request(10.0)
        first = svc.budget_left()
        assert first is not None and 9.0 < first <= 10.0
        svc.begin_request(1.0)
        second = svc.budget_left()
        assert second is not None and abs(second - first) < 0.5
        svc.end_request()
        assert svc.budget_left() is not None
        svc.end_request()
        assert svc.budget_left() is None

        svc.begin_request(0.00001)
        import time
        time.sleep(0.001)
        try:
            svc._request("POST", "/encode_hybrid", json={"texts": []})
        except RuntimeError as exc:
            assert "request_budget_exhausted" in str(exc), str(exc)
        else:
            raise AssertionError("exhausted budget must raise a timeout error")
    finally:
        svc.close()
