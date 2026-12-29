"""Regression tests for the R193 audit fixes (R192/D1 + N-1,N-2,N-3,N-5,N-8)."""

from __future__ import annotations

import threading

from platform_help.search import Searcher
from platform_help.server import _canonical_version
from tests.test_server_contract import _call, _server


def test_canonical_version_resolves_unique_prefix_only():
    versions = ["8.3.10.2772", "8.3.18.1959", "8.3.27.2490"]
    assert _canonical_version("8.3.27.2490", versions) == ("8.3.27.2490", None)
    v, note = _canonical_version("8.3.27", versions)
    assert v == "8.3.27.2490"
    assert note is not None and note["requested"] == "8.3.27"
    assert note["chosen_version"] == "8.3.27.2490"
    assert _canonical_version("8.3", versions) == ("8.3", None)
    assert _canonical_version("8.3.99", versions) == ("8.3.99", None)
    assert _canonical_version(None, versions) == (None, None)


def test_search_and_object_report_prefix_resolution_in_version_note(tmp_path, monkeypatch):
    monkeypatch.setattr(Searcher, "search", lambda self, q, **kw: {
        "query": q, "results": [], "versions": ["8.3.27.2490"], "hint": "ok",
    })
    monkeypatch.setattr(Searcher, "object", lambda self, name, **kw: {
        "name": name, "found": True, "hint": "ok",
    })
    path = tmp_path / "feedback.jsonl"
    mcp = _server({"ok": True, "rows": [], "count": 0, "truncated": False}, feedback_path=path)
    s = _call(mcp._tool_manager.get_tool("search"), {"query": "Массив", "version": "8.3.27"})
    assert s.structured_content["version_note"]["chosen_version"] == "8.3.27.2490"
    o = _call(mcp._tool_manager.get_tool("object"), {"name": "Массив", "version": "8.3.27"})
    assert o.structured_content["version_note"]["chosen_version"] == "8.3.27.2490"


def test_feedback_list_offset_pages_older_entries(tmp_path):
    path = tmp_path / "feedback.jsonl"
    mcp = _server({"ok": True, "rows": [], "count": 0, "truncated": False}, feedback_path=path)
    fb = mcp._tool_manager.get_tool("feedback")
    for i in range(3):
        _call(fb, {"message": f"отзыв {i}", "dedup": False})
    tool = mcp._tool_manager.get_tool("feedback_list")
    first = _call(tool, {"limit": 2}).structured_content
    assert first["offset"] == 0 and first["count"] == 2
    assert first["has_more"] is True
    assert "offset=2" in first["hint"]  # R193/D1: next page, not total_stored
    second = _call(tool, {"limit": 2, "offset": 2}).structured_content
    assert second["offset"] == 2 and second["count"] == 1
    assert second["has_more"] is False
    assert second["items"][0]["message"] == "отзыв 0"
    bad = _call(tool, {"offset": -1})
    assert bad.is_error is True and "offset=-1" in bad.structured_content["error"]
    assert bad.structured_content["total_stored"] == 3


def test_object_english_alias_resolves_real_card(monkeypatch):
    # R192/N-3: 'TableOfValues' must point to the real ValueTable/ТаблицаЗначений
    # card, not to an unrelated trigram near miss ('ВсеЗначения').
    s = object.__new__(Searcher)
    s._object_cache = {}
    s._cache_lock = threading.RLock()
    real = {
        "id": "card:r193vt0000000001", "canonical_id": "kr193vt0000000001",
        "name": "ТаблицаЗначений", "english_name": "ValueTable", "kind": "type",
        "versions": ["8.3.27.2490"], "version": "8.3.27.2490",
    }

    def _find(name, *, version=None):
        return [dict(real)] if name in ("ValueTable", "ТаблицаЗначений") else []

    monkeypatch.setattr(s, "_find_object", _find)
    monkeypatch.setattr(s, "_owner", lambda *a, **kw: None)
    monkeypatch.setattr(s, "_members", lambda *a, **kw: {})
    monkeypatch.setattr(s, "_types", lambda *a, **kw: {})
    monkeypatch.setattr(s, "_examples", lambda *a, **kw: [])
    monkeypatch.setattr(s, "_see_also", lambda *a, **kw: [])
    monkeypatch.setattr(s, "_history", lambda *a, **kw: [])
    monkeypatch.setattr(s, "_name_identity_rows", lambda *a, **kw: [dict(real)])
    out = s.object("TableOfValues")
    assert out["found"] is True
    assert out["object"]["name"] == "ТаблицаЗначений"
    assert out["exact_match"] is False
    assert out["query_correction"]["to"] == "ТаблицаЗначений"
    assert s.object(out["query_correction"]["to"])["found"] is True


def test_weak_note_has_no_machine_field_marker():
    # R192/N-8: weak_note explains, does not echo low_confidence/confidence_signals.
    note = Searcher._ensure_weak_note({
        "query": "message box", "results": [{"name": "Сообщить", "rank": 1}],
        "weak": True, "low_confidence": True,
        "confidence_signals": ["weak_answer", "unspecified"],
        "hint": "Подзапрос 'message' не включил слова запроса: box.",
    })["weak_note"]
    assert "box" in note
    assert "confidence_signals" not in note
    assert "low_confidence=true" not in note
