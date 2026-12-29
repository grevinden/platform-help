"""Regression tests for the R194 audit fixes (R193/D1 + N-1,N-2,N-3,N-4)."""

from __future__ import annotations

from tests.test_server_contract import _call, _server


def test_feedback_list_next_offset_is_offset_plus_take(tmp_path):
    # R193/D1 (fb-066418e8e654): hint must name the next page's offset,
    # not the remaining count (total_stored - offset).
    path = tmp_path / "feedback.jsonl"
    mcp = _server({"ok": True, "rows": [], "count": 0, "truncated": False}, feedback_path=path)
    fb = mcp._tool_manager.get_tool("feedback")
    for i in range(5):
        _call(fb, {"message": f"отзыв {i}", "dedup": False})
    tool = mcp._tool_manager.get_tool("feedback_list")
    p0 = _call(tool, {"limit": 2, "offset": 0}).structured_content
    p1 = _call(tool, {"limit": 2, "offset": 2}).structured_content
    p2 = _call(tool, {"limit": 2, "offset": 4}).structured_content
    assert "offset=2" in p0["hint"] and "offset=5" not in p0["hint"]
    assert "offset=4" in p1["hint"] and "offset=5" not in p1["hint"]
    assert p2["has_more"] is False and "более старые отзывы доступны" not in p2["hint"]
    assert [it["message"] for it in p0["items"]] == ["отзыв 4", "отзыв 3"]
    assert [it["message"] for it in p1["items"]] == ["отзыв 2", "отзыв 1"]
    assert [it["message"] for it in p2["items"]] == ["отзыв 0"]
