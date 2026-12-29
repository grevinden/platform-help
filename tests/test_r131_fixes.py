"""Regression tests for the R131 audit fixes (read-time, no corpus/sidecar rebuild)."""

from __future__ import annotations

from platform_help.search import Searcher
from platform_help.server import create_server
from tests.test_server_contract import _call


def _stub_searcher() -> Searcher:
    s = object.__new__(Searcher)
    s.versions = ["8.3.27.2490"]
    s.manifest = {}
    return s


def test_empty_and_whitespace_query_have_identical_error_envelopes():
    mcp = create_server(_stub_searcher())
    tool = mcp._tool_manager.get_tool("search")
    empty = _call(tool, {"query": ""})
    spaces = _call(tool, {"query": "   "})
    assert empty.is_error is True and spaces.is_error is True
    a, b = empty.structured_content, spaces.structured_content
    assert a["error"] == b["error"]
    assert a["hint"] == b["hint"]
    assert a["ok"] is False and b["ok"] is False
    assert a["found"] is False and b["found"] is False
    assert a["total"] == 0 and b["total"] == 0
    assert a["took_ms"] == b["took_ms"]


def test_help_schema_documents_r131_contracts():
    mcp = create_server(_stub_searcher())
    text = str(mcp._resource_manager._resources["help://schema"].fn())
    assert "audit R131/F-1" in text
    assert "audit R131/F-3" in text
    assert "деградации" in text and "RRF-нормализацией" in text


def test_non_latin_query_hint_names_cjk():
    # Read the source constant through the miss branch logic (no DB needed).
    from pathlib import Path

    src = Path("src/platform_help/search.py").read_text()
    assert "спецсимволов или иероглифов" in src
