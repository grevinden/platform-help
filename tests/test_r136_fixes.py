"""Regression tests for the R136 audit fixes (read-time, no corpus/sidecar rebuild)."""

from __future__ import annotations

from platform_help.search import Searcher
from platform_help.server import SearchPayload, create_server


def test_rank_over_score_declared_and_documented() -> None:
    assert "rank_over_score" in SearchPayload.__annotations__
    s = object.__new__(Searcher)
    s.versions = ["8.3.27.2490"]
    s.manifest = {}
    mcp = create_server(s)
    schema = str(mcp._resource_manager._resources["help://schema"].fn())
    assert "rank_over_score=true" in schema
    assert "audit R135/1" in schema
    assert "audit R135/3" in schema



