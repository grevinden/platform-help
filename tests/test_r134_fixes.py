"""Regression tests for the R134 audit fixes (read-time, no corpus/sidecar rebuild)."""

from __future__ import annotations

from platform_help.search import Searcher
from platform_help.server import create_server


def test_help_schema_documents_r134_contracts() -> None:
    s = object.__new__(Searcher)
    s.versions = ["8.3.27.2490"]
    s.manifest = {}
    mcp = create_server(s)
    schema = str(mcp._resource_manager._resources["help://schema"].fn())
    assert "audit R133/F-1" in schema
    doc = str(mcp._tool_manager.get_tool("sql").description)
    assert "0 строк или ошибку типов" in doc


def test_graph_dotted_typo_contract() -> None:
    assert hasattr(Searcher, "_graph_dotted_typo")
