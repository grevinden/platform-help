"""Regression for R174/N-1: no negation in query must not crown a negated card."""

from __future__ import annotations

from platform_help.server import create_server


class _Stub:
    versions = ["8.3.27.2490"]


def test_help_schema_documents_negation_inversion_promotion() -> None:
    mcp = create_server(_Stub())
    schema = str(mcp._resource_manager._resources["help://schema"].fn())
    assert "R174/N-1" in schema
    assert "НеСодержит" in schema
