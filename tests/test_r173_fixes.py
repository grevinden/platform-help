"""Regression for R172/N-4: nested output shapes documented in help://schema."""

from __future__ import annotations

from platform_help.server import INSTRUCTIONS, create_server


class _Stub:
    versions = ["8.3.27.2490"]


def test_help_schema_declares_nested_fields_and_coverage_helper() -> None:
    mcp = create_server(_Stub())
    schema = str(mcp._resource_manager._resources["help://schema"].fn())
    for token in (
        "nested_fields",
        "members.constructors",
        "types.params[].position / optional / declared / nullable",
        "similar[].sources.dense_distance / dense_similarity",
        "other_canonical_ids",
        "same_name_other_kinds",
        "_fill_shown_rerank",
    ):
        assert token in schema, token


def test_instructions_names_coverage_helper() -> None:
    assert "_fill_shown_rerank" in INSTRUCTIONS
