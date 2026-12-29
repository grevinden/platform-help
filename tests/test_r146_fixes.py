"""Regression tests for the R146 audit fixes (read-time, no corpus rebuild)."""

from __future__ import annotations

from platform_help.search import Searcher, _correction_took
from platform_help.server import create_server


def _stub_searcher() -> Searcher:
    s = object.__new__(Searcher)
    s.versions = ["8.3.27.2490"]
    s.manifest = {}
    return s


def test_correction_took_does_not_double_count_trial() -> None:
    """R146/M-1 (fb-7dc6c99b48a3): trial search is inside corr_ms."""
    trial = {"embedding": 31.4, "collect": 167.8, "rerank": 0.0, "overhead": 59.0, "total": 258.2}
    merged = _correction_took(trial, 273.7, includes_answer=True)
    assert merged["total"] == 273.7
    assert merged["suggest"] == 15.5
    assert round(sum(merged[k] for k in ("embedding", "collect", "rerank", "overhead", "suggest")), 1) == merged["total"]
    # Cached trial: corr_ms carries the probing work.
    cached = {"embedding": 0, "collect": 0, "rerank": 0, "overhead": 0.166, "total": 0.166}
    merged_c = _correction_took(cached, 124.7, includes_answer=True)
    assert merged_c["total"] == 124.7
    assert merged_c["suggest"] == 124.5
    # Pre-final probing: corr_ms is separate from the full pass.
    final = {"embedding": 20.0, "collect": 60.0, "rerank": 0, "overhead": 30.0, "total": 110.0}
    merged_f = _correction_took(final, 12.5, includes_answer=False)
    assert merged_f["total"] == 122.5
    assert merged_f["suggest"] == 12.5


def test_schema_documents_r146_markers() -> None:
    """R146/L-1, L-2, L-3: emitted markers and RETURN forms are documented."""
    mcp = create_server(_stub_searcher())
    text = str(mcp._resource_manager._resources["help://schema"].fn())
    assert "recognized_names дублируется также верхним полем ответа" in text
    assert "available_modes / available_relations (graph error)" in text
    assert "RETURN 1 и RETURN (SELECT ... FROM ...)" in text
    tools = {t.name: t for t in mcp._tool_manager.list_tools()}
    assert "recognized_names" in tools["search"].fn_metadata.output_schema["properties"]