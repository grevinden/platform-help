"""Regression tests for the R129 audit fixes (read-time, no corpus/sidecar rebuild)."""

from __future__ import annotations

from platform_help.search import Searcher
from platform_help.server import create_server


def _stub_searcher() -> Searcher:
    s = object.__new__(Searcher)
    s.versions = ["8.3.27.2490"]
    s.manifest = {}
    return s


def test_cache_hit_aligns_case_variant_correction_from_and_hint():
    payload = {
        "query": "записьткестаа",
        "query_correction": {
            "from": "записьткестаа",
            "to": "ЗаписьТекста",
            "note": "Точного совпадения для 'записьткестаа' нет; показаны результаты для ближайшего имени 'ЗаписьТекста'.",
        },
        "hint": "Похожие по написанию имена справки — ЗаписьТекста. Точного совпадения для 'записьткестаа' нет.",
    }
    hit = Searcher._cache_hit(payload, 0.0, echo_query="ЗАПИСЬТКЕСТАА")
    assert hit["query"] == "ЗАПИСЬТКЕСТАА"
    assert hit["query_correction"]["from"] == "ЗАПИСЬТКЕСТАА"
    assert "ЗАПИСЬТКЕСТАА" in hit["query_correction"]["note"]
    assert "ЗАПИСЬТКЕСТАА" in hit["hint"]
    assert "записьткестаа" not in hit["query_correction"]["note"]


def test_help_schema_documents_r129_contracts():
    mcp = create_server(_stub_searcher())
    text = str(mcp._resource_manager._resources["help://schema"].fn())
    assert "audit R129/M-1" in text
    assert "audit R129/L-1" in text
    assert "audit R129/L-2" in text