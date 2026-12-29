"""Regression tests for the R124 audit fixes (read-time, no corpus rebuild)."""

from __future__ import annotations

from platform_help.search import ALIASES, Searcher
from platform_help.server import create_server


def _stub_searcher() -> Searcher:
    s = object.__new__(Searcher)
    s.versions = ["8.3.27.2490"]
    s.manifest = {}
    return s


def test_bare_manager_is_not_aliased_to_template():
    # Bare manager keeps its own (empty-methods) card; only hint guides to template.
    assert "справочникменеджер" not in ALIASES


def test_help_schema_documents_r124_contracts():
    mcp = create_server(_stub_searcher())
    text = str(mcp._resource_manager._resources["help://schema"].fn())
    assert "ЗаписаитьОбъект" in text
    # R124 contract: score is normalized INSIDE one query. The old wording added
    # 'НЕ кап 1.0 ... score может превышать 1.0', which went stale when R199 clamped
    # the group score at 1.0; the corrected text is asserted instead (audit R202/N-7).
    assert "нормировка идёт по лучшему кандидату" in text
    assert "score<=1.0" in text
    assert "ПолучитьФормуу" in text
