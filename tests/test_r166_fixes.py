"""Regressions for R165/D-1 and R165/D-2."""

from __future__ import annotations

import json

from platform_help.server import create_server


class _StubTypoPathSearcher:
    versions = ["8.3.27.2490"]

    def __init__(self) -> None:
        self.calls: list[tuple[str, str]] = []

    def path(self, source: str, target: str, **kw):
        self.calls.append((source, target))
        if "." in source and "Даабвить" in source:
            return {
                "found": False,
                "ambiguous": False,
                "suggestions": ["Массив.Добавить"],
                "query_correction": {
                    "from": "Массив.Даабвить",
                    "to": "Массив.Добавить",
                    "role": "source",
                    "note": "проверьте 'Массив.Добавить'",
                },
                "hint": "Возможно, вы имели в виду 'Массив.Добавить' для source",
            }
        return {
            "found": True,
            "path": [{"id": "card:a", "name": "Добавить"}],
            "edges": [],
            "length": 0,
            "resolved": {"source": {"query": source, "name": "Добавить", "exact": False}, "target": {"query": target, "name": "Число", "exact": True}},
            "auto_resolved": ["source"],
            "direction": "both",
            "max_depth": 4,
        }


def test_path_typo_retry_does_not_emit_auto_resolved() -> None:
    """help://schema: auto_resolved is for corrections WITHOUT query_correction."""
    stub = _StubTypoPathSearcher()
    mcp = create_server(stub)
    tool = {t.name: t for t in mcp._tool_manager.list_tools()}["graph"]
    res = tool.fn(mode="path", source="Массив.Даабвить", target="Число")
    payload = json.loads(res.content[0].text)
    assert payload.get("found") is True
    assert payload.get("query_correction", {}).get("to") == "Массив.Добавить"
    assert payload.get("auto_resolved") == []


def test_help_schema_declares_sql_result_and_rerank_coverage_subfields() -> None:
    mcp = create_server(_StubTypoPathSearcher())
    schema = str(mcp._resource_manager._resources["help://schema"].fn())
    for token in ("sql_result", "SQLResult", "shown_results", "returned_scores", "complete / partial"):
        assert token in schema, token