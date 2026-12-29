"""Regressions for R171/N-1 (INSTRUCTIONS) and R171/N-6 (two-end path typo retry)."""

from __future__ import annotations

import json

from platform_help.server import INSTRUCTIONS, create_server


class _StubTwoEndTypoPathSearcher:
    versions = ["8.3.27.2490"]

    def __init__(self) -> None:
        self.calls: list[tuple[str, str]] = []

    def path(self, source: str, target: str, **kw):
        self.calls.append((source, target))
        if source == "Массив" and target == "Число":
            return {
                "found": True,
                "path": [{"id": "card:a", "name": "Массив"}],
                "edges": [],
                "length": 0,
                "resolved": {"source": {"query": source, "name": "Массив", "exact": True},
                             "target": {"query": target, "name": "Число", "exact": True}},
                "auto_resolved": ["source", "target"],
                "direction": "both",
                "max_depth": 4,
            }
        return {
            "found": False,
            "ambiguous": False,
            "query_correction": {
                "from": "Масссив",
                "to": "Массив",
                "role": "source",
                "note": "проверьте 'Массив'",
            },
            "other_query_corrections": [
                {
                    "from": "Числоо",
                    "to": "Число",
                    "role": "target",
                    "note": "проверьте 'Число'",
                }
            ],
            "hint": "Возможно, вы имели в виду 'Массив' для source, 'Число' для target",
        }


def test_path_applies_both_role_corrections_in_one_call() -> None:
    stub = _StubTwoEndTypoPathSearcher()
    mcp = create_server(stub)
    tool = {t.name: t for t in mcp._tool_manager.list_tools()}["graph"]
    res = tool.fn(mode="path", source="Масссив", target="Числоо")
    payload = json.loads(res.content[0].text)
    assert payload.get("found") is True
    assert stub.calls[-1] == ("Массив", "Число")
    assert payload["query_correction"]["to"] == "Массив"
    assert payload["other_query_corrections"][0]["to"] == "Число"
    assert "путь построен" in payload["query_correction"]["note"]
    assert "путь построен" in payload["other_query_corrections"][0]["note"]
    assert payload.get("auto_resolved") == []


def test_instructions_document_rerank_coverage() -> None:
    for token in ("rerank_coverage", "degraded", "sources", "rank_over_score", "R171/N-1"):
        assert token in INSTRUCTIONS, token
