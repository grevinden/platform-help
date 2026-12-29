"""Regression test for the R148/O-5 graph path typo auto-resolution."""

from __future__ import annotations

from platform_help.server import create_server


class _StubPathSearcher:
    versions = ["8.3.27.2490"]

    def __init__(self) -> None:
        self.calls: list[tuple[str, str, dict]] = []

    def path(self, source: str, target: str, **kw):
        self.calls.append((source, target, kw))
        if source == "Масссив":
            return {
                "found": False,
                "ambiguous": False,
                "suggestions": ["Массив"],
                "query_correction": {
                    "from": "Масссив", "to": "Массив", "role": "source",
                    "note": "проверьте 'Массив'",
                },
                "hint": "Возможно, вы имели в виду 'Массив' для source",
            }
        return {
            "found": True,
            "path": [{"from": source, "to": target}],
            "length": 1,
        }


def test_graph_path_applies_unambiguous_typo_correction() -> None:
    """R148/O-5: path('Масссив','Число') builds the corrected path, not found=false."""
    stub = _StubPathSearcher()
    mcp = create_server(stub)
    tool = {t.name: t for t in mcp._tool_manager.list_tools()}["graph"]
    res = tool.fn(mode="path", source="Масссив", target="Число")
    import json
    payload = json.loads(res.content[0].text)
    assert [c[:2] for c in stub.calls] == [("Масссив", "Число"), ("Массив", "Число")]
    assert payload.get("found") is True
    assert payload.get("query_correction", {}).get("to") == "Массив"
    assert "Масссив" in str(payload.get("note") or "")