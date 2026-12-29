"""Regression tests for the R140 audit fixes (read-time, no corpus/sidecar rebuild)."""

from __future__ import annotations

from platform_help.search import Searcher, _display_member
from platform_help.server import GraphPayload, create_server


def _stub_searcher() -> Searcher:
    s = object.__new__(Searcher)
    s.versions = ["8.3.27.2490"]
    s.manifest = {}
    return s


def test_template_member_display_and_map_key() -> None:
    row = {
        "id": "card:x",
        "name": "<Имя",
        "type_name": "СправочникМенеджер.<Имя справочника>",
        "syntax": "НайтиПоНаименованию(<Наименование>)",
    }
    disp = _display_member(row)
    assert disp["name"] == "НайтиПоНаименованию"
    assert disp["parameterized"] is True
    assert disp["name_template"] == "<Имя справочника>"
    key = str(disp["name"]).lower().replace("ё", "е")
    assert key == "найтипонаименованию"


def test_stem_coverage_does_not_accept_short_generic_prefix() -> None:
    hay = "Запрос.УстановитьПараметр"
    assert Searcher._stem_covers("установитьтекст", hay.lower()) is False
    assert Searcher._stem_covers("установитьпараметр", hay.lower()) is True


def test_graph_suggestions_declared_as_flat_string_array() -> None:
    assert "NotRequired[list[str]]" in str(GraphPayload.__annotations__["suggestions"])
    s = _stub_searcher()
    mcp = create_server(s)
    text = str(mcp._resource_manager._resources["help://schema"].fn())
    for marker in (
        "audit R140/M-1",
        "audit R140/L-1",
        "audit R140/L-2",
        "audit R140/L-3",
        "rank_over_score (финальный window)",
        "edges[] по режимам graph",
        "object().name",
        "english_substr",
        "audit R139/N-1",
        "audit R139/N-2",
        "audit R139/N-3",
        "audit R139/N-4",
        "audit R138/B",
        "suggestions (форма)",
        "parameterized / name_template / display_name",
        "72%",
    ):
        assert marker in text
