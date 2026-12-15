"""MCP server: four tools that answer with every platform version at once.

The tool surface is deliberately small: ``search``, ``object``, ``graph`` and a
read-only ``sql``.  Each answer carries the versions where an object exists and
the diff between its states, because the database holds several platform
versions under one root.
"""

from __future__ import annotations

import logging
from typing import Annotated, Any, Literal, NotRequired, TypedDict

import pydantic_core
from mcp.server.mcpserver import MCPServer
from mcp.types import CallToolResult, TextContent, ToolAnnotations

from . import __version__
from .search import Searcher
from .store import EDGE_TABLES

log = logging.getLogger(__name__)

class SQLResult(TypedDict):
    """Stable structured contract returned by the ``sql`` tool."""

    ok: bool
    rows: list[Any]
    count: int
    truncated: bool
    is_error: NotRequired[bool]
    query: NotRequired[str]
    note: NotRequired[str]
    hint: NotRequired[str]
    error: NotRequired[str]
    error_ru: NotRequired[str]


class SearchPayload(TypedDict):
    ok: bool
    query: str
    results: list[Any]
    versions: list[str]
    suggestions: NotRequired[list[str]]
    hint: NotRequired[str]
    truncated: NotRequired[bool]
    is_error: NotRequired[bool]
    error: NotRequired[str]


class ObjectPayload(TypedDict):
    ok: bool
    found: bool
    name: NotRequired[str]
    object: NotRequired[dict[str, Any]]
    owner: NotRequired[Any]
    # searcher.object() returns grouped maps, not flat lists, for these two fields.
    members: NotRequired[dict[str, Any]]
    types: NotRequired[dict[str, Any]]
    examples: NotRequired[list[Any]]
    see_also: NotRequired[list[Any]]
    versions: NotRequired[list[Any]]
    suggestions: NotRequired[list[str]]
    hint: NotRequired[str]
    ambiguous: NotRequired[bool]
    alternatives: NotRequired[list[Any]]
    alias_used: NotRequired[str]
    alias_of: NotRequired[str]
    is_error: NotRequired[bool]
    error: NotRequired[str]


class GraphPayload(TypedDict):
    ok: bool
    query: NotRequired[str]
    edges: NotRequired[list[Any]]
    hint: NotRequired[str]
    warning: NotRequired[str]
    is_error: NotRequired[bool]
    error: NotRequired[str]


INSTRUCTIONS = """\
Справка платформы 1С:Предприятие 8 как граф объектов с гибридным поиском.

Инструменты:
* search(query) — найти объекты (методы, свойства, типы, функции, примеры).
  Ответ сгруппирован по объектам; `versions` — все версии платформы, где объект
  есть, `states` — варианты объекта (если между версиями он менялся).
* object(name) — всё окружение объекта одним вызовом: сигнатура, параметры,
  типы, методы и свойства владельца, примеры, «см. также», история версий.
  Принимает точное имя, `Тип.Метод`, английское имя, `card:...` ID или
  canonical_id из результатов search().
* graph(mode=...) — соседи, похожие объекты, путь между объектами, поиск по
  рёбрам («что возвращает таблицу значений»). Для name/source/target можно
  передавать те же ID, что вернул search/object.
* sql(query) — read-only SurrealQL для нестандартных вопросов.

Имена можно писать по-русски (`РегистрНакопления.Остатки`) или по-английски
(`AccumulationRegister.Records`). Фильтр `version` ограничивает одну версию.
Если объект не найден — смотри `suggestions`/`hint` в ответе и повтори с точным именем.
"""


def create_server(searcher: Searcher, *, name: str = "platform-help") -> MCPServer:
    versions = searcher.versions
    version_hint = ", ".join(versions) if versions else "нет данных"
    mcp = MCPServer(
        name,
        version=__version__,
        instructions=INSTRUCTIONS + f"\nДоступные версии: {version_hint}.\n",
    )
    annotations = ToolAnnotations(
        title="platform-help",
        read_only_hint=True,
        destructive_hint=False,
        open_world_hint=False,
    )

    def _result(payload: Any, *, kind: str) -> CallToolResult:
        """One JSON object in both text and structured channels, with honest isError."""
        if not isinstance(payload, dict):
            payload = {"ok": True, "rows": payload, "count": 1, "truncated": False} if kind == "sql" else {"ok": True, "data": payload}
        data: dict[str, Any] = dict(payload)
        failed = data.get("ok") is False or data.get("is_error") is True or bool(data.get("error"))
        data["ok"] = not failed
        if kind == "sql":
            data.setdefault("rows", [])
            data.setdefault("count", 0)
            data.setdefault("truncated", False)
        elif kind == "search":
            data.setdefault("query", "")
            data.setdefault("results", [])
            data.setdefault("versions", list(versions))
        elif kind == "object":
            data.setdefault("found", False)
        if failed:
            data["is_error"] = True
            data.setdefault("error", "Ошибка запроса. Уточните параметры и повторите вызов.")
            data.setdefault("hint", "Используйте search() для поиска точного имени или sql() с read-only SELECT.")
        text = pydantic_core.to_json(data, fallback=str, indent=2).decode()
        return CallToolResult(
            content=[TextContent(type="text", text=text)],
            structured_content=data,
            is_error=failed,
        )

    @mcp.tool(structured_output=True, annotations=annotations)
    def search(
        query: str,
        limit: int = 8,
        version: str | None = None,
        kind: str | None = None,
    ) -> Annotated[CallToolResult, SearchPayload]:
        """Гибридный поиск по справке; результат сразу по всем версиям платформы.

        Args:
            query: запрос: имя объекта, путь `Тип.Метод`, фрагмент кода или проза.
            limit: сколько объектов вернуть.
            version: ограничить одной версией платформы (например 8.3.27.2490).
            kind: type, method, property, constructor, global_function или example.
        """
        return _result(searcher.search(query, limit=limit, version=version, kind=kind), kind="search")

    @mcp.tool(structured_output=True, annotations=annotations)
    def object(name: str, version: str | None = None) -> Annotated[CallToolResult, ObjectPayload]:
        """Всё окружение объекта: сигнатура, параметры, члены, примеры, связи, история.

        Args:
            name: точное имя, путь `Тип.Метод`, английское имя, `card:...` ID или canonical_id из search().
            version: версия, из которой брать основное состояние (по умолчанию новая).
        """
        return _result(searcher.object(name, version=version), kind="object")

    @mcp.tool(structured_output=True, annotations=annotations)
    def graph(
        mode: Literal["neighbors", "similar", "path", "edges"] = "neighbors",
        name: str | None = None,
        source: str | None = None,
        target: str | None = None,
        query: str | None = None,
        relation: str | None = None,
        direction: Literal["both", "in", "out"] = "both",
        limit: int = 20,
    ) -> Annotated[CallToolResult, GraphPayload]:
        """Связи графа: соседи, похожие, путь, поиск по рёбрам.

        Args:
            mode: neighbors — связи объекта; similar — семантически близкие;
                path — кратчайший путь между source и target; edges — поиск по
                тексту связей («кто возвращает таблицу значений»).
            name: объект для neighbors/similar (имя, Type.Member, card:... или canonical_id).
            source: начало пути для mode=path.
            target: конец пути для mode=path.
            query: текст для mode=edges.
            relation: ограничить тип связи (has_method, returns_type, ...).
            direction: направление обхода для neighbors.
            limit: предел числа результатов.
        """
        if mode == "neighbors":
            if not name:
                return _result({"error": "Для mode=neighbors укажите name (имя объекта или card:... ID)." }, kind="graph")
            return _result(searcher.neighbors(name, direction=direction, relation=relation, limit=limit), kind="graph")
        if mode == "similar":
            if not name:
                return _result({"error": "Для mode=similar укажите name (имя объекта или card:... ID)."}, kind="graph")
            return _result(searcher.similar(name, limit=limit), kind="graph")
        if mode == "path":
            if not source or not target:
                return _result({"error": "Для mode=path укажите source и target — две точки пути."}, kind="graph")
            return _result(searcher.path(source, target), kind="graph")
        if not query:
            return _result({"error": "Для mode=edges укажите query — текст связи, например 'возвращает ТаблицаЗначений'."}, kind="graph")
        return _result(searcher.edges(query, limit=limit, relation=relation), kind="graph")

    @mcp.tool(structured_output=True, annotations=annotations)
    def sql(query: str) -> Annotated[CallToolResult, SQLResult]:
        """Read-only SurrealQL по таблицам card, manifest, synonym, relation_meta и связям.

        Возвращает тот же JSON-объект и в text content, и в structuredContent:
        {ok, query, rows, count, truncated, note?, hint?}. Ошибка guard/выполнения
        дополнительно помечается is_error=true на уровне MCP. Пустой результат:
        ok=true, rows=[], count=0. count() без GROUP ALL дополняется GROUP ALL.

        Пример: SELECT name, syntax FROM card WHERE kind = 'method' AND version = '8.3.27.2490' LIMIT 5.
        """
        try:
            payload = searcher.sql(query)
        except Exception as exc:
            payload = {
                "ok": False,
                "is_error": True,
                "error": str(exc),
                "hint": "Ошибка выполнения SQL. Используйте read-only SELECT/INFO/SHOW/RETURN.",
            }
        return _result(payload, kind="sql")

    @mcp.resource("help://stats")
    def stats_resource() -> dict[str, Any]:
        """Размеры базы, версии, модель эмбеддингов и справочник связей."""
        return searcher.stats()

    @mcp.resource("help://versions")
    def versions_resource() -> dict[str, Any]:
        """Версии платформы, загруженные в базу."""
        return {"versions": searcher.versions, "manifest": searcher.manifest}

    @mcp.resource("help://schema")
    def schema_resource() -> dict[str, Any]:
        """Поля карточек и связи графа с их смыслом."""
        return {
            "card": [
                "kind",
                "name",
                "english_name",
                "type_name",
                "syntax",
                "params",
                "returns",
                "property_types",
                "contexts",
                "min_version",
                "versions",
                "canonical_id",
                "keys",
                "search_text",
            ],
            "relations": sorted(EDGE_TABLES),
            "note": "edge.versions — все версии, где связь идентична; edge.version — первая.",
        }

    @mcp.resource("help://relations")
    def relations_resource() -> Any:
        """Справочник связей: смысл, направление, вес."""
        return searcher.sql("SELECT * FROM relation_meta ORDER BY label")

    return mcp


__all__ = ["create_server", "INSTRUCTIONS"]
