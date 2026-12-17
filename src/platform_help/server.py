"""MCP server: four tools that answer with every platform version at once.

The tool surface is deliberately small: ``search``, ``object``, ``graph`` and a
read-only ``sql``.  Each answer carries the versions where an object exists and
the diff between its states, because the database holds several platform
versions under one root.
"""

from __future__ import annotations

import logging
from typing import Annotated, Any, NotRequired, TypedDict

import pydantic_core
from mcp.server.mcpserver import MCPServer
from mcp.types import CallToolResult, TextContent, ToolAnnotations
from pydantic import WithJsonSchema

from . import __version__
from .search import Searcher
from .store import EDGE_TABLES

log = logging.getLogger(__name__)

# Validation lives inside the tools: MCP/Python-level type errors would otherwise
# produce English pydantic text with structuredContent=null.
SEARCH_KINDS = ("type", "method", "property", "constructor", "global_function", "example")
GRAPH_MODES = ("neighbors", "similar", "path", "edges")
GRAPH_DIRECTIONS = ("both", "in", "out")


class _BadArgument(ValueError):
    """A list/dict arrived where the tool expects a scalar argument."""


def _text(value: Any) -> str | None:
    """Normalize LLM client input before validation; keep errors in Russian."""
    if value is None:
        return None
    if isinstance(value, str):
        return value
    if isinstance(value, (int, float, bool)):
        return str(value)
    raise _BadArgument("Аргумент должен быть строкой, числом или null; списки и объекты не поддерживаются.")


def _integer(value: Any, default: int) -> int:
    if value is None:
        return default
    if isinstance(value, (list, tuple, dict, set)):
        raise _BadArgument("Аргумент limit должен быть числом или null, не списком/объектом.")
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def _arg_error(exc: Exception, kind: str) -> Any:
    """Build a Russian, structured error for a rejected argument."""
    from mcp.types import CallToolResult, TextContent

    data = {
        "ok": False,
        "is_error": True,
        "error": str(exc),
        "hint": "Передайте одно скалярное значение (строку, число или null).",
    }
    payload: dict[str, Any] = dict(data)
    if kind == "sql":
        payload.update(rows=[], count=0, truncated=False)
    elif kind == "search":
        payload.update(query="", results=[], suggestions=[], versions=[])
    elif kind == "object":
        payload.update(found=False, resolved=False)
    text = pydantic_core.to_json(payload, fallback=str, indent=2).decode()
    return CallToolResult(
        content=[TextContent(type="text", text=text)],
        structured_content=payload,
        is_error=True,
    )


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
    available_versions: NotRequired[list[str]]
    suggestions: NotRequired[list[str]]
    hint: NotRequired[str]
    truncated: NotRequired[bool]
    note: NotRequired[str]
    overloaded: NotRequired[list[Any]]
    is_error: NotRequired[bool]
    error: NotRequired[str]


class ObjectPayload(TypedDict):
    ok: bool
    found: bool
    # found=False is a legitimate miss, not a tool failure: keep ok=true and mark it explicitly.
    resolved: NotRequired[bool]
    changed: NotRequired[bool]
    version_note: NotRequired[dict[str, Any]]
    parent_found: NotRequired[dict[str, Any]]
    member_suggestions: NotRequired[list[Any]]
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
    found: NotRequired[bool]
    object: NotRequired[dict[str, Any]]
    edges: NotRequired[list[Any]]
    similar: NotRequired[list[Any]]
    path: NotRequired[list[Any]]
    length: NotRequired[int]
    total_edges: NotRequired[int]
    truncated: NotRequired[bool]
    relations_scanned: NotRequired[list[str]]
    available_relations: NotRequired[list[str]]
    name: NotRequired[str]
    source: NotRequired[Any]
    target: NotRequired[Any]
    suggestions: NotRequired[Any]
    parent_found: NotRequired[Any]
    member_suggestions: NotRequired[Any]
    member_suggestions_names: NotRequired[Any]
    errors: NotRequired[list[Any]]
    hint: NotRequired[str]
    warning: NotRequired[str]
    is_error: NotRequired[bool]
    error: NotRequired[str]
    resolved: NotRequired[dict[str, Any]]
    auto_resolved: NotRequired[list[str]]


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
        query: Annotated[Any, WithJsonSchema({
            "type": "string",
            "description": (
                "Запрос: имя объекта, путь 'Тип.Метод', фрагмент кода или проза. "
                "Обязателен; пустой запрос вернёт структурированную ошибку."
            ),
        })] = None,
        limit: Annotated[Any, WithJsonSchema({
            "type": "integer", "minimum": 1, "maximum": 50, "default": 8,
            "description": (
                "Сколько объектов вернуть (по умолчанию 8). Значения больше 50 "
                "урезаются сервером до 50 с флагом truncated."
            ),
        })] = 8,
        version: Annotated[Any, WithJsonSchema({
            "anyOf": [{"type": "string"}, {"type": "null"}],
            "default": None,
            "description": (
                "Ограничить одной версией платформы (например 8.3.27.2490); "
                "null - все версии. enum перечисляет версии этого сервера."
            ),
        })] = None,
        kind: Annotated[Any, WithJsonSchema({
            "anyOf": [{"type": "string", "enum": list(SEARCH_KINDS)}, {"type": "null"}],
            "default": None,
            "description": "Фильтр по виду объекта; null - без фильтра.",
        })] = None,
    ) -> Annotated[CallToolResult, SearchPayload]:
        """Гибридный поиск по справке; результат сразу по всем версиям платформы.

        Args:
            query: запрос: имя объекта, путь `Тип.Метод`, фрагмент кода или проза.
            limit: сколько объектов вернуть.
            version: ограничить одной версией платформы (например 8.3.27.2490).
            kind: type, method, property, constructor, global_function или example.
        """
        try:
            query, version, kind = _text(query), _text(version), _text(kind)
            limit = _integer(limit, 8)
        except _BadArgument as exc:
            return _arg_error(exc, "search")
        if query is None or not query.strip():
            return _result(
                {
                    "error": "Пустой запрос search(). Укажите имя объекта, 'Тип.Метод', фрагмент кода или ключевые слова 1С.",
                    "hint": "Например: search('ТаблицаЗначений НайтиСтроки') или search('ИнтернетПрокси').",
                },
                kind="search",
            )
        if kind is not None and kind not in SEARCH_KINDS:
            return _result(
                {
                    "error": f"Неизвестный kind='{kind}'. Допустимые значения: {', '.join(SEARCH_KINDS)}.",
                    "query": query,
                    "hint": "Уберите kind или повторите поиск с корректным видом объекта.",
                },
                kind="search",
            )
        return _result(searcher.search(query, limit=limit, version=version, kind=kind), kind="search")

    @mcp.tool(structured_output=True, annotations=annotations)
    def object(
        name: Annotated[Any, WithJsonSchema({
            "type": "string",
            "description": (
                "Точное имя, путь 'Тип.Метод', английское имя, card:... ID или "
                "canonical_id из результатов search(). Обязателен."
            ),
        })] = None,
        version: Annotated[Any, WithJsonSchema({
            "anyOf": [{"type": "string"}, {"type": "null"}],
            "default": None,
            "description": "Версия для основного состояния; null - самая новая. enum - версии сервера.",
        })] = None,
    ) -> Annotated[CallToolResult, ObjectPayload]:
        """Всё окружение объекта: сигнатура, параметры, члены, примеры, связи, история.

        Args:
            name: точное имя, путь `Тип.Метод`, английское имя, `card:...` ID или canonical_id из search().
            version: версия, из которой брать основное состояние (по умолчанию новая).
        """
        try:
            name, version = _text(name), _text(version)
        except _BadArgument as exc:
            return _arg_error(exc, "object")
        if name is None or not name.strip():
            return _result(
                {
                    "error": "Пустое имя object(). Укажите точное имя, 'Тип.Метод', английское имя, card:... ID или canonical_id.",
                    "hint": "Например: object('ТаблицаЗначений.НайтиСтроки') или object('card:t028e6a54b9d0729b').",
                },
                kind="object",
            )
        return _result(searcher.object(name, version=version), kind="object")

    @mcp.tool(structured_output=True, annotations=annotations)
    def graph(
        mode: Annotated[Any, WithJsonSchema({
            "type": "string", "enum": list(GRAPH_MODES), "default": "neighbors",
            "description": (
                "neighbors - связи объекта (нужен name); similar - семантически близкие (name); "
                "path - кратчайший путь (source+target); edges - поиск по тексту связей (query)."
            ),
        })] = "neighbors",
        name: Annotated[Any, WithJsonSchema({
            "anyOf": [{"type": "string"}, {"type": "null"}], "default": None,
            "description": "Объект для neighbors/similar: имя, Тип.Метод, card:... ID или canonical_id.",
        })] = None,
        source: Annotated[Any, WithJsonSchema({
            "anyOf": [{"type": "string"}, {"type": "null"}], "default": None,
            "description": "Начало пути для mode=path.",
        })] = None,
        target: Annotated[Any, WithJsonSchema({
            "anyOf": [{"type": "string"}, {"type": "null"}], "default": None,
            "description": "Конец пути для mode=path.",
        })] = None,
        query: Annotated[Any, WithJsonSchema({
            "anyOf": [{"type": "string"}, {"type": "null"}], "default": None,
            "description": "Текст для mode=edges, например 'возвращает ТаблицаЗначений'.",
        })] = None,
        relation: Annotated[Any, WithJsonSchema({
            "anyOf": [{"type": "string", "enum": sorted(EDGE_TABLES)}, {"type": "null"}],
            "default": None,
            "description": "Ограничить тип связи; null - все relation-таблицы.",
        })] = None,
        direction: Annotated[Any, WithJsonSchema({
            "type": "string", "enum": list(GRAPH_DIRECTIONS), "default": "both",
            "description": "Направление обхода для mode=neighbors.",
        })] = "both",
        limit: Annotated[Any, WithJsonSchema({
            "type": "integer", "minimum": 1, "default": 20,
            "description": (
                "Предел числа результатов (по умолчанию 20; жёсткого серверного "
                "среза нет, для neighbors практически разумно до ~200)."
            ),
        })] = 20,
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
        try:
            mode, direction = _text(mode) or "neighbors", _text(direction) or "both"
            name, source, target = _text(name), _text(source), _text(target)
            query, relation = _text(query), _text(relation)
            limit = _integer(limit, 20)
        except _BadArgument as exc:
            return _arg_error(exc, "graph")
        if mode not in GRAPH_MODES:
            return _result(
                {
                    "error": f"Неизвестный mode='{mode}'. Допустимые значения: {', '.join(GRAPH_MODES)}.",
                    "hint": "Выберите один из перечисленных режимов графа.",
                },
                kind="graph",
            )
        if direction not in GRAPH_DIRECTIONS:
            return _result(
                {
                    "error": f"Неизвестное direction='{direction}'. Допустимые значения: {', '.join(GRAPH_DIRECTIONS)}.",
                    "hint": "Используйте both (обе стороны), in (входящие) или out (исходящие).",
                },
                kind="graph",
            )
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
    def sql(
        query: Annotated[Any, WithJsonSchema({
            "type": "string",
            "description": (
                "Read-only SurrealQL (SELECT/INFO/SHOW/RETURN) по card, manifest, synonym, "
                "relation_meta и 10 relation-таблицам. Обязателен."
            ),
        })] = None,
    ) -> Annotated[CallToolResult, SQLResult]:
        """Read-only SurrealQL по таблицам card, manifest, synonym, relation_meta и связям.

        Возвращает тот же JSON-объект и в text content, и в structuredContent:
        {ok, query, rows, count, truncated, note?, hint?}. Ошибка guard/выполнения
        дополнительно помечается is_error=true на уровне MCP. Пустой результат:
        ok=true, rows=[], count=0. count() без GROUP ALL дополняется GROUP ALL.

        Пример: SELECT name, syntax FROM card WHERE kind = 'method' AND version = '8.3.27.2490' LIMIT 5.
        SELECT DISTINCT version FROM manifest обрабатывается программно (список версий). Для
        кириллических псевдонимов/полей используйте backticks (`Имя`) или ASCII-псевдоним.
        """
        try:
            query = _text(query)
        except _BadArgument as exc:
            return _arg_error(exc, "sql")
        if query is None or not query.strip():
            return _result(
                {
                    "error": "Пустой SQL-запрос. Передайте read-only SELECT/INFO/SHOW/RETURN.",
                    "hint": "Например: sql(\"SELECT name, syntax FROM card WHERE kind = 'method' LIMIT 5\").",
                },
                kind="sql",
            )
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

    # Display-side contract completion. Runtime validation intentionally stays
    # inside the tools (Russian structured errors); these edits only enrich
    # inputSchema: required markers and the per-server version enum. They are
    # best-effort: if the library layout changes, tools keep working with the
    # generated schema as-is.
    try:
        for _tname, _req in (("search", ["query"]), ("object", ["name"]), ("sql", ["query"])):
            _t = mcp._tool_manager.get_tool(_tname)  # noqa: SLF001
            if _t is not None:
                _t.parameters["required"] = _req
                for _rn in _req:
                    # A required parameter must not advertise a default value.
                    _t.parameters.get("properties", {}).get(_rn, {}).pop("default", None)
        if versions:
            for _tname in ("search", "object"):
                _t = mcp._tool_manager.get_tool(_tname)  # noqa: SLF001
                _prop = _t.parameters.get("properties", {}).get("version", {}) if _t else {}
                for _sub in _prop.get("anyOf", []):
                    if _sub.get("type") == "string":
                        _sub["enum"] = list(versions)
    except Exception:  # pragma: no cover - schema polish must never break serving
        log.debug("inputSchema completion skipped", exc_info=True)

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
