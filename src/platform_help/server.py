"""MCP server: four tools that answer with every platform version at once.

The tool surface is deliberately small: ``search``, ``object``, ``graph`` and a
read-only ``sql``.  Each answer carries the versions where an object exists and
the diff between its states, because the database holds several platform
versions under one root.
"""

from __future__ import annotations

import logging
from typing import Any, Literal

from mcp.server.mcpserver import MCPServer

from . import __version__
from .search import Searcher
from .store import EDGE_TABLES

log = logging.getLogger(__name__)

INSTRUCTIONS = """\
Справка платформы 1С:Предприятие 8 как граф объектов с гибридным поиском.

Инструменты:
* search(query) — найти объекты (методы, свойства, типы, функции, примеры).
  Ответ сгруппирован по объектам; `versions` — все версии платформы, где объект
  есть, `states` — варианты объекта (если между версиями он менялся).
* object(name) — всё окружение объекта одним вызовом: сигнатура, параметры,
  типы, методы и свойства владельца, примеры, «см. также», история версий.
* graph(mode=...) — соседи, похожие объекты, путь между объектами, поиск по
  рёбрам («что возвращает таблицу значений»).
* sql(query) — read-only SurrealQL для нестандартных вопросов.

Имена можно писать по-русски (`РегистрНакопления.Остатки`) или по-английски
(`AccumulationRegister.Records`). Фильтр `version` ограничивает одну версию.
"""


def create_server(searcher: Searcher, *, name: str = "platform-help") -> MCPServer:
    versions = searcher.versions
    version_hint = ", ".join(versions) if versions else "нет данных"
    mcp = MCPServer(
        name,
        version=__version__,
        instructions=INSTRUCTIONS + f"\nДоступные версии: {version_hint}.\n",
    )

    @mcp.tool()
    def search(
        query: str,
        limit: int = 8,
        version: str | None = None,
        kind: str | None = None,
    ) -> dict[str, Any]:
        """Гибридный поиск по справке; результат сразу по всем версиям платформы.

        Args:
            query: запрос: имя объекта, путь `Тип.Метод`, фрагмент кода или проза.
            limit: сколько объектов вернуть.
            version: ограничить одной версией платформы (например 8.3.27.2490).
            kind: type, method, property, constructor, global_function или example.
        """
        return searcher.search(query, limit=limit, version=version, kind=kind)

    @mcp.tool()
    def object(name: str, version: str | None = None) -> dict[str, Any]:
        """Всё окружение объекта: сигнатура, параметры, члены, примеры, связи, история.

        Args:
            name: имя объекта или путь `Тип.Метод`.
            version: версия, из которой брать основное состояние (по умолчанию новая).
        """
        return searcher.object(name, version=version)

    @mcp.tool()
    def graph(
        mode: Literal["neighbors", "similar", "path", "edges"] = "neighbors",
        name: str | None = None,
        source: str | None = None,
        target: str | None = None,
        query: str | None = None,
        relation: str | None = None,
        direction: Literal["both", "in", "out"] = "both",
        limit: int = 20,
    ) -> dict[str, Any]:
        """Связи графа: соседи, похожие, путь, поиск по рёбрам.

        Args:
            mode: neighbors — связи объекта; similar — семантически близкие;
                path — кратчайший путь между source и target; edges — поиск по
                тексту связей («кто возвращает таблицу значений»).
            name: объект для neighbors/similar.
            source: начало пути для mode=path.
            target: конец пути для mode=path.
            query: текст для mode=edges.
            relation: ограничить тип связи (has_method, returns_type, ...).
            direction: направление обхода для neighbors.
            limit: предел числа результатов.
        """
        if mode == "neighbors":
            if not name:
                return {"error": "name is required for mode=neighbors"}
            return searcher.neighbors(name, direction=direction, limit=limit)
        if mode == "similar":
            if not name:
                return {"error": "name is required for mode=similar"}
            return searcher.similar(name, limit=limit)
        if mode == "path":
            if not source or not target:
                return {"error": "source and target are required for mode=path"}
            return searcher.path(source, target)
        if not query:
            return {"error": "query is required for mode=edges"}
        return searcher.edges(query, limit=limit, relation=relation)

    @mcp.tool()
    def sql(query: str) -> Any:
        """Read-only SurrealQL по таблицам card, manifest, synonym, relation_meta и связям.

        Пример: SELECT name, syntax FROM card WHERE kind = 'method' AND version = '8.3.27.2490' LIMIT 5.
        """
        try:
            return searcher.sql(query)
        except ValueError as exc:
            return {"error": str(exc)}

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
