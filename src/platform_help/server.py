"""MCP server: four tools that answer with every platform version at once.

The tool surface is deliberately small: ``search``, ``object``, ``graph`` and a
read-only ``sql``.  Each answer carries the versions where an object exists and
the diff between its states, because the database holds several platform
versions under one root.
"""

from __future__ import annotations

import inspect
import json
import logging
import re
import time
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Annotated, Any, NotRequired, TypedDict

import pydantic_core
from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ResourceNotFoundError, ToolError
from mcp.shared.exceptions import MCPError
from mcp.types import CallToolResult, TextContent, ToolAnnotations
from pydantic import ValidationError, WithJsonSchema
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.requests import Request
from starlette.responses import JSONResponse, Response, StreamingResponse

from . import __version__
from .search import Searcher
from .store import EDGE_TABLES

# 'object' is shadowed by the tool function inside create_server; keep a
# module-level handle to the real builtin for the R214/M-2 patch below.
_set_builtin_attr = object.__setattr__

log = logging.getLogger(__name__)

# Validation lives inside the tools: MCP/Python-level type errors would otherwise
# produce English pydantic text with structuredContent=null.
SEARCH_KINDS = ("type", "method", "property", "constructor", "global_function", "example")
GRAPH_MODES = ("neighbors", "similar", "path", "edges")
GRAPH_DIRECTIONS = ("both", "in", "out")
FEEDBACK_CATEGORIES = (
    "wrong_answer", "missing_data", "confusing", "slow", "idea", "other",
)
FEEDBACK_SEVERITIES = ("low", "medium", "high")
FEEDBACK_TOOLS = ("search", "object", "graph", "sql", "feedback", "feedback_list", "other")


class _BadArgument(ValueError):
    """A list/dict arrived where the tool expects a scalar argument."""


class _RussianValidationErrors:
    """Framework-level validation failures (missing/malformed request params,
    e.g. resources/read without uri) come back as English 'Invalid request
    parameters'; localize them into the same Russian contract as tool errors
    (audit R53 / fb-8e4a3e1ee898)."""

    async def __call__(self, ctx: Any, call_next: Any) -> Any:
        try:
            return await call_next(ctx)
        except ValidationError as exc:
            fields: list[str] = []
            for err in exc.errors()[:4]:
                loc = ".".join(str(part) for part in err.get("loc", ()) if part != "__root__")
                if loc and loc not in fields:
                    fields.append(loc)
            method = getattr(ctx, "method", "") or "запроса"
            raise MCPError(
                code=-32602,
                message=(
                    f"Недопустимые параметры метода {method}"
                    + (f": некорректны поля {', '.join(fields)}" if fields else "")
                    + ". Схемы инструментов — tools/list, ресурсы — resources/list "
                    "(например resources/read требует uri='help://stats')."
                ),
                data="",
            ) from exc


def _invalid_jsonrpc_envelope(body: bytes) -> dict[str, Any] | None:
    """JSON-RPC 2.0 envelope error for bodies the transport would choke on."""
    if not body:
        return None
    try:
        doc = json.loads(body)
    except ValueError:
        return None  # unparsable bodies belong to the -32700 path
    def valid(item: Any) -> bool:
        return (
            isinstance(item, dict)
            and item.get("jsonrpc") == "2.0"
            and (
                isinstance(item.get("method"), str)
                or ("id" in item and ("result" in item or "error" in item))
            )
        )
    if valid(doc):
        return None
    doc_id = doc.get("id") if isinstance(doc, dict) else None
    if isinstance(doc, list):
        problem = (
            "Пакетные массивы этим транспортом не поддерживаются — отправляйте "
            "по одному объекту JSON-RPC 2.0 за запрос."
        )
    elif isinstance(doc, dict) and not isinstance(doc.get("method"), str):
        problem = (
            "Объект должен содержать строковое поле method (jsonrpc=\"2.0\", "
            "method, при запросе — id)."
        )
    else:
        problem = (
            "Ожидается объект с jsonrpc=\"2.0\" и method (запрос/уведомление) "
            "либо id + result/error (ответ)."
        )
    return {
        "jsonrpc": "2.0",
        "id": doc_id,
        "error": {
            "code": -32600,
            "message": f"Некорректное JSON-RPC 2.0 сообщение: {problem}",
            "data": {"received": body[:200].decode("utf-8", "replace")},
        },
    }


_DEFAULT_LENGTH_HINT = (
    "Сократите вход: лимит задан контрактом аргумента (см. tools/list)."
)


def _text(
    value: Any,
    name: str = "аргумент",
    max_len: int | None = None,
    guidance: str | None = None,
) -> str | None:
    """Normalize LLM client input before validation; keep errors in Russian.

    Coercing numbers/booleans into strings meant searching for the literal
    '123' when a number was typed instead of a name — silently, unlike
    sql(query=42) which already rejected its type (audit R56 / fb-f2b65e0827e7).
    Every string argument now follows that one rule.
    """
    if value is None:
        return None
    if isinstance(value, str):
        if max_len is not None and len(value) > max_len:
            # Unbounded query length was a service-wide hang: super-long junk
            # queries spent seconds-to-minutes in near-name suggest and could
            # starve every other client (audit R67 / fb-e2ac47961416).
            raise _BadArgument(
                f"Аргумент {name} слишком длинный: {len(value)} символов, "
                f"максимум {max_len}. " + (guidance or _DEFAULT_LENGTH_HINT)
            )
        return value
    raise _BadArgument(
        f"Аргумент {name} должен быть строкой или null; получен тип {type(value).__name__}."
    )


def _integer(value: Any, default: int, name: str = "limit") -> int:
    # Silent fallback to the default for a malformed limit was a hidden
    # argument (audit R53 / fb-2d4e0cc90d79): reject, like unknown args.
    if value is None:
        return default
    if isinstance(value, (list, tuple, dict, set, bool)):
        raise _BadArgument(
            f"Аргумент {name} должен быть целым числом или null, не списком/объектом/флагом."
        )
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        if value.is_integer():
            return int(value)
        raise _BadArgument(f"Аргумент {name} должен быть целым числом; получено {value!r}.")
    # Numeric strings coerced silently contradicted the advertised contract
    # ('скаляры не приводятся молча'); reject them like everything non-int
    # (audit R59 / fb-5c4c5e13f716).
    raise _BadArgument(
        f"Аргумент {name} должен быть JSON-числом или null; получен тип "
        f"{type(value).__name__} ({value!r}). Строковые числа тоже не приводятся."
    )


def _arg_error(
    exc: Exception, kind: str, query: Any = None, defaults: dict[str, Any] | None = None
) -> Any:
    """Build a Russian, structured error for a rejected argument."""
    err = str(exc)
    kind_limits = {
        "search": "search query до 2000 символов",
        "object": "object name до 512 символов",
        "feedback": "feedback message до 4000 символов",
        "sql": "sql query до 8000 символов",
    }
    if "слишком длин" in err.lower():
        # Name the limit of the tool that was actually called (R116/L-3).
        lim = kind_limits.get(kind, "см. tools/list")
        hint = (
            f"Сократите аргумент (лимит: {lim}). Для длинного текста ищите "
            "точное имя/Тип.Метод или ключевые слова."
        )
    else:
        hint = "Скаляры не приводятся молча: строковые аргументы — только строки или null; limit — целое число. Схемы — tools/list."
    # search() documents took_ms as a phase object; keep the same shape on
    # validation errors so strict clients can always read took_ms.total (R116/L-1).
    took: Any = (
        {"embedding": 0.0, "collect": 0.0, "rerank": 0.0, "suggest": 0.0, "overhead": 0.0, "total": 0.0}
        if kind == "search" else 0.0
    )
    data = {
        "ok": False,
        "is_error": True,
        "took_ms": took,
        "error": err,
        "hint": hint,
    }
    payload: dict[str, Any] = dict(data)
    if kind == "sql":
        payload.update(rows=[], count=0, truncated=False)
    elif kind == "search":
        # Completeness markers stay on the envelope even for hard errors, so
        # callers can branch on one key set (audit R67 / fb-3656ce236e5e).
        payload.update(
            query=(query if isinstance(query, str) else ""),
            results=[], suggestions=[], versions=[],
            more_results=False, truncated=False,
            found=False, total=0,
        )
    elif kind == "feedback":
        # Audit R115/N-1: arg-validation errors must still satisfy the declared
        # feedback envelope so callers can branch on one key set.
        payload.update(
            saved=False,
            id="",
            message="",
            category="other",
            severity="medium",
            tool="other",
            path="",
        )
    elif kind == "object":
        payload.update(found=False, resolved=False)
    elif kind == "graph":
        payload.update(found=False, total=0)
    if defaults:
        # A tool whose success envelope has its own required fields (feedback_list)
        # must not lose them on the argument-error branch either (R113/F1).
        for key, value in defaults.items():
            payload.setdefault(key, value)
    text = pydantic_core.to_json(payload, fallback=str, indent=2).decode()
    return CallToolResult(
        content=[TextContent(type="text", text=text)],
        structured_content=payload,
        is_error=True,
    )
class FeedbackResult(TypedDict):
    """Structured confirmation returned by the ``feedback`` tool."""

    ok: bool
    saved: bool
    id: str
    message: str
    category: str
    severity: str
    tool: str
    path: str
    created_at: NotRequired[str]
    server_version: NotRequired[str]
    # The echo fields are present even when the caller omitted them (None).
    query: NotRequired[str | None]
    expected: NotRequired[str | None]
    hint: NotRequired[str]
    error: NotRequired[str]
    duplicate: NotRequired[bool]
    # Validation errors list the accepted values; MCP-level error flag mirrors
    # ok=false (audit R51 / fb-5952180eafa3).
    allowed_categories: NotRequired[list[str]]
    allowed_severities: NotRequired[list[str]]
    allowed_tools: NotRequired[list[str]]
    # Every tool envelope carries took_ms, feedback included (audit R114/2).
    took_ms: NotRequired[Any]
    is_error: NotRequired[bool]


class FeedbackListResult(TypedDict):
    """Structured contract returned by the ``feedback_list`` tool."""

    ok: bool
    items: list[dict[str, Any]]
    count: int
    path: str
    order: str
    total_stored: NotRequired[int]
    truncated: NotRequired[bool]
    note: NotRequired[str]
    hint: NotRequired[str]
    # Errors of this tool answer with the same envelope as every other tool,
    # so the schema must allow it too (R112/L-2).
    took_ms: NotRequired[Any]
    is_error: NotRequired[bool]
    error: NotRequired[str]
    offset: NotRequired[int]
    has_more: NotRequired[bool]


class SQLResult(TypedDict):
    """Stable structured contract returned by the ``sql`` tool."""

    ok: bool
    rows: list[Any]
    count: int
    truncated: bool
    took_ms: NotRequired[Any]
    is_error: NotRequired[bool]
    query: NotRequired[str]
    note: NotRequired[str]
    hint: NotRequired[str]
    error: NotRequired[str]
    error_ru: NotRequired[str]
    error_raw: NotRequired[str]
    # Emitted on the branches that rewrite the statement (shims) or cap long
    # values; a strict validator must know them (R113/F2).
    query_executed: NotRequired[str]
    suggested_query: NotRequired[str]
    warning: NotRequired[str]
    value_caps: NotRequired[dict[str, Any]]


class SearchPayload(TypedDict):
    ok: bool
    query: str
    results: list[Any]
    versions: list[str]
    version_note: NotRequired[dict[str, Any]]
    ranking: NotRequired[str]
    score_note: NotRequired[str]
    low_confidence: NotRequired[bool]
    weak: NotRequired[bool]
    weak_note: NotRequired[str]
    suspicious_owner: NotRequired[list[Any]]
    served_from_cache: NotRequired[bool]
    took_ms: NotRequired[Any]
    degraded: NotRequired[list[str]]
    degraded_note: NotRequired[str]
    rerank_applied: NotRequired[bool]
    rerank_coverage: NotRequired[dict[str, Any]]
    context_mismatch: NotRequired[list[str]]
    cache_scope: NotRequired[str]
    query_correction: NotRequired[dict[str, Any]]
    recognized_names: NotRequired[list[str]]
    promotion_caveat: NotRequired[str]
    near_exact_promoted: NotRequired[dict[str, Any]]
    concept_promoted: NotRequired[dict[str, Any]]
    rank_boost_promoted: NotRequired[dict[str, Any]]
    conceptual_intent: NotRequired[str]
    suggested_clusters: NotRequired[list[str]]
    suggested_cluster_details: NotRequired[list[dict[str, Any]]]
    covered_query_words: NotRequired[list[str]]
    uncovered_query_words: NotRequired[list[str]]
    partial_coverage_note: NotRequired[str]
    rerank_note: NotRequired[str]
    requested_version: NotRequired[str]
    parent_found: NotRequired[dict[str, Any]]
    member_suggestions: NotRequired[list[Any]]
    template_card: NotRequired[Any]
    feedback_hint: NotRequired[str]
    aggregation_note: NotRequired[str]
    confidence_signals: NotRequired[list[Any]]
    available_versions: NotRequired[list[str]]
    suggestions: NotRequired[list[str]]
    hint: NotRequired[str]
    truncated: NotRequired[bool]
    note: NotRequired[str]
    notes: NotRequired[list[str]]
    overloaded: NotRequired[list[Any]]
    identity_gap_note: NotRequired[str]
    more_results: NotRequired[bool]
    is_error: NotRequired[bool]
    error: NotRequired[str]
    # Only on error/validation envelopes, where every tool answers with the
    # same machine-branchable keys (R111/4); successful search() has neither.
    found: NotRequired[bool]
    total: NotRequired[int]
    # Emitted on weak/promoted answers and near-name misses; documented in
    # help://schema but missing from the machine schema (R112/L-2).
    junk_tokens: NotRequired[list[str]]
    partial_low_score_note: NotRequired[str]
    same_name_note: NotRequired[str]
    query_executed: NotRequired[str]
    # In search() this is the marker true (each affected result carries its
    # own identity_gap object); only object() returns the detail object.
    identity_gap: NotRequired[bool]
    ranking_unstable: NotRequired[bool]
    ranking_unstable_reason: NotRequired[str]
    ranking_note: NotRequired[str]
    # True when rank order in results[] is not a descending score order
    # (exact/intent/identity promotion); documented in help://schema (R135/1).
    rank_over_score: NotRequired[bool]


class ObjectPayload(TypedDict):
    ok: bool
    found: bool
    took_ms: NotRequired[Any]
    # found=False is a legitimate miss, not a tool failure: keep ok=true and mark it explicitly.
    resolved: NotRequired[bool]
    exact_match: NotRequired[bool]
    completeness_note: NotRequired[str]
    missing_content_fields: NotRequired[list[str]]
    renamed_to: NotRequired[str]
    renamed_from: NotRequired[str]
    name_matches_state_versions: NotRequired[list[str]]
    newest_state: NotRequired[dict[str, Any]]
    changed: NotRequired[bool]
    has_multiple_states: NotRequired[bool]
    alternatives_order_by: NotRequired[str]
    version_note: NotRequired[dict[str, Any]]
    available_versions: NotRequired[list[str]]
    query_correction: NotRequired[dict[str, Any]]
    parent_found: NotRequired[dict[str, Any]]
    member_suggestions: NotRequired[list[Any]]
    template_card: NotRequired[Any]
    suggestion_objects: NotRequired[list[Any]]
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
    states: NotRequired[list[Any]]
    covered_versions: NotRequired[list[str]]
    identity_gap: NotRequired[dict[str, Any]]
    covered_versions_note: NotRequired[str]
    name_collision: NotRequired[dict[str, Any]]
    # picture_library — показанное имя принадлежит БиблиотекаКартинок (имя
    # стандартной картинки), а не является членом API (audit R200/A).
    picture_library: NotRequired[bool]
    # picture_owner — в промахе object('Владелец.Член') картинкой является
    # владелец, а не запрошенный член; сам ответ при этом не найден
    # (audit R201/N-4, чтобы found=false не читался как «это картинка»).
    picture_owner: NotRequired[bool]
    requested_version: NotRequired[str]
    chosen_version: NotRequired[str]
    low_confidence: NotRequired[bool]
    weak: NotRequired[bool]
    weak_note: NotRequired[str]
    confidence_signals: NotRequired[list[str]]
    junk_tokens: NotRequired[list[str]]
    state_first_version: NotRequired[str]
    state_for_version: NotRequired[dict[str, Any]]
    chosen_by: NotRequired[str]
    alternatives_total: NotRequired[int]
    # member_found — имя члена, найденного под другим владельцем; owners — карточки-владельцы
    # (name+kind), поэтому список объектов, а не строк (R112/L-2).
    member_found: NotRequired[str]
    member_owner_types: NotRequired[list[dict[str, Any]]]
    low_confidence: NotRequired[bool]
    confidence_signals: NotRequired[list[str]]
    junk_tokens: NotRequired[list[str]]
    weak: NotRequired[bool]
    weak_note: NotRequired[str]
    is_error: NotRequired[bool]
    error: NotRequired[str]


class GraphPayload(TypedDict):
    ok: bool
    took_ms: NotRequired[Any]
    mode: NotRequired[str]
    served_from_cache: NotRequired[bool]
    cache_note: NotRequired[str]
    # Echo of the applied relation filter (success and unknown-relation
    # error), so strict schema validation does not trip on it (audit R114/1).
    relation: NotRequired[Any]
    warning_code: NotRequired[str]
    note: NotRequired[str]
    score_note: NotRequired[str]
    partial_match_note: NotRequired[str]
    covered_query_words: NotRequired[list[str]]
    uncovered_query_words: NotRequired[list[str]]
    partial_coverage_note: NotRequired[str]
    low_confidence: NotRequired[bool]
    weak: NotRequired[bool]
    weak_note: NotRequired[str]
    confidence_signals: NotRequired[list[str]]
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
    suggestions: NotRequired[list[str]]
    parent_found: NotRequired[Any]
    member_suggestions: NotRequired[Any]
    member_suggestions_names: NotRequired[Any]
    template_card: NotRequired[Any]
    errors: NotRequired[list[Any]]
    hint: NotRequired[str]
    warning: NotRequired[str]
    is_error: NotRequired[bool]
    error: NotRequired[str]
    resolved: NotRequired[dict[str, Any]]
    auto_resolved: NotRequired[list[str]]
    ambiguous: NotRequired[bool]
    candidates: NotRequired[dict[str, Any]]
    missing_roles: NotRequired[list[str]]
    total: NotRequired[int]
    excluded_same_name_states: NotRequired[int]
    junk_tokens: NotRequired[list[str]]
    alternatives_total: NotRequired[int]
    alternatives_order_by: NotRequired[str]
    direction: NotRequired[str]
    direction_note: NotRequired[str]
    max_depth: NotRequired[int]
    query_correction: NotRequired[dict[str, Any]]
    other_query_corrections: NotRequired[list[dict[str, Any]]]
    identity_gap: NotRequired[bool]
    window_capped: NotRequired[bool]
    available_modes: NotRequired[list[str]]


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

ОБРАТНАЯ СВЯЗЬ — важная часть контракта:
* feedback(message, category=..., tool=..., query=..., expected=..., severity=...)
  — записать отзыв разработчикам. Вызывайте его, как только заметили неточный
  или неполный ответ, непонятное поле/подсказку, медленный вызов, неудобный
  контракт или идею улучшения. category: wrong_answer | missing_data |
  confusing | slow | idea | other; severity: low | medium | high;
  tool: search | object | graph | sql | feedback | feedback_list | other. Повтор той же жалобы подавляется
  (saved:false, duplicate:true, id прежнего отзыва); чтобы посмотреть уже
  отправленные отзывы, вызовите feedback_list(limit=10, offset=...); offset
  листает более старые записи поверх капа limit=50. Отзыв append-only
  пишется в файл, не меняет базу и не влияет на другие ответы; подтверждение
  приходит в ответе.
  Не включайте в отзыв пароли, токены и приватные данные.
  Пример: feedback(message="НайтиСтроки вернул не тот владелец", category="wrong_answer",
                   tool="search", query="НайтиСтроки", expected="ТаблицаЗначений.НайтиСтроки").

Имена можно писать по-русски (`РегистрНакопления.Остатки`) или по-английски
(`AccumulationRegister.Records`). Фильтр `version` ограничивает одну версию.
Если объект не найден — смотри `suggestions`/`hint` в ответе и повтори с точным именем.

`search` честно помечает неполноту внешних каналов в `degraded`/`degraded_note` и
`rerank_coverage`: при `degraded` (например `embedding`, `rerank_partial`) шкала
`score` снижена RRF-нормализацией, поэтому сверяйся с `sources` (exact/synonym/rerank),
а не только с числом; `rank_over_score` означает расхождение итогового порядка rank с убыванием поля `score` (НЕ с оценкой cross-encoder; см. help://schema).
Группы, поднятые boost/точным именем из-за пределов основного пула
rerank, получают реальную оценку в `sources.rerank` после определения порядка без
изменения `score`/порядка; процедура называется `_fill_shown_rerank` (audit R171/N-1).
"""


def _with_keepalive(cached: dict[str, Any], searcher: Any) -> dict[str, Any]:
    """Overlay the live keep-warm probe on a stats snapshot (never cached).

    The external embedding/rerank backend answers in milliseconds when warm and
    stalls to seconds when cold; showing what the probe saw lets an agent tell
    a cold backend from a broken corpus (R112/M-5).
    """
    keep = getattr(searcher, "keepalive_state", None)
    if keep is None or not isinstance(cached, dict):
        return cached
    data = dict(cached)
    data["backend_keepalive"] = {
        **keep,
        "note": (
            "фоновый прогрев внешнего embedding/ColBERT/rerank-бэкенда: редкие "
            "короткие probes держат инференс горячим, чтобы холодный stall "
            "не приходился на вызов агента. Это не часть корпуса и не "
            "меняет ранжирование; свежее значение на каждый read ресурса. "
            "embedding_ok/colbert_ok/rerank_ok и *_ms - итог последнего probe, "
            "checks/failures копятся с запуска сервера."
        ),
    }
    return data


def _canonical_version(
    version: str | None, versions: list[str]
) -> tuple[str | None, dict[str, Any] | None]:
    """Audit R192/N-2: resolve an unambiguous version prefix once.

    '8.3.27' -> '8.3.27.2490' when exactly one loaded build starts with that
    prefix; ambiguous or truly unknown versions stay untouched so the ordinary
    version_note/hint path explains available builds.
    """
    if not version or version in versions:
        return version, None
    matches = [v for v in versions if v.startswith(version + ".")]
    if len(matches) != 1:
        return version, None
    chosen = matches[0]
    return chosen, {
        "requested": version,
        "chosen_version": chosen,
        "available_versions": list(versions),
        "note": f"Указан префикс версии '{version}': однозначно разрешён до '{chosen}'.",
    }


def _default_weak_note(data: dict[str, Any], kind: str) -> str:
    """Fallback prose for a low_confidence answer that has no weak_note yet."""
    if data.get("chosen_by") == "ambiguity_default_preview":
        # Audit R128/N-1: an ambiguous preview is a FOUND, fully described
        # object, not an empty answer — never say «Результатов нет» or point
        # at a suggestions key that object() does not emit in this branch.
        note = (
            "Имя неоднозначно и показан "
            f"preview одного из {data.get('alternatives_total')} владельцев "
            "(object найден и описан, но это не точное совпадение). "
            "Выберите нужную карточку через alternatives / canonical_id "
            "или уточните 'Тип.Член'."
        )
    elif kind == "search" and data.get("results") == [] and not data.get("suggestions"):
        # Audit R199/D-1 (fb-f1f3891135cd): an empty suggestions array must
        # not be described as a source of near-miss names.
        note = (
            "Результатов нет, ближайших имён для подсказки не найдено — "
            "уточните запрос термином 1С или проверьте написание через object()."
        )
    else:
        _results = data.get("results") or []
        _top_sources = (_results[0].get("sources") or {}) if _results else {}
        _hint_text = str(data.get("hint") or "")
        if {"exact", "aka"} & set(_top_sources) or (
            "точное совпадение имени объекта из запроса" in _hint_text
        ):
            # Audit R194/N-3: exact+junk queries keep low_confidence=true,
            # but the note must not deny the exact hit the hint confirms.
            note = (
                "В запросе есть шумовые слова, но лучший ответ — точное совпадение "
                "имени из запроса; уберите лишние слова или уточните запрос термином 1С."
            )
        else:
            note = (
                "Точного совпадения по имени нет, "
                "верхняя строка (если она есть) подобрана по близости, а не по точному "
                "имени. Сверьтесь по suggestions/hint или уточните запрос термином 1С."
            )
        if kind == "search" and data.get("results") == [] and data.get("suggestions"):
            note += (
                " Результатов нет: ближайшие имена в suggestions — только "
                "подсказки по написанию, а не замена запроса."
            )
    degraded_tokens = data.get("degraded")
    if isinstance(degraded_tokens, list) and degraded_tokens:
        # Same explanation the search-side weak_note gives (R111/N-5):
        # with channels down, a low score is partly RRF-normalisation.
        note += (
            " Часть внешних каналов была недоступна (degraded="
            + ",".join(str(t) for t in degraded_tokens)
            + "), поэтому шкала score снижена RRF-нормализацией: смотрите "
            "на sources (exact/synonym/rerank), а не на одно число."
        )
    return note


def create_server(
    searcher: Searcher,
    *,
    name: str = "platform-help",
    feedback_path: str | Path | None = None,
) -> MCPServer:
    versions = searcher.versions
    if feedback_path is None:
        db_path = getattr(searcher, "db_path", None)
        feedback_path = (
            Path(db_path).parent / "feedback.jsonl"
            if db_path
            else Path.cwd() / "feedback.jsonl"
        )
    feedback_file = Path(feedback_path)
    version_hint = ", ".join(versions) if versions else "нет данных"
    mcp = MCPServer(
        name,
        version=__version__,
        instructions=INSTRUCTIONS + f"\nДоступные версии: {version_hint}.\n",
        middleware=[_RussianValidationErrors()],
    )
    annotations = ToolAnnotations(
        title="platform-help",
        read_only_hint=True,
        destructive_hint=False,
        open_world_hint=False,
    )

    def _result(payload: Any, *, kind: str) -> CallToolResult:
        """One JSON object in both text and structured channels, with honest isError."""
        _t_result = time.perf_counter()
        if not isinstance(payload, dict):
            payload = {"ok": True, "rows": payload, "count": 1, "truncated": False} if kind == "sql" else {"ok": True, "data": payload}
        data: dict[str, Any] = dict(payload)
        # Uniform took_ms across all four tools, including validation errors
        # and found=false envelopes (R108/F7, R109/6). Tool handlers that
        # already measured their own phases keep their value.
        if "took_ms" not in data:
            data["took_ms"] = round((time.perf_counter() - _t_result) * 1000, 1)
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
            if (
                data.get("rerank_applied") is False
                and "rerank_coverage" not in data
                and "rerank_note" not in data
            ):
                # help://schema promises that attempted=false is always explained;
                # the miss and early-reject branches ended with rerank_applied and
                # no reason at all (R112/L-3).
                data["rerank_coverage"] = {
                    "returned_scores": False,
                    "attempted": False,
                    "scored_results": 0,
                    "shown_results": len(data.get("results") or []),
                    "complete": False,
                    "partial": False,
                }
                data["rerank_note"] = (
                    "rerank не запускался (attempted=false): кандидаты не дошли до "
                    "cross-encoder — запрос отклонён или не дал кандидатов; причину "
                    "смотрите в hint/low_confidence. Порядок в таком ответе определён "
                    "RRF/boost, а не кросс-энкодер."
                )
        elif kind == "object":
            data.setdefault("found", False)
        elif kind == "feedback_list":
            # outputSchema requires these four; an error envelope that drops
            # them forces the caller to branch on is_error first (R112/M-1).
            data.setdefault("items", [])
            data.setdefault("count", 0)
            data.setdefault("path", feedback_file.name)
            data.setdefault("order", "newest_first")
        elif kind == "graph":
            # Validation/error responses must still be machine-branchable.
            if failed:
                data.setdefault("found", False)
                data.setdefault("total", 0)
        if data.get("low_confidence") is True and "weak" not in data:
            # weak is documented as the compatible double of low_confidence
            # (fb-f8ae331c57b1); a branch that set only the latter broke the
            # invariant a caller could otherwise rely on (R112/L-4).
            data["weak"] = True
            if "weak_note" not in data:
                data["weak_note"] = _default_weak_note(data, kind)
        if failed:
            data["is_error"] = True
            data.setdefault("error", "Ошибка запроса. Уточните параметры и повторите вызов.")
            data.setdefault("hint", "Используйте search() для поиска точного имени или sql() с read-only SELECT.")
        # Audit R205/N-1: «hint» is a textual marker — an empty string carries
        # no information, yet replace/strip branches of search() and the
        # setdefault paths above can leave hint="" in the envelope. One rule
        # for all tools: no hint key when there is nothing to say.
        if isinstance(data.get("hint"), str) and not data["hint"].strip():
            data.pop("hint")
        text = pydantic_core.to_json(data, fallback=str, indent=2).decode()
        return CallToolResult(
            content=[TextContent(type="text", text=text)],
            structured_content=data,
            is_error=failed,
        )

    def _search_validation_error(error: str, hint: str, raw_query: Any = None) -> Any:
        """One error envelope for every search() argument rejection (R117/N-3)."""
        return _result(
            {
                "is_error": True,
                "error": error,
                "hint": hint,
                "query": raw_query if isinstance(raw_query, str) else "",
                "results": [], "suggestions": [], "versions": [],
                "more_results": False, "truncated": False,
                "found": False, "total": 0,
                "took_ms": {
                    "embedding": 0.0, "collect": 0.0, "rerank": 0.0,
                    "suggest": 0.0, "overhead": 0.0, "total": 0.0,
                },
            },
            kind="search",
        )

    @mcp.tool(structured_output=True, annotations=annotations)
    def search(
        query: Annotated[Any, WithJsonSchema({
            "type": "string",
            "description": (
                "Запрос: имя объекта, путь 'Тип.Метод', фрагмент кода или проза. "
                "Обязателен; пустой запрос вернёт структурированную ошибку. "
                "Максимум 2000 символов — более длинные входы отклоняются "
                "структурированной ошибкой, а не обрабатываются часами."
            ),
        })] = None,
        limit: Annotated[Any, WithJsonSchema({
            "type": "integer", "default": 8,
            "description": (
                "Сколько объектов вернуть (по умолчанию 8). Целое больше 50 урезается "
                "до 50 с флагом truncated; 0 и отрицательные значения отклоняются "
                "структурированной ошибкой (единая конвенция search/graph/"
                "feedback_list). Принимается только JSON-число: строки (в том числе "
                "числовые, '5') и прочие нечисловые значения отклоняются."
            ),
        })] = 8,
        version: Annotated[Any, WithJsonSchema({
            "anyOf": [{"type": "string"}, {"type": "null"}],
            "default": None,
            "description": (
                "Ограничить одной версией платформы (например 8.3.27.2490); "
                "null - все версии. Однозначный префикс (8.3.27) разрешается до "
                "полной сборки; в схеме перечислены известные версии, любую "
                "другую тоже можно передать - сервер вернёт подсказку."
            ),
        })] = None,
        kind: Annotated[Any, WithJsonSchema({
            "anyOf": [{"type": "string", "enum": list(SEARCH_KINDS)}, {"type": "null"}],
            "default": None,
            "description": (
                "Фильтр по виду объекта: type, method, property, constructor, "
                "global_function или example; null - без фильтра."
            ),
        })] = None,
        force_lexical: Annotated[Any, WithJsonSchema({
            "type": "boolean", "default": False,
            "description": (
                "Диагностика: true принудительно отключает embedding и rerank. "
                "Ответ честно помечается degraded=['requested_lexical_only'] с "
                "degraded_note — так поведение деградации можно проверить извне."
            ),
        })] = False,
    ) -> Annotated[CallToolResult, SearchPayload]:
        """Гибридный поиск по справке; результат сразу по всем версиям платформы.

        Args:
            query: запрос: имя объекта, путь `Тип.Метод`, фрагмент кода или проза.
            limit: сколько объектов вернуть.
            version: ограничить одной версией платформы (например 8.3.27.2490);
                неизвестная версия даёт пустой результат с подсказкой.
            kind: type, method, property, constructor, global_function или example.
            force_lexical: проверка деградации без embedding/rerank; только JSON
                boolean true/false или отсутствие (по умолчанию false).

        `score` — взвешенный RRF-балл, откалиброванный внутри одного запроса
        (приведён к шкале 0..1): сравнивайте его только с другими результатами этого
        же ответа. Для порогов используйте `rank` и `sources.rerank`
        (если rerank применялся; иначе name/exact), а не абсолютный score.
        Порядок выдачи задаёт `rank`, а не `score`: rerank и поднятия применяются
        после подсчёта score, поэтому у `rank=2` score может быть выше, чем у
        `rank=1` (в теле ответа это снимают поля `ranking` и `score_note`).
        В `took_ms` фазы не пересекаются; `overhead` закрывает остаток до `total`
        (на промахах время поиска близких имён выделено в фазу `suggest`).
        Фазы и `total` округляются до 0.1 мс, поэтому при строгом сложении
        двоичных чисел возможна погрешность представления ≤1e-6 мс
        (используйте допуск при проверке суммы фаз, audit R130/F-2);
        `took_ms` измеряет обработку этого вызова, а при конкурентных вызовах
        включает и ожидание общих ресурсов процесса — как в transport_notes
        help://schema (fb-17ab7d213ac7).
        Маркеры полноты выдачи: `more_results=true` — в пуле остались группы,
        не влезшие в `limit` (можно запросить больше, до капа 50); `truncated=true`
        — запрошенный `limit` был урезан до жёсткого капа 50. `more_results=false`
        при `truncated=false` означает «показаны все группы, сколько вмещает limit».
        `rerank_coverage` описывает покрытие порядка cross-encoder: `attempted`
        (запускался ли rerank), `returned_scores` (есть ли оценки),
        `scored_results`/`shown_results`, `complete`/`partial`. Флаг
        `rerank_applied=true` означает, что оценки cross-encoder покрыли ВСЕ
        показанные группы; `rerank_applied=false` при `attempted=true` —
        покрытие частичное или нулевое (числа в `rerank_coverage`). Группы,
        поднятые boost/точным именем из-за пределов основного пула rerank,
        получают реальную оценку cross-encoder в `sources.rerank` после
        определения порядка (эта оценка не меняет score/порядок; расхождение
        порядка со score честно помечается `rank_over_score`, audit R171/N-1).
        `weak=true`/`weak_note` — совместимый дубль пары
        `low_confidence=true` + причина в `confidence_signals` (fb-f8ae331c57b1).
        `card:...` / canonical_id принимают `object()` и `graph()`, не `search()`;
        при таком запросе `hint` сразу направляет в `object()` (audit R128/N-5).
        `confidence_signals` перечисляет причины низкой
        уверенности: `gibberish` (слова не похожи на термины 1С),
        `non_term_words` (мало знакомых корпусу слов), `weak_answer` (нет
        уверенного совпадения по имени), `suspicious_owner` (верхний результат
        принадлежит тестовому/отладочному типу), `context_mismatch` (владелец
        или контекст результата не совпадают с запросом),
        `conceptual_intent` (запрос про действие/артефакт смысловой прозой:
        — см. candidates, а при замене rank1 по покрытию слов ещё и
        concept_promoted), `unspecified` (иная причина — см. weak_note).
        Если embedding или rerank недоступны, ответ содержит `degraded` и
        `degraded_note`; такие ответы не кэшируются и следующий вызов повторит каналы.
        Однозначный префикс версии ('8.3.27' → '8.3.27.2490') разрешается до
        полной сборки и поясняется в version_note (audit R192/N-2).
        При неизвестной версии search возвращает results=[] и version_note
        (chosen_version=null), а object — объект/версии и version_note
        (version_in_database): обе формы описаны здесь, чтобы не смешивать их.
        """
        raw_query = query
        try:
            query, version, kind = (
                _text(
                    query,
                    "query",
                    2000,
                    "Поиск идёт по именам, путям 'Тип.Метод' и коротким "
                    "формулировкам — сократите запрос.",
                ),
                _text(version, "version", 64),
                _text(kind, "kind", 64),
            )
            limit = _integer(limit, 8)
        except _BadArgument as exc:
            return _arg_error(exc, "search", raw_query)
        if limit < 1:
            # One convention for every tool (audit R58 / fb-072a3c1d6354):
            # limit < 1 is a structured error, like graph already does.
            return _search_validation_error(
                f"limit={limit} недопустим: укажите целое число >= 1.",
                "Например limit=8; 1 — минимальное значение.",
                raw_query,
            )
        if query is None or not query.strip():
            return _search_validation_error(
                "Пустой запрос search(). Укажите имя объекта, 'Тип.Метод', фрагмент кода или ключевые слова 1С.",
                "Например: search('ТаблицаЗначений НайтиСтроки') или search('ИнтернетПрокси').",
                raw_query,
            )
        if version is not None and not version.strip():
            return _search_validation_error(
                "version не может быть пустой строкой: укажите версию из available_versions или опустите параметр.",
                "Доступные версии: " + (", ".join(versions) if versions else "нет данных") + ".",
                raw_query,
            )
        if kind is not None and kind not in SEARCH_KINDS:
            return _search_validation_error(
                f"Неизвестный kind='{kind}'. Допустимые значения: {', '.join(SEARCH_KINDS)}.",
                "Уберите kind или повторите поиск с корректным видом объекта.",
                raw_query,
            )
        if force_lexical is None:
            lexical = False
        elif isinstance(force_lexical, bool):
            lexical = force_lexical
        else:
            # force_lexical="yes" used to flip channels silently while limit='5'
            # was honestly rejected — one no-silent-coercion contract for all
            # scalars (audit R69 / fb-30e13d28fa38).
            return _arg_error(
                _BadArgument(
                    "Аргумент force_lexical должен быть JSON boolean (true/false) "
                    f"или отсутствовать; получен тип {type(force_lexical).__name__}."
                ),
                "search",
            )
        version, prefix_note = _canonical_version(version, versions)
        res = searcher.search(
            query, limit=limit, version=version, kind=kind,
            force_lexical=lexical,
        )
        if isinstance(res, dict) and (
            (isinstance(raw_query, str) and res.get("query") != raw_query)
            or prefix_note is not None
        ):
            # Exact echo of the caller's wording (R116/L-2); the cache key stays
            # trim/case-fold normalized, so a cached hit still describes this call.
            res = dict(res)
            if isinstance(raw_query, str):
                res["query"] = raw_query
            if prefix_note is not None:
                res.setdefault("version_note", prefix_note)
        return _result(res, kind="search")

    @mcp.tool(structured_output=True, annotations=annotations)
    def object(
        name: Annotated[Any, WithJsonSchema({
            "type": "string",
            "description": (
                "Точное имя, путь 'Тип.Метод', английское имя, card:... ID или "
                "canonical_id из результатов search(). Обязателен; максимум 512 "
                "символов."
            ),
        })] = None,
        version: Annotated[Any, WithJsonSchema({
            "anyOf": [{"type": "string"}, {"type": "null"}],
            "default": None,
            "description": "Версия для основного состояния; null - самая новая. enum - версии сервера; "
                "однозначный префикс (8.3.27) разрешается до полной сборки, "
                "для другой версии сервер вернёт version_note.",
        })] = None,
    ) -> Annotated[CallToolResult, ObjectPayload]:
        """Всё окружение объекта: сигнатура, параметры, члены, примеры, связи, история.

        Принимает точное имя, путь 'Тип.Метод', английское имя, card:... ID или
        canonical_id из search(); при неоднозначном имени возвращает alternatives.

        Args:
            name: точное имя, путь `Тип.Метод`, английское имя, `card:...` ID или canonical_id из search().
            version: версия, из которой брать основное состояние (по умолчанию новая);
                если её нет, объект/версии отдаются из доступной версии, а version_note
                явно перечисляет доступные (в search при той же ситуации results=[]).
        """
        try:
            name, version = _text(name, "name", 512), _text(version, "version", 64)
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
        if version is not None and not version.strip():
            return _result(
                {
                    "name": name,
                    "error": "version не может быть пустой строкой: укажите версию из available_versions или опустите параметр.",
                    "hint": "Доступные версии: " + (", ".join(versions) if versions else "нет данных") + ".",
                },
                kind="object",
            )
        version, prefix_note = _canonical_version(version, versions)
        t_obj = time.perf_counter()
        payload = searcher.object(name, version=version)
        if isinstance(payload, dict):
            payload = dict(payload)
            if prefix_note is not None:
                payload.setdefault("version_note", prefix_note)
            # Audit R140/L-2: top-level name for a resolved object (members
            # included), mirroring payload['object']['name'].
            if payload.get("found") and "name" not in payload and isinstance(payload.get("object"), dict):
                payload["name"] = payload["object"].get("name")
            payload["took_ms"] = round((time.perf_counter() - t_obj) * 1000, 1)
        return _result(payload, kind="object")

    @mcp.tool(structured_output=True, annotations=annotations)
    def graph(
        mode: Annotated[Any, WithJsonSchema({
            "anyOf": [{"type": "string", "enum": list(GRAPH_MODES)}, {"type": "null"}],
            "default": None,
            "description": (
                "neighbors - связи объекта (нужен name); similar - семантически близкие (name); "
                "path - кратчайший путь (source+target); edges - поиск по тексту связей (query). "
                "Не задан — neighbors (фактический режим эхоится в ответе)."
            ),
        })] = None,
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
            "description": (
                        "Направление обхода для mode=neighbors и mode=path: both (обе "
                        "стороны), in (входящие), out (исходящие). В path применяется к "
                        "каждому шагу от source; фактическое направление переходов — "
                        "в edges[].direction, применённое значение — в поле direction."
                    ),
        })] = "both",
        limit: Annotated[Any, WithJsonSchema({
            "type": "integer", "minimum": 1, "default": 20,
            "description": (
                "Предел числа результатов (по умолчанию 20). Серверного капа нет "
                "(у каждого режима своя выборка; усечение всегда помечается truncated), "
                "для neighbors практически разумно до ~200. Принимается только "
                "JSON-число: строки (включая числовые, '5') отклоняются."
            ),
        })] = 20,
        max_depth: Annotated[Any, WithJsonSchema({
            "anyOf": [
                {"type": "integer", "minimum": 1, "maximum": 8},
                {"type": "null"},
            ],
            "default": None,
            "description": (
                "Максимальное число рёбер в пути для mode=path (1..8, по "
                "умолчанию 4). JSON-число: строки отклоняются."
            ),
        })] = None,
    ) -> Annotated[CallToolResult, GraphPayload]:
        """Связи графа: соседи, похожие, путь, поиск по рёбрам.

        Args:
            mode: neighbors — связи объекта; similar — семантически близкие;
                path — кратчайший путь между source и target; edges — поиск по
                тексту связей («кто возвращает таблицу значений»).
            name: объект для neighbors/similar (имя, Type.Member, card:... или canonical_id).
            source: начало пути для mode=path.
            target: конец пути для mode=path.
            query: текст поиска связи — только mode=edges.
            relation: ограничить тип связи (has_method, returns_type, ...) — mode=neighbors и edges.
            direction: направление обхода для mode=neighbors и path (по умолчанию both);
            в path применяется к каждому шагу обхода, фактические направления
            переходов — в edges[].direction (mode=path/neighbors), применённое значение — в поле direction.
            В каждом режиме неприменимые аргументы игнорируются и перечисляются в note.
            limit: предел числа результатов (по умолчанию 20); серверного капа
                нет, усечение всегда помечается truncated (для neighbors
                практически разумно до ~200).
            max_depth: ограничение полной длины пути в рёбрах (1..8, по умолчанию 4) — mode=path.
        """
        t_graph = time.perf_counter()
        try:
            mode_arg = _text(mode, "mode", 32)
            mode, direction = (
                mode_arg or "neighbors",
                _text(direction, "direction", 16) or "both",
            )
            name, source, target = (
                _text(name, "name", 512),
                _text(source, "source", 512),
                _text(target, "target", 512),
            )
            query, relation = _text(query, "query", 2000), _text(relation, "relation", 64)
            limit = _integer(limit, 20)
            depth = _integer(max_depth, 4, name="max_depth")
        except _BadArgument as exc:
            return _arg_error(exc, "graph")
        if not 1 <= depth <= 8:
            return _result({
                "found": False, "is_error": True, "total": 0,
                "error": f"max_depth={depth} недопустим: укажите целое число от 1 до 8.",
                "hint": "По умолчанию max_depth=4; 1 ищет только прямое ребро (1 переход), 8 — путь длиной до 8 рёбер.",
            }, kind="graph")
        if limit < 1:
            # The advertised schema says minimum:1, but clients may bypass it.
            # Answer in the same structured Russian contract instead of
            # silently returning an empty edge list (audit R43).
            return _result({
                "found": False, "is_error": True, "total": 0,
                "error": f"limit={limit} недопустим: укажите целое число >= 1.",
                "hint": "Например limit=20; 1 — минимальное значение.",
            }, kind="graph")
        if mode not in GRAPH_MODES:
            return _result(
                {
                    "found": False,
                    "is_error": True,
                    "total": 0,
                    "error": f"Неизвестный mode='{mode}'. Допустимые значения: {', '.join(GRAPH_MODES)}.",
                    "available_modes": list(GRAPH_MODES),
                    "hint": "Выберите один из перечисленных режимов графа.",
                },
                kind="graph",
            )
        if direction not in GRAPH_DIRECTIONS:
            return _result(
                {
                    "found": False,
                    "is_error": True,
                    "total": 0,
                    "error": f"Неизвестное direction='{direction}'. Допустимые значения: {', '.join(GRAPH_DIRECTIONS)}.",
                    "hint": "Используйте both (обе стороны), in (входящие) или out (исходящие).",
                },
                kind="graph",
            )
        default_mode_note = (
            ""
            if mode_arg
            else " Аргумент mode не задан — применён режим по умолчанию neighbors."
        )
        # One honest applicability registry (audit R57 / fb-fc3c15931dc8):
        # every passed-but-unused argument is named in the answer's note,
        # in every mode, instead of a per-mode patchwork.
        required_for_mode = {
            "neighbors": {"name"},
            "similar": {"name"},
            "path": {"source", "target"},
            "edges": {"query"},
        }
        applicable_for_mode = {
            "neighbors": {"relation", "direction"},
            "similar": set(),
            "path": {"direction", "max_depth"},
            "edges": {"relation"},
        }
        passed_args = {
            "name": bool(name),
            "source": bool(source),
            "target": bool(target),
            "query": bool(query),
            "relation": bool(relation),
            "direction": direction != "both",
            "max_depth": max_depth is not None,
        }
        ignored_args = [
            arg
            for arg in ("name", "source", "target", "query", "relation",
                        "direction", "max_depth")
            if passed_args[arg]
            and arg not in required_for_mode[mode]
            and arg not in applicable_for_mode[mode]
        ]
        ignore_note = default_mode_note
        if ignored_args:
            ignore_note += (
                f" В режиме {mode} проигнорированы аргументы: {', '.join(ignored_args)}."
                " Применимость: name — neighbors/similar; source+target — path;"
                " query — edges; relation — neighbors/edges; direction — neighbors/path;"
                " max_depth — path."
            )
        if mode == "neighbors":
            if not name:
                return _result({"found": False, "is_error": True, "total": 0, "error": "Для mode=neighbors укажите name (имя объекта или card:... ID)." + default_mode_note, "hint": "Укажите name (например 'ТаблицаЗначений') или card:/canonical_id."}, kind="graph")
            t_nb = time.perf_counter()
            nb = searcher.neighbors(name, direction=direction, relation=relation, limit=limit)
            extra = ignore_note
            if isinstance(nb, dict) and nb.get("truncated"):
                extra += (
                    f" Показано {len(nb.get('edges') or [])} из {nb.get('total_edges')}"
                    + f" связей (limit={limit}); увеличьте limit — серверного капа нет —"
                    + " или отфильтруйте по relation, чтобы увидеть остальное."
                )
            if extra and isinstance(nb, dict):
                nb = dict(nb)
                nb["note"] = (str(nb.get("note") or "") + extra).strip()
            # Audit R153/N-4: neighbors/similar previously stopped at
            # found=false + query_correction, forcing an extra round-trip,
            # while path() already auto-substitutes an unambiguous typo.
            # Apply the same single retry here and preserve the correction.
            if (
                isinstance(nb, dict)
                and not nb.get("found")
                and not nb.get("ambiguous")
            ):
                _corr = nb.get("query_correction")
                if isinstance(_corr, dict) and isinstance(_corr.get("to"), str) and _corr["to"]:
                    _retry = searcher.neighbors(
                        _corr["to"], direction=direction, relation=relation, limit=limit
                    )
                    if isinstance(_retry, dict) and _retry.get("found"):
                        _retry = dict(_retry)
                        _retry["query_correction"] = {
                            **_corr,
                            "note": (
                                f"Точного совпадения для '{_corr.get('from')}' нет; "
                                f"связи построены с автоматической подстановкой '{_corr['to']}'."
                            ),
                        }
                        _retry["note"] = (
                            str(_retry.get("note") or "")
                            + " Автоматически подставлено исправлённое имя: "
                            + f"'{_corr.get('from')}' → '{_corr['to']}' (см. query_correction)."
                        ).strip()
                        nb = _retry
            if isinstance(nb, dict):
                nb = dict(nb)
                nb.setdefault("direction", direction)
                if direction != "both":
                    nb.setdefault(
                        "direction_note",
                        f"direction='{direction}' применён к обходу соседей (both — поведение по умолчанию, пояснения не требует).",
                    )
                nb["took_ms"] = round((time.perf_counter() - t_nb) * 1000, 1)
            return _result({**nb, "mode": mode}, kind="graph")
        if mode == "similar":
            if not name:
                return _result({"found": False, "is_error": True, "total": 0, "error": "Для mode=similar укажите name (имя объекта или card:... ID)." + default_mode_note, "hint": "Укажите name (например 'ТаблицаЗначений') или card:/canonical_id."}, kind="graph")
            t_sim = time.perf_counter()
            sim = searcher.similar(name, limit=limit)
            extra = ignore_note
            # direction is irrelevant for similarity ranking, but a caller that
            # passed it gets no effect — say so explicitly (audit R115/N-12).
            if direction != "both" and isinstance(sim, dict):
                extra += (
                    f" Аргумент direction='{direction}' в режиме similar не применяется: "
                    "similarity выбирается по вектору/имени, а не по направлению рёбер; "
                    "direction используется только в neighbors/path."
                )
            if extra and isinstance(sim, dict):
                sim = dict(sim)
                sim["note"] = (str(sim.get("note") or "") + extra).strip()
            # Audit R153/N-4: same unambiguous-typo auto-substitution as in
            # path()/neighbors(), keeping query_correction visible.
            if (
                isinstance(sim, dict)
                and not sim.get("found")
                and not sim.get("ambiguous")
            ):
                _corr = sim.get("query_correction")
                if isinstance(_corr, dict) and isinstance(_corr.get("to"), str) and _corr["to"]:
                    _retry = searcher.similar(_corr["to"], limit=limit)
                    if isinstance(_retry, dict) and _retry.get("found"):
                        _retry = dict(_retry)
                        _retry["query_correction"] = {
                            **_corr,
                            "note": (
                                f"Точного совпадения для '{_corr.get('from')}' нет; "
                                f"похожие объекты найдены с автоматической подстановкой '{_corr['to']}'."
                            ),
                        }
                        _retry["note"] = (
                            str(_retry.get("note") or "")
                            + " Автоматически подставлено исправлённое имя: "
                            + f"'{_corr.get('from')}' → '{_corr['to']}' (см. query_correction)."
                        ).strip()
                        sim = _retry
            if isinstance(sim, dict):
                sim = dict(sim)
                sim["took_ms"] = round((time.perf_counter() - t_sim) * 1000, 1)
                # The traversal parameter is echoed in every graph mode
                # (R116/M-2); similarity ranking does not traverse edges.
                sim.setdefault("direction", direction)
                if direction != "both":
                    sim.setdefault(
                        "direction_note",
                        f"direction='{direction}' принят, но в режиме similar не применяется; "
                        "подробности в note.",
                    )
            return _result({**sim, "mode": mode}, kind="graph")
        if mode == "path":
            if not source or not target:
                return _result({"found": False, "is_error": True, "total": 0, "error": "Для mode=path укажите source и target — две точки пути." + default_mode_note, "hint": "Укажите source и target — имена/ID двух объектов."}, kind="graph")
            # Direction and max_depth are part of the path contract; keep
            # compatibility with searcher implementations that predate the
            # parameters (test doubles).
            path_params = inspect.signature(searcher.path).parameters
            path_kwargs: dict[str, Any] = {}
            if "direction" in path_params:
                path_kwargs["direction"] = direction
            if "max_depth" in path_params:
                path_kwargs["max_depth"] = depth
            res = searcher.path(source, target, **path_kwargs)
            if isinstance(res, dict):
                res = dict(res)
                # Audit R139/N-2: normalize legacy role-keyed suggestions from
                # older/test searchers to the flat array promised by the schema.
                _sug = res.get("suggestions")
                if isinstance(_sug, dict):
                    res["suggestions"] = list(dict.fromkeys(
                        s for vals in _sug.values() if isinstance(vals, list)
                        for s in vals if isinstance(s, str)
                    ))
                res.setdefault("direction", direction)
                if direction != "both":
                    res.setdefault(
                        "direction_note",
                        f"direction='{direction}' применён к каждому шагу пути от source (both — поведение по умолчанию, пояснения не требует).",
                    )
                # R148/O-5: a missing end with an unambiguous typo now gets the
                # corrected path built automatically, matching neighbors()/
                # similar() (which already apply query_correction). The original
                # correction stays visible for transparency.
                # Audit R171/N-6: apply ALL unambiguous role corrections at
                # once (query_correction + other_query_corrections), so a path
                # with typos at both ends is built in one call instead of
                # forcing a second round-trip. Every substituted role stays
                # machine-readable and is excluded from auto_resolved.
                _corr = res.get("query_correction") if isinstance(res.get("query_correction"), dict) else {}
                _extra_corrs = res.get("other_query_corrections")
                _all_corrs = [_corr] + [
                    c for c in (_extra_corrs if isinstance(_extra_corrs, list) else [])
                    if isinstance(c, dict)
                ]
                _by_role = {
                    c["role"]: c
                    for c in _all_corrs
                    if c.get("role") in ("source", "target")
                    and isinstance(c.get("to"), str)
                    and c["to"]
                }
                if (
                    not res.get("found")
                    and not res.get("ambiguous")
                    and _by_role
                ):
                    _retry = searcher.path(
                        _by_role["source"]["to"] if "source" in _by_role else source,
                        _by_role["target"]["to"] if "target" in _by_role else target,
                        **path_kwargs,
                    )
                    if isinstance(_retry, dict) and _retry.get("found"):
                        _retry = dict(_retry)
                        _sug = _retry.get("suggestions")
                        if isinstance(_sug, dict):
                            _retry["suggestions"] = list(dict.fromkeys(
                                s for vals in _sug.values() if isinstance(vals, list)
                                for s in vals if isinstance(s, str)
                            ))
                        # help://schema: auto_resolved means corrected *without*
                        # query_correction. On a typo-correction retry the role
                        # is already explained by query_correction, so it must
                        # not appear in auto_resolved too (audit R165/D-1).
                        if isinstance(_retry.get("auto_resolved"), list):
                            _retry["auto_resolved"] = [
                                r for r in _retry["auto_resolved"] if r not in _by_role
                            ]
                        _retry["query_correction"] = dict(_corr)
                        _retry["query_correction"]["note"] = (
                            f"Точного совпадения для '{_corr.get('from')}' нет; путь построен "
                            f"с автоматической подстановкой '{_corr.get('to')}' для {_corr.get('role')}."
                        )
                        if isinstance(_extra_corrs, list):
                            _retry["other_query_corrections"] = [
                                {
                                    **c,
                                    "note": (
                                        f"Точного совпадения для '{c.get('from')}' нет; путь построен "
                                        f"с автоматической подстановкой '{c.get('to')}' для {c.get('role')}."
                                    ),
                                }
                                for c in _extra_corrs
                                if isinstance(c, dict)
                            ]
                        _advice = ", ".join(
                            f"'{c['from']}' → '{c['to']}' для {role}"
                            for role, c in _by_role.items()
                        )
                        _retry["note"] = (
                            str(_retry.get("note") or "")
                            + f" Автоматически подставлены исправлённые имена: {_advice} "
                            "(см. query_correction / other_query_corrections)."
                        ).strip()
                        _retry.setdefault("direction", direction)
                        if direction != "both":
                            _retry.setdefault(
                                "direction_note",
                                f"direction='{direction}' применён к каждому шагу пути от source (both — поведение по умолчанию, пояснения не требует).",
                            )
                        res = _retry
                res["took_ms"] = round((time.perf_counter() - t_graph) * 1000, 1)
                if ignore_note:
                    res["note"] = (str(res.get("note") or "") + ignore_note).strip()
            return _result({**res, "mode": mode}, kind="graph")
        if not query:
            return _result({"found": False, "is_error": True, "total": 0, "error": "Для mode=edges укажите query — текст связи, например 'возвращает ТаблицаЗначений'." + default_mode_note, "hint": "Например query='возвращает ТаблицаЗначений'."}, kind="graph")
        ed = searcher.edges(query, limit=limit, relation=relation)
        if isinstance(ed, dict) and ed.get("truncated"):
            # Truncation always explains the window (audit R58 / fb-631a1a6d5c98).
            ed = dict(ed)
            ed["note"] = (
                str(ed.get("note") or "")
                + f" Показано {len(ed.get('edges') or [])} из {ed.get('total_edges')}"
                + f" подходящих рёбер (limit={limit}); увеличьте limit или уточните"
                + " query/relation, чтобы увидеть остальное."
            ).strip()
        if ignore_note and isinstance(ed, dict):
            ed = dict(ed)
            ed["note"] = (str(ed.get("note") or "") + ignore_note).strip()
        if isinstance(ed, dict):
            ed = dict(ed)
            ed.setdefault("direction", direction)
            # Audit R139/N-3: an explicitly passed direction in edges mode
            # must be acknowledged, not silently ignored.
            if direction != "both":
                ed.setdefault(
                    "direction_note",
                    f"direction='{direction}' передан, но в режиме edges не применяется: "
                    "поиск идёт по тексту связей во всех направлениях; для направленного "
                    "обхода используйте neighbors/path.",
                )
        return _result({**ed, "mode": mode}, kind="graph")

    @mcp.tool(structured_output=True, annotations=annotations)
    def sql(
        query: Annotated[Any, WithJsonSchema({
            "type": "string",
            "description": (
                "Read-only SurrealQL (SELECT/INFO/SHOW/RETURN) по card, manifest, synonym, "
                "relation_meta и 10 relation-таблицам. FROM обязателен (для "
                "выражений: SELECT 1 AS one FROM manifest LIMIT 1). RETURN работает "
                "в формах RETURN 1 и RETURN (SELECT ... FROM ...), но не RETURN ... "
                "AS ... FROM ... (используйте SELECT ... AS ... FROM ...) "
                "(audit R146/L-3). Не более "
                "200 строк (кап применяется до выполнения запроса: при отсутствии "
                "LIMIT он добавляется, LIMIT больший 200 уменьшается; truncated=true, усечение "
                "объясняется в warning, исполненная форма — в query_executed) "
                "(audit R150/D-1). "
                "Длинные значения (строк >4000 симв., списки >200, словари >120 "
                "ключей) обрезаются на месте с маркером — это тоже сообщается в "
                "warning и в поле value_caps. Максимум 8000 символов. "
                "Обязателен."
            ),
        })] = None,
    ) -> Annotated[CallToolResult, SQLResult]:
        """Read-only SurrealQL по таблицам card, manifest, synonym, relation_meta и связям.

        Допустимы операторы SELECT, INFO, SHOW и RETURN (RETURN работает в формах
        RETURN 1 и RETURN (SELECT ... FROM ...), не RETURN ... AS ... FROM ...;
        подробности — в help://schema).

        Возвращает тот же JSON-объект и в text content, и в structuredContent:
        {ok, query, rows, count, truncated, warning?, value_caps?, note?,
        hint?}. Ошибка guard/выполнения
        дополнительно помечается is_error=true на уровне MCP. Пустой результат:
        ok=true, rows=[], count=0. count() без GROUP ALL дополняется GROUP ALL;
        остальные агрегаты (array::group() и т.п.) требуют GROUP ALL явно, иначе
        движок возвращает 0 строк или ошибку типов (шим дополняет GROUP ALL
        только для count(); audit R133/F-2).
        Сервис возвращает не более 200 строк: LIMIT больше 200 уменьшается до 200
        (truncated=true, срез объясняет warning; note — только авто-переписывание
        запроса, например GROUP ALL).

        Пример: SELECT name, syntax FROM card WHERE kind = 'method' AND version = '8.3.27.2490' LIMIT 5.
        SELECT DISTINCT version FROM manifest обрабатывается программно (список версий);
        SELECT DISTINCT <поля> FROM <таблица> [WHERE ...] [LIMIT N] переписывается
        программно в GROUP BY по тем же полям (исполненная форма — в query_executed).
        Для
        кириллических псевдонимов/полей используйте backticks (`Имя`) или ASCII-псевдоним.
        IN — оператор принадлежности SurrealQL: expr IN ['a','b'] работает; в скобочной форме
        движок принимает только одно значение (expr IN ('a')), список через запятую в скобках —
        parse error. Скобочная форма со строкой и скалярная форма x IN 'строка' — Containment
        по подстроке, НЕ равенство ('СокрЛ' IN 'СокрЛП' истинно; сервис добавит предупреждение
        в note). Для перечислений используйте INSIDE [...] или IN [...], скалярное
        сравнение — через =.
        Поля концов связей пишите строчными: in, out, in.name / out.name; заглавные
        SELECT IN, OUT.name и т.п. тихо вернут null (сервис добавит предупреждение в note).
        """
        t_sql = time.perf_counter()
        if query is not None and not isinstance(query, str):
            # Type diagnosis must not hide behind the read-only guard message
            # (audit R54 / fb-14bc14fbe698).
            return _arg_error(
                _BadArgument(
                    f"Аргумент query должен быть строкой с SurrealQL; получен тип {type(query).__name__}."
                ),
                "sql",
            )
        try:
            query = _text(
                query, "query", 8000,
                "SurrealQL должен быть компактным read-only запросом — "
                "сократите его.",
            )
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
            # Same Russian-first convention as Searcher.sql (audit R59).
            payload = {
                "ok": False,
                "is_error": True,
                "error": f"Ошибка выполнения SQL. Сообщение движка: {exc}",
                "error_raw": str(exc),
                "error_ru": (
                    "Ошибка выполнения SQL. Используйте read-only "
                    "SELECT/INFO/SHOW/RETURN; сообщение движка — в error_raw."
                ),
                "hint": "Ошибка выполнения SQL. Используйте read-only SELECT/INFO/SHOW/RETURN.",
            }
        # SurrealDB resolves lowercase in./out. endpoint fields; uppercase
        # spelling (dotted or bare SELECT IN) is silently null. Warn instead of
        # returning fake emptiness (audits R48/R49).
        if isinstance(payload, dict) and not payload.get("is_error"):
            # Never mutate a possibly-cached payload from the searcher.
            payload = dict(payload)
            q_no_strings = re.sub(r"'(?:''|[^'])*'", "''", query)
            q_no_strings = re.sub(r'"[^"]*"', '""', q_no_strings)
            # Uppercase IN/OUT is a field reference only in value position:
            # SELECT-list / function argument / "IN.name" / before ',' or FROM.
            # "expr IN kind" and "IN [..]" / "IN (..)" are the membership
            # operator and must NOT be warned about (audit R50 / fb-5acb9bda2843).
            endpoint_field = False
            for match in re.finditer(r"\b(?:IN|OUT)\b", q_no_strings):
                before = q_no_strings[: match.start()].rstrip()
                after = q_no_strings[match.end():]
                nxt = after.lstrip()
                if nxt[:1] in ("[", "("):
                    continue  # membership operator with a literal
                if nxt[:1] == ".":
                    endpoint_field = True
                    break
                in_value_list = bool(re.search(r"(?i)(?:\bSELECT\b|,)\s*$", before))
                before_comma_from = bool(re.match(r"^\s*(?:,|\bFROM\b|$)", after))
                if in_value_list and before_comma_from:
                    endpoint_field = True
                    break
            if endpoint_field:
                warning = (
                    "Вы передали заглавные IN/OUT: как поле это несуществующий столбец, "
                    "и SurrealQL тихо вернёт null. Record-ссылки рёбер — строчные in/out "
                    "(SELECT in, out, in.name FROM has_method)."
                )
                payload["note"] = (str(payload.get("note") or "") + " " + warning).strip()
        # SELECT * FROM card drags index internals into the context; say so
        # instead of letting the agent discover it (audit R57 criterion 5).
        if (
            isinstance(payload, dict)
            and not payload.get("is_error")
            and re.search(r"select\s+(distinct\s+)?\*", query, re.IGNORECASE)
            and re.search(r"\bfrom\b\s+`?card`?\b", query, re.IGNORECASE)
        ):
            payload = dict(payload)
            payload["note"] = (
                str(payload.get("note") or "")
                + " SELECT * из card возвращает индексные internals (keys_trigram,"
                + " name_words, title_text, embedding_text, embedding, title_embedding…)"
                + " — полный список в help://schema (card_internals); для компактности"
                + " выбирайте нужные поля явно."
            ).strip()
        # IN ('строка') in SurrealQL is substring containment, not equality;
        # agents read it as equality unless told (audit R54 / fb-e820fbc1c7c8).
        if (
            isinstance(payload, dict)
            and not payload.get("is_error")
            and re.search(r"\bIN\s*(?:\(\s*)?['\"]", query, re.IGNORECASE)
        ):
            payload = dict(payload)
            payload["note"] = (
                str(payload.get("note") or "")
                + " 'x IN 'строка'' и 'x IN (\"строка\")' в SurrealQL — Containment по"
                + " подстроке, не равенство ('СокрЛ' IN 'СокрЛП' истинно). Для равенства"
                + " используйте x = 'значение', для перечисления — x INSIDE ['a','b']."
            ).strip()
        # One logical link is stored as one document per version; count() over a
        # relation table counts documents, not links, and disagrees with
        # graph()/object() unless grouped by the other endpoint
        # (audit R56 / fb-11e5a62a6b21).
        if (
            isinstance(payload, dict)
            and not payload.get("is_error")
            and re.search(r"count\s*\(", query, re.IGNORECASE)
            and re.search(r"\b(" + "|".join(sorted(EDGE_TABLES)) + r")\b", query, re.IGNORECASE)
            and not re.search(r"\bGROUP\s+BY\b[^;)]*\b(out|in)\b", query, re.IGNORECASE)
        ):
            payload = dict(payload)
            payload["note"] = (
                str(payload.get("note") or "")
                + " Рёбра связей хранятся отдельными документами на версию: одна"
                + " логическая связь — несколько строк, и count() считает документы."
                + " Для числа уникальных связей группируйте по второй стороне:"
                + " SELECT count() AS total FROM (SELECT out FROM has_method"
                + " WHERE in = card:... GROUP BY out) GROUP ALL."
                + " graph(neighbors) и object() считают именно уникальные связи."
            ).strip()
        # card.version stores the FIRST version of a state, not every version
        # in card.versions; an empty filter on a later version is expected and
        # needs a working alternative (audit R104 / L5).
        m_ver_eq = re.search(
            r"\bversion\s*=\s*['\"](8\.3\.\d+\.\d+)['\"]", query, re.IGNORECASE
        )
        from_card = bool(re.search(r"\bfrom\s+`?card`?\b", query, re.IGNORECASE))
        if (
            isinstance(payload, dict)
            and not payload.get("is_error")
            and payload.get("count") == 0
            and re.search(r"\bversion\s*=\s*['\"]", query, re.IGNORECASE)
            and from_card
        ):
            payload = dict(payload)
            payload["note"] = (
                str(payload.get("note") or "")
                + " card.version — первая версия состояния, а не все версии, где оно"
                + " действует; для поиска по любой версии используйте"
                + " versions CONTAINS '8.3.27.2490' (или INSIDE [...])."
            ).strip()
        elif (
            isinstance(payload, dict)
            and not payload.get("is_error")
            and m_ver_eq
            and from_card
        ):
            # R108/F3: version='...' returns only the states FIRST published in
            # that version (e.g. 3445 vs 24945 for versions CONTAINS). The
            # exact remedy belongs in the answer, not only in help://stats.
            ver = m_ver_eq.group(1)
            payload = dict(payload)
            payload["note"] = (
                str(payload.get("note") or "")
                + f" card.version = '{ver}' отбирает только состояния, впервые "
                + "появившиеся в этой версии; для всех карточек, действующих в "
                + f"версии '{ver}', используйте versions CONTAINS '{ver}' "
                + "(или INSIDE [...])."
            ).strip()
        if (
            isinstance(payload, dict)
            and not payload.get("is_error")
            and from_card
            and re.search(r"\bGROUP\s+BY\s+`?version`?\b", query, re.IGNORECASE)
            and not re.search(r"\bversion\s*=", query, re.IGNORECASE)
        ):
            # R108/F3: GROUP BY version sums state rows by first version; it is
            # not a population per platform version (versions[] holds all).
            payload = dict(payload)
            payload["note"] = (
                str(payload.get("note") or "")
                + " GROUP BY version по card считает строки-состояния по их первой "
                + "версии и НЕ даёт число объектов в каждой версии платформы: "
                + "одно состояние действует во многих версиях (поле versions). "
                + "Для отбора на версию используйте versions CONTAINS '8.3.27.2490'."
            ).strip()
        if isinstance(payload, dict):
            payload = dict(payload)
            payload["took_ms"] = round((time.perf_counter() - t_sql) * 1000, 1)
        return _result(payload, kind="sql")

    feedback_annotations = ToolAnnotations(
        title="platform-help: обратная связь",
        read_only_hint=False,
        destructive_hint=False,
        open_world_hint=False,
    )

    @mcp.tool(structured_output=True, annotations=feedback_annotations)
    def feedback(
        message: Annotated[Any, WithJsonSchema({
            "type": "string",
            "description": (
                "Обязательно. Что именно не так: неточный/неполный ответ, "
                "непонятное поле, медленный вызов, неудобный контракт, идея. "
                "Максимум 4000 символов. Не включайте пароли, токены и "
                "приватные данные."
            ),
        })] = None,
        category: Annotated[Any, WithJsonSchema({
            "type": "string",
            "enum": list(FEEDBACK_CATEGORIES),
            "default": "other",
            "description": "Тип замечания: wrong_answer | missing_data | confusing | slow | idea | other.",
        })] = None,
        tool: Annotated[Any, WithJsonSchema({
            "type": "string",
            "enum": list(FEEDBACK_TOOLS),
            "description": (
                "Инструмент, к которому относится отзыв: search | object | graph | sql "
                "| feedback | feedback_list | other."
            ),
        })] = None,
        query: Annotated[Any, WithJsonSchema({
            "type": "string",
            "description": (
                        "Запрос/аргументы, воспроизводящие проблему "
                        "(необязательно). Максимум 500 символов."
                    ),
        })] = None,
        expected: Annotated[Any, WithJsonSchema({
            "type": "string",
            "description": (
                        "Что агент ожидал увидеть вместо полученного "
                        "(необязательно). Максимум 1000 символов."
                    ),
        })] = None,
        severity: Annotated[Any, WithJsonSchema({
            "type": "string",
            "enum": list(FEEDBACK_SEVERITIES),
            "default": "medium",
            "description": "Насколько это мешает работе: low | medium | high.",
        })] = None,
        dedup: Annotated[Any, WithJsonSchema({
            "type": "boolean",
            "default": True,
            "description": (
                "По умолчанию true: если такой же отзыв уже отправлен, вернуть "
                "его id без новой записи. false — записать всё равно. Только "
                "JSON boolean true/false или отсутствие."
            ),
        })] = None,
    ) -> Annotated[CallToolResult, FeedbackResult]:
        """Записать отзыв об инструментах platform-help: ошибку, неудобство или идею.

        Вызывайте, когда ответ неточный/неполный, поле или подсказка непонятны,
        вызов медленный, контракт неудобен или есть идея улучшения. Запись
        append-only добавляется в файл и читается разработчиками; база справки
        и другие ответы не меняются. В ответе — ok/saved/id/path. При dedup=true
        повтор той же жалобы возвращает duplicate:true и прежний id; дубликат —
        это совпадение message, category И query одновременно (тот же message с
        другим query сохранится как новая запись; форсирует запись dedup=false).
        Посмотреть
        уже отправленные отзывы можно через feedback_list(limit=10).

        Пример: feedback(message="НайтиСтроки вернул не тот владелец",
        category="wrong_answer", tool="search", query="НайтиСтроки",
        expected="ТаблицаЗначений.НайтиСтроки", severity="high").
        """
        try:
            msg = _text(message, "message", 4000)
            cat = _text(category, "category", 32) or "other"
            tool_name = _text(tool, "tool", 64)
            q = _text(query, "query", 500)
            exp = _text(expected, "expected", 1000)
            sev = _text(severity, "severity", 16) or "medium"
        except _BadArgument as exc:
            return _arg_error(exc, "feedback")
        if msg is None or not msg.strip():
            return _result({
                "error": "Пустой отзыв: передайте message с описанием проблемы или идеи.",
                "hint": (
                    'Например: feedback(message="search вернул чужого владельца", '
                    'category="wrong_answer", tool="search", query="...", expected="...").'
                ),
            }, kind="feedback")
        msg = msg.strip()[:5000]
        cat = cat.strip().lower()
        sev = sev.strip().lower()
        tool_name = tool_name.strip().lower() if tool_name else "other"
        if cat not in FEEDBACK_CATEGORIES:
            return _result({
                "error": f"Неизвестная категория '{cat}'.",
                "allowed_categories": list(FEEDBACK_CATEGORIES),
                "hint": "Допустимые category: " + ", ".join(FEEDBACK_CATEGORIES) + ".",
            }, kind="feedback")
        if sev not in FEEDBACK_SEVERITIES:
            return _result({
                "error": f"Неизвестная важность '{sev}'.",
                "allowed_severities": list(FEEDBACK_SEVERITIES),
                "hint": "Допустимые severity: " + ", ".join(FEEDBACK_SEVERITIES) + ".",
            }, kind="feedback")
        if tool_name not in FEEDBACK_TOOLS:
            return _result({
                "error": f"Неизвестный инструмент '{tool_name}'.",
                "allowed_tools": list(FEEDBACK_TOOLS),
                "hint": "Допустимые tool: " + ", ".join(FEEDBACK_TOOLS) + ".",
            }, kind="feedback")
        if dedup is None:
            do_dedup = True
        elif isinstance(dedup, bool):
            do_dedup = dedup
        else:
            # Silent coercion contradicted the schema and the strict handling
            # of force_lexical/limit (audit R73 / fb-baa3d08d3954).
            return _arg_error(
                _BadArgument(
                    "Аргумент dedup должен быть JSON boolean (true/false) или "
                    f"отсутствовать; получен тип {type(dedup).__name__}."
                ),
                "feedback",
            )
        if do_dedup and feedback_file.exists():
            try:
                previous = [
                    json.loads(line)
                    for line in feedback_file.read_text(encoding="utf-8").splitlines()
                    if line.strip()
                ]
            except (OSError, ValueError):  # a damaged line must not block feedback
                previous = []
            q_norm = (q or "").strip()
            for item in previous:
                if (
                    item.get("message") == msg
                    and item.get("category") == cat
                    and (item.get("query") or "") == q_norm
                ):
                    return _result({
                        **item,
                        "ok": True,
                        "saved": False,
                        "duplicate": True,
                        "path": feedback_file.name,
                        "hint": (
                            "Такой отзыв уже записан (id=" + str(item.get("id")) +
                            "); дубликат не создан. Для нового отзыва измените "
                            "message/category/query или передайте dedup=false."
                        ),
                    }, kind="feedback")
        record = {
            "id": "fb-" + uuid.uuid4().hex[:12],
            "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
            "server_version": __version__,
            "category": cat,
            "severity": sev,
            "tool": tool_name,
            "query": (q or "").strip()[:1000] or None,
            "expected": (exp or "").strip()[:1000] or None,
            "message": msg,
        }
        try:
            feedback_file.parent.mkdir(parents=True, exist_ok=True)
            with feedback_file.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(record, ensure_ascii=False) + "\n")
        except OSError as exc:
            return _result({
                "ok": False,
                "is_error": True,
                "error": f"Не удалось записать отзыв: {exc}",
                "hint": "Проверьте путь файла отзывов и попробуйте ещё раз.",
            }, kind="feedback")
        return _result({
            **record,
            "ok": True,
            "saved": True,
            # Audit R155/N-11: the documented feedback envelope always carries
            # duplicate (false on a fresh save, true on dedup).
            "duplicate": False,
            "path": feedback_file.name,
            "hint": "Отзыв сохранён. Спасибо: его прочитают разработчики сервиса.",
        }, kind="feedback")

    @mcp.tool(structured_output=True, annotations=annotations)
    def feedback_list(
        limit: Annotated[Any, WithJsonSchema({
            "type": "integer", "default": 10,
            "description": (
                "Сколько последних отзывов показать (по умолчанию 10). Больше 50 "
                "урезается до 50 с note; 0 и отрицательные отклоняются структурированной "
                "ошибкой (единая конвенция search/graph/feedback_list)."
            ),
        })] = 10,
        offset: Annotated[Any, WithJsonSchema({
            "type": "integer", "default": 0,
            "description": (
                "Сколько последних отзывов пропустить (по умолчанию 0, "
                "целое >= 0). Вместе с limit=50 позволяет проверить дубликаты "
                "в более старых записях; has_more показывает, есть ли ещё."
            ),
        })] = 0,
    ) -> Annotated[CallToolResult, FeedbackListResult]:
        """Показать последние отзывы агентов, чтобы не отправлять дубликаты.

        Возвращает {ok, items, count, path, order}: в items — полные записи с id,
        created_at, category, severity, tool, query, expected, message. Порядок
        newest_first (сначала новые), path — логическое имя файла хранения;
        внутренний абсолютный путь сервера не раскрывается (fb-794e84571def).
        Кап 50: limit>50 урезается, ответ получает note и `truncated=true`
        (та же конвенция, что у search; fb-c08889f4759c). offset>=0 листает
        более старые записи; has_more сообщает, остались ли ещё (audit R192/N-5).
        Отзывы хранятся в feedback.jsonl рядом с --db; этот инструмент только читает.
        """
        try:
            requested_take = _integer(limit, 10)
            offset_n = _integer(offset, 0, "offset")
        except _BadArgument as exc:
            return _arg_error(exc, "feedback_list", defaults={
                "items": [], "count": 0, "total_stored": 0,
                "path": feedback_file.name, "order": "newest_first",
                "offset": 0,
            })
        if offset_n < 0:
            try:
                stored_total = (
                    sum(1 for ln in feedback_file.read_text(encoding="utf-8").splitlines() if ln.strip())
                    if feedback_file.exists()
                    else 0
                )
            except OSError:
                stored_total = 0
            return _result({
                "items": [], "count": 0, "total_stored": stored_total,
                "offset": offset_n, "is_error": True,
                "path": feedback_file.name, "order": "newest_first",
                "error": f"offset={offset_n} недопустим: укажите целое число >= 0.",
                "hint": "Например offset=50, чтобы посмотреть отзывы перед последними 50.",
            }, kind="feedback_list")
        if requested_take < 1:
            # Same convention as search/graph (audit R58 / fb-072a3c1d6354).
            # total_stored must stay truthful on the error branch too
            # (audit R62 / fb-aac17b3f1b44).
            try:
                stored_total = (
                    sum(1 for ln in feedback_file.read_text(encoding="utf-8").splitlines() if ln.strip())
                    if feedback_file.exists()
                    else 0
                )
            except OSError:
                stored_total = 0
            return _result({
                "items": [], "total_stored": stored_total, "is_error": True,
                "error": f"limit={requested_take} недопустим: укажите целое число >= 1.",
                "hint": "Например limit=10; 1 — минимальное значение.",
            }, kind="feedback_list")
        take = max(0, min(50, requested_take))
        items: list[dict[str, Any]] = []
        if feedback_file.exists():
            try:
                for line in feedback_file.read_text(encoding="utf-8").splitlines():
                    if line.strip():
                        items.append(json.loads(line))
            except (OSError, ValueError) as exc:
                return _result({
                    "error": f"Не удалось прочитать отзывы: {exc}",
                    "hint": "Проверьте путь файла отзывов и попробуйте ещё раз.",
                }, kind="feedback_list")
        # Newest-first so the latest report is immediately visible (audit R15).
        end = max(0, len(items) - offset_n)
        start = max(0, end - take)
        tail = [] if take == 0 else list(reversed(items[start:end]))
        has_more = start > 0
        if take == 0 and items:
            hint = (
                f"limit={requested_take}: записи не возвращены, но в хранилище есть "
                f"отзывы ({len(items)}). Укажите limit>=1, чтобы увидеть последние."
            )
        elif tail:
            hint = (
                "Показаны последние отзывы (сначала новые). Если ваша жалоба уже есть — не "
                "отправляйте её повторно; новый отзыв пишите через feedback()."
            )
        elif offset_n and not tail and items:
            hint = (
                f"offset={offset_n} превышает число хранимых отзывов ({len(items)}); "
                "уменьшите offset, чтобы увидеть более старые записи."
            )
        else:
            hint = "Отзывов пока нет; первый можно записать через feedback()."
        if has_more and tail:
            # Audit R193/D1 (fb-066418e8e654): offset counts entries skipped
            # from the newest end, so the next older page starts at
            # offset + len(tail), not at total_stored - offset.
            hint += (
                f" Показана страница с offset={offset_n}; более старые отзывы "
                f"доступны с offset={offset_n + len(tail)}."
            )
        cap_note = None
        if requested_take > 50:
            cap_note = (
                f"Запрошенный limit={requested_take} уменьшен до 50: "
                "feedback_list возвращает не более 50 последних записей."
            )
        elif requested_take < 0:
            cap_note = (
                f"Отрицательный limit={requested_take} трактован как 0: записи не возвращены."
            )
        listed: dict[str, Any] = {
            "ok": True,
            "items": tail,
            "count": len(tail),
            "total_stored": len(items),
            "path": feedback_file.name,
            "order": "newest_first",
            "offset": offset_n,
            "has_more": bool(has_more),
            "hint": hint,
        }
        if requested_take > 50:
            # Same cap marker convention as search() (fb-c08889f4759c).
            listed["truncated"] = True
        if cap_note:
            listed["note"] = cap_note
        return _result(listed, kind="feedback_list")

    # Display-side contract completion. Runtime validation intentionally stays
    # inside the tools (Russian structured errors); these edits only enrich
    # inputSchema: required markers and the per-server version enum. They are
    # best-effort: if the library layout changes, tools keep working with the
    # generated schema as-is.
    try:
        for _tname, _req in (
            ("search", ["query"]), ("object", ["name"]), ("sql", ["query"]),
            ("feedback", ["message"]),
        ):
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
                _variants = _prop.get("anyOf", [])
                for _sub in list(_variants):
                    if _sub.get("type") == "string":
                        # Keep the known versions discoverable, but let an agent
                        # pass any other version: object() answers with version_note
                        # instead of the client rejecting the call (audit finding).
                        _sub["enum"] = list(versions)
                        _variants.append({
                            "type": "string",
                            "description": (
                                "Любая другая версия: сервер вернёт version_note "
                                "с доступными версиями."
                            ),
                        })
                        break
    except Exception:  # pragma: no cover - schema polish must never break serving
        log.debug("inputSchema completion skipped", exc_info=True)

    # R106/F4: corpus statistics are immutable for a running process; compute
    # the heavy aggregate once rather than paying ~1.3 s on the first read.
    _stats_cache: dict[str, Any] | None = None

    @mcp.resource("help://stats", mime_type="application/json")
    def stats_resource() -> dict[str, Any]:
        """Размеры базы, версии, модель эмбеддингов и справочник связей."""
        nonlocal _stats_cache
        if _stats_cache is not None:
            # The keep-warm snapshot is live state, not part of the cached
            # corpus snapshot: returning the cache verbatim hid the field on
            # every read after the first (R112/M-5).
            return _with_keepalive(_stats_cache, searcher)
        data = searcher.stats()
        # The manifest cache counters are frozen at build time; presenting
        # them as live would be a false inference (audit R54 / fb-22370050faf0).
        _cache_note_text = (
            "cache — build-time снимок из manifest (счётчики на момент сборки корпуса), "
            "он не отражает runtime; runtime-кеш виден по served_from_cache в самих "
            "ответах search()."
        )
        if isinstance(data, dict):
            if "cache" in data:
                data = dict(data)
                data["cache_note"] = _cache_note_text
            elif isinstance(data.get("manifest"), dict) and "cache" in data["manifest"]:
                # Real corpus stats keep the counters nested inside manifest.
                data = dict(data)
                data["manifest_cache_note"] = _cache_note_text
            # counts[ver].cards answers "present in this version" (versions[]),
            # not "first appeared": a naive GROUP BY over version disagrees
            # (audit R63). Say so instead of letting the agent diff in vain.
            if "counts" in data or (
                isinstance(data.get("manifest"), dict) and "counts" in data["manifest"]
            ):
                data = dict(data)
                data["counts_note"] = (
                    "counts[версия].cards — присутствие карты в версии (массив "
                    "versions[]), а не первое появление; наивный SELECT version "
                    "FROM card GROUP BY version считает только первые состояния "
                    "и даёт меньшее число."
                )
        _stats_cache = data
        return _with_keepalive(data, searcher)

    @mcp.resource("help://versions", mime_type="application/json")
    def versions_resource() -> dict[str, Any]:
        """Версии платформы, загруженные в базу."""
        # fb-3568acc90f4b: operational cache telemetry belongs to stats, not
        # to «which versions exist» — the agent-visible section stays clean.
        manifest = searcher.manifest
        if isinstance(manifest, dict):
            manifest = {k: v for k, v in manifest.items() if k != "cache"}
        return {"versions": searcher.versions, "manifest": manifest}

    @mcp.resource("help://schema", mime_type="application/json")
    def schema_resource() -> dict[str, Any]:
        """Поля карточек и связи графа с их смыслом."""
        return {
            # Curated subset of fields actually observable in "SELECT * FROM card".
            # SurrealDB does not store NONE values, so a field can be absent on a
            # given row even when the schema knows it (audit R50 / fb-a90933301a06).
            "card": [
                "id",
                "kind",
                "name",
                "english_name",
                "type_name",
                "type_english",
                "syntax",
                "description",
                "params",
                "returns",
                "property_types",
                "iter_element_types",
                "aka",
                "contexts",
                "parent_id",
                "min_version",
                "version",
                "versions",
                "canonical_id",
                "keys",
                "search_text",
                "notes",
                "variant",
                "examples",
                "see_also",
                "is_readonly",
                "source",
            ],
            # Build-time artifacts that also live in the card bucket but are not
            # agent-facing data (audit R52 / fb-b2c97703f13a).
            "card_internals": [
                "name_words",
                "keys_trigram",
                "title_text",
                "embedding_text",
                "embedding",
                "title_embedding",
                "sparse_indices",
                "sparse_values",
                "synthetic",
            ],
            "relations": sorted(EDGE_TABLES),
            "note": (
                "Логическая связь хранится отдельными документами на версию (одна "
                "пара in->out может занимать несколько строк); graph()/object() "
                "дедуплицируют по второму концу, а SQL count() без GROUP BY по "
                "out/in считает документы. edge.versions — все версии, где связь идентична; edge.version — первая. "
                "aka — переименования/алиасы объекта; они участвуют в search(), а object() "
                "помечает совпадение по алиасу полями alias_used/alias_of. "
                "SurrealDB не хранит NONE: конкретная строка может не содержать "
                "документированное поле, если его значение null (проверяйте фактический "
                "набор через SELECT * FROM card ... LIMIT 1). Поля card_internals — "
                "артефакты индексации и векторов для search(), клиентам они не нужны. "
                "Таблица synonym (синонимы поиска) имеет поля term, kind, expansion "
                "(array<string>); полный набор и индексы смотрите через "
                "INFO FOR TABLE synonym."
            ),
            "transport_notes": (
                "POST /mcp — все вызовы JSON-RPC; GET — опциональный "
                "долгий SSE-поток (Accept: text/event-stream) с активной "
                "сессией; DELETE — завершение сессии. Транспортные ошибки "
                "(-32700/-32600/-32601/-32602/-32000) возвращаются по-русски "
                "в JSON и в SSE. Лимиты: search query <=2000 симв. и до 50 "
                "групп; object/graph name <=512; graph path max_depth 1..8 "
                "(по умолчанию 4); sql запрос <=8000 симв. и до 200 строк "
                "ответа. Параллельные вызовы перекрываются на общих ресурсах "
                "(встроенная БД и единый embedding/rerank-бэкенд), строгой "
                "последовательной очереди нет — но и свободной параллельности "
                "нет: по живым замерам (в одной сессии и между сессиями) "
                "took_ms конкурентных вызовов включает ожидание этих общих "
                "ресурсов, wall группы параллельных запросов примерно равен "
                "максимальному took_ms и заведомо меньше суммы took_ms; "
                "took_ms последовательных вызовов измеряет обработку честно "
                "(fb-8cb0a4d078a9, fb-e0e67fefcbbe, fb-6b75a7f4ac78). "
                "SurrealQL: агрегатные функции (count(), array::group() и др.) "
                "требуют GROUP ALL; без GROUP ALL движок возвращает 0 строк "
                "или ошибку типов, а шим дополняет GROUP ALL только для count(). "
                "Например: "
                "SELECT array::group(name) AS names FROM card GROUP ALL "
                 "(audit R127/F-3). Скалярные аргументы tools/call сервис не "
                 "JSON-разбирает: облегчение SDK FuncMetadata.pre_parse_json — "
                 "когда аннотация параметра не str, строка, парсящаяся как "
                 "JSON-объект/массив, молча подменяется им — отключено для "
                 "всех инструментов; строка query='{\"a\":1}' доходит до "
                 "скалярных валидаторов строкой, а настоящий dict/list в "
                 "аргументе честно отвергается как 'получен тип dict' "
                 "(audit R214/M-2)."
            ),
            "sql_result": (
                "Инструмент sql аннотирован контрактом SQLResult: "
                "{ok, query, rows, count, truncated, warning?, value_caps?, "
                "note?, hint?}. Поле note — пояснение к ответу: авто-переписывание "
                "запроса шимом (GROUP ALL для count(), замена комментариев) либо "
                "информационная оговорка о корпусе/счётчиках (SELECT * из card, "
                "запросы к manifest); при переписывании исполненная форма видна в "
                "query_executed. Преп-инъекция или уменьшение капа LIMIT 200 — НЕ "
                "rewrite и идут не в note: они объясняются в warning вместе с "
                "truncated=true и query_executed ('SELECT name FROM card' → "
                "'Добавлен LIMIT 200…', 'LIMIT 300 уменьшен до 200…'; audit "
                "R209/M2, §30 инвариант «усечение → warning, rewrite → note»). "
                "note НЕ является признаком деградации; предупреждения и усечения "
                "передаются в warning/value_caps/truncated "
                "(audit R160/N-9, R165/D-2, R167/D-2)."
            ),
            "search_example_fields": (
                "В search() результаты results[] могут содержать example_code, "
                "example_owner, example_owner_id — прикреплённый к карточке "
                "пример (фрагмент BSL, владелец и его record-ID); поля "
                "присутствуют только у карточек с примером (audit R166/N-6)."
            ),
            "nested_fields": {
                "members.constructors / members.methods / members.properties": (
                    "object(): массивы карточек {id, name, kind, syntax, version, versions,...}."
                ),
                "types.params[].position / optional / declared / nullable": (
                    "object(): привязка типа параметра (и возврата/свойства/элемента) "
                    "с target:{id,name,kind,version,versions}; дубли по синопсисам "
                    "свёрнуты по target.id."
                ),
                "similar[].sources.dense_distance / dense_similarity": (
                    "graph(similar): метрики плотного канала на каждой карточке."
                ),
                "identity_gap.possible / other_canonical_ids": (
                    "object()/search(): при разрыве цепочки version_of — "
                    "{possible:true, uncovered_same_name_versions[], other_canonical_ids[], note}; "
                    "в search() может быть булевым флагом identity_gap=true + identity_gap_note."
                ),
                "picture_library (search rows, object)": (
                    "true — карточка принадлежит БиблиотекаКартинок/PictureLib, то есть "
                    "это имя стандартной картинки (тип Картинка), а не член API: "
                    "'Провести', 'РегистрНакопления', 'Печать'. Вне запроса про картинки "
                    "('картинк', 'picture', 'библиотек') такие карточки понижаются "
                    "ОТНОСИТЕЛЬНО обычных: это head-тир ниже обычных head, а не запрет — "
                    "при малом limit или узком пуле кандидатов картинка может попасть в "
                    "видимый топ (audit R206/minor-2); перечисление в hint работает "
                    "независимо от этого (первые три имени и счётчик остальных "
                    "— «(и ещё N)» / «и ещё N», если их больше — audit R203/B; имена "
                    "берутся по всей returned выдаче, а не только из первых строк — "
                    "audit R202/N-6); для "
                    "метаданных того же имени hint "
                    "называет object('ОбъектМетаданных: <Имя>'), если такая карточка "
                    "есть (audit R200/A, fb-8d2f6de16d53). Если затребованное имя "
                    "принадлежит только картинке, hint говорит об этом независимо от "
                    "limit — по точному поиску самого запроса, а не по видимому окну "
                    "(audit R201/N-1), — и цитирует имя в языке запроса: "
                    "'AccumulationRegister' (имя карточки — 'РегистрНакопления') "
                    "(audit R201/N-5). Исключение понижения: запрос из ≥2 содержательных "
                    "токенов, у которого КАЖДЫЙ токен имеет exact-хит и ВСЕ эти хиты — "
                    "картинки БиблиотекаКартинок "
                    "('Печать ПечатьСразу Провести ПометитьНаУдаление'); токен без "
                    "exact-хита отменяет перечисление — запрос остаётся обычным с "
                    "понижением: карточки 'НеПроводить' в корпусе нет, поэтому "
                    "'НеПроводить ПометитьНаУдаление УдалитьНепосредственно Печать' — "
                    "не перечисление (audit R206/minor-1); молчания про картиночную "
                    "часть нет: в таких мульти-именных запросах с нераспознанными или "
                    "смешанными токенами ('Печать Записать') hint дополнительно называет "
                    "распознанные picture-only имена и путь object('БиблиотекаКартинок."
                    "<Имя>') (путей не больше трёх), а токены без exact-хита именует "
                    "явно: 'Нераспознанные токены запроса: …'; сильный claim одиночного "
                    "имени и перечисление чистого enumeration при этом не дублируются, "
                    "критерий перечисления и понижение не меняются (audit R210) — "
                    "читается как "
                    "перечисление имён картинок: они не понижаются и перечисляются в "
                    "hint на тех же правах, что picture-контекст (audit R203/C). Имена, "
                    "точно совпадающие с содержательными токенами запроса, дополнительно "
                    "закрепляются в начале выдачи (head-тир, как dotted_exact): при "
                    "limit не меньше числа затребованных имён все они остаются в "
                    "results, даже если rerank их топил (audit R205/MAJOR-1); при "
                    "меньшем limit окно физически обрезает часть — hint тогда называет "
                    "все затребованные имена и честно помечает выпавшие: «Имена "
                    "картинок из запроса: …; в выдаче при limit=N: …; не поместились "
                    "в окно limit: …» (audit R209/M1); счётчик «и ещё N» относится "
                    "только к незатребованным дополнениям; "
                    "одноимённый близнец метаданных ('ОбъектМетаданных: РегистрНакопления') "
                    "exact-хитом токена не является и перечисление не отменяет (кто "
                    "окажется на rank1 — картинка или близнец — решает rerank, и weak "
                    "это отражает честно). Перечисление в hint подавляется только "
                    "когда оно или сильный claim «Точное имя…» уже присутствуют; "
                    "прочие упоминания БиблиотекаКартинок (coverage-подсказка "
                    "'X@БиблиотекаКартинок') ему не мешают (audit R203 follow-up)."
                ),
                "picture_owner (object, промах)": (
                    "true в found=false ответе на 'Владелец.Член', когда владелец — "
                    "свойство БиблиотекаКартинок (имя стандартной картинки), а не тип: "
                    "картинкой является владелец, а не запрошенный член; путь 'Владелец.Член' "
                    "построить нельзя. Прежний флаг picture_library здесь ставил метку "
                    "картинки на ненайденный ответ (audit R201/N-4)."
                ),
                "name_collision.same_name_other_kinds.<kind>": (
                    "object(): число одноимённых карточек других видов, "
                    "приоритет type > глобальная функция > конструктор > член > свойство."
                ),
                "note": (
                    "Вложенные поля не перечислены поимённо в outputSchema инструментов, "
                    "но реально эмитируются ответами (audit R172/N-4)."
                ),
            },
            "cache_notes": (
                "Runtime-кеш ответов search(): positive-ключ "
                "'kind|version|query|limit', miss-ключ 'kind|version|query' — "
                "для пустых ответов limit в ключ не входит, потому что miss не "
                "содержит результатов, а suggestions от limit не зависят; "
                "served_from_cache=true при другом limit пустого запроса — тот "
                "же закешированный miss, повторные вычисления не выполнялись. "
                "Кеш живёт в процессе сервера и обнуляется при рестарте. "
                "Деградированные ответы (degraded не пуст) не кэшируются ни при "
                "каких условиях — повтор запроса после выздоровления внешних "
                "каналов считается заново (fb-a3dcab1773c5). Одинаковые "
                "конкурентные вызовы могут вычислиться несколько раз: запись в "
                "кеш происходит по завершении, все стартовавшие до неё считают "
                "сами (fb-3f283303fc45). При query_correction кеш относится к "
                "исправленному запросу, а ответ честно содержит и "
                "served_from_cache, и query_correction (fb-da3d4cf5d7d8). "
                "Rerank-attempted с scored_results<3 и complete=false (холодный "
                "rerank-бэкенд) не кэшируется: одинокий балл может венчать случайное "
                "совпадение по title, и такой ответ иначе прилипает к запросу."
            ),
            # fb-4c910dab61dc: every response marker an agent can observe in
            # search()/object() must be documented somewhere machine-readable.
            "response_markers": {
                "low_confidence": (
                    "true — ранжирование под сомнением: причина в "
                    "confidence_signals, пояснение в weak_note/hint (пустая "
                    "строка в hint не пишется; audit R205/N-1, R207/M-2). С "
                    "R208/M-1 ветка format_mask пишет пояснение маски и в hint, а "
                    "weak_note повторяет его перед формулировкой порога (repro "
                    "search('чч:мм:сс'): hint называет маску, weak_note начинает с "
                    "него); случая «пустой hint и пояснение только в weak_note» на "
                    "актуальных repro не воспроизведён — weak-ветки пишут пояснение "
                    "в hint, а weak_note его повторяет или дополняет (audit "
                    "R214/M-1). Сверяйтесь "
                    "через object()/graph() и не выполняйте найденные операции "
                    "(особенно деструктивные) без подтверждения."
                ),
                "context_mismatch (поле search)": (
                    "массив слов запроса, из-за которых заподозрено несоответствие "
                    "владельца/контекста rank1; то же основание может присутствовать "
                    "в confidence_signals как код 'context_mismatch' (audit R125/2)."
                ),
                "confidence_signals": {
                    # Полный закрытый набор живых сигналов; значение вне этого
                    # списка — дефект сервиса (fb-f8ae331c57b1).
                    "gibberish": "часть слов запроса не похожа на термины 1С (клавиатурный шум).",
                    "non_term_words": "содержательные слова запроса почти не похожи на имена карточек — ответы могут быть не о запросе.",
                    "weak_answer": "ранг определён только семантикой: имя rank1 не разделяет содержательных слов запроса либо честный (пред-нормировочный) балл ниже 0.90 при незащищённом имени rank1 — покрытие слов, в том числе по CamelCase-компоненту, от этого маркера не спасает (см. правила weak_answer/low_confidence, audit R215/M-1); на пустой выдаче (results=[]) — слитное/опечаточное имя, ближайшие suggestions НЕ являются заменой запроса (repro search('ЗаписаитьОбъект'), в отличие от чистого miss search('Рекурсия') без low_confidence).",
                    "suspicious_owner": "rank1 принадлежит тестовому/отладочному типу (TestClient и подобным) — сомнительный ответ на рабочий вопрос; проверяйте владельца перед выбором результата (сигнал выставляется по типу владельца с заглавным префиксом Тест/Тестируем/Отладоч/Debug/Test, а не по фиксированному примеру запроса: в текущем корпусе search('addrow') даёт ДобавитьСтроку@ТабличноеПоле на rank1, а тестовый владелец — ниже; низкорегистровое «тестируемого поля формы» в имени легитимного свойства не помечается во избежание ложных срабатываний, такие кейсы ловит context_mismatch).",
                    "context_mismatch": "владелец или контекст rank1 противоречат формулировке запроса — проверьте object('Тип').",
                    "ambiguous_preview": "object() выбрал preview из нескольких владельцев (ambiguous=true, exact_match=false, chosen_by='ambiguity_default_preview') — это не точное совпадение; уточните владельца через alternatives или object('Тип.Метод') (audit R126/F3).",
                    "conceptual_intent": "запрос описывает действие/артефакт прозой; при изменении порядка смысловым подъёмом — см. concept_promoted/near_exact_promoted.",
                    "unspecified": "иная причина — см. weak_note/hint.",
                    "format_mask": "запрос целиком — маска формата даты/времени "
                        "('yyyy-mm-dd', 'дд.мм.гггг', 'чч:мм:сс'), а не термин "
                        "справки; weak_note называет её и просит уточнить "
                        "термином 1С. gibberish при этом НЕ ставится — маска "
                        "не шумовой набор (audit R208/M-1, R202/N-3). Смешанные "
                        "запросы маска+термин ('дд.мм.гггг формат') этого "
                        "маркера не получают.",
                },
                "weak / weak_note": (
                    "совместимый дубль: weak=true всегда ставится вместе с "
                    "low_confidence=true; machine-читаемая причина — в "
                    "confidence_signals, текст — в weak_note/hint (fb-f8ae331c57b1). "
                    "Цифры score в weak_note/hint цитируются по честному "
                    "пред-нормировочному значению стадии решения (те же врата, что "
                    "у weak_answer/partial_coverage_note): семантический кап 0.99 "
                    "умножает весь ответ позже, поэтому показанный score rank1 "
                    "может быть меньше процитированного (repro search('записать "
                    "текст в файл'): note «её score 0.87 < 0.90», rank1 показан "
                    "0.858763 после множителя кепа), а при identity-гранте rank1 "
                    "показывается ровно 1.0 — пороговое утверждение в note "
                    "относится к честному значению, не к показанному (audit "
                    "R215/M-3). "
                    "Фраза «Результатов нет: ближайшие имена в suggestions…» "
                    "относится только к пустой выдаче search() с непустым "
                    "suggestions; при пустом suggestions говорится, что ближайших "
                    "имён не найдено (audit R199/D-1). При ambiguous preview "
                    "object() найден и описан, а weak_note объясняет "
                    "выбор через alternatives/canonical_id (audit R128/N-1). "
                    "Пустая выдача results=[] не всегда помечается weak: при "
                    "неузнаваемых/шумовых словах выставляются weak/low_confidence и "
                    "confidence_signals, а при промахе по имени без лексических "
                    "кандидатов флаги могут отсутствовать; причина объясняется в "
                    "hint/weak_note в обеих ветках (audit R199/OBS-3). Граница для "
                    "латинских псевдослов выводима точно (audit R205/N-2): при ≥3 "
                    "словах без кириллицы и без узнаваемых 1С-имён поиск возвращается "
                    "в честный ноль, а weak/junk_tokens добавляются ровно когда хоть "
                    "один токен (≥3 буквы) отвечает форме клавиатурного шума: (1) три "
                    "повтора одной буквы ('zzzz'); (2) длина ≤16 и уникальных букв не "
                    "больше половины ('qqzz'); (3) латинский всплеск: ≥5 знаков и "
                    "согласная серия ≥5 ('asdkjgh'), старт с q/x/z при серии ≥3 "
                    "('qlwek') или целая строка клавиатуры ('asdfgh…') — в чисто-"
                    "латинском запросе этот пункт не применяется к словам из "
                    "вспомогательного EN-словаря (стоп-слова, глаголы, переводы "
                    "топиков). 'asdkjgh qcwe asdqw' даёт пункт (3) по 'asdkjgh' → "
                    "weak+gibberish+junk_tokens; 'unicorn flubble wubble' не даёт ни "
                    "одного пункта (гласные чередуются, уникальных букв больше "
                    "половины) → чистый miss без weak/confidence_signals/junk_tokens. "
                    "Критерий детерминированный, не случайный."
                ),
                "query_correction": (
                    "{from,to,note}: запрос переписан (опечатка, алиас, "
                    "EN-якорный подзапрос). Поле to ВСЕГДА резолвится через "
                    "object() (audit R192/D1): если EN-якорный подзапрос "
                    "переписан в текст, не являющийся именем карточки, "
                    "query_correction не эмитится, а исполненный текст "
                    "сообщается в query_executed/hint. Для EN-якорей "
                    "to совпадает с query_executed (единственный "
                    "текст, по которому реально выполнен поиск); добавляются recognized_names (все "
                    "распознанные имена 1С) и probe_correction (вложенное "
                    "уточнение, если было), audit R130/F-3; на EN-якорной ветке "
                    "recognized_names дублируется также верхним полем ответа "
                    "(audit R146/L-1). В graph() query_correction также "
                    "эмитится при однозначной опечатке имени ('Масссив' → 'Массив') "
                    "и при однозначной опечатке члена 'Тип.Метод' "
                    "('Массив.Дабавить' → 'Массив.Добавить', "
                    "'Массив.Даабвить' → 'Массив.Добавить'); во всех трёх "
                    "режимах graph() (neighbors/path/similar) коррекция даёт "
                    "полный путь 'Тип.Член' (audit R133/F-1); если в path() "
                    "однозначно исправлены оба конца, второй END-конец приходит "
                    "в other_query_corrections (список таких же объектов "
                    "{from,to,role,note}, audit R170/N-11), и путь строится "
                    "с обеими подстановками за один вызов (audit R171/N-6); "
                    "в object() при "
                    "однозначной опечатке члена существующего типа тоже эмитится "
                    "полный 'Тип.Член' (repro object('Массив.Даабвить') → "
                    "'Массив.Добавить', audit R135/3); при неоднозначности "
                    "выдаются только suggestions/member_suggestions, при этом "
                    "graph(mode='neighbors') называет ближайшие кандидаты в hint "
                    "(audit R133/F-4); в graph(mode='path') "
                    "коррекция однозначной опечатки конца пути ('Масссив' → 'Массив') "
                    "тоже эмитится с полем role (audit R127/F-1) и автоматически "
                    "применяется при построении пути (audit R148/O-5): "
                    "graph(mode='path', source='Масссив', target='Число') строит "
                    "путь для 'Массив'→'Число', сохраняя query_correction и "
                    "поясняя подстановку в note; если же исправим только один "
                     "конец, а второй некорректируем ('Масссив' + 'Чысло'), путь "
                     "не строится вообще: found=false, в missing_roles остаются "
                     "оба конца, resolved.source/resolved.target=null — подмена "
                     "исправленного конца без второго не используется; hint и "
                     "query_correction называют кандидата ('Массив'), после "
                     "подбора точного имени второго конца вызов стоит повторить "
                     "(audit R211/наблюдение); с R153/N-4 та же "
                    "автоподстановка применяется в neighbors() и similar() "
                    "('Масссив' → 'Массив' сразу отдаёт связи/похожие, "
                    "query_correction и note сохраняются); а при неоднозначном "
                    "ближайшем кандидате ('Массив' → 'Дабавить') hint называет "
                    "кандидата для target без query_correction (audit R128/N-6). "
                    "Регистр не меняет ветку: КАПС-опечатка ('ЗАПИСЬТКЕСТАА', "
                    "'ПОЛУЧИТЬФОРМУУ') проходит тот же case-fold путь и даёт "
                    "query_correction, как и строчная (audit R129/M-1); в object() "
                    "однозначная опечатка простого имени ('Масссив'→'Массив', "
                    "'ЗАПИСЬТКЕСТАА'→'ЗаписьТекста', 'Чысло'→'Число') тоже даёт "
                    "query_correction при существующем объекте, SequenceMatcher>=0.8 "
                    "и |delta длины|<=2; близкие кандидаты 0.80<=ratio<0.85 идут в "
                    "query_correction.rejected_close_candidates, а два кандидата "
                    ">=0.85 дают только suggestions (audit R151/D-1). "
                    "Машинный критерий однозначности в graph() (audit R132/L-4): "
                    "принимается ровно один кандидат из suggestions с "
                    "difflib.SequenceMatcher>=0.85, |delta длины|<=2 и "
                    "совпадением первых 3 букв; отвергнутые близкие кандидаты "
                    "с 0.80<=ratio<0.85 перечисляются в "
                    "query_correction.rejected_close_candidates "
                    "(repro graph neighbors/path 'ЗаписТекста' → "
                    "'ЗаписьТекста', rejected_close_candidates=['ЗаписатьТекст']). "
                    "Латинская раскладка опечатки имени ('Masyive' → 'Массив', "
                    "'Arrray' → 'Массив') проходит тот же однозначный путь "
                    "query_correction в search()/object()/graph() "
                    "(audit R154/N-4, R155/N-4)."
                ),
                "near_exact_promoted": (
                    "карточка поднята на rank1 по имени, близкому к точному "
                    "(опечатка/падеж); содержит name/canonical_id. Также "
                    "выставляется при устранении инверсии отрицания: когда "
                    "запрос без «не» (repro 'строка содержит подстроку'), а "
                    "cross-encoder поставил на rank1 «НеСодержит» при показанной "
                    "точной карточке «Содержит» (audit R174/N-1); score не "
                    "пересчитывается, расхождение порядка честно помечается "
                    "rank_over_score и hint."
                ),
                "rank_boost_promoted": (
                    "{name,reason,previous_top,rerank,previous_top_rerank,note}: "
                    "rank1 поднят подсказкой по имени/интенту, когда во время "
                    "сортировки у него ещё не было оценки cross-encoder (результат "
                    "пост-ранжирования _fill_shown_rerank); score и порядок не "
                    "пересчитываются, а расхождение с более высокой оценкой rank2 "
                    "объясняется этим флагом и rank_over_score. reason: "
                    "'intent_boost_unscored_at_sort' (repro 'получить все записи "
                    "регистра', audit R180/N-1) или "
                    "'exact_name_boost_over_cross_encoder' (точное имя, repro "
                    "'DoMessageBox', audit R181/N-2)."
                ),
                "concept_promoted": (
                    "{name,covered_words,previous_top,previous_top_words,...}: "
                    "карточка поднята на rank1 по смыслу (покрытие ключевых слов "
                    "запроса: repro 'как вывести сообщение пользователю' → "
                    "СообщениеПользователю, либо по оценке cross-encoder (тогда "
                    "добавлены reason='cross_encoder_rerank', rerank, "
                    "previous_top_rerank); reason='query_keyword_coverage' означает "
                    "подъём по покрытию ключевых слов запроса (audit R126/P-6). "
                    "Массив results всегда отсортирован по "
                    "rank: results[0].rank=1, поднятая карточка перенумерована "
                    "(audit R116/M-1; R121/3). Когда порядок rank не совпадает "
                    "с убыванием score (точное/смысловое совпадение, группировка "
                    "личностей), эмитится флаг rank_over_score=true: не сортируйте "
                    "выдачу по score, опирайтесь на rank и sources.rerank "
                    "(repro search('value table'), search('addrow'), "
                    "search('обработка ошибок'), audit R135/1)."
                ),
                "conceptual_intent / suggested_clusters / suggested_cluster_details": (
                    "в ветке смыслового запроса про готовый артефакт/отчёт, когда "
                    "верхний результат не совпадает с искомым артефактом: "
                    "conceptual_intent — формулировка артефакта из запроса, "
                    "suggested_clusters и suggested_cluster_details — реальные "
                    "карточки из справки с похожим именем (repro: "
                    "search('сформировать печатную форму документа')) (audit R121/1)."
                ),
                "covered_query_words / uncovered_query_words (search)": (
                    "слова содержательного запроса, покрытые / не покрытые именем "
                    "и английским именем rank1 (по тем же стемам, что и "
                    "partial_low_score_note); эмитятся при наличии результатов и "
                    "содержательных слов, чтобы агент видел частичное покрытие "
                    "даже при высоком нормированном score (audit R121/2); "
                    "partial_coverage_note эмитится при score>=0.90 и непокрытых "
                    "словах без low_confidence, чтобы агент не сравнивал списки "
                    "слов вручную (ветки promotion и query_correction с "
                    "нулевым покрытием исключение не делают: заметка остаётся, "
                    "если score>=0.90 и low_confidence нет; audit R125/3). Спец-случая "
                    "для точного затребованного имени нет: заметка решается по честному "
                    "нормированному score rank1 на финальной сборке, а выдача identity-1.0 "
                    "(R212/M-1) происходит позже — в финализаторе, — поэтому показанное "
                    "1.0 само заметку ни не вызывает, ни не отменяет ('дд.мм.гггг "
                    "формат': честный score 0.879 при uncovered=['гггг'] — заметки нет, "
                    "хотя в выдаче rank1=1.0; 'Печать ПечатьСразу Провести "
                    "ПометитьНаУдаление' limit=50 получает заметку, когда честный score "
                    "доходит до 0.90, и не получает при 0.88x без/с частичным rerank — "
                    "это обычная ranking_unstable, а не исключение имени; audit R213/N-1). "
                    "Weak-"
                     "ветки, включающие low_confidence позже эмиссии заметки "
                     "(R193/N-2 токен-ниже-rank1, R168 аббревиатуры), снимают "
                     "partial_coverage_note на финальной сборке: weak-ответ "
                     "объясняет себя weak_note, uncovered_query_words остаются "
                     "(audit R211/M-2). "
                    "Для одиночного слитного CamelCase-токена "
                    "('НайтиПоНаименованию', 'НайтиПоСсылке') покрытие считается "
                    "только по полному имени (или опечатке ≤2 символов с "
                    "similarity≥0.92), а не по общему префиксу 'НайтиПо'; "
                    "несовпадение даёт uncovered=[токен] + low_confidence/"
                    "weak_answer; если запрошенный токен целиком входит в более "
                    "длинное имя rank1, hint прямо говорит 'входит в более длинное "
                    "имя', а не 'не разделяет ни одного слова' (repro "
                    "search('ФормаПоиска') -> ОсновнаяФормаПоиска, audit R126/F4) "
                    "(audit R123/M-1). На ветках query_correction "
                    "покрытие пересчитывается по ИСХОДНОМУ запросу, а не по "
                    "подставленному имени; само query_correction остаётся "
                    "маркером неуверенности, поэтому одиночный weak_answer от "
                    "общего zero-coverage правила на correction-ветке снимается "
                    "(repro search('Массив.Даабвить') → 'Массив.Добавить' без "
                    "low_confidence; другие сигналы не снимаются) (audit R124/low). "
                    "Списки дедуплицируются с сохранением порядка; в запросах вида "
                    "'Тип.Член' сегмент владельца считается покрытым, когда "
                    "совпадает с type_name/owner rank1, и partial_coverage_note "
                    "не называет его непокрытым (audit R128/N-3, N-4). "
                    "То же правило для формы 'Владелец Член' через пробел: "
                    "слово владельца считается покрытым при совпадении с "
                    "type_name/owner rank1 целиком (или по стемам его "
                    "слов; CamelCase-владелец, разбитый пробелами: "
                    "'Таблица Значений' → 'ТаблицаЗначений'), без ложного "
                    "засчёта по короткому стему внутри чужого составного "
                    "имени (repro search('ТаблицаЗначений НайтиСтроки'), "
                    "covered=['таблицазначений','найтистроки'], "
                    "uncovered=[], audit R132/M-1). Покрытие словами владельца "
                     "атомарно: если любое слово запроса уже покрыто словом имени "
                     "владельца ('Табличная часть'/'ТабличнаяЧасть'/'TablePart' → "
                     "слова отдельно), то все слова запроса, являющиеся "
                     "словоформами слов того же имени владельца (равно, подстрока "
                     "или similarity>=0.8), засчитываются покрытыми вместе — "
                     "uncovered не может содержать 'части' при покрытом "
                     "'табличной' того же владельца (repro search('как обойти все "
                     "строки табличной части документа'), audit R211/M-3); прочие "
                     "слова судятся обычными правилами."
                ),
                "rerank_coverage / rerank_applied / rerank_note": (
                    "attempted=true означает, что HTTP-вызов rerank делался — "
                    "включая случай таймаута (тогда rerank_note назовёт "
                    "таймаут, а took_ms.rerank покажет ожидание); "
                    "attempted=false тоже объясняется в rerank_note: rerank "
                    "не запускался ни для проверки исправления запроса "
                    "(ответ построен быстрой проверкой), ни при пустом пуле "
                    "кандидатов (repro: search('ПолучитьФормуу')); "
                    "scored_results — число показанных карточек с "
                    "sources.rerank; shown_results — всего показанных карточек; "
                    "returned_scores — вернул ли бэкенд оценки; complete / partial "
                    "— полнота покрытия; rerank_applied=true только при полном "
                    "покрытии показанных результатов. Группы, поднятые "
                    "boost/точным именем из-за пределов основного пула rerank, "
                    "получают реальную оценку cross-encoder в sources.rerank "
                    "после определения порядка: эта оценка не меняет score/порядок, "
                    "расхождение порядка со score помечается rank_over_score; "
                    "процедура догрузки называется _fill_shown_rerank "
                    "(audit R171/N-1)."
                ),
                "served_from_cache / degraded": (
                    "served_from_cache=true — ответ взят из runtime-кеша "
                    "search() (см. cache_notes); degraded перечисляет каналы, "
                    "не участвовавшие в этом ответе (requested_lexical_only, "
                    "embedding, rerank, rerank_partial), с пояснением "
                    "degraded_note и числами rerank_coverage: rerank — бэкенд "
                    "не ответил/таймаут, rerank_partial — оценено меньше "
                    "показанных результатов (включая 0 при частичном ответе)."
                ),
                "identity_gap": "разрыв личности между версиями — см. data_caveats.",
                "ranking / score_note / кап 1.0 (audit R200/B,D)": (
                    "самоописания в каждом ответе search() с результатами "
                    "(в пустых выдачах они не эмитятся, вместо них hint/suggestions): "
                    "ranking — чем задан "
                    "порядок (сначала cross-encoder rerank, затем score и "
                    "подсказки по типу/имени; при голяном точном имени члена "
                    "конкретный владелец предпочтительнее параметризованного "
                    "равном rerank, а в EN-прозе точный английский алиас не "
                    "вытесняется лидером rerank без лексических совпадений "
                    "(audit R152/O-2,O-3)), score_note — score нормирован "
                    "внутри одного запроса: нормировка идёт по лучшему кандидату, а "
                    "после неё score уже не растёт (graph-буст применён до нормировки, "
                    "верх обрезает _group), поэтому score<=1.0 — аудит R202/N-7; пороги берут по rank и "
                    "sources.rerank (fb-a0fe5cf85db1). При этом score=1.0 "
                    "означает «верхняя карточка — затребованное имя»: канал "
                    "exact/aka/synonym или совпавшее целое слово запроса, если "
                    "запрос именовал объект (не более двух содержательных слов); "
                    "имя, повторяющее одно слово длинного вопроса "
                    "('выборка из регистра сведений за период' → 'Период'), "
                    "кепом не получает (audit R201/N-2). С R212/M-1 правило двусторонне "
                     "и детерминированно: верхняя карточка, признавшаяся затребованным "
                     "именем (канал exact/aka/synonym на ней либо целое слово короткого "
                     "именного запроса), получает ровно score=1.0 — раньше значение "
                     "зависело от того, владел ли защищённый лидер RRF-пиком ('Массив' "
                     "читал 0.968662, 'Записать' 0.994922, а 'Добавить' без exact-канала — "
                     "1.0); 1.0 назначается на финальной сборке, поэтому ветки, "
                     "судящие по score (weak_answer, partial_coverage_note), видят честное "
                     "значение и своих решений не меняют; у семантических ответов кап "
                     "0.99 сохраняется. Ответ, "
                    "построенный семантикой, не превышает 0.99: если сырой RRF-пик"
                    "выше порога, весь ответ умножается одним множителем до ровно"
                    "0.99; ответы с пиком ниже порога сохраняют свои значения —"
                    "инвариант «максимум не больше 0.99», а не «всегда 0.99»"
                     "('message box' max=0.4544, 'display a message to the user"
                    " max=0.828574 — audit R213/N-3); порядок rank и порядок score "
                    "совпадают как раньше (audit R200/D). Точное полное имя, чей "
                    "сырой RRF попал за пределы окна в 80 карточек "
                    "('ОбъектМетаданных: РегистрНакопления' тонет в собственных "
                    "членах), тоже получает свою строку и участвует в сортировке "
                    "(audit R200/B). Состав пула кандидатов зависит от limit, поэтому "
                    "порядок и даже rank1 одного запроса могут различаться между "
                    "разными limit: 'Печать' даёт 'Напечатать' на rank1 при limit 5/10 "
                    "и 'Использовать' при limit=20 — последний попадает в широкий пул "
                    "только при большем сборе и держится лишь на dense/colbert без "
                    "лексической поддержки имени (видно по sources: у него нет "
                    "exact/synonym/title-каналов имени). Внутри одного ответа порядок "
                    "согласован, инверсии rank↔score помечаются rank_over_score; "
                    "каналы, закрепляющие идентичность (полные точные имена "
                    "dotted_exact/full_name_exact, точные имена перечисления картинок "
                    "— audit R205/MAJOR-1), поднимаются в head независимо от размера "
                    "пула и значений rerank. В строках search/graph "
                    "similar поле versions дублирует covered_versions (покрытие "
                    "личности во всех версиях), а в object().object.versions то же "
                    "имя означает версии выбранного состояния; type дублирует "
                    "type_name, а в similar score дублирует similarity "
                    "(audit R121/4,7). Многословный англоязычный запрос, "
                    "слитно совпадающий с english_name/ASCII-ключом карточки "
                    "('value table' → ТаблицаЗначений/ValueTable), поднимается "
                    "над member того же владельца, если rerank не хуже лучшего "
                    "более чем на 0.25; при таком точном EN-совпадении "
                    "low_confidence не ставится (audit R122/N-1)."
                ),
                "version_note (object)": (
                    "вложенная справка при выборе состояния: first_state_version, "
                    "name_in_requested_version, chosen_version, available_versions; "
                    "repro — object('Полужирный', version='8.3.10.2772')."
                ),
                "available_versions": (
                    "полный список версий сервера в search()/object() (top-level); "
                    "вложенный version_note.available_versions — наоборот, версии "
                    "ТОЙ ЖЕ ЛИЧНОСТИ (canonical_id), включая состояния под другими "
                    "именами, а не список сервера; versions при фильтре version — "
                    "область этого ответа, а не все версии сервера."
                ),
                "notes (card / object.notes)": (
                    "строковое поле карты card.notes (string, а не list[str]); "
                    "SurrealDB не хранит NONE, поэтому поле есть не у всех карточек. "
                    "Возвращается внутри вложенной карточки object().object.notes "
                    "(repro: object('Послать')); в object.outputSchema.properties "
                    "это вложенное поле не выносится отдельным top-level ключом. "
                    "Для полного текста через sql берите SELECT notes FROM card ... ."
                ),
                "same_name_siblings / same_name_note (search)": (
                    "когда в одном окне results несколько карточек с одной парой "
                    "(name, kind), каждая помечается same_name_siblings=<число>, "
                    "а ответ получает same_name_note: это разные состояния/перегрузки "
                    "или коллизии корпуса; уточняйте через object() с canonical_id/version "
                    "(repro: search('дата', kind='constructor', limit=10))."
                ),
                "owner.truncated / owner.truncation_note (object)": (
                    "owner.description урезается до 400 символов; при усечении "
                    "owner получает truncated=true и truncation_note с запросом "
                    "для полного текста (repro: object('Послать'))."
                ),
                "low_confidence / weak / weak_note / confidence_signals (graph edges)": (
                    "если в запросе graph(mode='edges') есть слова, не похожие на "
                    "термины справки (warning_code=junk_terms_in_query), рёбра "
                    "по остальным словам помечаются low_confidence=true, weak=true, "
                    "confidence_signals=['gibberish'] с пояснением в weak_note: "
                    "score=1.0 здесь — нормировка BM25, а не точное совпадение "
                    "фразы (audit R175/N-obs-6). Маркеры сосуществуют и с пустой "
                    "выдачей (уточнение audit R205/known, поведение честное): если "
                    "рёбер нет вообще и запрос — клавиатурный шум по форме "
                    "(junk_tokens), ответ несёт warning_code=empty_edges_result "
                    "вместе с weak/low_confidence/confidence_signals=['gibberish'] "
                    "и junk_tokens (repro 'zzzz qwertyuiop'); пустые рёбра без "
                    "шумовых токенов остаются чистым miss только с warning и hint "
                    "(repro 'flubble wubble unicorn'). То есть empty_edges_result "
                    "не гарантирует отсутствия weak-маркеров — смотрите на их "
                    "наличие отдельно."
                ),
                "partial_match_note / covered_query_words / uncovered_query_words (graph edges)": (
                    "в режиме edges при многословном запросе показываются слова, "
                    "покрытые найденными связями/концами, и непокрытые слова; "
                    "partial_match_note предупреждает, что score=1.0 — нормировка "
                    "выдачи, а не точное совпадение фразы. В каждой строке edges[]: "
                    "score — нормированный ранг (0..1 в пределах выдачи), score_raw — "
                    "абсолютный BM25-балл до нормировки, "
                    "relation/label/text/in/out — связь и концы (направление шага "
                    "задаётся парой in→out; отдельного поля direction в edges[] нет, "
                    "при direction≠both в edges эмитится direction_note с пояснением, "
                    "что направление в этом режиме не применяется). "
                    "Режим similar использует отдельный массив similar[] (карточки "
                    "с name/kind/canonical_id/score/similarity/rank, а не рёбра); "
                    "режимы neighbors/edges/path кладут строки в edges[] "
                    "(audit R145/L-1). "
                    "(repro: graph(mode='edges', query='зелёный крокодил летает'))."
                ),
                "parameterized / name_template / display_name (audit R139/N-1)": (
                    "члены параметризованных владельцев ('СправочникМенеджер.<Имя "
                    "справочника>') хранятся в корпусе с литералом name='<Имя', а "
                    "реальное имя метода лежит в head syntax. search()/object()/graph() "
                    "показывают восстановленное имя с parameterized=true и "
                    "name_template; голое имя метода ('НайтиПоНаименованию') находится "
                    "по каналу template_member, а object() в miss-ветке даёт точные "
                    "шаблонные пути 'Владелец.<Имя …>.Метод'. sql() возвращает сырое "
                    "хранимое имя '<Имя', добавляя display_name (если выбран syntax) "
                    "и note с разницей представлений — это не разные объекты."
                ),
                "suggestions (форма)": (
                    "во всех инструментах и режимах, включая graph(mode=path) при "
                    "промахе, suggestions — плоский массив строк-имён; для path "
                    "роль/сторона указана в missing_roles и hint (audit R139/N-2)."
                ),
                "подсказки при промахе без совпадения по написанию (audit R138/B)": (
                    "когда suggestions подобраны переводом/семантикой и близости "
                    "написания нет (пример до R212/M-2 — 'messagebox' → "
                    "'Предупреждение', ~0%; теперь этот токен возвращается "
                    "результатами через english_substr, правило относится к любому "
                    "промаху с переводными suggestions — audit R214/M-1), "
                    "вводная фраза не называет их «похожими по написанию» и не "
                    "советует заменять запрос; явно указано, что имя из suggestions "
                    "может не относиться к вопросу."
                ),
                "covered_query_words / uncovered_query_words (правило stems)": (
                    "слова запроса засчитываются по имени rank1, его english_name, "
                    "владельцу ('Владелец Член') или по stem длиной не менее 72% "
                    "от длины слова — короткий общий префикс не засчитывает "
                    "составное имя ('УстановитьПараметр' не покрывает "
                    "'УстановитьТекст'; audit R139/N-4)."
                ),
                "rank_over_score (финальный window)": (
                    "выставляется на стадии ранжирования по окну _search_impl и "
                    "пересчитывается после всех wrapper-подъёмов "
                    "(_mark_rank_over_score) на финальном окне results: если "
                    "какая-либо карточка выше имеет меньший score, чем карточка "
                    "ниже, флаг присутствует (audit R140/M-1). Пересчёт происходит "
                    "ДО финализатора, выдающего затребованному имени "
                    "детерминированный score=1.0 (R212/M-1), и этот грант может "
                    "сделать видимое окно монотонным при сохранённом флаге — "
                    "инверсия была честной на всех оценённых стадиях (repro "
                    "search('ПолучитьФормуу'): окно [1, 0.972367, 0.96838] "
                    "монотонно, флаг true — до гранта rank1 нёс честный балл ниже "
                    "последующих; при частичном rerank покрытие/оценки меняются "
                    "между прогонами, значение флага может меняться — это rank-"
                    "нестабильность, не дефект; audit R215/M-2). Про подъём "
                    "карточки, не имевшей на сортировке оценки cross-encoder, "
                    "см. rank_boost_promoted."
                ),
                "edges[] по режимам graph (audit R140/L-1)": (
                    "форма рёбер зависит от режима: neighbors → edges[].object "
                    "(имя/тип/canonical_id); edges → edges[].in и "
                    "edges[].out с именами; path → edges[].from/to = record ID, "
                    "плюс from_name/to_name и path[] с полными узлами."
                ),
                "object().name (audit R140/L-2)": (
                    "для найденного объекта, включая члена 'Тип.Метод', "
                    "дублируется в верхнем поле name (= object.name); "
                    "владелец для члена — в owner.name."
                ),
                "english_substr (audit R140/L-3)": (
                    "голый латинский токен длиной ≥6 без точного совпадения "
                    "ищется как подстрока english_name слабым каналом "
                    "english_substr ('messagebox' → 'DoMessageBox'); слово "
                    "запроса при этом не считается покрытым, поэтому ответ "
                    "помечается как слабый. То же подстрочное покрытие не идёт и в "
                     "covered_query_words, в том числе в multi-word запросах: если "
                     "карточка приведена каналом english_substr, латинское слово "
                     "считается покрытым только без склейки english_name — точное "
                     "совпадение с полным именем остаётся покрытием, а ответы без "
                     "этого канала судятся по-прежнему (repro search('message box'): "
                     "'message'/'box' перенесены в uncovered_query_words, "
                     "audit R212/M-2)."
                ),
                "suggested_query / query_executed (sql)": (
                    "suggested_query — исполнимая совместимая форма, которую "
                    "сервис предлагает в ОТВЕТЕ-ОШИБКЕ (ok=false), когда форма "
                    "не поддержана и переписывается: не-shim-ifiable SELECT DISTINCT ... FROM "
                    "(repro sql('SELECT DISTINCT * FROM card') → ok=false и "
                    "suggested_query='SELECT * FROM card'; audit R143/N-3, R144/L-1) или "
                    "агрегат без GROUP BY, который shim не дополняет и движок отверг "
                    "(подсказка GROUP ALL, audit R155/L-1). count() без GROUP BY в этот "
                    "перечень не входит: shim успешно дописывает GROUP ALL и ответ "
                    "ok=true с query_executed+note без suggested_query "
                    "(repro sql('SELECT count() FROM card'), audit R213/N-2). "
                    "Программные rewrite'ы, которые реально исполнились "
                    "(SELECT DISTINCT version FROM card → GROUP BY, shim "
                    "manifest), возвращают ok=true с результатами и полями "
                    "query_executed + note БЕЗ suggested_query — там предлагать "
                    "уже нечего, запрос выполнен (audit R208/M-2). "
                    "query_executed — фактически переданный в SurrealQL текст "
                    "после шимов/комментариев (если отличается от query). "
                    "Комментарии разбираются блочными раньше построчных, поэтому "
                    "'http://' внутри /* ... */ не обрезает WHERE/LIMIT "
                    "(audit R144/H-1). Если блочный комментарий не закрыт, "
                    "авто-кап LIMIT 200 не вставляется, чтобы не искажать "
                    "сообщение парсера (audit R153/N-5)."
                ),
                "SurrealQL RETURN (sql)": (
                    "RETURN разрешён guard'ом и работает в формах RETURN 1 и "
                    "RETURN (SELECT ... FROM ...), но не RETURN ... AS ... FROM ... "
                    "— для псевдонима используйте SELECT ... AS ... FROM ... "
                    "(audit R146/L-3)."
                ),
                "available_modes / available_relations (graph error)": (
                    "при неизвестном mode в graph() возвращается available_modes "
                    "(список допустимых режимов), при неизвестном relation — "
                    "available_relations (список relation-таблиц); оба поля "
                    "объявлены в graph.outputSchema и в этом разделе "
                    "(audit R146/L-2)."
                ),
                "served_from_cache / cache_note (graph.edges)": (
                    "при попадании в runtime-кеш graph.edges возвращает "
                    "served_from_cache=true и свежий took_ms этого вызова "
                    "(время обращения к кешу, а не исходного обхода), плюс "
                    "cache_note с этим пояснением (audit R143/N-2)."
                ),
                "total / truncated / window_capped (graph similar)": (
                    "в similar total — число карточек в отфильтрованном пуле "
                    "после исключения самой карточки и повторов (name, kind); "
                    "окно кандидатов фиксировано (150 ближайших векторов, не зависит "
                    "от limit), поэтому total стабилен при limit=2/5/10/50. "
                    "truncated=true и note «Показано X из Y» означают, что пул "
                    "больше limit; window_capped=true добавляется, когда достигнуто "
                    "окно 150 и полный пул похожих может быть больше (на текущем "
                    "корпусе максимум ~118 карточек, поэтому ветка не наступает; "
                    "repro стабильности: graph(mode='similar', name='Массив', limit=2))."
                ),
                "ranking_unstable / ranking_unstable_reason / ranking_note": (
                    "порядок может измениться при повторе того же запроса: rerank "
                    "отработал частично или не отработал. reason — машинный код "
                    "rerank_partial_low_coverage | rerank_partial_top_unscored | "
                    "rerank_timeout | rerank_zero_scores | "
                    "rerank_budget_exhausted (бюджет одного search() на внешние "
                    "вызовы исчерпан предыдущими каналами, ожидания ответа "
                    "бэкенда не было), "
                    "ranking_note — то же по-русски. Точный порог: ranking_unstable "
                    "эмитится при scored_results <= 1, при rerank_partial с "
                    "scored_results < 3 на выдаче >= 3 (reason='rerank_partial_low_coverage') "
                    "или когда rank1 не оценён rerank, а другая показанная карточка "
                    "имеет rerank>=0.9 (reason='rerank_partial_top_unscored'; "
                    "audit R125/5), либо при attempted=true без оценок (timeout/zero_scores); "
                    "degraded=['rerank_partial'] выставляется при любом частичном "
                    "покрытии. Повтор вызова допустим, но сравнивать rank между "
                    "такими ответами нельзя."
                ),
                "direction_note": (
                    "graph(): пояснение к направлению при явном direction≠both "
                    "('both' — поведение по умолчанию, пояснения не требует). "
                    "В neighbors/path оно описывает применённый обход; в similar — "
                    "кратко сообщает, что direction не применяется (подробности в "
                    "note: похожие объекты ищутся по вектору/имени; audit R127/F-2). "
                    "Эхо параметра в поле direction есть в "
                    "neighbors/path/similar; заданный relation эхоится в neighbors "
                    "(audit R129/L-1); в edges направление не применяется "
                    "(там relations_scanned), но при direction≠both эмитится "
                    "direction_note и direction (audit R139/N-3). Фактическое направление каждого шага "
                    "path/neighbors "
                    "— в edges[].direction в path/neighbors, оно есть и при direction=both "
                    "(audit R114/3); в edges[] отдельного поля direction нет."
                ),
                "identity_gap (по разному в инструментах)": (
                    "в search() — маркер true: у некоторых результатов в выдаче есть"
                    " собственный объект identity_gap (см. identity_gap_note); в"
                    " object() — сам объект деталей {uncovered_same_name_versions,...}."
                    " Разная форма одного имени сознательна: в поиске детали относятся"
                    " к строке результата, в объекте — к самому объекту."
                ),
                "cache_scope": (
                    "у ответа из кеша после подбора исправления: served_from_cache=true "
                    "относится к ответу на исправленный запрос, а время подбора "
                    "исправления этого вызова учтено в took_ms.suggest (repro: "
                    "повтор search('Массив.Даабвить')). Ключи кеша нормализуются "
                    "trim/case-fold (поэтому '  Массив  ' и 'МАССИВ' попадают в "
                    "один кеш), но поле query всегда эхоит точную строку этого вызова; "
                    "это же правило распространяется на обёртки query_correction и "
                    "miss с suggestions (audit R129/L-2)."
                ),
                "backend_keepalive (help://stats)": (
                    "живое поле ресурса stats: итог фонового прогрева внешнего "
                    "embedding/rerank-бэкенда (embedding_ok/rerank_ok, *_ms, "
                    "checks/failures с запуска сервера). Полем можно отличить "
                    "холодный бэкенд от сломанного корпуса; поле не кэшируется "
                    "вместе со snapshot stats и отсутствует, если прогрев выключен "
                    "(serve --keepalive 0)."
                ),
                "холодный старт (первый вызов после рестарта serve)": (
                    "serve блокирует приём запросов до warmup: прогрев FTS/trigram-"
                    "индексов и внешних каналов rerank, encode_hybrid и encode_colbert "
                    "(best-effort, 3 попытки). Фоновый keepalive делает probe сразу "
                    "после старта и затем каждые --keepalive секунд, его итог — живое "
                    "backend_keepalive на help://stats. Если бэкенд всё же холоден к "
                    "первому запросу, ответ деградирует честно (degraded + "
                    "degraded_note с подсказкой «повторите запрос через несколько "
                    "секунд»; к подсказке ведёт только отсутствующий или "
                    "не подтвердивший канал keepalive_state, а не отпечатанный "
                    "лексический/бюджетный режим). Деградированные ответы не "
                    "кэшируются: повтор запроса пересчитывается после "
                    "прогрева (audit R203/A)."
                ),
                "прочие поля выдачи": (
                    "promotion_caveat — предупреждение рядом с точным или поднятым "
                    "совпадением, а также на пустой выдаче при фильтре version+переименовании "
                    "(нет совпадения по имени при фильтре version/kind; "
                    "невысокий score near-exact при множестве близких карточек); "
                    "aggregation_note — запрос описывает агрегацию/отчёт (оживает на оборотах «по месяцам/датам/периодам/годам/неделям», repro: «построить гистограмму сумм по месяцам», fb-1e53264475a0), это подсказка "
                    "про 'Запрос'/'Группировка', а не карточка из запроса; feedback_hint "
                    "— предложение записать feedback при пустом или сомнительном ответе; "
                    "overloaded — [{name,owners}] точные (регистрозависимые для "
                    "латиницы, для кириллицы по слову без регистра) вхождения имён методов в прозу запроса, определённые у "
                    ">=3 типов (например 'ТаблицаЗначений НайтиСтроки'; одиночное "
                    "'НайтиСтроки' overloaded не эмитит; обычные слова "
                    "'добавить/удалить/найти' не считаются и EN-перевод не "
                    "подставляется: repro 'write text to file' без overloaded, "
                    "audit R125/1), нужно уточнение владельца; пример владельца "
                    "берётся из rank1, если оно совпадает с опознанным владельцем "
                    "метода (repro search('ТаблицаЗначений НайтиСтроки') → "
                    "'ТаблицаЗначений.НайтиСтроки', audit R132/M-1); "
                    "если точное имя из запроса стоит ниже rank1 с бо́льшим score, "
                    "hint прямо называет его ранг и score (audit R132/L-1); "
                    "в graph() при parent_found не-типа hint объясняет "
                    "property-vs-type, как object() (audit R132/L-3); "
                    "suspicious_owner — массив "
                    "[{rank,name,owner}] карточек с тестовым владельцем среди top-3 "
                    "(значение confidence_signals того же имени появляется только когда "
                    "такая карточка — rank1); requested_version — версия из параметра, к "
                     "которой отнесена выдача; identity_gap_note — текстовое "
                     "пояснение к identity_gap верхнего уровня search() (в object() "
                     "пояснение вложено в identity_gap.note); alternatives_order_by "
                     "— порядок сортировки поля candidates в graph(mode=similar) "
                     "при ambiguous=true; alternatives_total — полное число "
                     "альтернатив, candidates может быть срезан (fb-f8970d36e800). "
                    "partial_low_score_note — текст weak-маркера частичного "
                    "покрытия (retract-хэндл при последующей промоции); "
                    "junk_tokens — токены запроса/имени, похожие на клавиатурный "
                    "шум. Границы ветки намеренные (детектор формы, а не смысла): "
                    "мусором считаются повторы одной буквы ('щщщщ'), токены, где "
                    "различных букв не больше половины ('qqzz'), согласные "
                    "скопления из 5+ букв с долей гласных <=1/5 ('чшкрлнгцх') и "
                    "склейка двух+ клавиатурных рядов; одиночный проход по ОДНОМУ "
                    "ряду ('фывапролдж') остаётся опечаткой, а не gibberish, и "
                    "маркера не даёт намеренно. В search() поле идёт вместе с "
                    "confidence_signals=gibberish и low_confidence (включая "
                    "correction-ветку: 'щщщщ Массив.Даабвить', audit R130/F-1), "
                    "в object() — так же по имени объекта, в graph() (miss-ветки) — только "
                    "список шумовых токенов без low_confidence; warning_code — машинный код "
                    "warning'а graph (например empty_edges_result); version_note "
                    "— объект {requested,available_versions,chosen_version,"
                    "version_in_database,note} на version-несовпадениях; "
                    "excluded_same_name_states — число схлопнутых повторов "
                    "(name,kind) и самореференсных карточек с тем же именем, но "
                    "другим kind (например конструктор запрошенного типа), в "
                    "graph(mode=similar) на УСПЕШНОМ резолвинге имени "
                    "(audit R149/O-6). В "
                    "ambiguous-ветке (имя с несколькими владельцами) поле не "
                    "эмитится: там повторы показаны числом candidates.items[].count "
                    "(audit R114/7); relations_scanned — список "
                    "relation-таблиц, просмотренных graph(mode=edges) (имена таблиц); "
                    "suggestion_objects — карточки-подсказки с canonical_id; "
                    "member_owner_types — типы-владельцы члена при 'Тип.Метод' "
                    "с неизвестным типом; auto_resolved — роли path(), где имя "
                    "исправлено без query_correction; total_edges/truncated — "
                    "полное число рёбер до среза по limit; name_collision — "
                    "объект {chosen,same_name_other_kinds,note}: одно имя под "
                    "разными kinds, показан приоритет type > глобальная функция "
                    "> конструктор > член (fb-cf7083ddcd6b); covered_versions_note — "
                    "пояснение к неполному covered_versions при identity_gap; "
                    "identity_gap — true в search()/graph() и объект в object(); "
                    "is_error/error/ok — оболочка ошибки или успеха инструмента; found — флаг "
                    "резолва имени в object()/graph(); в error-конвертах search() те же "
                    "found=false и total=0 эмитятся намеренно (единая ветка разбора ошибок "
                    "для всех инструментов), в успешной выдаче search() их нет; "
                    "hint — текстовая пометка, включается в конверт только когда "
                    "есть что сказать: пустая строка в этот ключ не пишется, "
                    "ключа просто нет (едино для всех инструментов, "
                    "audit R205/N-1); items/count/total_stored/path/order/offset/has_more — "
                    "оболочка feedback_list: items — страница (порядок order="
                    "'newest_first', count — число строк на странице), "
                    "total_stored — полное число хранимых отзывов, path — имя файла отзывов; "
                    "offset — число отзывов, пропущенных от новых к старым (входной "
                    "параметр offset, по умолчанию 0), has_more — остались ли более "
                    "старые страницы (при true следующая страница — offset + count; "
                    "audit R203/N-1); members — "
                    "члены объекта; state_first_version/changed/"
                    "has_multiple_states/chosen_by/exact_match/state_for_version "
                    "— состояние личности, чем оно выбрано и точность имени; "
                    "при ambiguous preview (exact_match=false, "
                    "chosen_by='ambiguity_default_preview') object() дополнительно "
                    "ставит low_confidence=true и "
                    "confidence_signals=['ambiguous_preview']; в search() на "
                    "zero-hit промахе query_correction и suggestions ставит и "
                    "документированный английский алиас объекта "
                    "('TableOfValues' → 'ТаблицаЗначений') — та же таблица, "
                    "которую резолвит object(), без выдумывания карточек "
                    "(audit R204/N-1); length/direction — поля graph(); rows — строки sql; "
                    "query_executed — фактически исполненный текст: в sql() после "
                    "шимов и до-исполнительного капа LIMIT 200 (audit R150/D-1), "
                    "в search() на EN-якорной ветке — текст, по которому "
                    "реально выполнен поиск (совпадает с query_correction.to, "
                    "audit R130/F-3); "
                    "error_raw/error_ru — сырые детали и русское объяснение "
                    "ошибок; value_caps — предупреждение об усечении длинных "
                    "значений ПОЛЕЙ (с маркерами в данных); усечение числа строк "
                    "передаётся отдельно через truncated/warning, а не через "
                    "value_caps (audit R126/F1); completeness_note — честная оговорка о полноте пустого/срезанного по версии состояния (fb-d83e9e88e967); name_matches_state_versions — имя совпадает с картами и других версий той же личности; эмитится только для переименованных личностей и только когда выбранное состояние не единственное с таким именем (repro: object('Полужирный', version='8.3.10.2772'), fb-7db1dbfcdb49); available_tools — список инструментов при "
                    "неизвестном ИМЕНИ инструмента в tools/call (не путать с "
                    "JSON-RPC методом — там -32601 с перечнем в message) "
                    "(fb-dae042c04052); member_suggestions — связанные члены "
                    "при промахе 'Тип.Член'; member_found/parent_found — "
                    "что именно нашлось из цепочки 'Тип.Член' (член у другого "
                    "владельца / найденный тип-владелец; member_found repro: "
                    "object('НетТакогоТипаХЗ.Записать') (fb-f223fb13f922); "
                    "template_card — при промахе 'Шаблон.<РеальноеИмя>' называет "
                    "Param-карточку с литеральным плейсхолдером (например "
                    "object('СправочникСсылка.Номенклатура') → "
                    "'СправочникСсылка.<Имя справочника>'); в object(), search() и "
                    "graph() это один и тот же объект {name,kind,"
                    "literal_placeholder} (fb-ad6936e8a118). Базовое имя "
                    "параметризованного владельца без methods ('СправочникМенеджер') "
                    "в hint направляет к шаблону "
                    "'СправочникМенеджер.<Имя справочника>' и его "
                    "object('<Шаблон>.<Метод>') (audit R123/M-1); missing_roles — какие "
                    "концы (source/target) graph(path) не найдены; конверт "
                    "feedback — ok/saved/id/message/category/severity/tool/path/"
                    "created_at/server_version/query/expected/duplicate/hint; "
                    "ambiguous у "
                    "neighbors/similar — found=false + candidates при реальной "
                    "коллизии имён, тогда как имена с разрывом version_of "
                    "авто-резолвятся в самое новое состояние (found=true + "
                    "identity_gap)."
                    " (fb-d7f2e43ee9d1, fb-56abcd759f5c, fb-7c9eaff7e1fc)."
                ),
                "правила weak_answer/low_confidence": (
                    "маркер ставится, когда rank1 не защищён именем; общий повод — "
                    "честный score rank1 < 0.90 (защитой является именно имя, см. "
                    "ниже), частные поводы: (1) ноль "
                    "содержательных слов запроса в имени rank1; (2) частичное "
                    "покрытие (rank1 покрывает часть слов, но не все) при score "
                    "< 0.90 — правило действует и на промоцию по ключевым словам "
                    "запроса (concept_promoted reason='query_keyword_coverage'): "
                    "её собственная оговорка «это не точное имя» не даёт name-"
                    "защиты, и при score<0.90 с непокрытыми словами ветка получает "
                    "weak_answer-трио и weak_note (repro "
                    "search('output сообщение пользователю'), audit R211/M-1); "
                    "(3) прозаический запрос на английском судится по "
                    "тем же правилам через english_name карточек. Near-exact "
                    "(ранк1 — словоформа слова запроса) снимает частичный "
                    "маркер, если это артефакт запроса — существительное; для "
                    "generic-глаголов («закрыть», «записать», «получить», "
                    "«отправить»...) и EN-поднятий маркер остаётся при "
                    "score < 0.75 — в том числе когда точное имя глагола совпало "
                    "с rank1 на прозе (repro 'записать текстовый файл на диск', "
                    "score 0.734; audit R125/4). При "
                    "недоступном rerank (rerank_coverage.complete=false) баллы "
                    "ниже по шкале RRF, и этот же порог срабатывает честнее "
                    "(fb-c0472447c6b9). Полное покрытие слов освобождает только от "
                    "правила (2): общий маркер при честном score<0.90 снимает не "
                    "покрытие, а защищённое имя rank1 — точное затребованное имя "
                    "(регистронезависимо, независимо от промоции и limit — "
                    "включая члена перечисления имён БиблиотекаКартинок, audit "
                    "R207/M-1) — маркера нет даже при score < 0.90. "
                    "Компонентное/подстрочное покрытие не освобождает "
                    "(repro search('дата', kind='constructor'): covered=['дата'] "
                    "засчитано CamelCase-компонентом 'Дата' внутри "
                    "'СтандартнаяДатаНачала', uncovered=[], rerank полон, а weak "
                    "на месте: rank1 не затребованное имя, и конструктора с именем "
                    "'Дата' в корпусе нет — kind-фильтр отсекает type/global_function "
                    "'Дата', точному каналу нечему срабатывать; audit R215/M-1). "
                    "Исключение — затребованное имя, принадлежащее "
                    "только картинке: картинка не защищает rank1 (её карточка "
                    "вытесняется picture-правилом, а повтор имени картинки запросом "
                    "не даёт name-защиты — R200/A), поэтому trio weak/low_confidence/"
                    "weak_answer вместе с promotion_caveat включается по общему порогу "
                    "score<0.90 даже при полном покрытии: 'Печать' covered=['печать'], "
                    "uncovered=[], trio при limit 5 и 30 (кто окажется на rank1 и его "
                    "score — limit-зависимы по правилу ranking); hint при этом даёт "
                    "копируемый путь object('БиблиотекаКартинок.<Имя>') — сигнал "
                    "коллизии имени, а не сомнение в покрытии (audit R213/N-4). "
                    "Буквенный якорь-существительное в ПРОЗЕ "
                    "судится отдельно (R121/2): 'PNG' в rank1 не защищает "
                    "прозаический запрос, остальные слова которого не покрыты, "
                    "— частичный маркер остаётся при score < 0.90; порог 0.90 "
                    "относится к словесным/терминологическим weak-веткам, а не "
                    "к zero-coverage правилу (fb-ef2630e05ae1). Деградация "
                    "внешнего rerank (degraded=['rerank_partial'], "
                    "rerank_coverage.complete=false) сжимает шкалу score "
                    "RRF-нормализацией, и общий низко-балльный маркер "
                    "срабатывает чаще: repro search {'query':'дата',"
                    "'kind':'constructor','limit':10} снят в таком состоянии: "
                    "covered=['дата'], uncovered=[], degraded=['rerank_partial'], "
                    "audit R131/F-1; при полном rerank тот же repro тоже weak "
                    "— по указанной выше причине незащищённого rank1, то есть "
                    "деградация меняет лишь частоту прохода порога и ни при "
                    "каком состоянии к покрытию не относится; сверяйтесь с "
                    "degraded_note. "
                    "covered_query_words/uncovered_query_words строятся по "
                    "стемам содержательных слов (широкие/общеморфные слова вроде "
                    "'имя' в покрытие не включаются), поэтому списки не "
                    "исчерпывают все слова запроса: при слабом ответе решение "
                    "принимает weak_answer/weak_note, а не только uncovered "
                    "(audit R131/F-3). Отдельная ветка — маски формата: запрос, "
                    "целиком состоящий из маск даты/времени ('yyyy-mm-dd'), "
                    "получает weak_answer-трио с сигналом format_mask и "
                    "пояснением в weak_note, без gibberish (audit R208/M-1). "
                    "Владелец-несоответствие "
                    "судится отдельно (context_mismatch), для английской прозы "
                    "— по переводу тематических слов, независимо от score "
                    "(fb-82cfbbcc54aa)."

                ),
            },
            "data_caveats": [
                "version_of между 8.3.18.1959 и 8.3.27.2490 разрежены (~1.4k рёбер на "
                "~21.5k переходов, измеримое покрытие связности ~6.5%; проверить живым "
                "счётчиком с фильтром пары версий: SELECT count() FROM version_of WHERE "
                "in.version='8.3.18.1959' AND out.version='8.3.27.2490' — без фильтра тот же "
                "счётчик считает все пары версий сразу (18335)): часть объектов получила новый canonical_id без "
                "связи, и covered_versions может показывать объект новым, хотя карта "
                "с тем же именем есть в старых версиях под другим canonical_id. "
                "Сервис помечает такие случаи полем identity_gap (object/search/graph) и "
                "подсказкой в graph(neighbors, relation=version_of). Отсутствие "
                "version_of у карты значит скорее новое имя, чем переименование, но "
                "не доказывает новизну: при 6.5% покрытии вывод 'объект новый в "
                "версии N' следует подкреплять SELECT name FROM card WHERE "
                "string::lowercase(name)='...' (поиск по всем версиям).",
                "states[].missing_content_fields — в состоянии совсем нет текста "
                "(syntax/description/returns): это пробел исходной справки (обычно "
                "8.3.10.2772/8.3.18.1959), а не отсутствие синтаксиса у объекта.",
                "Поле aka (переименования) в текущем корпусе почти пусто (единицы "
                "карточек из ~44k): отсутствие renamed_to/renamed_from в ответе "
                "означает, что переименование не зафиксировано в корпусе, а не то, "
                "что его не было на платформе.",
                "covered_versions < 3 — это ещё не разрыв: объект мог действительно "
                "появиться в поздней версии. identity_gap срабатывает только когда в "
                "непокрытой версии есть карта с тем же именем под другим canonical_id; "
                "наблюдаемый пример — object('ДополнительныеДанныеЗапускаПриложения"
                "МобильногоУстройства') показывает uncovered_same_name_versions="
                "['8.3.10.2772', '8.3.18.1959'].",
                "Маркеры выдачи search(): more_results=true — кандидаты сверх limit "
                "остались в пуле; truncated=true — limit был урезан до капа 50. "
                "took_ms есть у всех четырёх инструментов: у search() — объект "
                "фаз (embedding/collect/rerank/suggest/overhead; сумма фаз равна "
                "total с точностью ≤1e-6 мс из-за двоичного представления "
                "округлённых до 0.1 мс чисел, audit R130/F-2). В suggest попадает "
                "и время отброшенной попытки по "
                "исходной строке, когда ответ отдан по query_correction: "
                "served_from_cache=true там описывает ответ на исправленный "
                "запрос (см. cache_scope), а время этого вызова — suggest. "
                "Внутри collect_detail — время каналов (exact_synonym/fts/"
                "dense/edges/sparse) и внешние обращения encode_hybrid_ms/"
                "encode_colbert_ms (значение 'skipped:cold_backend' означает, что "
                "медленный hybrid уже исчерпал бюджет вызова и дополнительная "
                "ColBERT-встреча пропущена); у object(), "
                "graph() и sql() — число миллисекунд обработки вызова; при "
                "конкурентных вызовах took_ms включает ожидание общих ресурсов "
                "(БД, embedding/rerank-бэкенд) — согласованно с transport_notes "
                "(fb-6b75a7f4ac78). Все маркеры "
                "выдачи описаны в разделе response_markers этого ресурса.",
            ],
        }

    @mcp.resource("help://relations", mime_type="application/json")
    def relations_resource() -> Any:
        """Справочник связей: смысл, направление, вес."""
        return searcher.sql("SELECT * FROM relation_meta ORDER BY label")

    # The MCP framework turns an unknown tool name into a bare English
    # CallToolResult without structuredContent. Normalize it to the same
    # structured, Russian, hint-bearing contract as every other error (audit R41).
    # Unknown/typoed arguments must not be silently dropped: an agent would
    # believe a filter was applied when it was not (audit R47).
    for _tool in mcp._tool_manager.list_tools():
        _tool.fn_metadata.arg_model.model_config["extra"] = "forbid"
        _tool.fn_metadata.arg_model.model_rebuild(force=True)
        # Audit R214/M-2: the SDK pre-parses any string argument whose
        # annotation is not exactly str (FuncMetadata.pre_parse_json runs
        # json.loads and keeps a dict/list result). Our scalar params are
        # annotated Any by design - the Russian validators in this module
        # own every type check - so a user string like '{"probe":1}' was
        # silently replaced by a dict before the validator saw it and got
        # rejected as "получен тип dict": the advertised "скаляры не
        # приводятся молча" held only for strings that are not valid JSON.
        # No tool of this service takes complex arguments (dict/list values
        # are rejected by design), so the Claude-Desktop convenience is
        # pure harm here: freeze the pre-parse to identity for every
        # registered tool. FuncMetadata is a pydantic model, so plain
        # assignment raises - hence the module-level builtin alias.
        _set_builtin_attr(
            _tool.fn_metadata, "pre_parse_json", lambda data: dict(data)
        )

    # The lowlevel server declares the prompts capability exactly when a
    # prompts/list handler exists; this service has no prompts, so drop the
    # handlers and the empty capability disappears from initialize
    # (audit R52 / fb-8ed0ad079cf2).
    _lowlevel = getattr(mcp, "_lowlevel_server", None)
    _handlers = getattr(_lowlevel, "_request_handlers", None)
    if isinstance(_handlers, dict):
        for _method in ("prompts/list", "prompts/get"):
            _handlers.pop(_method, None)

    _ENVELOPE_KINDS = {
        "search": "search",
        "object": "object",
        "graph": "graph",
        "sql": "sql",
        "feedback": "feedback",
        "feedback_list": "feedback_list",
    }
    _original_call_tool = mcp.call_tool

    async def _call_tool(name: str, arguments: dict[str, Any], context: Any = None):
        try:
            return await _original_call_tool(name, arguments, context)
        except ToolError as exc:
            if "Extra inputs are not permitted" in str(exc):
                # Name the offending arguments and the allowed set so the agent
                # can fix the call iteratively (audit R52 / fb-74d73781b317).
                bad = list(dict.fromkeys(re.findall(
                    r"\n([A-Za-z_][A-Za-z0-9_]*)\n\s+Extra inputs are not permitted", str(exc)
                )))
                allowed = ""
                try:
                    allowed = ", ".join(
                        (mcp._tool_manager.get_tool(name).parameters or {}).get("properties", {})
                    )
                except Exception:  # pragma: no cover - diagnostics only
                    pass
                error = (
                    f"Неизвестные аргументы инструмента {name}: {', '.join(bad)}."
                    if bad
                    else f"Неизвестный аргумент в инструменте {name}."
                )
                hint = (
                    (f"Допустимые аргументы: {allowed}. " if allowed else "")
                    + "Неизвестные аргументы не игнорируются, чтобы фильтр не пропал молча."
                )
                if name == "graph" and "version" in bad:
                    hint += (
                        " graph работает со всеми версиями сразу (версии видны в объектах/рёбрах); "
                        "для выборки по версии используйте search(version=...) или object(version=...), "
                        "затем передайте card:... или canonical_id в graph."
                    )
                # Report through the tool's own kind so the envelope keeps the
                # fields its outputSchema declares as required (R112/M-1).
                return _result({
                    "ok": False,
                    "is_error": True,
                    "error": error,
                    "hint": hint,
                }, kind=_ENVELOPE_KINDS.get(name, "unknown"))
            if "Unknown tool" not in str(exc):
                raise
            return _result({
                "ok": False,
                "is_error": True,
                "error": f"Неизвестный инструмент: {name}.",
                "hint": (
                    "Проверьте имя инструмента: доступны search, object, graph, sql, "
                    "feedback, feedback_list. Список — через tools/list."
                ),
                "available_tools": [
                    "search", "object", "graph", "sql", "feedback", "feedback_list",
                ],
            }, kind="unknown")

    mcp.call_tool = _call_tool

    # Resource errors arrive as JSON-RPC text. Unknown URIs get the same
    # Russian, teaching style as tool errors (audit R48).
    _original_read_resource = mcp.read_resource

    async def _read_resource(uri: Any, context: Any = None):
        try:
            return await _original_read_resource(uri, context)
        except ResourceNotFoundError as exc:
            try:
                known = sorted(str(item.uri) for item in mcp._resource_manager.list_resources())
            except Exception:  # pragma: no cover - hint must never break the error
                known = ["help://stats", "help://versions", "help://schema", "help://relations"]
            raise ResourceNotFoundError(
                "Неизвестный ресурс: " + str(uri) + ". Доступные ресурсы: "
                + ", ".join(known) + ". Полный список — resources/list."
            ) from exc

    mcp.read_resource = _read_resource

    return mcp


class RussianTransportErrorsMiddleware(BaseHTTPMiddleware):
    """Answer session-less traffic in Russian instead of the SDK's English.

    The StreamableHTTP transport rejects requests without `mcp-session-id`
    before they reach any handler; an agent then sees English while every
    tool-level error is Russian (audit R48). `initialize` must still pass.
    """

    def __init__(self, app: Any, path: str = "/mcp") -> None:
        super().__init__(app)
        self.path = path.rstrip("/") or "/mcp"

    async def dispatch(self, request: Request, call_next: Any) -> Response:
        if request.url.path.rstrip("/") != self.path:
            response = await call_next(request)
            if response.status_code == 404:
                # Starlette answered unknown paths with an English plain-text
                # "Not Found" while 404 is a documented Russian code
                # (audit R71 / fb-7f04ff30490c).
                async for _ in response.body_iterator:
                    pass
                return JSONResponse(
                    {
                        "jsonrpc": "2.0",
                        "id": None,
                        "error": {
                            "code": -32601,
                            "message": (
                                f"Путь '{request.url.path}' не существует. "
                                "Сервис доступен по одному endpoint: POST "
                                f"{self.path} (JSON-RPC поверх Streamable HTTP)."
                            ),
                        },
                    },
                    status_code=404,
                )
            return response
        if request.headers.get("mcp-session-id") is not None:
            # A parseable JSON body that is not a JSON-RPC request made the
            # SDK close the TCP connection without any answer; keep the
            # promised single envelope (audit R63 / fb-3271548716bf).
            requested_method: str | None = None
            if request.method == "POST":
                body = await request.body()
                invalid = _invalid_jsonrpc_envelope(body)
                if invalid is not None:
                    return JSONResponse(invalid, status_code=400)
                try:
                    requested_method = json.loads(body).get("method")
                except (ValueError, AttributeError):
                    requested_method = None
            if requested_method == "initialize":
                # fb-93c7aa6261d8: a reconnect that replays initialize while the
                # old mcp-session-id header is still attached used to arrive as
                # a 404 whose advice («initialize заново») deadlocked clients.
                # A handshake always starts a fresh session: strip the header.
                request.scope["headers"] = [
                    (k, v)
                    for k, v in request.scope.get("headers", [])
                    if k != b"mcp-session-id"
                ]
            response = await call_next(request)
            if response.status_code == 406:
                # The transport rejects a wrong Accept header in English
                # (audit R69, very low): keep the Russian envelope, keep the id.
                raw_406 = b""
                async for chunk in response.body_iterator:
                    raw_406 += chunk
                    if len(raw_406) > 8192:
                        break
                bad_id = None
                try:
                    doc = json.loads(raw_406)
                    if isinstance(doc, dict):
                        bad_id = doc.get("id")
                except ValueError:
                    pass
                return JSONResponse(
                    {
                        "jsonrpc": "2.0",
                        "id": bad_id,
                        "error": {
                            "code": -32600,
                            "message": (
                                "Заголовок Accept должен разрешать оба формата "
                                "Streamable HTTP: 'Accept: application/json, "
                                "text/event-stream' (для GET-потока — "
                                "text/event-stream)."
                            ),
                            "data": {
                                "error_raw": raw_406.decode("utf-8", "replace")[:400]
                            },
                        },
                    },
                    status_code=406,
                )
            if response.status_code == 405:
                # PUT/PATCH arrive as an English "Method Not Allowed" from the
                # transport (audit R73 / fb-66e550aa76ef): keep the Russian
                # envelope and the Allow header.
                raw_405 = b""
                async for chunk in response.body_iterator:
                    raw_405 += chunk
                    if len(raw_405) > 8192:
                        break
                return JSONResponse(
                    {
                        "jsonrpc": "2.0",
                        "id": None,
                        "error": {
                            "code": -32600,
                            "message": (
                                f"HTTP-метод {request.method} не поддерживается: "
                                "вызовы выполняются POST на /mcp, завершение "
                                "сессии — DELETE, GET — только опциональный "
                                "SSE-поток с Accept: text/event-stream."
                            ),
                            "data": {
                                "error_raw": raw_405.decode("utf-8", "replace")[:400]
                            },
                        },
                    },
                    status_code=405,
                    headers={
                        "Allow": response.headers.get("allow", "GET, POST, DELETE")
                    },
                )
            # The SDK answers a malformed JSON body with an English -32700
            # while every other error here is Russian (audit R62 /
            # fb-d0d5a10601c1). Translate the wrapper, keep the raw text.
            ctype = str(response.headers.get("content-type", ""))
            clen = int(response.headers.get("content-length") or 0)
            sse = ctype.startswith("text/event-stream")
            # The SDK sends parse failures as HTTP 400 (audit R62 gate run),
            # some other JSON-RPC errors as 200: localize either shape.
            # Plain-text transport rejections (e.g. an invalid Content-Type)
            # arrive as English prose without any JSON-RPC envelope, and
            # -32601 arrives as a single SSE message for POST (audit R66 /
            # fb-298f045a1d26). The long-lived GET SSE stream stays untouched.
            readable = response.status_code in (200, 400) and (
                (
                    ctype.startswith("application/json")
                    or ctype.startswith("text/plain")
                    # The Content-Type rejection ships no content-type header
                    # at all (observed live, audit R66).
                    or not ctype
                )
                and 0 <= clen < 8192
                or (sse and request.method == "POST")
            )
            if readable:
                chunks: list[bytes] = []
                total = 0
                overflow = False
                async for chunk in response.body_iterator:  # type: ignore[attr-defined]
                    part = chunk if isinstance(chunk, bytes) else str(chunk).encode("utf-8")
                    chunks.append(part)
                    total += len(part)
                    if clen == 0 and total > 65536:
                        overflow = True
                        break
                raw_body = b"".join(chunks)

                def _fresh_headers(base: Any) -> dict[str, str]:
                    # The body is re-emitted here: let Starlette recompute
                    # framing instead of reusing stale length/chunking headers.
                    hdrs = dict(base)
                    hdrs.pop("content-length", None)
                    hdrs.pop("transfer-encoding", None)
                    return hdrs

                if overflow:
                    # A large POST SSE stream: hand back the buffered bytes
                    # and pass the remainder through without rewriting.
                    async def _replay():
                        for part in chunks:
                            yield part
                        async for part in response.body_iterator:  # type: ignore[attr-defined]
                            yield part

                    return StreamingResponse(
                        _replay(),
                        status_code=response.status_code,
                        headers=_fresh_headers(response.headers),
                    )
                if b"-32700" in raw_body:
                    try:
                        doc = json.loads(raw_body)
                        err = doc.get("error") if isinstance(doc, dict) else None
                        if isinstance(err, dict) and err.get("code") == -32700:
                            doc["error"] = {
                                "code": -32700,
                                "message": (
                                    "Ошибка разбора JSON в теле запроса: тело должно "
                                    "содержать один корректный JSON-RPC 2.0 объект."
                                ),
                                "data": {"error_raw": str(err.get("message") or "")},
                            }
                            return JSONResponse(doc, status_code=response.status_code)
                    except ValueError:
                        pass
                    return Response(
                        raw_body,
                        status_code=response.status_code,
                        headers=_fresh_headers(response.headers),
                    )
                if b"-32601" in raw_body:
                    # The SDK answers unknown JSON-RPC methods in English — as
                    # JSON or as one SSE message (audit R66 / fb-298f045a1d26):
                    # keep the Russian contract in both transports.
                    try:
                        if sse:
                            data_lines = [
                                line[5:].lstrip()
                                for line in raw_body.splitlines()
                                if line.startswith(b"data:")
                            ]
                            doc = json.loads(b"".join(data_lines)) if data_lines else None
                        else:
                            doc = json.loads(raw_body)
                        err = doc.get("error") if isinstance(doc, dict) else None
                        if isinstance(err, dict) and err.get("code") == -32601:
                            doc["error"] = {
                                "code": -32601,
                                "message": (
                                    f"Метод '{requested_method or 'неизвестный'}' не "
                                    "поддерживается. Основные методы MCP: initialize, "
                                    "ping, tools/list, tools/call, resources/list, "
                                    "resources/templates/list, resources/read; "
                                    "уведомления начинаются с notifications/ "
                                    "(например, notifications/initialized)."
                                ),
                                "data": {"error_raw": str(err.get("message") or "")},
                            }
                            if sse:
                                body = (
                                    "event: message\r\ndata: "
                                    + json.dumps(doc, ensure_ascii=False)
                                    + "\n\n"
                                )
                                return Response(
                                    body.encode("utf-8"),
                                    status_code=response.status_code,
                                    headers=_fresh_headers(response.headers),
                                )
                            return JSONResponse(doc, status_code=response.status_code)
                    except ValueError:
                        pass
                if b"-32602" in raw_body:
                    # fb-b67fb9b80f1c: 'params' sent as an array answers with an
                    # English pydantic union dump — the RU contract must cover
                    # validation rejections too (the dump stays in error_raw).
                    try:
                        if sse:
                            data_lines = [
                                line[5:].lstrip()
                                for line in raw_body.splitlines()
                                if line.startswith(b"data:")
                            ]
                            doc = json.loads(b"".join(data_lines)) if data_lines else None
                        else:
                            doc = json.loads(raw_body)
                        err = doc.get("error") if isinstance(doc, dict) else None
                        if (
                            isinstance(err, dict)
                            and err.get("code") == -32602
                            and not re.search(r"[А-Яа-яЁё]", str(err.get("message") or ""))
                        ):
                            raw_msg = str(err.get("message") or "")
                            # Name the actual received type, not always "array"
                            # (fb-3ab6e832b8b2 verification: params as a string
                            # must not be called a массив).
                            input_m = re.search(r"input_type=(\w+)", raw_msg)
                            type_word = {
                                "list": "массивом",
                                "str": "строкой",
                                "bool": "логическим значением",
                                "int": "числом",
                                "float": "числом",
                                "NoneType": "значением null",
                            }.get(input_m.group(1) if input_m else "", "не объект")
                            params_hint = (
                                " 'params' должен быть объектом ({...}), а не "
                                + type_word + ";"
                                if "params" in raw_msg
                                else ""
                            )
                            doc["error"] = {
                                "code": -32602,
                                "message": (
                                    "Некорректный запрос JSON-RPC 2.0:" + params_hint
                                    + " объект запроса должен содержать jsonrpc='2.0',"
                                    " id, method и необязательный params-объект;"
                                    " детали валидатора — в error_raw."
                                ),
                                "data": {"error_raw": raw_msg[:800]},
                            }
                            if sse:
                                body = (
                                    "event: message\r\ndata: "
                                    + json.dumps(doc, ensure_ascii=False)
                                    + "\n\n"
                                )
                                return Response(
                                    body.encode("utf-8"),
                                    status_code=response.status_code,
                                    headers=_fresh_headers(response.headers),
                                )
                            return JSONResponse(doc, status_code=response.status_code)
                    except ValueError:
                        pass
                if (
                    response.status_code == 400
                    and b"ontent-Type" in raw_body
                    and not raw_body.lstrip().startswith(b"{")
                ):
                    return JSONResponse(
                        {
                            "jsonrpc": "2.0",
                            "id": None,
                            "error": {
                                "code": -32600,
                                "message": (
                                    "Неподдерживаемый Content-Type: тело JSON-RPC "
                                    "принимается только с Content-Type: "
                                    "application/json."
                                ),
                                "data": {
                                    "error_raw": raw_body.decode("utf-8", "replace")[:200]
                                },
                            },
                        },
                        status_code=400,
                    )
                # The body iterator above is consumed: hand the original bytes
                # back so responses that matched no rewrite stay intact.
                return Response(
                    raw_body,
                    status_code=response.status_code,
                    headers=_fresh_headers(response.headers),
                )
            # Expired/unknown sessions arrive as an English HTTP 404 from the
            # transport; keep the Russian contract (audit R49).
            if response.status_code == 404:
                return JSONResponse(
                    {
                        "jsonrpc": "2.0",
                        "id": None,
                        "error": {
                            "code": -32000,
                            "message": (
                                "Сессия mcp-session-id не найдена или истекла. "
                                "Вызовите initialize заново (заголовок "
                                "mcp-session-id при handshake можно не "
                                "отправлять): он вернёт актуальный "
                                "mcp-session-id для последующих запросов."
                            ),
                        },
                    },
                    status_code=404,
                )
            return response
        if request.method == "POST":
            body = await request.body()
            try:
                rpc_method = json.loads(body).get("method")
            except (ValueError, AttributeError):
                rpc_method = None
            if rpc_method == "initialize":
                return await call_next(request)
        return JSONResponse(
            {
                "jsonrpc": "2.0",
                "id": None,
                "error": {
                    "code": -32000,
                    "message": (
                        ("Отсутствует заголовок mcp-session-id. Сначала вызовите "
                         "initialize: он вернёт mcp-session-id, который нужно "
                         "передавать во всех последующих запросах.")
                        if request.method == "POST"
                        else (
                            (
                                "Метод GET не подходит для вызовов: все запросы "
                                f"идут POST на {self.path}. GET применяется только "
                                "для опционального SSE-потока и тоже требует "
                                "mcp-session-id из initialize."
                            )
                            if request.method == "GET"
                            else (
                                f"Метод {request.method} не поддерживается: "
                                f"вызовы выполняются POST на {self.path}, "
                                "завершение сессии — DELETE, GET — только "
                                "опциональный SSE-поток с Accept: "
                                "text/event-stream."
                            )
                        )
                    ),
                },
            },
            # A session-less GET is the wrong method, not a bad request:
            # answer 405 with Allow (audit R62 / fb-d0d5a10601c1).
            status_code=400 if request.method == "POST" else 405,
            headers=None if request.method == "POST" else {"Allow": "GET, POST, DELETE"},
        )


__all__ = ["create_server", "INSTRUCTIONS", "RussianTransportErrorsMiddleware"]
