"""Build graph cards from a ``platform_data.json`` corpus.

The corpus is produced by ``bsl-analyzer platform-help package`` from the two
platform help archives (``shcntx_ru.hbk`` + ``shlang_ru.hbk``).  This module
turns the raw lists into a single node table (``card``) plus typed edges, with
deterministic identifiers so that a rebuild of the same corpus yields the same
database.
"""

from __future__ import annotations

import hashlib
import html
import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

CONTEXTS = (
    ("thick_client", "толстый клиент"),
    ("thin_client", "тонкий клиент"),
    ("web_client", "веб-клиент"),
    ("server", "сервер"),
    ("mobile_client", "мобильный клиент"),
    ("external_connection", "внешнее соединение"),
)

# Types that appear in signatures but have no article of their own.
PRIMITIVES = (
    "Строка",
    "Булево",
    "Число",
    "Дата",
    "Неопределено",
    "Произвольный",
    "Тип",
    "Структура",
    "Соответствие",
    "Массив",
    "ТаблицаЗначений",
    "ДвоичныеДанные",
    "ХранилищеЗначения",
    "УникальныйИдентификатор",
    "МоментВремени",
    "Граница",
    "Картинка",
    "Цвет",
    "Шрифт",
    "Запрос",
    "РезультатЗапроса",
    "ВыборкаИзРезультатаЗапроса",
    "ТабличныйДокумент",
    "ГеографическаяСхема",
    "ГрафическаяСхема",
    "СхемаКомпоновкиДанных",
    "КомпоновщикНастроекКомпоновкиДанных",
    "НастройкиКомпоновкиДанных",
    "ПользовательскиеНастройкиКомпоновкиДанных",
    "РасширениеКомпоновкиДанных",
    "ВнешнийИсточникДанных",
    "Обещание",
    "Действие",
    "ОписаниеОповещения",
    "РегулярноеВыражение",
    "СериализаторXDTO",
    "ФабрикаXDTO",
    "ПакетXDTO",
    "ЧтениеXML",
    "ЗаписьXML",
    "ЧтениеJSON",
    "ЗаписьJSON",
    "ЧтениеТекста",
    "ЗаписьТекста",
    "Поток",
    "Файл",
    "ПочтовоеСообщение",
    "Документ",
    "СерверныйКонтекст",
)

# Type names that are really prose fragments; never turn them into nodes.
_BAD_TYPE = re.compile(
    r"(котор|которые|может|может быть|другой|другое|если|значение|объект|содержимое|см\.)",
    re.IGNORECASE,
)
_TYPE_TOKEN = re.compile(r"^[А-ЯЁA-Z][А-Яа-яЁёA-Za-z0-9]{1,60}$")
_SEE_ALSO = re.compile(
    r"^(?P<type>.*?), (?P<rel>метод|свойство|событие) (?P<name>.+)$", re.DOTALL
)


def clean(value: Any) -> str:
    """Unescape HTML entities and normalise whitespace (code blocks keep newlines)."""
    if value is None:
        return ""
    text = html.unescape(str(value))
    text = text.replace("\u00a0", " ").replace("\r\n", "\n")
    return "\n".join(line.rstrip() for line in text.split("\n")).strip()


def record_id(prefix: str, *parts: str) -> str:
    digest = hashlib.sha1("\x1f".join(parts).encode("utf-8")).hexdigest()[:16]
    return f"{prefix}{digest}"


def _context_flags(raw: dict[str, Any] | None) -> list[str]:
    if not raw:
        return []
    return [label for key, label in CONTEXTS if raw.get(key)]


def _known_type_names(types: list[dict[str, Any]]) -> set[str]:
    known: set[str] = set(PRIMITIVES)
    for t in types:
        known.add(clean(t.get("name")))
        known.add(clean(t.get("english_name")))
    known.discard("")
    return known


def split_types(value: Any, known: set[str]) -> list[str]:
    """Split a comma separated type list, dropping prose and markup fragments."""
    if not value:
        return []
    out: list[str] = []
    for part in str(value).split(","):
        token = clean(part)
        token = token.strip(" .;:")
        if not token:
            continue
        if token in known or (_TYPE_TOKEN.match(token) and not _BAD_TYPE.search(token)):
            if token not in out:
                out.append(token)
    return out


# Every edge carries its own meaning: label/role/evidence travel with the record,
# so an agent reading the graph never has to guess what a link stands for.
EDGE_META: dict[str, dict[str, Any]] = {
    "has_method": {
        "label": "метод типа",
        "role": "membership",
        "weight": 1.0,
        "meaning": "Тип (in) объявляет метод (out). Обход: тип->has_method->метод.",
    },
    "has_property": {
        "label": "свойство типа",
        "role": "membership",
        "weight": 1.0,
        "meaning": "Тип (in) объявляет свойство (out). Обход: тип->has_property->свойство.",
    },
    "has_ctor": {
        "label": "конструктор типа",
        "role": "membership",
        "weight": 1.0,
        "meaning": "Тип (in) создаётся конструктором (out). Обход: тип->has_ctor->конструктор.",
    },
    "param_type": {
        "label": "тип параметра",
        "role": "input",
        "weight": 1.2,
        "meaning": "Метод/функция (in) принимает параметр типа (out). Атрибуты: param, position, optional, declared.",
    },
    "returns_type": {
        "label": "возвращаемый тип",
        "role": "output",
        "weight": 1.2,
        "meaning": "Метод/функция (in) возвращает значение типа (out).",
    },
    "property_type": {
        "label": "тип значения свойства",
        "role": "value",
        "weight": 1.2,
        "meaning": "Свойство (in) имеет значение типа (out).",
    },
    "iter_element": {
        "label": "элемент итерации",
        "role": "element",
        "weight": 1.1,
        "meaning": "Коллекция (in) перебирает элементы типа (out).",
    },
    "see_also": {
        "label": "см. также",
        "role": "reference",
        "weight": 0.6,
        "meaning": "Ссылка из текста справки (in → out); evidence=prose, raw сохраняет исходную фразу.",
    },
    "example_of": {
        "label": "пример кода",
        "role": "illustration",
        "weight": 0.5,
        "meaning": "Пример кода (in) иллюстрирует карточку (out).",
    },
    "version_of": {
        "label": "версия объекта",
        "role": "history",
        "weight": 0.8,
        "meaning": (
            "Тот же объект (canonical_id) в соседних версиях платформы: in — старая, "
            "out — новая. Атрибуты: from_version, to_version, changed, fields, similarity."
        ),
    },
}


@dataclass
class Graph:
    cards: list[dict[str, Any]] = field(default_factory=list)
    edges: list[dict[str, Any]] = field(default_factory=list)

    def add_edge(self, kind: str, src: str, dst: str, **attrs: Any) -> None:
        meta = EDGE_META[kind]
        edge = {
            "kind": kind,
            "in": src,
            "out": dst,
            "label": meta["label"],
            "role": meta["role"],
            "weight": meta["weight"],
            "evidence": attrs.pop("evidence", "field"),
        }
        edge.update(attrs)
        self.edges.append(edge)


def _example_cards(
    graph: Graph, owner_id: str, owner_name: str, examples: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    """Inline examples stay on the card; each one also becomes a searchable node."""
    plain: list[dict[str, Any]] = []
    for idx, example in enumerate(examples or []):
        if not isinstance(example, dict):
            continue
        code = clean(example.get("code"))
        if not code:
            continue
        description = clean(example.get("description"))
        plain.append({"code": code, "description": description})
        ex_id = record_id("e", owner_id, str(idx), code[:200])
        card = {
            "id": ex_id,
            "kind": "example",
            "name": f"{owner_name} — пример {idx + 1}",
            "owner": owner_id,
            "code": code,
            "description": description or None,
            "syntax": None,
            "keys": [],
            "contexts": [],
            "see_also": [],
            "examples": [],
            "params": [],
            "returns": [],
        }
        graph.cards.append(card)
        graph.add_edge("example_of", ex_id, owner_id, position=idx, language="bsl")
    return plain


def build_graph(corpus: dict[str, Any], *, corpus_id: str, platform_version: str) -> Graph:
    graph = Graph()
    raw_types = corpus.get("types") or []
    known = _known_type_names(raw_types)

    type_by_en: dict[str, dict[str, Any]] = {}
    type_by_ru: dict[str, dict[str, Any]] = {}
    type_ids: dict[str, str] = {}
    see_also_pending: list[tuple[str, list[str]]] = []

    # ---- types -----------------------------------------------------------
    for raw in raw_types:
        ru = clean(raw.get("name"))
        en = clean(raw.get("english_name")) or ru
        if not ru:
            continue
        existing = type_by_en.get(en)
        if existing is not None:
            # The same type is sometimes published as two articles (different
            # min_version/context).  Keep one card, the earliest version, the
            # union of contexts and members, and every Russian alias.
            if ru != existing["name"] and ru not in existing["keys"]:
                existing["keys"].append(ru.lower())
            if ru not in type_by_ru:
                type_by_ru[ru] = existing
            other_min = clean(raw.get("min_version")) or None
            if other_min and _version_key(other_min) < _version_key(existing.get("min_version")):
                existing["min_version"] = other_min
            for label in _context_flags(raw.get("context")):
                if label not in existing["contexts"]:
                    existing["contexts"].append(label)
            for name in raw.get("iter_element_types") or []:
                name = clean(name)
                if name and name not in existing["iter_element_types"]:
                    existing["iter_element_types"].append(name)
            if not existing.get("description") and clean(raw.get("description")):
                existing["description"] = clean(raw.get("description"))
            if not existing.get("notes") and clean(raw.get("notes")):
                existing["notes"] = clean(raw.get("notes"))
            extra_refs = [clean(x) for x in (raw.get("see_also") or []) if clean(x)]
            fresh_refs = [ref for ref in extra_refs if ref not in existing["see_also"]]
            if fresh_refs:
                existing["see_also"].extend(fresh_refs)
                see_also_pending.append((existing["id"], fresh_refs))
            continue
        tid = record_id("t", platform_version, "type", en)
        iter_types = [clean(x) for x in (raw.get("iter_element_types") or []) if clean(x)]
        see_also_raw = [clean(x) for x in (raw.get("see_also") or []) if clean(x)]
        examples = _example_cards(graph, tid, ru, list(raw.get("examples") or []))
        card = {
            "id": tid,
            "kind": "type",
            "name": ru,
            "english_name": en,
            "type_name": None,
            "type_english": None,
            "syntax": None,
            "description": clean(raw.get("description")) or None,
            "notes": clean(raw.get("notes")) or None,
            "params": [],
            "returns": [],
            "property_types": [],
            "iter_element_types": iter_types,
            "variant": None,
            "is_readonly": None,
            "min_version": clean(raw.get("min_version")) or None,
            "contexts": _context_flags(raw.get("context")),
            "see_also": see_also_raw,
            "examples": examples,
            "keys": [ru.lower(), en.lower()] if en.lower() != ru.lower() else [ru.lower()],
            "synthetic": False,
        }
        graph.cards.append(card)
        type_by_en[en] = card
        type_by_ru[ru] = card
        type_ids[en] = tid
        if see_also_raw:
            see_also_pending.append((tid, see_also_raw))
    # synthetic container for the global context (its properties exist, the type article does not)
    if "Global context" not in type_by_en:
        tid = record_id("t", platform_version, "type", "Global context")
        card = {
            "id": tid,
            "kind": "type",
            "name": "Глобальный контекст",
            "english_name": "Global context",
            "type_name": None,
            "type_english": None,
            "syntax": None,
            "description": "Корневой контекст платформы: глобальные свойства и методы.",
            "notes": None,
            "params": [],
            "returns": [],
            "property_types": [],
            "iter_element_types": [],
            "variant": None,
            "is_readonly": None,
            "min_version": None,
            "contexts": [],
            "see_also": [],
            "examples": [],
            "keys": ["глобальный контекст", "global context", "глобальныйконтекст"],
            "synthetic": True,
        }
        graph.cards.append(card)
        type_by_en["Global context"] = card
        type_by_ru["Глобальный контекст"] = card

    def ensure_type(name: str, *, english: str | None = None) -> dict[str, Any]:
        """Return (creating if needed) the node for a referenced type name."""
        key = clean(name)
        card = type_by_en.get(key) or type_by_ru.get(key)
        if card is not None:
            return card
        english = clean(english) if english else None
        tid = record_id("t", platform_version, "synth", english or key)
        card = {
            "id": tid,
            "kind": "type",
            "name": key,
            "english_name": english,
            "type_name": None,
            "type_english": None,
            "syntax": None,
            "description": None,
            "notes": None,
            "params": [],
            "returns": [],
            "property_types": [],
            "iter_element_types": [],
            "variant": None,
            "is_readonly": None,
            "min_version": None,
            "contexts": [],
            "see_also": [],
            "examples": [],
            "keys": [key.lower()] + ([english.lower()] if english else []),
            "synthetic": True,
        }
        graph.cards.append(card)
        type_by_ru[key] = card
        if english:
            type_by_en[english] = card
        return card

    def parent_for(en: str, fallback: str) -> dict[str, Any]:
        card = type_by_en.get(en)
        if card is None:
            card = ensure_type(fallback, english=en)
        return card

    def link_types(
        owner_id: str, edge: str, names: list[str], *, declared: str | None = None, **attrs: Any
    ) -> None:
        nullable = any(n == "Неопределено" for n in names)
        base_position = attrs.pop("position", None)
        extras = {k: v for k, v in attrs.items() if v is not None}
        for index, name in enumerate(names):
            target = ensure_type(name)
            kwargs: dict[str, Any] = {}
            if declared:
                kwargs["declared"] = declared
            if edge in {"param_type", "returns_type", "property_type"}:
                kwargs["nullable"] = nullable
            graph.add_edge(
                edge,
                owner_id,
                target["id"],
                position=base_position if base_position is not None else index,
                **kwargs,
                **extras,
            )

    # ---- methods ---------------------------------------------------------
    for m_index, raw in enumerate(corpus.get("methods") or []):
        name = clean(raw.get("name"))
        en = clean(raw.get("english_name"))
        parent_en = clean(raw.get("type_name"))
        parent = parent_for(parent_en, parent_en)
        doc = raw.get("documentation") or {}
        syntax = clean(doc.get("syntax"))
        mid = record_id(
            "m", platform_version, "method", parent_en, name, syntax, clean(doc.get("description"))
        )
        params = [
            {
                "name": clean(p.get("name")),
                "type": clean(p.get("param_type")),
                "optional": bool(p.get("is_optional")),
            }
            for p in raw.get("parameters") or []
        ]
        returns = split_types(raw.get("return_type"), known)
        see_also_raw = [clean(x) for x in (doc.get("see_also") or []) if clean(x)]
        examples = _example_cards(
            graph, mid, name, [clean_ex for clean_ex in (doc.get("examples") or [])]
        )
        card = {
            "id": mid,
            "kind": "method",
            "name": name,
            "english_name": en or None,
            "type_name": parent["name"],
            "type_english": parent_en or None,
            "parent_id": parent["id"],
            "syntax": syntax or None,
            "description": clean(doc.get("description")) or None,
            "notes": clean(doc.get("notes")) or None,
            "params": params,
            "returns": returns,
            "property_types": [],
            "iter_element_types": [],
            "variant": None,
            "is_readonly": None,
            "min_version": clean(raw.get("min_version")) or None,
            "contexts": _context_flags(raw.get("context")),
            "see_also": see_also_raw,
            "examples": examples,
            "keys": _member_keys(name, en, parent["name"], parent_en),
            "synthetic": False,
        }
        graph.cards.append(card)
        graph.add_edge("has_method", parent["id"], mid, section="methods", position=m_index)
        link_types(mid, "returns_type", returns, declared=clean(raw.get("return_type")) or None)
        for pos, param in enumerate(params):
            types = split_types(param["type"], known)
            link_types(
                mid,
                "param_type",
                types,
                declared=param["type"] or None,
                position=pos,
                param=param["name"],
                optional=param["optional"],
            )
        if see_also_raw:
            see_also_pending.append((mid, see_also_raw))

    # ---- properties ------------------------------------------------------
    for p_index, raw in enumerate(corpus.get("properties") or []):
        name = clean(raw.get("name"))
        en = clean(raw.get("english_name"))
        parent_en = clean(raw.get("type_name"))
        parent = parent_for(parent_en, parent_en)
        doc = raw.get("documentation") or {}
        ptypes = [clean(x) for x in (raw.get("property_types") or []) if clean(x)]
        pid = record_id(
            "p",
            platform_version,
            "property",
            parent_en,
            name,
            ",".join(sorted(ptypes)),
            clean(doc.get("description")),
        )
        see_also_raw = [clean(x) for x in (doc.get("see_also") or []) if clean(x)]
        card = {
            "id": pid,
            "kind": "property",
            "name": name,
            "english_name": en or None,
            "type_name": parent["name"],
            "type_english": parent_en or None,
            "parent_id": parent["id"],
            "syntax": None,
            "description": clean(doc.get("description")) or None,
            "notes": clean(doc.get("notes")) or None,
            "params": [],
            "returns": [],
            "property_types": ptypes,
            "iter_element_types": [],
            "variant": None,
            "is_readonly": bool(raw.get("is_readonly")) if raw.get("is_readonly") is not None else None,
            "min_version": clean(raw.get("min_version")) or None,
            "contexts": _context_flags(raw.get("context")),
            "see_also": see_also_raw,
            "examples": [],
            "keys": _member_keys(name, en, parent["name"], parent_en),
            "synthetic": False,
        }
        graph.cards.append(card)
        graph.add_edge("has_property", parent["id"], pid, section="properties", position=p_index)
        link_types(pid, "property_type", ptypes, declared=", ".join(ptypes) or None)
        if see_also_raw:
            see_also_pending.append((pid, see_also_raw))

    # ---- constructors ----------------------------------------------------
    for c_index, raw in enumerate(corpus.get("constructors") or []):
        parent_en = clean(raw.get("type_name"))
        parent = parent_for(parent_en, parent_en)
        variant = clean(raw.get("variant_name")) or "По умолчанию"
        doc = raw.get("documentation") or {}
        syntax = clean(doc.get("syntax"))
        cid = record_id(
            "c", platform_version, "ctor", parent_en, variant, syntax, clean(doc.get("description"))
        )
        params = [
            {
                "name": clean(p.get("name")),
                "type": clean(p.get("param_type")),
                "optional": bool(p.get("is_optional")),
            }
            for p in raw.get("parameters") or []
        ]
        see_also_raw = [clean(x) for x in (doc.get("see_also") or []) if clean(x)]
        examples = _example_cards(
            graph, cid, f"Новый {parent['name']}", [clean_ex for clean_ex in (doc.get("examples") or [])]
        )
        card = {
            "id": cid,
            "kind": "constructor",
            "name": parent["name"],
            "english_name": parent_en or None,
            "type_name": parent["name"],
            "type_english": parent_en or None,
            "parent_id": parent["id"],
            "syntax": syntax or None,
            "description": clean(doc.get("description")) or None,
            "notes": clean(doc.get("notes")) or None,
            "params": params,
            "returns": [parent["name"]],
            "property_types": [],
            "iter_element_types": [],
            "variant": variant,
            "is_readonly": None,
            "min_version": clean(raw.get("min_version")) or None,
            "contexts": [],
            "see_also": see_also_raw,
            "examples": examples,
            "keys": [
                f"новый {parent['name']}".lower(),
                f"new {parent_en}".lower(),
                f"{parent['name']}.{variant}".lower(),
            ],
            "synthetic": False,
        }
        graph.cards.append(card)
        graph.add_edge("has_ctor", parent["id"], cid, section="constructors", position=c_index)
        link_types(cid, "returns_type", [parent["name"]], declared=parent["name"])
        for pos, param in enumerate(params):
            types = split_types(param["type"], known)
            link_types(cid, "param_type", types, declared=param["type"] or None, position=pos, param=param["name"], optional=param["optional"])
        if see_also_raw:
            see_also_pending.append((cid, see_also_raw))

    # ---- global functions ------------------------------------------------
    for raw in corpus.get("global_functions") or []:
        name = clean(raw.get("name"))
        en = clean(raw.get("english_name"))
        doc = raw.get("documentation") or {}
        syntax = clean(doc.get("syntax"))
        fid = record_id(
            "f", platform_version, "func", name, syntax, clean(doc.get("description"))
        )
        params = [
            {
                "name": clean(p.get("name")),
                "type": clean(p.get("param_type")),
                "optional": bool(p.get("is_optional")),
            }
            for p in raw.get("parameters") or []
        ]
        returns = split_types(raw.get("return_type"), known)
        see_also_raw = [clean(x) for x in (doc.get("see_also") or []) if clean(x)]
        examples = _example_cards(
            graph, fid, name, [clean_ex for clean_ex in (doc.get("examples") or [])]
        )
        card = {
            "id": fid,
            "kind": "global_function",
            "name": name,
            "english_name": en or None,
            "type_name": None,
            "type_english": None,
            "parent_id": None,
            "syntax": syntax or None,
            "description": clean(doc.get("description")) or None,
            "notes": clean(doc.get("notes")) or None,
            "params": params,
            "returns": returns,
            "property_types": [],
            "iter_element_types": [],
            "variant": None,
            "is_readonly": None,
            "min_version": clean(raw.get("min_version")) or None,
            "contexts": _context_flags(raw.get("context")),
            "see_also": see_also_raw,
            "examples": examples,
            "keys": [name.lower()] + ([en.lower()] if en else []),
            "synthetic": False,
        }
        graph.cards.append(card)
        link_types(fid, "returns_type", returns, declared=clean(raw.get("return_type")) or None)
        for pos, param in enumerate(params):
            types = split_types(param["type"], known)
            link_types(fid, "param_type", types, declared=param["type"] or None, position=pos, param=param["name"], optional=param["optional"])
        if see_also_raw:
            see_also_pending.append((fid, see_also_raw))

    # ---- iter element edges ---------------------------------------------
    for raw in raw_types:
        ru = clean(raw.get("name"))
        card = type_by_ru.get(ru)
        if not card:
            continue
        for i_index, name in enumerate(raw.get("iter_element_types") or []):
            target = ensure_type(clean(name))
            graph.add_edge("iter_element", card["id"], target["id"], position=i_index)

    _merge_duplicates(graph)

    by_key: dict[str, dict[str, Any]] = {}
    for existing in graph.cards:
        for key in existing.get("keys") or []:
            by_key.setdefault(key, existing)
    for owner_id, refs in see_also_pending:
        _link_see_also(graph, owner_id, refs, type_by_ru, by_key)

    _attach_texts(graph, corpus_id=corpus_id, platform_version=platform_version)
    return graph


def _member_keys(name: str, english: str, parent_ru: str, parent_en: str) -> list[str]:
    keys = [name.lower()]
    if english:
        keys.append(english.lower())
    if parent_ru:
        keys.append(f"{parent_ru}.{name}".lower())
    if parent_en:
        keys.append(f"{parent_en}.{english or name}".lower())
    out: list[str] = []
    for key in keys:
        key = re.sub(r"\s+", " ", key).strip()
        if key and key not in out:
            out.append(key)
    return out


def _version_key(value: str | None) -> tuple[int, ...]:
    if not value:
        return (9999,)
    try:
        return tuple(int(part) for part in value.split("."))
    except ValueError:
        return (9999,)


def _params_score(params: list[dict[str, Any]]) -> tuple[int, int]:
    """Prefer the variant that documents more parameter types."""
    typed = sum(1 for p in params if p.get("type"))
    return (typed, len(params))


def _merge_into(base: dict[str, Any], other: dict[str, Any]) -> None:
    """Fold a duplicate article into ``base`` without losing aliases or richer data."""
    for name in ("english_name", "notes"):
        if not base.get(name) and other.get(name):
            base[name] = other[name]
    other_description = other.get("description")
    if other_description and other_description != base.get("description"):
        if not base.get("description"):
            base["description"] = other_description
        elif other_description not in base["description"]:
            base["description"] += "\n\n" + other_description
    keys = list(base.get("keys") or [])
    for key in other.get("keys") or []:
        if key not in keys:
            keys.append(key)
    base["keys"] = keys
    if _version_key(other.get("min_version")) < _version_key(base.get("min_version")):
        base["min_version"] = other.get("min_version")
    if _params_score(other.get("params") or []) > _params_score(base.get("params") or []):
        base["params"] = other["params"]
    for name in (
        "returns",
        "property_types",
        "iter_element_types",
        "contexts",
        "see_also",
        "examples",
    ):
        values = list(base.get(name) or [])
        for item in other.get(name) or []:
            if item not in values:
                values.append(item)
        base[name] = values
    if base.get("is_readonly") is None:
        base["is_readonly"] = other.get("is_readonly")
    if base.get("syntax") is None:
        base["syntax"] = other.get("syntax")


def _merge_duplicates(graph: Graph) -> None:
    """Collapse articles that describe the same thing with different synonyms.

    The platform help contains a few dozen duplicated articles where the same
    method/property is published twice with a different English name and a
    different ``min_version``.  Identifiers are built from the semantic key, so
    such records would otherwise clash; merging keeps both synonyms searchable.
    """
    groups: dict[tuple[Any, ...], list[dict[str, Any]]] = {}
    for card in graph.cards:
        if card["kind"] == "example":
            # Examples share names across owners; identity is their content hash.
            key: tuple[Any, ...] = ("example", card["id"])
        elif card["kind"] == "property":
            # A type cannot declare two properties with one Russian name: the
            # help may publish such a property twice (different description and
            # min_version), and both articles describe the same object.
            key = (card["kind"], card.get("parent_id"), card["name"])
        else:
            # Methods, functions and constructors may be overloaded: keep the
            # syntax (and the constructor variant) in the identity.
            key = (
                card["kind"],
                card.get("parent_id"),
                card["name"],
                card.get("syntax"),
                card.get("variant"),
            )
        groups.setdefault(key, []).append(card)

    remap: dict[str, str] = {}
    merged: list[dict[str, Any]] = []
    for items in groups.values():
        base = items[0]
        for other in items[1:]:
            _merge_into(base, other)
            remap[other["id"]] = base["id"]
        merged.append(base)
    if not remap:
        return

    for card in merged:
        if card.get("owner") in remap:
            card["owner"] = remap[card["owner"]]
    graph.cards = merged

    seen: set[tuple[Any, ...]] = set()
    edges: list[dict[str, Any]] = []
    for edge in graph.edges:
        edge["in"] = remap.get(edge["in"], edge["in"])
        edge["out"] = remap.get(edge["out"], edge["out"])
        if edge["in"] == edge["out"] and edge["kind"] in {"see_also", "example_of"}:
            continue
        signature = (
            edge["kind"],
            edge["in"],
            edge["out"],
            tuple(sorted((k, str(v)) for k, v in edge.items() if k not in {"kind", "in", "out"})),
        )
        if signature in seen:
            continue
        seen.add(signature)
        edges.append(edge)
    graph.edges = edges


def _link_see_also(
    graph: Graph,
    owner_id: str,
    refs: list[str],
    type_by_ru: dict[str, dict[str, Any]],
    by_key: dict[str, dict[str, Any]],
) -> None:
    """Resolve ``see_also`` prose into semantic edges after the whole graph exists."""
    for ref in refs:
        match = _SEE_ALSO.match(ref)
        if not match:
            continue
        type_name = clean(match.group("type"))
        relation = {"метод": "method", "свойство": "property", "событие": "event"}[match.group("rel")]
        member = clean(match.group("name"))
        member_key = f"{type_name}.{member}".lower()
        target = by_key.get(member_key)
        if target is not None and target["id"] != owner_id:
            graph.add_edge(
                "see_also",
                owner_id,
                target["id"],
                evidence="prose",
                raw=ref,
                target_kind=target["kind"],
                relation=relation,
                resolved=True,
            )
            continue
        parent = type_by_ru.get(type_name)
        if parent is not None and parent["id"] != owner_id:
            graph.add_edge(
                "see_also",
                owner_id,
                parent["id"],
                evidence="prose",
                raw=ref,
                target_kind="event" if relation == "event" else "type",
                relation=relation,
                resolved=relation != "event",
            )


def _member_blob(card: dict[str, Any]) -> str:
    parts = [card["name"]]
    if card.get("english_name"):
        parts.append(card["english_name"])
    if card.get("type_name"):
        parts.append(card["type_name"])
    if card.get("type_english"):
        parts.append(card["type_english"])
    if card.get("syntax"):
        parts.append(card["syntax"])
    if card.get("variant"):
        parts.append(f"вариант {card['variant']}")
    return " · ".join(parts)


def build_texts(card: dict[str, Any], members: list[dict[str, Any]] | None = None) -> tuple[str, str]:
    """Return ``(search_text, embedding_text)`` for one card."""
    kind_ru = {
        "type": "тип",
        "method": "метод",
        "property": "свойство",
        "constructor": "конструктор",
        "global_function": "глобальная функция",
        "example": "пример кода",
    }[card["kind"]]

    head = f"{kind_ru} {card['name']}"
    if card.get("english_name"):
        head += f" ({card['english_name']})"
    if card.get("aka"):
        head += f", ранее: {', '.join(card['aka'])}"
    if card.get("type_name") and card["kind"] in {"method", "property", "constructor"}:
        head += f" типа {card['type_name']}"
        if card.get("type_english"):
            head += f" ({card['type_english']})"
    if card.get("variant"):
        head += f", вариант {card['variant']}"

    body: list[str] = []
    if card.get("syntax"):
        body.append(f"Синтаксис: {card['syntax']}")
    if card.get("description"):
        body.append(card["description"])
    if card.get("params"):
        rendered = "; ".join(
            f"{p['name']}: {p['type']}{' (необязательный)' if p['optional'] else ''}"
            for p in card["params"]
        )
        body.append(f"Параметры: {rendered}")
    if card.get("returns"):
        body.append("Возвращает: " + ", ".join(card["returns"]))
    if card.get("property_types"):
        body.append("Типы: " + ", ".join(card["property_types"]))
    if card.get("notes"):
        body.append(f"Примечание: {card['notes']}")
    if card.get("contexts"):
        body.append("Контекст: " + ", ".join(card["contexts"]))
    if card.get("see_also"):
        body.append("См. также: " + "; ".join(card["see_also"]))

    extra: list[str] = []
    if members:
        names = [f"{m['name']}" + (f" ({m['english_name']})" if m.get("english_name") else "") for m in members[:120]]
        extra.append(f"{card['name']}: " + ", ".join(names))
    if card.get("code"):
        extra.append(card["code"])

    search_text = "\n".join([head, *body, *extra])
    # Embeddings do not need illustrative code; keep the semantic core, bounded.
    embedding_text = "\n".join([head, *body[:6]])
    return search_text[:12000], embedding_text[:2000]


_CAMEL_BOUNDARY = re.compile(r"(?<=[а-яёa-z0-9])(?=[А-ЯЁA-Z])")


def split_words(name: str) -> str:
    """Split a Russian/English CamelCase identifier into searchable words."""
    spaced = _CAMEL_BOUNDARY.sub(" ", clean(name))
    return re.sub(r"\s+", " ", spaced).strip()


def build_title(card: dict[str, Any]) -> str:
    """Short identity text: names, owner, syntax — no prose."""
    parts = [
        card.get("name") or "",
        *[alias for alias in card.get("aka") or []],
        card.get("english_name") or "",
        card.get("type_name") or "",
        card.get("type_english") or "",
        card.get("variant") or "",
        card.get("syntax") or "",
    ]
    return " ".join(part for part in parts if part)[:800]


def build_name_words(card: dict[str, Any]) -> str:
    """All identifiers of a card split into words (for the ``words`` channel)."""
    parts: list[str] = []
    for value in (
        card.get("name"),
        *[alias for alias in card.get("aka") or []],
        card.get("english_name"),
        card.get("type_name"),
        card.get("type_english"),
        card.get("variant"),
    ):
        if value:
            parts.append(str(value))
    if card["kind"] == "example":
        parts.append(card.get("owner") or "")
    for param in card.get("params") or []:
        if param.get("name"):
            parts.append(str(param["name"]))
        if param.get("type"):
            parts.append(str(param["type"]))
    words: list[str] = []
    for part in parts:
        words.extend(split_words(part).split())
    seen: list[str] = []
    for word in words:
        word = word.strip(" .,:;()<>")
        if word and word.lower() not in {w.lower() for w in seen}:
            seen.append(word)
    return " ".join(seen)[:1200]


_EDGE_TEMPLATES = {
    "has_method": "тип {i} содержит метод {o}",
    "has_property": "тип {i} содержит свойство {o}",
    "has_ctor": "тип {i} создаётся конструктором {o}",
    "param_type": "{i} принимает параметр {param} типа {o}",
    "returns_type": "{i} возвращает тип {o}",
    "property_type": "свойство {i} имеет тип {o}",
    "iter_element": "{i} перебирает элементы типа {o}",
    "see_also": "статья {i} ссылается на {o}",
    "example_of": "пример кода к {o}",
    "version_of": "{i} в версии {from_version}, {o} в версии {to_version}",
}


def edge_text(edge: dict[str, Any], by_id: dict[str, dict[str, Any]]) -> str:
    """Human readable sentence for one relation: the edge itself is searchable."""
    source = by_id.get(edge["in"])
    target = by_id.get(edge["out"])
    if source is None or target is None:
        return ""
    template = _EDGE_TEMPLATES[edge["kind"]]
    text = template.format(
        i=source["name"],
        o=target["name"],
        param=edge.get("param") or "",
        from_version=edge.get("from_version") or "",
        to_version=edge.get("to_version") or "",
    ).strip()
    if edge["kind"] == "version_of":
        fields = edge.get("fields") or []
        text += "; изменения: " + (", ".join(fields) if fields else "нет")
    return re.sub(r"\s+", " ", text)[:400]


def build_synonyms(graph: Graph) -> list[dict[str, Any]]:
    """Russian <-> English name pairs from the corpus itself, for query expansion."""
    rows: dict[str, dict[str, Any]] = {}

    def add(term: str, expansion: str, kind: str) -> None:
        term_norm = re.sub(r"\s+", " ", clean(term).lower().replace("ё", "е")).strip()
        expansion_norm = re.sub(r"\s+", " ", clean(expansion).replace("ё", "е")).strip()
        if not term_norm or not expansion_norm or term_norm == expansion_norm.lower():
            return
        row = rows.setdefault(
            term_norm,
            {"term": term_norm, "expansion": [], "kind": kind},
        )
        if expansion_norm not in row["expansion"]:
            row["expansion"].append(expansion_norm)

    for card in graph.cards:
        if card["kind"] == "type":
            ru, en = card.get("name") or "", card.get("english_name") or ""
            if ru and en:
                add(ru, en, "type")
                add(en, ru, "type")
        elif card["kind"] in {"method", "property", "constructor", "global_function"}:
            en = card.get("english_name") or ""
            parent_ru = card.get("type_name") or ""
            parent_en = card.get("type_english") or ""
            if en and card.get("name") and parent_ru:
                add(f"{parent_ru}.{card['name']}", f"{parent_en}.{en}", "member")
            if en and card.get("name"):
                add(card["name"], en, "member")

    out: list[dict[str, Any]] = []
    for key, row in rows.items():
        digest = hashlib.sha1(key.encode("utf-8")).hexdigest()[:16]
        row["id"] = digest
        out.append(row)
    return out


def link_cross_version_refs(graphs: list[Graph]) -> int:
    """Resolve ``see_also`` that points at an object living in another version.

    An article in one platform version may mention a method or type that only
    exists in a neighbouring version. Such a reference is kept as a real edge
    to the other version's card, marked ``cross_version``.
    """
    if len(graphs) < 2:
        return 0
    indexes: dict[str, tuple[dict[str, dict[str, Any]], dict[str, dict[str, Any]]]] = {}
    for graph in graphs:
        if not graph.cards:
            continue
        version = graph.cards[0]["version"]
        by_key: dict[str, dict[str, Any]] = {}
        by_name: dict[str, dict[str, Any]] = {}
        for card in graph.cards:
            if card["kind"] in {"method", "property", "constructor", "global_function"}:
                parent = (card.get("type_name") or "").lower()
                by_key[f"{parent}.{card['name']}".lower()] = card
            elif card["kind"] == "type":
                by_name[card["name"].lower()] = card
                if card.get("english_name"):
                    by_name[card["english_name"].lower()] = card
        indexes[version] = (by_key, by_name)

    created = 0
    for graph in graphs:
        if not graph.cards:
            continue
        version = graph.cards[0]["version"]
        for edge in list(graph.edges):
            if edge["kind"] != "see_also" or edge.get("resolved"):
                continue
            match = _SEE_ALSO.match(edge.get("raw") or "")
            if not match:
                continue
            type_name = clean(match.group("type"))
            member = clean(match.group("name"))
            relation = {"метод": "method", "свойство": "property", "событие": "event"}[
                match.group("rel")
            ]
            key = f"{type_name}.{member}".lower()
            for other_version, (by_key, by_name) in indexes.items():
                if other_version == version:
                    continue
                target = by_key.get(key) or by_name.get(type_name.lower())
                if target is None:
                    continue
                graph.add_edge(
                    "see_also",
                    edge["in"],
                    target["id"],
                    evidence="prose",
                    raw=edge.get("raw"),
                    target_kind=target["kind"],
                    relation=relation,
                    resolved=True,
                    cross_version=True,
                    target_version=other_version,
                    version=version,
                    versions=[version],
                )
                created += 1
                break
    return created



def fill_edge_texts(graphs: list[Graph]) -> None:
    """Give every edge a readable sentence; cross-version edges span graphs."""
    by_id: dict[str, dict[str, Any]] = {}
    for graph in graphs:
        by_id.update({card["id"]: card for card in graph.cards})
    for graph in graphs:
        for edge in graph.edges:
            if edge.get("cross_version"):
                edge["version"] = by_id[edge["in"]]["version"]
            text = edge_text(edge, by_id)
            if text:
                edge["text"] = text



def canonical_id(card: dict[str, Any], owner: dict[str, Any] | None = None) -> str:
    """Version-independent identity: the same object across platform versions.

    Members and overloads of one type share this id, which is what makes
    cross-version comparison a plain ``GROUP BY canonical_id``.
    """
    kind = card["kind"]
    if kind == "type":
        key = (card.get("english_name") or card["name"]).lower()
    elif kind == "example":
        owner_key = owner["canonical_id"] if owner else (card.get("owner") or "")
        digest = hashlib.sha1((card.get("code") or "").encode("utf-8")).hexdigest()[:16]
        key = f"{owner_key}:{digest}"
    else:
        parent = (card.get("type_english") or card.get("type_name") or "").lower()
        english = (card.get("english_name") or "").lower()
        if english:
            key = f"{parent}:{english}"
        else:
            arity = len(card.get("params") or [])
            key = f"{parent}:{card['name'].lower()}:{arity}"
        if kind == "constructor":
            if card.get("variant"):
                key += f":{card['variant'].lower()}"
            # Constructors are overloadable: one type publishes several with
            # the same variant name and different arity.
            key += f":{len(card.get('params') or [])}"
    return record_id("k", kind, key)



CHANGE_FIELDS = (
    "name",
    "syntax",
    "params",
    "returns",
    "property_types",
    "iter_element_types",
    "description",
    "notes",
    "contexts",
    "min_version",
    "is_readonly",
    "english_name",
    "code",
    "variant",
)


SIGNATURE_FIELDS = CHANGE_FIELDS


def _comparable(card: dict[str, Any], name: str) -> Any:
    value = card.get(name)
    if isinstance(value, str):
        return clean(value)
    return value


def _content_signature(card: dict[str, Any]) -> str:
    """One string per distinct state of an object (version-independent)."""
    payload = [
        _comparable(card, name) for name in CHANGE_FIELDS
    ]
    return json.dumps(payload, sort_keys=True, ensure_ascii=False, default=str)


def _edge_signature(edge: dict[str, Any]) -> str:
    payload = {
        key: value
        for key, value in edge.items()
        if key not in {"kind", "in", "out", "version", "versions", "text"}
    }
    return json.dumps(
        [edge["kind"], edge["in"], edge["out"], payload],
        sort_keys=True,
        ensure_ascii=False,
        default=str,
    )


def card_cache_signature(card: dict[str, Any]) -> str:
    """Version-independent digest of a card state for the embedding cache."""
    raw = _content_signature(card).encode("utf-8", "surrogatepass")
    return hashlib.sha256(raw).hexdigest()


def endpoint_signatures(
    cards: dict[str, dict[str, Any]],
) -> dict[str, tuple[str, str]]:
    """Map record id to (canonical id, content digest) for edge signatures."""
    return {
        record: (card.get("canonical_id") or record, card_cache_signature(card))
        for record, card in cards.items()
    }


def edge_cache_signature(
    edge: dict[str, Any], endpoints: dict[str, tuple[str, str]]
) -> str:
    """Version-independent edge signature for the embedding cache.

    Endpoints are named by canonical identity plus content, so the same relation
    between the same object states hits the cache even though record ids carry
    the platform version.
    """

    def endpoint(record: str) -> str:
        item = endpoints.get(record)
        if item is None:
            return f"?{record}"
        canonical, digest = item
        return f"{canonical}:{digest}"

    payload = {
        key: value
        for key, value in edge.items()
        if key not in {"kind", "in", "out", "version", "versions", "text", "key"}
    }
    return json.dumps(
        [edge["kind"], endpoint(edge["in"]), endpoint(edge["out"]), payload],
        sort_keys=True,
        ensure_ascii=False,
        default=str,
    )


def _refresh_merged_texts(graphs: list[Graph], by_id: dict[str, dict[str, Any]]) -> None:
    """A merged type card must list the members of every version it covers."""
    members: dict[str, list[str]] = {}
    for graph in graphs:
        for edge in graph.edges:
            if edge["kind"] in {"has_method", "has_property", "has_ctor"}:
                members.setdefault(edge["in"], []).append(edge["out"])
    for graph in graphs:
        for card in graph.cards:
            if card["kind"] != "type" or len(card.get("versions") or []) < 2:
                if card.get("aka"):
                    card["search_text"], card["embedding_text"] = build_texts(card)
                    card["title_text"] = build_title(card)
                    card["name_words"] = build_name_words(card)
                continue
            kids = []
            seen = set()
            for kid_id in members.get(card["id"], []):
                if kid_id in seen:
                    continue
                seen.add(kid_id)
                kid = by_id.get(kid_id)
                if kid is not None:
                    kids.append(kid)
            card["search_text"], card["embedding_text"] = build_texts(card, kids)


def _state_richness(card: dict[str, Any]) -> tuple[int, int, int, int]:
    """Tie-break for two different states of one object in one version."""
    return (
        bool(card.get("description")),
        len(card.get("description") or ""),
        len(card.get("params") or []),
        len(card.get("syntax") or ""),
    )


def _add_alias(card: dict[str, Any], alias: str | None) -> None:
    """Another name of the same object in this version (rename or typo fix)."""
    if not alias or alias == card["name"]:
        return
    aka = card.setdefault("aka", [])
    if alias not in aka:
        aka.append(alias)
    keys = card.setdefault("keys", [])
    if alias.lower() not in keys:
        keys.append(alias.lower())


def merge_versions(graphs: list[Graph]) -> dict[str, int]:
    """Store identical cards once; link distinct states with ``version_of``.

    Cards are grouped by ``canonical_id`` and then by content.  A group of
    identical cards keeps a single record whose ``versions`` lists every
    platform version it covers.  Distinct states become separate cards joined
    by ``version_of`` edges, so a change is traceable.  Edges are remapped to
    the surviving cards and identical edges from several versions are merged.

    A platform version belongs to exactly one state of an object.  The help
    often publishes both the old and the new name in the version where a
    property was renamed (``ПрозрачныйФон`` → ``Прозрачный`` in 8.3.27); the
    state that starts later owns that version and the old name becomes an
    alias of it.
    """
    result = {
        "merged_cards": 0,
        "states": 0,
        "version_edges": 0,
        "merged_edges": 0,
        "identity_fixes": _resolve_identities(graphs),
        "superseded_states": 0,
    }
    graph_by_version = {
        graph.cards[0]["version"]: graph for graph in graphs if graph.cards
    }
    versions = sorted(graph_by_version)
    for graph in graphs:
        if not graph.cards:
            continue
        graph_version = graph.cards[0]["version"]
        for card in graph.cards:
            card.setdefault("versions", [card["version"]])
        for edge in graph.edges:
            edge.setdefault("version", graph_version)

    if len(graphs) > 1:
        by_canonical: dict[str, list[dict[str, Any]]] = {}
        for graph in graphs:
            for card in graph.cards:
                by_canonical.setdefault(card["canonical_id"], []).append(card)

        remap: dict[str, str] = {}
        for cards in by_canonical.values():
            cards.sort(key=lambda card: versions.index(card["version"]))
            clusters: dict[str, list[dict[str, Any]]] = {}
            for card in cards:
                clusters.setdefault(_content_signature(card), []).append(card)
            states = sorted(
                clusters.values(),
                key=lambda cluster: (
                    versions.index(cluster[0]["version"]),
                    _state_richness(cluster[0]),
                ),
            )
            kept: list[dict[str, Any]] = []
            for cluster in states:
                survivor = cluster[0]
                survivor["versions"] = sorted(
                    {card["version"] for card in cluster}, key=versions.index
                )
                for duplicate in cluster[1:]:
                    remap[duplicate["id"]] = survivor["id"]
                    result["merged_cards"] += 1
                kept.append(survivor)

            owner: dict[str, int] = {}
            for index, survivor in enumerate(kept):
                for version in survivor["versions"]:
                    owner[version] = index
            alive: list[dict[str, Any]] = []
            for index, survivor in enumerate(kept):
                keep = [v for v in survivor["versions"] if owner[v] == index]
                lost = [v for v in survivor["versions"] if owner[v] != index]
                survivor["versions"] = keep
                for version in lost:
                    _add_alias(kept[owner[version]], survivor["name"])
                if keep:
                    alive.append(survivor)
                    continue
                # Fully superseded duplicate of the same version: drop it and
                # let its edges and examples point at the survivor.
                winner = kept[owner[lost[0]]]
                _add_alias(winner, survivor["name"])
                remap[survivor["id"]] = winner["id"]
                result["superseded_states"] += 1
            result["states"] += len(alive)
            for older, newer in zip(alive, alive[1:], strict=False):
                if versions.index(max(older["versions"], key=versions.index)) >= versions.index(
                    min(newer["versions"], key=versions.index)
                ):
                    # overlapping version ranges are duplicates/overloads, not history
                    continue
                changed = [
                    name
                    for name in CHANGE_FIELDS
                    if _comparable(older, name) != _comparable(newer, name)
                ]
                graph = graph_by_version[newer["version"]]
                graph.add_edge(
                    "version_of",
                    older["id"],
                    newer["id"],
                    from_version=max(older["versions"], key=versions.index),
                    to_version=min(newer["versions"], key=versions.index),
                    changed=bool(changed),
                    fields=changed,
                    similarity=round(1.0 - len(changed) / len(CHANGE_FIELDS), 3),
                    weight=0.8,
                    evidence="canonical",
                    version=min(newer["versions"], key=versions.index),
                )
                result["version_edges"] += 1

        for key, target in remap.items():
            while target in remap:
                target = remap[target]
            remap[key] = target

        for graph in graphs:
            graph.cards = [card for card in graph.cards if card["id"] not in remap]
            for card in graph.cards:
                if card.get("owner") in remap:
                    card["owner"] = remap[card["owner"]]
            for edge in graph.edges:
                edge["in"] = remap.get(edge["in"], edge["in"])
                edge["out"] = remap.get(edge["out"], edge["out"])

    for graph in graphs:
        graph.edges = [
            edge
            for edge in graph.edges
            if not (
                edge["in"] == edge["out"]
                and edge["kind"] in {"see_also", "example_of"}
            )
        ]

    seen: dict[str, dict[str, Any]] = {}
    for graph in graphs:
        kept_edges: list[dict[str, Any]] = []
        for edge in graph.edges:
            signature = _edge_signature(edge)
            existing = seen.get(signature)
            if existing is not None:
                versions_seen = existing.setdefault("versions", [existing["version"]])
                if edge["version"] not in versions_seen:
                    versions_seen.append(edge["version"])
                result["merged_edges"] += 1
                continue
            edge.setdefault("versions", [edge["version"]])
            seen[signature] = edge
            kept_edges.append(edge)
        graph.edges = kept_edges

    by_id = {card["id"]: card for graph in graphs for card in graph.cards}
    _refresh_merged_texts(graphs, by_id)
    return result


_MEMBER_KINDS = frozenset({"method", "property", "constructor", "global_function"})


def _member_parent_key(card: dict[str, Any]) -> str:
    return (card.get("type_english") or card.get("type_name") or "").lower()


def _russian_identity_key(card: dict[str, Any]) -> str:
    key = f"{_member_parent_key(card)}:{card['name'].lower()}"
    if card["kind"] == "constructor":
        if card.get("variant"):
            key += f":{card['variant'].lower()}"
        key += f":{len(card.get('params') or [])}"
    return key


def _resolve_identities(graphs: list[Graph]) -> int:
    """Separate members that one English name wrongly merges.

    Within one version a type cannot declare two members with one Russian name,
    so two members with different Russian names are two objects even when the
    corpus gives them the same English name: 8.3.18 and 8.3.27 both publish
    ``РолиОграничивающиеРасширениеПравДоступа`` and
    ``РолиПривилегированногоРежима`` under
    ``AccessRightsExtensionLimitingRoles``.  Such members are keyed by the
    Russian name.  When another version knows the same Russian name under an
    unambiguous English name, the card rejoins that English-keyed identity, so
    the object still spans versions (that is how a wrong ``english_name`` in
    one version is repaired).
    """
    attested_versions: dict[tuple[str, str, str], set[str]] = {}
    for graph in graphs:
        for card in graph.cards:
            if card["kind"] not in _MEMBER_KINDS:
                continue
            key = (card["kind"], _member_parent_key(card), card["name"].lower())
            attested_versions.setdefault(key, set()).add(card["version"])

    renamed: set[str] = set()
    fixed = 0
    for graph in graphs:
        groups: dict[str, list[dict[str, Any]]] = {}
        for card in graph.cards:
            if card["kind"] in _MEMBER_KINDS:
                groups.setdefault(card["canonical_id"], []).append(card)
        for members in groups.values():
            names = {card["name"].lower() for card in members}
            if len(names) < 2:
                continue
            version = members[0]["version"]
            attested = sum(
                1
                for name in names
                if attested_versions.get(
                    (members[0]["kind"], _member_parent_key(members[0]), name), set()
                )
                - {version}
            )
            if 0 < attested < len(names):
                # The help publishes the old and the new name together in the
                # version of a rename; that is one object with an alias, not
                # two objects sharing an English name.
                continue
            for card in members:
                card["canonical_id"] = record_id(
                    "k", card["kind"], _russian_identity_key(card)
                )
                renamed.add(card["id"])
                fixed += 1

    if len(graphs) < 2 or not renamed:
        return fixed

    attested: dict[tuple[str, str, str], dict[str, set[str]]] = {}
    for graph in graphs:
        for card in graph.cards:
            if card["kind"] not in _MEMBER_KINDS:
                continue
            key = (card["kind"], _member_parent_key(card), card["name"].lower())
            attested.setdefault(key, {}).setdefault(card["canonical_id"], set()).add(
                card["version"]
            )
    canonical_versions: dict[str, set[str]] = {}
    for graph in graphs:
        for card in graph.cards:
            canonical_versions.setdefault(card["canonical_id"], set()).add(card["version"])

    for graph in graphs:
        for card in graph.cards:
            if card["id"] not in renamed:
                continue
            key = (card["kind"], _member_parent_key(card), card["name"].lower())
            alternatives = [
                canonical
                for canonical, seen in attested.get(key, {}).items()
                if canonical != card["canonical_id"]
                and seen - {card["version"]}
                and card["version"] not in canonical_versions.get(canonical, set())
            ]
            if len(alternatives) != 1:
                continue
            target = alternatives[0]
            canonical_versions[card["canonical_id"]].discard(card["version"])
            canonical_versions.setdefault(target, set()).add(card["version"])
            card["canonical_id"] = target
            fixed += 1
    return fixed


def _attach_texts(graph: Graph, *, corpus_id: str, platform_version: str) -> None:
    members: dict[str, list[dict[str, Any]]] = {}
    for edge in graph.edges:
        if edge["kind"] in {"has_method", "has_property", "has_ctor"}:
            members.setdefault(edge["in"], []).append(edge["out"])
    by_id = {card["id"]: card for card in graph.cards}
    source = {
        "corpus_id": corpus_id,
        "platform_version": platform_version,
        "hbk": ["shcntx_ru.hbk", "shlang_ru.hbk"],
    }
    for card in graph.cards:
        kids = [by_id[i] for i in members.get(card["id"], []) if i in by_id]
        card["search_text"], card["embedding_text"] = build_texts(card, kids)
        card["title_text"] = build_title(card)
        card["name_words"] = build_name_words(card)
        card["version"] = platform_version
        card["versions"] = [platform_version]
        card["source"] = dict(source, article=card["name"])
    for card in graph.cards:
        if card["kind"] != "example":
            card["canonical_id"] = canonical_id(card)
    for card in graph.cards:
        if card["kind"] == "example":
            owner = by_id.get(card.get("owner") or "")
            card["canonical_id"] = canonical_id(card, owner)
    fill_edge_texts([graph])


def load_corpus(path: str | Path) -> dict[str, Any]:
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def summarize(graph: Graph) -> dict[str, int]:
    counts: dict[str, int] = {}
    for card in graph.cards:
        counts[card["kind"]] = counts.get(card["kind"], 0) + 1
    counts["edges"] = len(graph.edges)
    counts["cards"] = len(graph.cards)
    return counts
