"""Hybrid search over the platform-help graph.

Every query goes through several independent channels (exact names, three
lexical indexes, two dense spaces, learned sparse weights, ColBERT late
interaction and the edge graph), fused with weighted reciprocal rank fusion and
finished by a cross-encoder rerank.  Results are grouped by ``canonical_id`` so
one answer shows the object in every indexed platform version at once.
"""

from __future__ import annotations

import bisect
import copy
import difflib
import logging
import re
import threading
import time
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from surrealdb import RecordID

from .cards import _content_signature
from .embed import EmbeddingService
from .sidecar import Sidecar
from .store import EDGE_TABLES, connect, execute, read_manifest, stats

log = logging.getLogger(__name__)

# Audit R198/D2 (fb-3cd53a16d130): shared wall budget for one search()'s
# external backend calls (hybrid + ColBERT + rerank + coverage retries).
# A 2.5 s cap degraded ~20% of ordinary searches when several agent calls
# ran concurrently even though the warm backend answered in 10-100 ms.
REQUEST_BACKEND_BUDGET = 8.0

RRF_K = 60
# R104/F5: BSL keywords/operators that are not platform-help objects. Shared
# by object()/graph() and search() so their hints agree.
_BSL_KEYWORDS = {
    # Только русские операторы/ключевые слова: на английском имена вроде
    # 'Execute'/'Return' совпадают с english_name методов, и такой hint
    # противоречил бы собственному результату поиска (аудит R104 / M2).
    'новый', 'если', 'тогда', 'иначе', 'иначеесли', 'конецесли', 'пока',
    'для', 'каждого', 'каждой', 'из', 'по', 'цикл', 'конеццикла', 'процедура',
    'функция', 'конецпроцедуры', 'конецфункции', 'попытка', 'исключение',
    'конецпопытки', 'возврат', 'продолжить', 'прервать', 'и', 'или', 'не',
    'истина', 'ложь', 'неопределено', 'экспорт', 'знач', 'перем', 'выполнить',
}
CARD_FIELDS = (
    "id, canonical_id, version, kind, name, aka, english_name, type_name, type_english, "
    "syntax, description, notes, min_version, contexts, is_readonly, params, returns, "
    "property_types, iter_element_types, variant, code, owner, keys, see_also, versions"
)
EDGE_LABELS = {
    "has_method": ("тип", "метод"),
    "has_property": ("тип", "свойство"),
    "has_ctor": ("тип", "конструктор"),
    "param_type": ("вызываемый", "тип параметра"),
    "returns_type": ("вызываемый", "тип результата"),
    "property_type": ("свойство", "тип значения"),
    "iter_element": ("коллекция", "тип элемента"),
    "see_also": ("статья", "упомянутая статья"),
    "example_of": ("пример", "статья"),
    "version_of": ("старая версия", "новая версия"),
}

# channel weights for weighted RRF
WEIGHTS = {
    "exact": 3.0,
    # An aka is an exact old name, just not the current one (audit R45).
    "aka": 2.8,
    "synonym": 1.4,
    "ident": 2.0,
    "words": 1.6,
    "text": 1.2,
    "syntax": 0.9,
    "trigram": 0.5,
    "code": 0.6,
    "dense": 1.0,
    "title": 1.3,
    "sparse": 1.1,
    "edges": 0.7,
    # A declined near-exact name («гистограмму» → Гистограмма) is stronger
    # lexical evidence than a generic FTS match; keep it below exact (audit R8).
    "stem": 1.8,
    # Exact bare-name hit on a method of a parameterized owner (stored name
    # '<Имя', real name in syntax). Same evidence as exact, but shown with
    # parameterized=true so the agent knows the owner is a template
    # (audit R139/N-1).
    "template_member": 2.9,
    # Weak substring hit inside english_name for a bare Latin token
    # ('messagebox' -> 'DoMessageBox'), audit R140/L-3.
    "english_substr": 0.9,
}

RELATION_TABLES = sorted(EDGE_TABLES)
_EDGE_VECTOR_TABLES = [
    table for table in (
        "has_method", "has_property", "has_ctor", "returns_type",
        "see_also", "example_of",
    ) if table in EDGE_TABLES
]
# For neighbors traversal, answer "what can I do with this card" first. Plain
# alphabetical order puts example_of/version_of ahead of properties and methods,
# so limit=10 showed only examples (external audit finding).
_NEIGHBOR_PRIORITY = (
    "has_property", "has_method", "has_ctor", "iter_element",
    "returns_type", "property_type", "param_type",
    "see_also", "example_of", "version_of",
)
NEIGHBOR_TABLES = [t for t in _NEIGHBOR_PRIORITY if t in EDGE_TABLES] + [
    t for t in RELATION_TABLES if t not in _NEIGHBOR_PRIORITY
]

# Known alias/compatibility names (programmatic, no data rebuild).
# Key: lowercase query name (or Type.Member alias owner) -> canonical target name.
ALIASES: dict[str, str] = {
    "колонкитаблицызначений": "КоллекцияКолонокТаблицыЗначений",
    "columnsofvaluetable": "КоллекцияКолонокТаблицыЗначений",
    "колонкатаблицызначений": "КолонкаТаблицыЗначений",
    "valuetablecolumn": "КолонкаТаблицыЗначений",

}

_JUNK_NAME_RE = re.compile(r"[<>;]")
# A high rerank score on a test/debug owner is not evidence about the domain
# object the caller asked for (external audit finding).
# «РазрешенноеВнешнееПриложение» is a test-client security profile element;
# without it a prose query landed on that owner's Записать unmarked
# (audit R81 / fb-3cd515614ff5).
_SUSPICIOUS_OWNER_RE = re.compile(
    # R98 / fb-562f6809980e: IGNORECASE let the legitimate property card
    # «Расширение тестируемого поля формы...» match «тестируем». The pattern
    # now matches only capitalized developer-debug owner tokens.
    r"(?:Тест\w*|Тестируем\w*|Отладоч\w*|Отладк\w*|Debug\w*|Test\w*|Разрешенн\w*Внешне)",
)
# Conceptual requests ask for a ready-made report/chart, while the help corpus
# describes platform objects. Such a top hit is often a related type («Месяц»
# for a histogram), so it needs an explicit caveat (external audit finding).
_CONCEPT_INTENT_RE = re.compile(
    r"(гистограмм\w*|диаграмм\w*|график\w*|длительн\w*|прогресс\w*|закры\w*|печатн\w*\s+форм\w*|подпис\w*\s+руководител\w*)",
    re.IGNORECASE,
)
# A numeric-format request mentions a printable form only incidentally; the
# artifact actually asked for is the global function Формат (audit R12).
_FORMAT_INTENT_RE = re.compile(
    r"(нул\w*\s+после\s+запятой|десятичн\w*\s+знак\w*|форматирован\w*)",
    re.IGNORECASE,
)


def _concept_near_exact(concept_word: str | None, name: str | None) -> bool:
    """Declensed exact artifact name (гистограмму → Гистограмма), not a compound
    that merely shares the first five letters (длительность → ДлительностьВызововСУБД)."""
    if not concept_word:
        return False
    cw = concept_word.lower().replace("ё", "е")
    nl = str(name or "").lower().replace("ё", "е")
    # A declension pair shares its first SIX letters when both words are
    # long enough; a 5-letter prefix let 'передвинуть' claim 'Передняя' as a
    # near-exact (audit R75 / fb-5c71e44228a7 side finding).
    need = 6 if min(len(cw), len(nl)) >= 7 else 5
    if not nl.startswith(cw[:need]):
        return False
    if abs(len(nl) - len(cw)) > 3:
        return False
    # R143/N-1: same-length/close-length compounds can share a long prefix but
    # diverge into different artifacts ("установитьтекст" vs "УстановитьПараметр",
    # "получитьсхемутекста" vs "ПолучитьТекстЗапроса"). Only inflection-like
    # tails are allowed to differ when the full words themselves share that prefix.
    i = 0
    while i < min(len(cw), len(nl)) and cw[i] == nl[i]:
        i += 1
    rem_cw, rem_nl = cw[i:], nl[i:]
    if i >= need and max(len(rem_cw), len(rem_nl)) > 4:
        return False
    return True


def _is_junk_name(name: str | None) -> bool:
    n = str(name or "").strip()
    if not n:
        return False
    return bool(_JUNK_NAME_RE.search(n)) or n.startswith("<") or n.endswith(">")


# Audit R200/A (fb-8d2f6de16d53): the corpus carries 510 property cards whose
# owner is the picture library ('БиблиотекаКартинок' / 'PictureLib'). Their
# names are standard PICTURE names ('Провести', 'РегистрНакопления', 'Печать'),
# not API members, so an unqualified query must never crown them silently: they
# are demoted below ordinary cards and labelled 'picture_library'.
_PICTURE_LIB_OWNERS = frozenset({"библиотекакартинок", "picturelib"})
_PICTURE_CONTEXT_RE = re.compile(r"картинк|picture|библиотек")
# Audit R203 follow-up: the idempotency guard of _annotate_picture_library must
# key on the two notes THIS method emits, not on any mention of the library —
# the coverage hint «Покрыть пропущенное слово могут: X@БиблиотекаКартинок»
# legitimately names the library while the promised enumeration stays missing
# (contradicting help://schema «перечислены в hint ... по всей returned выдаче»).
_PICTURE_STRONG_NOTE = "носит только стандартная картинка БиблиотекаКартинок"
_PICTURE_ENUM_NOTE = "в выдаче — свойства БиблиотекаКартинок"
# R209/M-1: the honest split variant of the same enumeration note (some
# requested names did not fit into the limit window).
_PICTURE_ENUM_WINDOW_NOTE = "Имена картинок из запроса"
# R210: the partial guidance note for multi-name queries whose enumeration
# was cancelled by a token without an exact hit (distinct wording from the
# strong claim «носит только стандартная картинка», so the guards never
# mistake one for the other).
_PICTURE_PARTIAL_NOTE = "носят только стандартные картинки"


def _picture_content_tokens(query: str | None) -> list[tuple[str, str]]:
    """(normalized, as-typed) content tokens of a multi-word picture query.

    One shared rule for _pure_picture_enumeration (R203/C) and the R210
    partial guidance: RU words from four letters minus conceptual stopwords,
    ASCII words from three minus English stopwords, ё folded to е.
    """
    pairs: list[tuple[str, str]] = []
    for match in re.finditer(r"[A-Za-zА-Яа-я0-9_]+", str(query or "")):
        tok = match.group(0)
        norm = tok.lower().replace("ё", "е")
        if (
            tok.isascii()
            and len(tok) >= 3
            and norm not in _EN_STOPWORDS
        ) or (
            not tok.isascii()
            and len(tok) >= 4
            and norm not in _CONCEPT_STOPWORDS
        ):
            pairs.append((norm, tok))
    return pairs


def _is_picture_lib_row(row: dict[str, Any] | None) -> bool:
    """True for cards owned by the picture library (standard picture names)."""
    if not row:
        return False
    for key in ("type_name", "owner", "type_english"):
        value = str(row.get(key) or "").strip().lower().replace("ё", "е")
        if value in _PICTURE_LIB_OWNERS:
            return True
    return False


def _picture_context(query: str | None) -> bool:
    """True when the query itself asks about pictures/libraries (no demotion)."""
    return bool(_PICTURE_CONTEXT_RE.search(str(query or "").lower().replace("ё", "е")))


def _display_member(item: dict[str, Any]) -> dict[str, Any]:
    """Give placeholder member cards ('<Имя') a usable name from their syntax.

    The corpus stores methods of parameterized types under a template owner with
    name '<Имя'; the real method name is the head of `syntax`, e.g. 'Прочитать()'.
    This is a PROGRAMMATIC fix only: the corpus is never rebuilt or edited.
    """
    raw = str(item.get("name") or "").strip()
    syntax = str(item.get("syntax") or "").strip()
    if not raw.startswith("<") or not syntax:
        return item
    head = re.split(r"[(<\s]", syntax, maxsplit=1)[0].strip()
    if not re.fullmatch(r"[A-Za-zА-Яа-яЁё_][A-Za-zА-Яа-яЁё0-9_]*", head):
        return item
    out = dict(item)
    out["name"] = head
    out["parameterized"] = True
    # The stored name is only '<Имя'; the full template lives in the owner
    # suffix of type_name, e.g. 'СправочникМенеджер.<Имя справочника>'.
    # Never leak the truncated '<Имя' as a template. If a full template
    # cannot be recovered, omit the field instead of showing a bogus one.
    type_name = str(item.get("type_name") or "").strip()
    template = ""
    if "." in type_name:
        candidate = type_name.rsplit(".", 1)[1].strip()
        if candidate.startswith("<") and candidate.endswith(">") and len(candidate) > len(raw):
            template = candidate
    if template:
        out["name_template"] = template
    else:
        out.pop("name_template", None)
    return out


# Cross-language lexical bridges for frequent agent prose queries (EN -> RU 1С terms).
# These are programmatic query-expansion hints, not edits to the data corpus.
CROSS_LANG_HINTS: list[tuple[tuple[str, ...], str]] = [
    (("select", "rows"), "НайтиСтроки"),
    (("find", "rows"), "НайтиСтроки"),
    (("filter", "rows"), "НайтиСтроки"),
    (("select", "row"), "ВыбратьСтроку"),
    (("filter",), "Отбор"),
    (("value", "table"), "ТаблицаЗначений"),
    (("copy",), "Скопировать"),
    (("write",), "Записать"),
    (("read",), "Получить"),
    (("register",), "Регистр"),
    (("document",), "Документ"),
    (("catalog",), "Справочник"),
]


def _cross_lang_terms(query: str) -> list[str]:
    q = (query or "").lower().replace("ё", "е")
    toks = set(re.findall(r"[a-zа-я0-9_]+", q))
    if not toks or toks & {
        "таблица","значений","найтистроки","скопировать","записать","получить","отбор",
        "регистр","документ","справочник","выбратьстроку","таблицы",
    }:
        return []
    out: list[str] = []
    for triggers, term in CROSS_LANG_HINTS:
        if all(t in toks for t in triggers) and term not in out:
            out.append(term)
    return out[:4]


def _en_phrase_key(query_low: str) -> str | None:
    """Normalized joined ASCII key for a multi-word EN identity ('value table' -> 'valuetable')."""
    if not query_low or not query_low.isascii():
        return None
    joined = re.sub(r"[^a-z0-9_]", "", query_low)
    return joined if len(joined) >= 4 else None


def _row_en_exact_keys(row: dict[str, Any]) -> set[str]:
    """English exact identities of a card (english_name + ascii keys), normalized."""
    keys = row.get("keys")
    if isinstance(keys, str):
        keys = keys.split(",")
    raw = [str(row.get("english_name") or "")] + [
        str(k).strip() for k in (keys or []) if str(k).isascii()
    ]
    return {re.sub(r"[^a-z0-9_]", "", v.lower()) for v in raw if v}


# fb-82cfbbcc54aa: English prose is judged for owner/topic mismatch through
# this conservative noun/adjective dictionary; verbs are deliberately absent
# (generic-verb lifts are handled by _lift_evidence).
# Common English renderings of 1С type names that are NOT the exact
# english_name in the corpus. Used by object() to resolve a real card and by
# search()'s zero-hit path to name it in suggestions/query_correction (never
# to invent one); audit R192/N-3 ('TableOfValues' -> ValueTable), search
# parity per audit R204/N-1.
_EN_OBJECT_ALIASES: dict[str, str] = {
    "tableofvalues": "ValueTable",
}

_EN_TOPIC_TRANSLATIONS = {
    "file": "файл", "files": "файл", "form": "форма", "forms": "форма",
    "document": "документ", "documents": "документ", "date": "дата",
    "string": "строка", "number": "число", "value": "значение",
    "message": "сообщение", "messages": "сообщение", "user": "пользователь",
    "window": "окно", "server": "сервер", "client": "клиент",
    "table": "таблица", "column": "столбец", "columns": "столбец",
    "query": "запрос", "request": "запрос", "report": "отчёт",
    "image": "картинка", "picture": "картинка",
    "session": "сеанс", "dialog": "диалог", "tree": "дерево",
    "list": "список", "text": "текст", "path": "путь", "catalog": "каталог",
    "directory": "каталог", "folder": "каталог", "clipboard": "буфер",
    "application": "приложение", "configuration": "конфигурация",
    "password": "пароль", "email": "почта", "journal": "журнал",
    "log": "журнал", "event": "событие", "current": "текущий",
    "error": "ошибка", "title": "заголовок", "comment": "комментарий",
    "row": "строка", "rows": "строка",
    # R91 / fb-f77378af1e4b: technical-domain nouns outside the original dict
    # let rank1 sit in a wrong owner silently (LOCK@HTTPМетод for «lock the
    # data before editing»).
    "lock": "блокировка", "unlock": "блокировка",
    "data": "данные", "database": "база", "editing": "редактирование",
    "edit": "редактирование", "connection": "соединение",
    "counter": "счетчик", "record": "запись", "records": "запись",
    "http": "http", "https": "http",
    # R93 / fb-774861ba596f: heads of common English phrasings.
    "setting": "настройка", "settings": "настройка", "time": "время",
    "entry": "запись", "entries": "запись", "field": "поле", "fields": "поле",
    "filter": "фильтр", "filters": "фильтр", "temporary": "временный",
    "identifier": "идентификатор",
}

# Synonyms for translated topics: card text says 'письмо' where the user's
# English 'message' translates to 'сообщение' — the EN-owner context check
# must accept the synonym (fb-82cfbbcc54aa precision follow-up).
_TOPIC_SYNONYMS = {
    "сообщение": ("письмо", "оповещение"),
    "картинка": ("изображение",),
}


def _english_topic_words(query: str) -> list[str]:
    toks = re.findall(r"[a-z]{4,}", (query or "").lower())
    out: list[str] = []
    for tok in toks:
        ru = _EN_TOPIC_TRANSLATIONS.get(tok)
        if ru and ru not in out:
            out.append(ru)
    return out
_METHOD_INTENT_RE = re.compile(
    r"(?<![A-Za-zА-Яа-яЁё0-9_])(метод(?:ы|а|у|ом|е)?|methods?)(?![A-Za-zА-Яа-яЁё0-9_])",
    re.IGNORECASE,
)


def _en_owner_topic_absent(searcher: Any, top: dict[str, Any], query: str) -> list[str]:
    """fb-82cfbbcc54aa: topic mismatch for Latin-only prose queries.

    R91 (fb-6d09ecf69168, fb-8fc4789fda3a): topics are judged against the
    whole card context — name, description, owner, owner description.
    R93 (fb-774861ba596f): head-noun + adjacent-pair rule, global_function
    allowed. R95 (fb-663614c6ba48): the card description must be fetched by
    canonical_id/id — by (name, kind) it returned a DIFFERENT owner's card
    («Записать» of any type), so context_mismatch could deny a word that the
    ranked card's own description contains. cm is now always exactly the
    topics missing from the truthfully assembled context.
    """
    if top.get("kind") not in ("method", "property", "constructor", "global_function"):
        return []
    top_owner = str(top.get("type_name") or top.get("owner") or "").strip()
    topics = _english_topic_words(query)
    if not topics:
        return []

    def _norm(text: Any) -> str:
        # R177: keep word boundaries so a 4-char stem matches a word prefix,
        # not an accidental mid-word substring ('реда' of 'редактирование'
        # inside 'передачи' used to silence a real context_mismatch).
        return re.sub(r"[^a-zа-я0-9]+", " ", str(text or "").lower().replace("ё", "е"))

    def _first(rows: Any) -> dict[str, Any]:
        head = rows[0] if rows else []
        if isinstance(head, dict):
            head = rows
        for row in head:
            if isinstance(row, dict):
                return row
        return {}

    def _stem(word: str) -> str:
        return word[:4] if len(word) >= 5 else word[:3]

    def _hit(word_ru: str) -> bool:
        if not word_ru:
            return False
        st = _stem(word_ru)
        if re.search(r"(?<![a-zа-я0-9])" + re.escape(st), hay):
            return True
        return any(
            re.search(r"(?<![a-zа-я0-9])" + re.escape(_stem(x)), hay)
            for x in _TOPIC_SYNONYMS.get(word_ru, ())
        )

    owner_desc = ""
    top_desc = str(top.get("description") or "")
    try:
        if not top_desc:
            cid = str(top.get("canonical_id") or "").strip()
            rid = str(top.get("id") or "").strip()
            row: dict[str, Any] = {}
            if cid:
                # The identity has one row per version state and the OLDEST
                # state row can carry an empty description — LIMIT 1 without a
                # filter used to fetch exactly that ('Послать'@Почта).
                row = _first(searcher._execute(
                    "SELECT description FROM card WHERE canonical_id = $c"
                    " AND description != '' ORDER BY version DESC LIMIT 1",
                    {"c": cid},
                ) or [])
            if not str(row.get("description") or "") and rid and ":" not in rid:
                row = _first(searcher._execute(
                    "SELECT description FROM card WHERE meta::id(id) = $r LIMIT 1",
                    {"r": rid},
                ) or [])
            top_desc = str(row.get("description") or "")
        if top_owner:
            owner_desc = str(_first(searcher._execute(
                "SELECT description FROM card WHERE name = $o AND kind = 'type' LIMIT 1",
                {"o": top_owner},
            ) or []).get("description") or "")
    except Exception:  # pragma: no cover - diagnostics only
        pass
    hay = (
        _norm(top_owner) + _norm(top.get("name") or "")
        + _norm(top_desc) + _norm(owner_desc)
    )
    tokens = [
        t for t in re.findall(r"[a-z]{4,}", (query or "").lower())
        if t not in _EN_STOPWORDS and t not in _EN_VERB_WORDS
    ]
    translated = [_EN_TOPIC_TRANSLATIONS.get(t, "") for t in tokens]
    head_ru = translated[-1] if translated else ""
    if head_ru and _hit(head_ru):
        return []
    if head_ru:
        # an adjacent content-word pair fully present in the context means the
        # card is about the phrase the user asked about, not just a stray word
        for k in range(len(translated) - 1):
            left, right = translated[k], translated[k + 1]
            if left and right and _hit(left) and _hit(right):
                return []
        # fb-663614c6ba48: name only the topics the context really lacks —
        # returning every topic (owner «Почта» + cm 'почта') repeated the
        # dishonest-data pattern the audit flagged.
        return [t for t in topics if not _hit(t)]
    if any(_hit(t) for t in topics):
        return []
    return [t for t in topics if not _hit(t)] or topics

def _method_intent(query: str) -> bool:
    """Explicit request for methods, not merely a prose mention of a method name."""
    return bool(_METHOD_INTENT_RE.search((query or "").lower().replace("ё", "е")))


_RU_FUNCTION_WORDS = frozenset({
    "после", "перед", "между", "через", "около", "вместо", "среди", "ради",
    "который", "которая", "которое", "которые", "такой", "такая", "такое",
    "такие", "свой", "своя", "свои", "своё", "объекта", "значения",
})


def _near_exact_word(word: str, name: str) -> bool:
    """Does a query word name the very artifact in ``name`` (not merely relate)?"""
    nl = str(name or "").lower().replace("ё", "е")
    if not nl or " — пример" in str(name or ""):
        return False
    if _concept_near_exact(word, name):
        return True
    wl = str(word or "").lower().replace("ё", "е")
    for stem in Searcher._word_stems(wl):
        if len(stem) >= 6 and nl.startswith(stem[:6]) and abs(len(stem) - len(nl)) <= 4:
            # R143/N-1: shared prefix is not enough for different compounds
            # ("установитьтекст" vs "УстановитьПараметр"). Require inflection-like
            # tails on the full words when both words actually share that prefix;
            # different-root pairs (отформатировать/Формат) may match via stem.
            i = 0
            while i < min(len(wl), len(nl)) and wl[i] == nl[i]:
                i += 1
            rem_w, rem_n = wl[i:], nl[i:]
            if i >= 5 and max(len(rem_w), len(rem_n)) > 4:
                continue
            return True
    return False


def _edit_within_one(a: str, b: str) -> bool:
    """True when ``b`` is at Damerau-Levenshtein distance <= 1 from ``a``:
    one substitution, insertion, deletion or adjacent transposition."""
    if abs(len(a) - len(b)) > 1:
        return False
    if len(a) == len(b):
        diff = [i for i in range(len(a)) if a[i] != b[i]]
        if len(diff) <= 1:
            return True
        i = diff[0]
        return (
            len(diff) == 2
            and diff[1] == i + 1
            and a[i] == b[i + 1]
            and a[i + 1] == b[i]
        )
    if len(a) > len(b):
        a, b = b, a
    i = 0
    while i < len(a) and a[i] == b[i]:
        i += 1
    return a[i:] == b[i + 1:]


# Function words of a semantic question («как записать в журнал…», audit R76 /
# fb-bb4129332863); words shorter than 4 chars never count as content anyway.
_CONCEPT_STOPWORDS = frozenset({
    "какой", "какие", "какая", "какое", "каком", "какого",
    "когда", "сколько", "чтобы", "очень", "нужно", "надо", "можно",
    "нельзя", "этот", "эта", "эти", "этом", "этого", "этой", "этим",
    "этих", "который", "которая", "которое", "которые", "которых",
    "которым", "самого", "другие", "других", "любой", "любых",
    "через", "может", "более", "менее", "самой", "само", "сама",
    "самому", "самим", "неё", "него", "нею", "ними",
})

# R87 / fb-c62d4d938bf1: function words for English prose queries (the
# coverage judge counts English content words and matches them against the
# rows' english_name field).
# R87 / fb-ee8ba1a3e94c: these verb stems near-exactly match almost any prose
# query («при закрытии», «после записи»…) and must not grant the low-score
# near-exact exemption when they lift rank1.
_GENERIC_VERB_LIFTS = frozenset({
    "записать", "закрыть", "открыть", "получить", "вывести", "создать",
    "удалить", "найти", "показать", "выполнить", "проверить", "посчитать",
    "отправить", "обработать", "использовать", "преобразовать",
})

# R98 / fb-f4fb0208bed3: intent-verb coverage. When the requested ACTION is
# absent from the rank1 card context (name+description+owner), the card is at
# best a noun adjacent to the question — «сохранить результат вычислений»
# answered by the property «ДляТекущегоРезультата» at rerank 1.0. Deliberately
# excludes get/make/do/use/have: false-friend risk without a stable RU stem.
_RU_INTENT_VERBS: dict[str, tuple[str, ...]] = {
    "сохранить": ("сохран", "запис"),
    "получить": ("получ", "извлечь"),
    "установить": ("установ", "задан"),
    "закрыть": ("закр",),
    "открыть": ("откр",),
    "найти": ("найд", "иск"),
    "вывести": ("вывед", "отобраз"),
    "создать": ("созд",),
    "удалить": ("удал",),
    "добавить": ("добав",),
    "проверить": ("провер", "существ"),
    "показать": ("покаж", "отобраз"),
    "отправить": ("отправ", "посл"),
    "записать": ("запис",),
    "преобразовать": ("преобраз",),
    "заблокировать": ("блокир",),
    "выполнить": ("выполн",),
    "обработать": ("обработ",),
    "посчитать": ("посчит", "вычисл"),
}
_EN_INTENT_VERBS: dict[str, tuple[str, ...]] = {
    "close": ("закр",), "open": ("откр",), "write": ("запис",), "save": ("сохран", "запис"),
    "read": ("чит", "чтен"), "find": ("найд", "иск"), "search": ("найд", "иск"),
    "sort": ("сорт",), "send": ("отправ", "посл"), "create": ("созд",),
    "delete": ("удал",), "remove": ("удал",), "add": ("добав",),
    "insert": ("встав",), "show": ("покаж", "показ", "отобраз", "show"),
    "display": ("отобраз",), "check": ("провер",), "convert": ("преобраз",),
    "parse": ("разбор", "парс"), "lock": ("блокир",),
    "run": ("выполн", "запуст"), "execute": ("выполн",), "update": ("обнов",),
    "start": ("запуст",), "stop": ("останов",), "generate": ("созд", "генер"),
}

_EN_STOPWORDS = frozenset({
    "the", "and", "for", "with", "from", "into", "onto", "this", "that",
    "what", "when", "where", "which", "who", "how", "why", "have", "has",
    "does", "not", "all", "any", "are", "was", "were", "you", "your",
    "our", "can", "could", "would", "should", "will", "about", "after",
    "before", "them", "they", "there", "here", "some", "more", "most",
    "other", "than", "then", "between", "without", "within", "because",
})


# R93 / fb-774861ba596f: the head noun of an English query decides the
# context gate; these tokens are actions/questions, never heads.
_EN_VERB_WORDS = frozenset({
    "read", "reads", "write", "writes", "wrote", "send", "sends", "sent",
    "receive", "receives", "get", "gets", "set", "sets", "create", "creates",
    "delete", "deletes", "remove", "removes", "show", "shows", "display",
    "displays", "open", "opens", "close", "closes", "sort", "sorts",
    "find", "finds", "search", "searches", "make", "makes", "generate",
    "generates", "add", "adds", "insert", "inserts", "update", "updates",
    "run", "runs", "execute", "executes", "check", "checks", "convert",
    "converts", "parse", "parses", "start", "starts", "stop", "stops",
    "use", "uses", "need", "needs", "want", "wants", "ask", "asks",
})
def _topic_overlap(row: dict[str, Any], query: str) -> int:
    """How many query content stems actually occur in the card's own text.

    Used only to break ties between identically named owners of a near-exact
    concept hit (audit R9: «Гистограмма:ТипДиаграммы» above the geo-schema one).
    """
    text = " ".join(
        str(row.get(field) or "")
        for field in ("name", "type_name", "description", "search_text")
    )
    tokens = " " + " ".join(
        token for token in re.findall(r"[a-zа-я0-9]+", text.lower().replace("ё", "е"))
    ) + " "
    words = [
        word for word in re.findall(r"[a-zа-я0-9]+", query.lower().replace("ё", "е"))
        if len(word) >= 4 and word not in _RU_FUNCTION_WORDS
    ]
    # Any 4-char substring: «построить» must meet «Строится», not just «пост…».
    return sum(
        1 for word in words
        if any(word[i:i + 4] in tokens for i in range(len(word) - 3))
    )


def _query_owner_types(query: str, type_names: list[str]) -> list[str]:
    """Distinctive type names named in natural prose ('таблица значений').

    Word stems (first 4 chars) tolerate Russian declensions ('таблице
    значений'). Used by the prose ranker to prefer a member of the explicitly
    named owner when a cross-encoder covered only part of the pool (R105/M3).
    """
    if not type_names:
        return []
    qstems = {
        w[:4] for w in re.findall(r"[a-zа-я0-9]+", query.lower().replace("ё", "е"))
        if len(w) >= 4 and w not in _RU_FUNCTION_WORDS
    }
    # R111/N2: 'ТаблицаЗначений Копировать' names the owner as one CamelCase
    # token, so the CamelCase split never sees its second stem — the owner was
    # still mentioned verbatim and deserves the same owner preference as the
    # spaced prose form ('в таблице значений').
    qtokens = {w for w in re.findall(r"[a-zа-я0-9]+", query.lower().replace("ё", "е"))}
    verbatim = [
        t.lower().replace("ё", "е")
        for t in type_names
        if t.lower().replace("ё", "е") in qtokens
    ]
    if len(qstems) < 2 and not verbatim:
        return []
    out: list[str] = [t for t in verbatim[:3]]
    for tname in type_names:
        # Type names are CamelCase ('ТаблицаЗначений'), while prose uses
        # spaced declined words ('в таблице значений') — split on upper case.
        split_name = re.sub(r"(?<!^)(?=[А-ЯЁA-Z0-9])", " ", tname)
        tstems = [
            w[:4] for w in re.findall(r"[a-zа-я0-9]+", split_name.lower().replace("ё", "е"))
            if len(w) >= 4
        ]
        if not tstems or not set(tstems).issubset(qstems):
            continue
        if len(tstems) < 2 and len(tstems[0]) < 6:
            continue
        lowered = tname.lower().replace("ё", "е")
        if lowered not in out:
            out.append(lowered)
        if len(out) >= 3:
            break
    return out


def _name_stem_hits(row: dict[str, Any], query: str) -> int:
    """Distinctive query stems present in a card's own name/keys/english_name.

    Used only when the cross-encoder returned zero scores (R106/F2) so a
    lexical name match can lead instead of an unrelated dense-channel card.
    """
    name_text = " ".join(
        str(row.get(f) or "") for f in ("name", "keys", "english_name")
    ).lower().replace("ё", "е")
    qstems = {
        w[:4] for w in re.findall(r"[a-zа-я0-9]+", query.lower().replace("ё", "е"))
        if len(w) >= 4 and w not in _RU_FUNCTION_WORDS
    }
    return sum(1 for w in qstems if w in name_text)


def _owner_member_strength(row: dict[str, Any], query: str, owner_types: list[str]) -> int:
    """Non-owner query stems present in the candidate member's own name."""
    tn = str(row.get("type_name") or "").lower().replace("ё", "е")
    if tn not in owner_types or row.get("kind") not in ("method", "property", "constructor"):
        return 0
    owner_stems = {w[:4] for w in re.findall(r"[a-zа-я0-9]+", tn) if len(w) >= 4}
    name_text = " ".join(
        str(row.get(f) or "") for f in ("name", "keys", "english_name")
    ).lower().replace("ё", "е")
    qstems = {
        w[:4] for w in re.findall(r"[a-zа-я0-9]+", query.lower().replace("ё", "е"))
        if len(w) >= 4 and w not in _RU_FUNCTION_WORDS and w[:4] not in owner_stems
    }
    return sum(1 for w in qstems if w in name_text)


def _ru_plural(n: int, one: str, few: str, many: str) -> str:
    # "1 повтор / 2 повтора / 5 повторов" — counts in agent notes must read
    # like Russian (audit R69 cosmetic).
    n = abs(int(n)) % 100
    if 11 <= n <= 14:
        return many
    d = n % 10
    if d == 1:
        return one
    if 2 <= d <= 4:
        return few
    return many


def _disambiguation_advice(
    items: list[dict[str, Any]], field: str = "candidates.items"
) -> str:
    # "Уточните 'Тип.Член'" only helps when members are among the candidates;
    # when every candidate is a bare type the only real way out is a
    # canonical id (audit R70 / fb-180a24b12cc6).
    kinds = {str(it.get("kind") or "") for it in items if isinstance(it, dict)}
    if kinds and kinds <= {"type"}:
        return (
            f"передайте canonical_id/card id из {field} — уточнение "
            "'Тип.Член' не поможет: все кандидаты являются типами"
        )
    return (
        f"уточните 'Тип.Член' или передайте canonical_id/card id из {field}"
    )


_SHAPE_REPEAT = re.compile(r"(.)\1{2,}")


def _vocab_has_exact(tok: str, vocab: list[str]) -> bool:
    # '_help_word' pass-throughs short stems (<4) — unusable for 4-letter
    # noise; shape junk is whitelisted only by EXACT vocabulary membership.
    i = bisect.bisect_left(vocab, tok)
    return i < len(vocab) and vocab[i] == tok


_LATIN_VOWELS = frozenset("aeiouy")
_KEYBOARD_ROWS = ("asdfgh", "qwerty", "zxcvbn")


def _latin_burst(tok: str) -> bool:
    # Consonant keyboard bursts the repeat/half-unique rules miss
    # (audit R81 / fb-4ee52454cadf: 'qqqwww' was gibberish but 'asdkjgh',
    # 'qlwek', 'asdfghouten' passed unmarked). Deliberately narrow: lowercase
    # ASCII, >=5 chars, a consonant run >=5 ('asdkjgh', 'asdfghouten'), or a
    # q/x/z start with run >=3 ('qlwek' — English q is followed by a vowel),
    # or a whole keyboard row ('asdfgh…'). Ordinary English words top out at
    # run 3-4; the caller still whitelists vocabulary-anchored tokens, and the
    # rule runs only when the query itself contains Cyrillic (noise mixed into
    # a Russian request), so pure-English queries keep their old behaviour.
    if not re.fullmatch(r"[a-z]{5,}", tok):
        return False
    run = best = 0
    for ch in tok:
        if ch in _LATIN_VOWELS:
            run = 0
        else:
            run += 1
            best = max(best, run)
    if best >= 5:
        return True
    if tok[0] in "qxz" and best >= 3:
        return True
    return any(row in tok for row in _KEYBOARD_ROWS)


def _cyr_burst(tok: str) -> bool:
    # Cyrillic keyboard bursts: 'чшкрлнгцх'/'фдлзвжгщ' contain consonant runs
    # no Russian word has (audit R95 / fb-f31c4c4431d6). Real words top out at
    # clusters of 3-4 ('встреча', 'взгляд'); five consonants in a row only
    # happen when a hand slid across the home row.
    if not re.fullmatch(r"[а-я]{5,}", tok):
        return False
    run = best = 0
    vowels = 0
    for ch in tok:
        if ch in "аеёиоуыэюя":
            run = 0
            vowels += 1
        else:
            run += 1
            best = max(best, run)
    # Real compounds ('ТекстЗначение' → 'кстзн' run) keep their component
    # vowels; keyboard mashes do not. Require the run AND a starved vowel
    # share (<=1/5), so concatenated camel-name queries stay unflagged.
    # R73 contract (test_shape_junk_empty_miss_is_honest): the plain home-row
    # slide 'фывапролджх' stays a typo-shaped miss, so no keyboard-row rule
    # here — only starved-vowel consonant bursts ('чшкрлнгцх') are junk.
    # Несколько клавиатурных рядов в одном токене ('йцукенгшщзхъфывапрол') —
    # уверенный мусор, даже если гласных больше 1/5; один ряд ('фывапролджх')
    # намеренно остаётся опечаткой, а не gibberish (R73 контракт).
    rows_hit = sum(1 for row in ('йцукен', 'фывапр', 'ячсмить') if row in tok)
    if rows_hit >= 2 and vowels * 3 <= len(tok):
        return True
    return best >= 5 and vowels * 5 <= len(tok)


# Date/time format masks are domain text, not keyboard noise (audit R201/N-3):
# 'дд.мм.гггг' and 'yyyy-mm-dd' are how a caller writes a date format, yet their
# 'гггг'/'yyyy' runs matched the repeated-letter rule. Only a full mask of known
# specifiers is excused, so 'qqzz' and 'щщщщ' stay junk and 'a.b' is untouched.
_FORMAT_SPEC_TOKENS = frozenset(
    {
        "д", "дд", "ддд", "дддд", "м", "мм", "ммм", "г", "гг", "ггг", "гггг",
        "ч", "чч", "с", "сс", "мин", "сек",
        "d", "dd", "ddd", "dddd", "m", "mm", "mmm", "y", "yy", "yyy", "yyyy",
        "h", "hh", "hhh", "hhhh", "s", "ss", "n", "nn",
    }
)
_FORMAT_STRONG_TOKENS = frozenset(
    {
        "дд", "ддд", "дддд", "гг", "ггг", "гггг", "чч", "сс", "мм", "ммм",
        "dd", "ddd", "dddd", "yy", "yyy", "yyyy", "hh", "hhh", "hhhh", "ss",
        "mm", "mmm",
    }
)
_FORMAT_MASK_SHAPE = re.compile(
    r"[A-Za-zА-Яа-я0-9]{1,4}(?:[./\-:][A-Za-zА-Яа-я0-9]{1,4}){1,}"
)


def _is_format_mask(token: str) -> bool:
    parts = re.split(r"[./\-:]", token)
    if len(parts) < 2 or not all(part in _FORMAT_SPEC_TOKENS for part in parts):
        return False
    return any(part in _FORMAT_STRONG_TOKENS for part in parts)


def _strip_format_masks(lowered: str) -> str:
    """Blank out date/time masks so the shape scan never sees their repeats."""

    def _blank(match: re.Match[str]) -> str:
        text = match.group(0)
        return " " * len(text) if _is_format_mask(text) else text

    return _FORMAT_MASK_SHAPE.sub(_blank, lowered)


def _shape_junk_tokens(text: str) -> list[str]:
    # Keyboard-noise shapes in any script (audit R72 / fb-797d73bcf733):
    # 'щщщщ' (three repeats) and 'qqzz'/'jjxx' (one distinct letter per two),
    # plus — inside Cyrillic queries — Latin consonant bursts (audit R81).
    # Callers still whitelist tokens that exist in the corpus vocabulary.
    out: list[str] = []
    lowered = _strip_format_masks((text or "").lower().replace("ё", "е"))
    mixed_cyrillic = bool(re.search(r"[а-я]", lowered))
    for tok in re.findall(r"[A-Za-zА-Яа-яЁё]{3,}", lowered):
        if _SHAPE_REPEAT.search(tok):
            out.append(tok)
        elif len(tok) <= 16 and len(set(tok)) * 2 <= len(tok):
            # The half-unique rule is for keyboard noise (<=16 chars): long
            # legitimate compounds ('СохранитьЗначениеВЖурналеРегистрации2')
            # naturally have <50% distinct letters and must NOT be flagged
            # (audit R74 false positive, caught while verifying fb-ba51813c9583).
            out.append(tok)
        elif not tok.isascii() and _cyr_burst(tok):
            out.append(tok)
        elif tok.isascii() and _latin_burst(tok) and (
            mixed_cyrillic
            # R93 / fb-44bc6ebcff38: Latin-only prose needs the burst rule
            # too ('asdkjh table znacheniy zxcvv' anchored on 'table' and the
            # junk silently disappeared); whitelisted helper vocab stays safe.
            or (
                tok not in _EN_STOPWORDS
                and tok not in _EN_VERB_WORDS
                and tok not in _EN_TOPIC_TRANSLATIONS
            )
        ):
            out.append(tok)
    return out


def _vocab_tokenize(text: str) -> list[str]:
    """Lowercase word stems of one card name/alias: whole token plus camelCase parts.

    Used only for the all-unknown-word junk gate, so precision matters in one
    direction only: every real 1С term must find itself here; over-accepting
    costs a full pipeline run, false rejection must not happen.
    """
    out: list[str] = []
    for part in re.split(r"[^0-9A-Za-zА-Яа-яЁё]+", text or ""):
        if not part:
            continue
        whole = part.lower().replace("ё", "е")
        if len(whole) >= 3:
            out.append(whole)
        for sub in re.sub(r"(?<!^)(?=[А-ЯЁ])", " ", part).lower().replace("ё", "е").split():
            if len(sub) >= 3:
                out.append(sub)
    return out


def _prune_empty(value: Any) -> Any:
    """Drop null/empty fields recursively so agents pay only for real data."""
    if isinstance(value, dict):
        return {
            key: _prune_empty(item)
            for key, item in value.items()
            # Empty lists/dicts are meaningful ("no methods"); only null/"" is noise.
            if item is not None and item != ""
        }
    if isinstance(value, (list, tuple)):
        return [_prune_empty(item) for item in value]
    return value


def _plain(value: Any) -> Any:
    if isinstance(value, RecordID):
        return str(value)
    if isinstance(value, dict):
        return {key: _plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(item) for item in value]
    return value


def _cut(text: str | None, limit: int) -> str | None:
    if not text:
        return None
    text = " ".join(str(text).split())
    return text if len(text) <= limit else text[: limit - 1] + "…"


_CAMEL_SPLITTERS = (
    re.compile(r"(?<=[a-zа-яё0-9])(?=[A-ZА-ЯЁ])"),
    # Acronym followed by a capitalized word ('HTTPСоединение', 'PDFОтчет')
    # or by a one-letter preposition + capitalized word ('XMLВФайл').
    re.compile(r"(?<=[A-ZА-ЯЁ]{2})(?=[A-ZА-ЯЁ][а-яё]|[А-ЯЁ][А-ЯЁ][а-яё])"),
    re.compile(r"(?<=[A-ZА-ЯЁ])(?=[A-ZА-ЯЁ][a-zа-яё])"),
)


def _camel_words(query: str) -> list[str]:
    """Split CamelCase names without breaking ASCII/Cyrillic acronyms.

    'ЗаписатьXMLВФайл' -> ['Записать', 'XML', 'В', 'Файл'],
    'ВСтрокуJSON' -> ['В', 'Строку', 'JSON'] (audit R119/N-1).
    """
    text = query or ""
    for pat in _CAMEL_SPLITTERS:
        text = pat.sub(" ", text)
    return [w for w in text.split() if w]


def _camel_split_example(parts: list[str], exact_fn) -> str | None:
    """Only offer a concrete split query when it is not an acronym puzzle.

    A split containing an acronym (JSON/XML/HTTP/МСК) or no known card word
    led the agent to a dead-end search('в строку j s o n') (audit R119/N-1).
    """
    if len(parts) < 2 or any(len(p) >= 2 and p.isupper() for p in parts):
        return None
    if len(parts) > 2 and not any(exact_fn(p) for p in parts):
        return None
    return " ".join(p.lower() for p in parts)


def _version_key(version: str) -> tuple[int, ...]:
    try:
        return tuple(int(part) for part in version.split("."))
    except (AttributeError, ValueError):
        return (9999,)


# Owners agents most often need when a bare member name is ambiguous. Without
# this, alphabetical order pushes ТаблицаЗначений.Колонки past a 20-item cap.
_COMMON_OWNERS: tuple[str, ...] = (
    "ТаблицаЗначений",
    "РезультатЗапроса",
    "ВременнаяТаблицаЗапроса",
    "ДеревоЗначений",
    "СхемаЗапроса",
    "Запрос",
    "Массив",
    "Структура",
    "Соответствие",
)


def _rank_candidates(
    rows: list[dict[str, Any]],
    *,
    primary: dict[str, Any] | None = None,
    limit: int = 20,
) -> tuple[list[dict[str, Any]], int]:
    """Deduplicated, predictively ordered owners for an ambiguous name.

    Shared by object() and graph(path): both tools must recommend the same
    target in the same order instead of silently choosing one by record id.
    """
    distinct: dict[str, dict[str, Any]] = {}
    for row in rows:
        if not isinstance(row, dict):
            continue
        name = str(row.get("name") or "")
        owner = str(row.get("type_name") or "")
        identity = str(row.get("canonical_id") or row.get("id") or "")
        # Template owners ('<Имя документа>') recur for every generated type.
        # Collapse them, but keep a count so the agent sees how many exist.
        template_key = re.sub(r"<[^>]+>", "<*>", owner)
        key = f"{name}|{template_key}" if "<*>" in template_key else (identity or f"{name}|{owner}")
        item = distinct.get(key)
        if item is None:
            item = {
                k: _plain(row.get(k))
                for k in ("id", "name", "kind", "type_name", "canonical_id", "versions")
                if row.get(k) is not None
            }
            item["count"] = 1
            distinct[key] = item
        else:
            item["count"] += 1

    primary_key = str(primary.get("canonical_id") or primary.get("id") or "") if primary else ""
    kind_priority = {
        "type": 0, "property": 1, "global_function": 1, "method": 2, "constructor": 3,
    }

    def _key(item: dict[str, Any]) -> tuple:
        owner = str(item.get("type_name") or "")
        try:
            common = _COMMON_OWNERS.index(owner)
        except ValueError:
            common = len(_COMMON_OWNERS)
        item_key = str(item.get("canonical_id") or item.get("id") or "")
        starts_latin = bool(re.match(r"^[A-Za-z]", owner))
        return (
            0 if primary_key and item_key == primary_key else 1,
            1 if "<" in owner else 0,
            common,
            1 if starts_latin else 0,
            kind_priority.get(str(item.get("kind")), 4),
            owner.lower(),
            str(item.get("name") or "").lower(),
        )

    ranked = sorted(distinct.values(), key=_key)
    return ranked[:limit], len(distinct)


def _dedup_params(params: list[dict[str, Any]] | None, *, compact: bool = False) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    seen: set[str] = set()
    for p in (params or []):
        if not isinstance(p, dict):
            continue
        name = str(p.get("name") or "").strip()
        ptype = p.get("type") or []
        if isinstance(ptype, list):
            ptype_key = "|".join(str(x) for x in ptype)
        else:
            ptype_key = str(ptype)
        key = f"{name.lower()}|{ptype_key}|{bool(p.get('optional'))}|{p.get('default') or ''}"
        if key in seen:
            continue
        seen.add(key)
        if compact:
            item = {"name": name, "type": ptype}
            if p.get("optional"):
                item["optional"] = True
        else:
            item = {
                "name": name,
                "type": ptype,
                "optional": bool(p.get("optional")),
            }
            if p.get("default") is not None:
                item["default"] = p.get("default")
            if p.get("description"):
                item["description"] = p.get("description")
        out.append(item)
    return out


_READ_ONLY_STARTS = {"select", "info", "show", "return"}
_MUTATIONS = {
    "insert",
    "update",
    "upsert",
    "delete",
    "create",
    "define",
    "remove",
    "relate",
    "alter",
    "drop",
    "merge",
    "rebuild",
    "kill",
    "begin",
    "commit",
    "cancel",
    "live",
    "use",
    "access",
    "option",
    "sleep",
}
_SIDE_EFFECT_PREFIXES = ("http::", "surreal::", "surreal:")
_STRINGS = (
    re.compile(r"'(?:[^'\\]|\\.)*'", re.S),
    re.compile(r'"(?:[^"\\]|\\.)*"', re.S),
    re.compile(r"`(?:[^`\\]|\\.)*`", re.S),
)
_COMMENTS = (
    # Block comments MUST come before line comments: 'http://' inside /* ... */
    # contains '//', and a line pattern running first would eat through '*/'
    # to end-of-line, silently dropping WHERE/LIMIT/GROUP BY (audit R144/H-1).
    re.compile(r"/\*.*?\*/", re.S),
    re.compile(r"--[^\n]*"),
    re.compile(r"//[^\n]*"),
    # '#'-comments are accepted by the engine, so hiding forbidden words
    # behind them while the guard still sees them was inconsistent
    # (audit R72 / fb-f1050df83b50). Literals are stripped before comments.
    re.compile(r"#[^\n]*"),
)


def _strip_literals(query: str) -> str:
    # Single parser for both the read-only guard and query rewriting:
    # blank comments first (preserving string literals), then blank literals.
    text, _ = _blank_sql_comments(query)
    for pattern in _STRINGS:
        text = pattern.sub(" ", text)
    return text.lower()


def _blank_sql_comments(query: str) -> tuple[str, bool]:
    """Replace SQL comments with spaces, keeping string literals intact.

    fb-ebab5abf8d8f: the shape shims append text to the end of the query, and
    a trailing ``-- comment`` swallowed ``GROUP ALL`` — the engine then ran
    the un-aggregated query silently. A leading comment additionally blinded
    the aggregate-shape detectors. Offsets are preserved: literals are masked
    with same-length placeholders before comment spans are located.

    R144/H-1: block comments must be blanked before line comments. Otherwise a
    line marker inside a block comment (e.g. 'http://' contains '//') is matched
    on the original masked text and eats through '*/' to end-of-line, silently
    dropping the rest of the query (WHERE/LIMIT/GROUP BY).
    """
    masked = query
    for pattern in _STRINGS:
        masked = pattern.sub(lambda m: "\x00" * len(m.group(0)), masked)
    chars = list(query)
    masked_chars = list(masked)
    changed = False
    # Block comments first, then line comments; update masked view so line
    # markers inside an already-blanked block cannot match.
    for pattern in _COMMENTS:
        masked_now = "".join(masked_chars)
        for m in pattern.finditer(masked_now):
            for pos in range(m.start(), m.end()):
                if chars[pos] != "\n":
                    chars[pos] = " "
                    masked_chars[pos] = " "
            changed = True
    return "".join(chars), changed


def ensure_read_only(query: str) -> str:
    """Reject anything that can change the database or reach the network.

    The MCP ``sql`` tool is advertised as read-only, so the check must hold for
    multi-statement scripts and for mutations hidden inside subqueries, not just
    for the first word of the query.
    """
    text = (query or "").strip()
    if not text:
        raise ValueError("Пустой SQL-запрос. Передайте один read-only запрос (SELECT/INFO/SHOW/RETURN).")
    body = text[:-1].rstrip() if text.endswith(";") else text
    script = _strip_literals(body).strip()
    # Check semicolons after stripping string literals/comments to avoid false positives.
    if ";" in _strip_literals(body):
        raise ValueError("Разрешён только один read-only запрос (SELECT/INFO/SHOW/RETURN) без нескольких операторов.")
    # R91 / fb-7c879457609b: 'RETURN(SELECT ...)' (no space) died on the
    # first-word check because the leading token glued to the paren. Take
    # the leading identifier letters; mutations stay banned by the keyword
    # scan over the whole script below.
    _m_first = re.match(r"[A-Za-z]+", script) if script else None
    first = _m_first.group(0) if _m_first else ""
    if first not in _READ_ONLY_STARTS:
        # R141/F-2: real mutation keywords must get the same clear read-only
        # error as UPDATE/INSERT/..., not a misleading "typo -> SELECT" hint.
        if first.lower() in _MUTATIONS:
            raise ValueError(
                f"Операция '{first.upper()}' запрещена: sql() принимает только read-only "
                "запросы (SELECT/INFO/SHOW/RETURN). Для изменений данных используйте "
                "сборку/администрирование, а не MCP sql."
            )
        import difflib
        close = difflib.get_close_matches(first.lower(), [x.lower() for x in _READ_ONLY_STARTS], n=1, cutoff=0.6)
        if close and first:
            raise ValueError(
                f"Неизвестная операция '{first}'. Возможно, опечатка: используйте {close[0].upper()}. "
                "Разрешены только read-only запросы: SELECT/INFO/SHOW/RETURN."
            )
        raise ValueError("Разрешены только read-only запросы: SELECT/INFO/SHOW/RETURN.")
    words = set(re.findall(r"[a-z_][a-z0-9_]*", script))
    forbidden = sorted(words & _MUTATIONS)
    if forbidden:
        raise ValueError("Запрос не read-only: обнаружены запрещённые операции: " + ", ".join(forbidden))
    for prefix in _SIDE_EFFECT_PREFIXES:
        if prefix in script:
            raise ValueError(f"Запрос не read-only: вызовы {prefix} запрещены.")
    return text


@dataclass
class Hit:
    id: str
    score: float = 0.0
    sources: dict[str, float] | None = None


def _rank_boost_promotion(query: str, rows: list[dict[str, Any]]) -> dict[str, Any] | None:
    """Explain a rank1 boost that outranks a better cross-encoder candidate.

    R180/N-1: intent/name boost can crown a card before _fill_shown_rerank
    attaches its real (lower) score post-ranking. Audit R181 observed the same
    inversion for exact-name boost ('DoMessageBox' -> Предупреждение 0.0033
    above Отправитель 1.0); report the actual reason instead of leaving only
    rank_over_score. Scores and order are never changed here.
    """
    if len(rows) < 2:
        return None
    r0, r1 = rows[0], rows[1]
    src0, src1 = r0.get("sources") or {}, r1.get("sources") or {}
    rr0, rr1 = src0.get("rerank"), src1.get("rerank")
    if rr0 is None or rr1 is None:
        return None
    rr0, rr1 = float(rr0), float(rr1)
    if rr1 - rr0 < 0.25 or rr0 >= 0.90:
        return None
    exact_like = any(k in src0 for k in ("exact", "aka", "synonym"))
    if not exact_like and " " not in str(query or ""):
        return None
    if not exact_like:
        reason = "intent_boost_unscored_at_sort"
        note = (
            "rank1 был поднят по имени/интенту до оценки cross-encoder "
            "(во время сортировки оценки не было); после пост-ранжирования "
            "его rerank ниже, чем у rank2. Проверьте rank2 через object()/search()."
        )
    elif (
        "exact" in src0
        and "aka" not in src0
        and "synonym" not in src0
        and rr0 < 0.05
        and rr1 >= 0.90
    ):
        reason = "exact_name_boost_over_cross_encoder"
        note = (
            "rank1 был поднят по точному совпадению имени до оценки cross-encoder "
            "(во время сортировки оценки не было); после пост-ранжирования его "
            "rerank существенно ниже, чем у rank2. Проверьте rank2 через "
            "object()/search()."
        )
    else:
        return None
    return {
        "name": r0.get("name"),
        "reason": reason,
        "previous_top": r1.get("name"),
        "rerank": round(rr0, 4),
        "previous_top_rerank": round(rr1, 4),
        "note": note,
    }


def _correction_took(
    corr_took: dict[str, Any], corr_ms: float, *, includes_answer: bool
) -> dict[str, Any]:
    """Merge correction-phase timing without double-counting the trial search.

    When the trial _search_impl ran inside the correction window, its own
    took_ms.total is already included in corr_ms (audit R146/M-1,
    fb-7dc6c99b48a3). Only probing time beyond the trial's own total belongs
    in 'suggest', and total is the max of the two.
    """
    out = dict(corr_took)
    inner_total = float(out.get("total") or 0.0)
    old_suggest = float(out.get("suggest") or 0.0)
    if includes_answer:
        out["suggest"] = round(max(old_suggest, max(0.0, corr_ms - inner_total)), 1)
        out["total"] = round(max(inner_total, corr_ms), 1)
    else:
        out["suggest"] = round(old_suggest + corr_ms, 1)
        out["total"] = round(inner_total + corr_ms, 1)
    return out


def _unscored_should_yield(rerank_value: Any, rr_best: float | None, rr_count: int) -> bool:
    """R147/O-2: an unscored hit yields to a scored cross-encoder pool.

    When >=3 candidates carry rerank scores, an UNSCORED hit must not leapfrog
    strong rerank hits just because its name/owner repeats query words
    ('Закрыть'@ЗаписьДанных above 'БлокироватьДляИзменения' rr=1.0).
    A cold/partial backend with <3 scores keeps the documented lexical tiers.
    """
    return rerank_value is None and rr_best is not None and rr_count >= 3


class Searcher:
    """Owns the database handle, the sidecar and the embedding client."""

    # Corpus term prefixes for the junk gate; None = not built yet. Instances
    # built via object.__new__ in tests get this default transparently.
    _vocab: list[str] | None = None
    _vocab_names: list[str] | None = None
    _vocab_prefix: dict[str, list[str]] | None = None
    _exact_lower: dict[str, list[str]] | None = None
    _card_kind_lower: dict[str, None] | None = None
    _english_lower: dict[str, list[str]] | None = None
    _keys_lower: dict[str, list[str]] | None = None
    _aka_lower: dict[str, list[str]] | None = None
    _type_names_cache: list[str] | None = None
    _type_names_camel_cache: list[str] | None = None

    def __init__(
        self,
        db_path: str | Path,
        sidecar_path: str | Path,
        *,
        embed_url: str | None = None,
        rerank: bool = True,
        limit_pool: int = 400,
        rerank_pool: int = 10,
    ) -> None:
        self.db_path = Path(db_path)
        self.db = connect(self.db_path)
        self.sidecar = Sidecar(sidecar_path)
        # Interactive serving must not wait minutes on a contended embedding
        # service. Bulk builds keep the permissive EmbeddingService defaults;
        # search degrades to lexical/RRF with an explicit note instead (audit finding).
        # R141/F-1: a single heavy query can block the MCP worker thread for long
        # enough that clients time out and retry, piling up behind the same path.
        # The external backend is fast when healthy (3-6 ms) and slow only when
        # degraded; keep the per-request wait short (4 s) and never retry read
        # timeouts, so a bad backend degrades honestly instead of wedging search.
        self.embed = (
            EmbeddingService(embed_url, timeout=4.0, retries=1) if embed_url else None
        )
        self.rerank_enabled = rerank
        # Last result of the background keep-warm probe (see start_keepalive).
        self.keepalive_state: dict[str, Any] | None = None
        self._keepalive_stop: threading.Event | None = None
        self.limit_pool = limit_pool
        self.rerank_pool = rerank_pool
        self.manifest = read_manifest(self.db) or {}
        self.versions: list[str] = [
            item["version"] for item in self.manifest.get("versions") or []
        ]
        # Concurrency model (docs/audit/plan-log.md §22, «Модель параллелизма»):
        # _cache_lock guards only the small in-memory caches (microsecond sections);
        # _db_lock serializes round-trips of the single shared SurrealKV connection
        # (a second connection to the same path cannot be opened). Embedding/rerank
        # HTTP calls and CPU-heavy fusion/group work run outside both locks, so a
        # slow vector search never blocks sql()/object()/graph().
        self._cache_lock = threading.RLock()
        self._db_lock = threading.RLock()
        self._neighbors_cache: dict[tuple[str, str, str, int], dict[str, Any]] = {}
        self._card_keys = [key for key in self.sidecar.keys if not key.startswith("r")]
        self.synonyms = self._load_synonyms()
        self._miss_cache: dict[str, dict[str, Any]] = {}
        self._positive_cache: dict[str, dict[str, Any]] = {}
        self._object_cache: dict[tuple[str, str | None], dict[str, Any]] = {}
        self._edges_cache: dict[tuple[str, int, str | None], dict[str, Any]] = {}
        # R104/F1: same-name peer identities are static for a given corpus;
        # cache the (name, kind, type_name) slice so a search with many hits
        # does not rescan 44k cards on every result group.
        self._identity_gap_cache: dict[str, list[tuple[str, Any, str, list[str]]]] = {}
        # R105/M1: corpus is immutable per process; memoize exact name
        # resolution and near-miss suggestions so repeated negative lookups
        # inside search() overhead do not re-scan 44k cards.
        self._find_object_cache: dict[tuple[str, str | None], list[dict[str, Any]]] = {}
        # Audit R156/D-1 (fb-79be303b8457): parameterized owner names behind
        # has_method/has_property edges are all cards with '<' in the name.
        # One cached card query replaces two ~1-2 s cold full-edge scans in
        # object()'s template_hint branch.
        self._param_card_names: set[str] | None = None
        self._suggest_cache: dict[tuple[str, int], list[str]] = {}
        # R203/C: per-query memo for the pure picture-enumeration probe
        # (corpus immutable per process, so the verdict never changes).
        # value: (is_pure_enumeration, token identity names, token exact ids)
        # — audit R205/MAJOR-1
        self._pure_pic_memo: dict[str, tuple[bool, tuple[str, ...], tuple[str, ...]]] = {}
        # Audit R206/MAJOR-1: canonical_id -> ALL compact state cards of the
        # identity, so a search() group can show the same states/changed as
        # object() even when the corpus hit only one of its states. The corpus
        # is immutable per process; capped like _suggest_cache.
        self._identity_states_memo: dict[str, list[dict[str, Any]]] = {}
        # Warm the corpus vocabulary at startup: otherwise the first prose
        # query pays ~0.6 s to build it, which looks like a latency spike.
        try:
            self._vocab_tokens()
            # R107/N2: keep the (lowercase + CamelCase) type-name lists warm so
            # the first prose query does not pay ~125 ms for a cold type scan.
            self._type_names()
            self._type_names_camel()
        except Exception as exc:  # pragma: no cover - warm-up is optional
            log.debug("vocab warm-up failed: %s", exc)

    # -- lifecycle -------------------------------------------------------
    def close(self) -> None:
        stop = getattr(self, "_keepalive_stop", None)
        if stop is not None:
            stop.set()
        with self._db_lock:
            self.db.close()
        if self.embed is not None:
            self.embed.close()

    def warmup(self) -> dict[str, bool]:
        """Heat the embedding/cross-encoder services before the first request.

        The first real search hit a cold cross-encoder, came back with
        degraded=['rerank'] and a different order than the immediate repeat —
        result order must not depend on request number (audit R56 /
        fb-3cd53a16d130). Best-effort: an unreachable service stays degraded
        honestly at query time.
        """
        done = {"embedding": False, "rerank": False}
        # R85 / fb-496ae7f45def: the first real FTS/trigram query after start
        # paid 51 s of index page-in (took_ms.collect_detail.fts=51190) —
        # neither latency nor result order may depend on the request number,
        # so two cheap searches heat every DB channel before the first call.
        # Best-effort: a failing probe leaves query-time behaviour unchanged.
        try:
            self.search("таблица значений", limit=3)
            self.search("Копировать", kind="method", limit=3)
            # Audit R154/N-6: the first object('Число') after startup paid ~3 s
            # of cold page-in on the _find_object SQL (repeat: 0-3 ms). Heat
            # that query path at startup so the first user call is not a spike.
            # Best-effort: any failure here leaves query-time behaviour unchanged.
            self.object("Число")
            # The backends answer instantly only for cache-hit words — the old
            # "разогрев" pair hit their caches while an uncached word still
            # cold-loaded the inference path for 52-90 s (observed httpx waits
            # of 88 s encode + 78 s rerank). One dictionary-missing nonce word
            # forces the real cold path (trigram miss, encode miss, rerank
            # miss) to be paid here, never on request #1.
            self.search(f"хзпрогрев{format(int(time.time()), 'x')}", limit=1)
            self._parameterized_card_names()
            # Audit R161/N-6: object() typo/alias branches call _suggest(),
            # whose 20 near-name DB-trigram queries paid ~0.4-1.0 s on the
            # first miss after startup (page-in of the name index). Heat that
            # path once here; best-effort, no response text changes.
            self._suggest("ПолучитьФормуу")
            # Audit R162/N-4: the first dotted-fuzzy object() correction
            # (_correct_dotted_path -> _exact_member_under, plus _suggest on
            # the dotted name) paid ~0.5-0.8 s of cold page-in on the trigram
            # and syntax indexes. Heat that path once here too; best-effort,
            # no response text changes.
            self._suggest("Массив.Дабавить")
            self._correct_dotted_path("Масссив", "Дабавить")
        except Exception as exc:  # pragma: no cover - external services
            log.debug("warmup search probes failed: %s", exc)
        if self.embed is None:
            return done
        if self.rerank_enabled:
            for attempt in range(3):
                try:
                    scores = self.embed.rerank(
                        "разогрев", [("warmup:card", "разогрев кросс-энкодера")]
                    )
                    if scores:
                        done["rerank"] = True
                        break
                except Exception as exc:  # pragma: no cover - external service
                    log.warning("warmup rerank attempt %d: %s", attempt + 1, exc)
                time.sleep(1.0)
        for attempt in range(3):
            try:
                if self.embed.encode_hybrid(["разогрев"], batch_size=1):
                    done["embedding"] = True
                    break
            except Exception as exc:  # pragma: no cover - external service
                log.warning("warmup embedding attempt %d: %s", attempt + 1, exc)
            time.sleep(1.0)
        # R203/A2: /encode_colbert is a separate backend route; warming only
        # encode_hybrid left the first colbert query of a restart paying the
        # cold inference path. Same best-effort pattern; the return contract
        # (embedding/rerank keys) is unchanged.
        if hasattr(self.embed, "encode_colbert"):
            for attempt in range(3):
                try:
                    if self.embed.encode_colbert(
                        ["разогрев"], batch_size=1, max_length=128
                    ):
                        break
                except Exception as exc:  # pragma: no cover - external service
                    log.warning("warmup colbert attempt %d: %s", attempt + 1, exc)
                time.sleep(1.0)
        return done

    def start_keepalive(self, interval: float = 15.0) -> None:
        """Keep the external embedding/rerank backend warm between requests.

        The backend answers in 3-6 ms when warm and stalls to seconds (and to
        our 3 s timeout) after it has cooled; those stalls land on the agent's
        call as a degraded answer. A tiny best-effort probe right at startup
        and then every 'interval' seconds keeps the inference path hot and
        records what the backend
        actually said in keepalive_state (surfaced by help://stats). Nothing
        here changes ranking or masks degradation: query-time calls are still
        made per request and marked as before.
        """
        if self.embed is None or interval <= 0:
            return
        self._keepalive_stop = threading.Event()
        threading.Thread(
            target=self._keepalive_loop, args=(interval,), daemon=True, name="keepalive"
        ).start()

    def _keepalive_probe(self) -> None:
        nonce = "прогрев" + format(int(time.time()), "x")
        state: dict[str, Any] = {}
        for phase, call in (
            ("embedding", lambda: self.embed.encode_hybrid([nonce], batch_size=1)),
            (
                "colbert",
                (
                    lambda: self.embed.encode_colbert(
                        [nonce], batch_size=1, max_length=128
                    )
                    if hasattr(self.embed, "encode_colbert")
                    else None
                ),
            ),
            (
                "rerank",
                (
                    lambda: self.embed.rerank(nonce, [("keepalive:card", nonce)])
                    if self.rerank_enabled
                    else None
                ),
            ),
        ):
            if call is None:
                continue
            t0 = time.perf_counter()
            try:
                call()
                state[phase + "_ok"] = True
            except Exception as exc:  # pragma: no cover - external service
                state[phase + "_ok"] = False
                state[phase + "_error"] = type(exc).__name__ + ": " + str(exc)[:120]
            state[phase + "_ms"] = round((time.perf_counter() - t0) * 1000, 1)
        state["checked_at"] = time.strftime("%Y-%m-%dT%H:%M:%S")
        prev = self.keepalive_state or {}
        state["checks"] = int(prev.get("checks") or 0) + 1
        state["failures"] = int(prev.get("failures") or 0) + sum(
            1 for k, v in state.items() if k.endswith("_ok") and v is False
        )
        self.keepalive_state = state

    def _keepalive_loop(self, interval: float) -> None:
        stop = getattr(self, "_keepalive_stop", None)
        if stop is None:
            return
        # R203/A1 (leader F5): the first probe runs BEFORE the first wait, so
        # keepalive_state exists by the time the first real query arrives after
        # a restart — previously it appeared only after one full interval.
        while True:
            try:
                self._keepalive_probe()
            except Exception as exc:  # pragma: no cover - external service
                log.debug("keepalive probe failed: %s", exc)
            if stop.wait(interval):
                break

    def stats(self) -> dict[str, Any]:
        with self._db_lock:
            raw = stats(self.db)
        result = _plain(raw)
        # R99 P2: cards/edges are version-state rows; expose unique object count
        # and an explicit caveat so agents don't overestimate object totals.
        try:
            rows = self._execute(
                "SELECT count() AS n FROM (SELECT VALUE canonical_id FROM card GROUP BY canonical_id) GROUP ALL"
            )
            row = (rows[0][0] if rows and rows[0] else {}) if isinstance(rows, list) else {}
            unique = row.get('n') if isinstance(row, dict) else None
            if unique is not None:
                result['unique_objects'] = int(unique)
                result['cards_note'] = (
                    "cards/relations считают строки-состояния по версиям (один canonical_id может иметь несколько состояний); "
                    f"уникальных объектов (canonical_id): {int(unique)}."
                )
        except Exception as exc:  # pragma: no cover - best effort
            log.debug("stats unique_objects: %s", exc)
        return result

    def _execute(self, query: str, params: dict[str, Any] | None = None) -> Any:
        # Shared path for every SurrealKV query this class issues: holds _db_lock
        # strictly for the round-trip, never across embedding/rerank network calls
        # or CPU work. All MCP worker threads share one connection (opening a
        # second one to the same path is impossible), and serialized round-trips
        # keep it consistent.
        return execute(self.db, query, params, lock=self._db_lock)

    def _load_synonyms(self) -> dict[str, list[str]]:
        """Russian <-> English pairs from the corpus, for query expansion."""
        try:
            rows = self._execute("SELECT term, expansion FROM synonym")
        except Exception as exc:
            log.debug("synonyms: %s", exc)
            return {}
        return {
            row["term"]: row["expansion"]
            for row in (rows[0] if rows else [])
            if row.get("term") and row.get("expansion")
        }

    # -- query encoding --------------------------------------------------
    def _query_vectors(self, text: str) -> dict[str, Any]:
        if self.embed is None:
            return {}
        started = time.perf_counter()
        # R112/M-4: one search can wait for the external backend up to three
        # times (hybrid, ColBERT, rerank). When a caller sees a multi-second
        # answer, 'which round trip waited' has to be answerable from the
        # response, and a cold backend must not cost three full timeouts: a
        # slow hybrid call skips the optional ColBERT round trip.
        backend_calls: dict[str, Any] = {}
        try:
            t_hybrid = time.perf_counter()
            hybrid = self.embed.encode_hybrid([text], batch_size=1)[0]
            backend_calls["encode_hybrid_ms"] = round(
                (time.perf_counter() - t_hybrid) * 1000, 1
            )
            vectors: dict[str, Any] = {
                "dense": hybrid.dense,
                "sparse": (hybrid.sparse_indices, hybrid.sparse_values),
            }
            _left = self.embed.budget_left() if hasattr(self.embed, "budget_left") else None
            if backend_calls["encode_hybrid_ms"] > 1500 or (_left is not None and _left <= 0):
                backend_calls["encode_colbert_ms"] = "skipped:cold_backend"
            else:
                try:
                    t_colbert = time.perf_counter()
                    colbert = self.embed.encode_colbert([text], batch_size=1, max_length=128)[0]
                    vectors["colbert"] = colbert.tokens
                    backend_calls["encode_colbert_ms"] = round(
                        (time.perf_counter() - t_colbert) * 1000, 1
                    )
                except Exception as exc:  # ColBERT is an enhancement, not a dependency
                    backend_calls["encode_colbert_ms"] = round(
                        (time.perf_counter() - t_colbert) * 1000, 1
                    )
                    log.warning("colbert query encoding failed: %s", exc)
            vectors["_ms"] = round((time.perf_counter() - started) * 1000, 1)
            vectors["_backend_calls"] = backend_calls
            return vectors
        except Exception as exc:
            log.warning("query embedding failed: %s", exc)
            backend_calls["error"] = type(exc).__name__
            # Signal degradation instead of silently returning a weaker answer.
            return {
                "_degraded": "embedding_service",
                "_ms": round((time.perf_counter() - started) * 1000, 1),
                "_backend_calls": backend_calls,
            }

    # -- individual channels --------------------------------------------
    def _exact(self, query: str) -> list[str]:
        # Indexed equality probes (card_name / card_keys / card_english) plus an
        # in-memory case-insensitive name map. One OR with string::lowercase(name)
        # used to cover all four, but the function term disabled index usage and
        # made every exact lookup a ~0.9 s full scan (measured on the 3-version
        # corpus); case-folding semantics are unchanged.
        ql = query.lower()
        found: list[str] = []
        seen: set[str] = set()
        if (
            self._exact_lower is not None
            and self._english_lower is not None
            and self._keys_lower is not None
            and self._aka_lower is not None
        ):
            # Warm in-memory maps replace three SQL probes: on a cold cache they
            # cost ~0.1 s per search (external audit latency finding).
            for mapping in (self._exact_lower, self._keys_lower, self._english_lower, self._aka_lower):
                for rid in mapping.get(ql, []):
                    if rid not in seen:
                        seen.add(rid)
                        found.append(rid)
            return found[:40]
        for sql, params in (
            ("SELECT id FROM card WHERE name = $q LIMIT 40", {"q": query}),
            ("SELECT id FROM card WHERE $ql IN keys LIMIT 40", {"ql": ql}),
            ("SELECT id FROM card WHERE english_name = $q LIMIT 40", {"q": query}),
        ):
            rows = self._execute(sql, params)
            for row in rows[0] if rows else []:
                rid = str(row["id"])
                if rid not in seen:
                    seen.add(rid)
                    found.append(rid)
        if self._exact_lower is None:
            self._vocab_tokens()
        for rid in (self._exact_lower or {}).get(ql, []):
            if rid not in seen:
                seen.add(rid)
                found.append(rid)
        return found[:40]

    def _synonym_ids(self, query: str) -> list[str]:
        """Exact hits under the other language of the same name."""
        key = " ".join(query.lower().replace("ё", "е").split())
        expansions = self.synonyms.get(key) or []
        found: list[str] = []
        for expansion in expansions[:4]:
            found.extend(self._exact(expansion))
        return list(dict.fromkeys(found))

    def _fts(self, field: str, index: str, query: str, limit: int = 60) -> list[str]:
        # R179/N-1: SurrealDB cannot push a bound $q into some FULLTEXT indexes
        # (card_trigram_fts, card_words_fts) and falls back to scoring the whole
        # card table — 'data' took 3.1 s via $q versus 9.6 ms via a SQL literal
        # with the same result set. Escape and inline the term instead.
        q_lit = "'" + str(query).replace("\\", "\\\\").replace("'", "\\'") + "'"
        rows = self._execute(
            f"SELECT id, search::score(1) AS score FROM card "
            f"WHERE {field} @1@ {q_lit} ORDER BY score DESC LIMIT {int(limit)}",
        )
        return [str(row["id"]) for row in (rows[0] if rows else [])]

    def _dense(self, field: str, vector: list[float], limit: int = 80) -> list[str]:
        rows = self._execute(
            f"SELECT id FROM card WHERE {field} <|{int(limit)},200|> $v",
            {"v": vector},
        )
        return [str(row["id"]) for row in (rows[0] if rows else [])]

    def _dense_rows(self, field: str, vector: list[float], limit: int = 80) -> list[dict[str, Any]]:
        rows = self._execute(
            f"SELECT id, vector::distance::knn() AS distance FROM card WHERE {field} <|{int(limit)},200|> $v",
            {"v": vector},
        )
        return [_plain(row) for row in (rows[0] if rows else []) if isinstance(row, dict)]

    def _sparse(self, indices: list[int], values: list[float], limit: int = 120) -> list[str]:
        scores = self.sidecar.sparse_scores(indices, values)
        cards = []
        for record, score in scores.items():
            if not 0 <= record < len(self.sidecar.keys):
                continue
            key = self.sidecar.keys[record]
            if key.startswith("r"):
                continue
            cards.append((score, key if key.startswith("card:") else f"card:{key}"))
        cards.sort(reverse=True)
        return [key for _, key in cards[:limit]]

    def _edge_channels(self, query: str, vector: list[float] | None) -> list[str]:
        """Search the edges themselves: the relation is a first-class object."""
        found: list[str] = []
        if vector:
            # Vector KNN over all ten edge tables is the largest cold-start cost
            # in `collect`. These six relations carry the semantic load; the rest
            # still participate through the text channel below.
            for table in _EDGE_VECTOR_TABLES:
                try:
                    rows = self._execute(
                        f"SELECT in FROM {table} WHERE embedding <|12,200|> $v",
                        {"v": vector},
                    )
                    found.extend(str(row["in"]) for row in (rows[0] if rows else []))
                except Exception as exc:
                    log.debug("edge vector channel %s: %s", table, exc)
        for table in RELATION_TABLES:
            try:
                rows = self._execute(
                    f"SELECT in, search::score(1) AS score FROM {table} "
                    f"WHERE text @1@ $q ORDER BY score DESC LIMIT 20",
                    {"q": query},
                )
                found.extend(str(row["in"]) for row in (rows[0] if rows else []))
            except Exception as exc:
                log.debug("edge text channel %s: %s", table, exc)
        return found

    def _english_substring_ids(self, query: str) -> list[str]:
        """Weak cards whose english_name contains a bare Latin query token.

        FTS and trigram channels need a whole token or shared trigrams, so
        'messagebox' missed 'DoMessageBox' completely (audit R140/L-3).
        Only a single Latin token >=6 chars with no exact match qualifies,
        keeping this channel off normal prose and Russian queries.
        """
        tok = str(query or "").strip().lower()
        if not re.fullmatch(r"[a-z][a-z0-9_]{5,}", tok):
            return []
        if (self._english_lower or {}).get(tok):
            return []
        out: list[str] = []
        for en, rids in (self._english_lower or {}).items():
            if tok in en:
                out.extend(rids[:2])
        return list(dict.fromkeys(out))[:24]

    def _template_member_ids(self, name: str) -> list[str]:
        """Card IDs of parameterized-owner members whose syntax head is *name*.

        Their stored name is the literal placeholder '<Имя'; the real member
        name is recovered from syntax (audit R139/N-1). Warm map built once
        with _vocab_tokens(), so this is an O(1) lookup.
        """
        if self._syntax_head_lower is None:
            self._vocab_tokens()
        key = str(name or "").lower().replace("ё", "е")
        return list((self._syntax_head_lower or {}).get(key, []))[:40]

    # -- fusion ----------------------------------------------------------
    def _collect(
        self, query: str, *, version: str | None, force_lexical: bool = False
    ) -> tuple[dict[str, Hit], dict[str, Any]]:
        channels: dict[str, list[str]] = {}
        # force_lexical is an explicit diagnostic mode: external callers can
        # verify the honest degraded contract without breaking the service.
        vectors = (
            {"_forced_lexical": True, "_ms": 0.0}
            if force_lexical
            else self._query_vectors(query)
        )
        t1 = time.perf_counter()

        channels["exact"] = self._exact(query)
        # Bare exact member name of a parameterized owner ('НайтиПоНаименованию'
        # -> 'СправочникМенеджер.<Имя справочника>.НайтиПоНаименованию').
        # Kept as a separate channel so it never pollutes generic prose queries
        # with hundreds of template cards (audit R139/N-1).
        if query and not any(ch in query for ch in (" ", ".", "<", ">", "(")):
            channels["template_member"] = self._template_member_ids(query)
        # Renamed cards are findable by their old name (audit R45). The channel
        # is separate so the answer can mark the hit as an alias, not an exact name.
        if self._aka_lower is None:
            self._vocab_tokens()
        aka_key = query.lower().replace("ё", "е")
        channels["aka"] = list(dict.fromkeys(
            (self._aka_lower or {}).get(aka_key, [])
        ))[:40]
        channels["english_substr"] = self._english_substring_ids(query)
        channels["synonym"] = self._synonym_ids(query)
        channels["stem"] = self._stem_ids(query)
        t2 = time.perf_counter()
        channels["ident"] = self._fts("keys", "card_keys_fts", query)
        channels["words"] = self._fts("name_words", "card_words_fts", query)
        # R141/F-1: full-text search_text scoring on a very common short token
        # ("Тип", "Дата") can scan/score tens of thousands of matches and hold the
        # DB lock for tens of seconds, blocking the whole MCP server. For a single
        # bare token <= 4 chars ident/words/trigram/syntax/exact already cover name
        # lookup; skip the heavy prose channel. Longer/phrase queries keep it.
        q_tokens = re.findall(r"[A-Za-zА-Яа-я0-9_]+", query.lower().replace('ё', 'е'))
        heavy_text = (
            len(q_tokens) == 1
            and len(q_tokens[0]) <= 4
            and "." not in query
            and " " not in query.strip()
        )
        channels["text"] = [] if heavy_text else self._fts("search_text", "card_text", query)
        channels["syntax"] = self._fts("syntax", "card_syntax_fts", query)
        try:
            channels["trigram"] = self._fts("keys_trigram", "card_trigram_fts", query, limit=40)
        except Exception as exc:
            log.debug("trigram channel: %s", exc)
            channels["trigram"] = []
        channels["code"] = self._fts("code", "card_code", query, limit=30)
        t3 = time.perf_counter()
        if vectors.get("dense"):
            channels["dense"] = self._dense("embedding", vectors["dense"])
            channels["title"] = self._dense("title_embedding", vectors["dense"])
            t4 = time.perf_counter()
            channels["edges"] = self._edge_channels(query, vectors.get("dense"))
            t5 = time.perf_counter()
        else:
            t4 = t5 = t3
        if vectors.get("sparse"):
            channels["sparse"] = self._sparse(*vectors["sparse"])
        t6 = time.perf_counter()
        vectors["_collect_detail"] = {
            "exact_synonym": round((t2 - t1) * 1000, 1),
            "fts": round((t3 - t2) * 1000, 1),
            "dense": round((t4 - t3) * 1000, 1),
            "edges": round((t5 - t4) * 1000, 1),
            "sparse": round((t6 - t5) * 1000, 1),
            # Which external round trips this answer waited for (R112/M-4).
            **(vectors.get("_backend_calls") or {}),
        }

        hits: dict[str, Hit] = {}
        for channel, ids in channels.items():
            weight = WEIGHTS.get(channel, 0.5)
            for rank, record in enumerate(dict.fromkeys(ids)):
                if not record.startswith("card:"):
                    continue
                hit = hits.setdefault(record, Hit(record))
                hit.sources = hit.sources or {}
                hit.sources[channel] = weight / (RRF_K + rank)
                hit.score += weight / (RRF_K + rank)
        # Exact bare-name hits on parameterized-owner members must survive to
        # the intent-aware ranker, which pins exact names above semantic noise
        # (audit R139/N-1). Only the exact template_member channel gets this
        # floor; general FTS/dense traffic is untouched.
        for record in dict.fromkeys(channels.get("template_member") or []):
            hit = hits.get(record)
            if hit is not None:
                hit.score = max(hit.score, 0.55)
        return hits, vectors

    def _in_version(self, row: dict[str, Any], version: str | None) -> bool:
        if not version:
            return True
        return version in (row.get("versions") or [row.get("version")])

    def _apply_colbert(self, query_tokens: list[list[float]], hits: dict[str, Hit]) -> None:
        pool = sorted(hits.values(), key=lambda hit: -hit.score)[:150]
        wanted: dict[int, str] = {}
        for hit in pool:
            record = self.sidecar.index.get(hit.id)
            if record is not None:
                wanted[record] = hit.id
        if not wanted:
            return
        scores = self.sidecar.maxsim(query_tokens, wanted)
        top = max(scores.values(), default=0.0) or 1.0
        for record, score in scores.items():
            hit = hits.get(wanted[record])
            if hit is not None:
                hit.sources = hit.sources or {}
                hit.sources["colbert"] = score / top
        # blend: keep RRF ordering but let late interaction reorder the head
        ordered = sorted(hits.values(), key=lambda hit: -hit.score)
        peak = ordered[0].score if ordered else 1.0
        for hit in pool:
            colbert = (hit.sources or {}).get("colbert", 0.0)
            hit.score = 0.55 * (hit.score / peak) + 0.45 * colbert

    def _graph_boost(self, hits: dict[str, Hit], version: str | None = None) -> None:
        """Boost neighbours of the top hits, never reviving another version (§1.2)."""
        seeds = sorted(hits.values(), key=lambda hit: -hit.score)[:5]
        if not seeds:
            return
        def _neighbours(value: Any) -> list[Any]:
            # _execute() yields one result per statement: a dict with "out".
            # Some SDK versions wrap it in a list; edge targets are RecordID or
            # {id: ...} maps. Handle every observed shape instead of silently
            # iterating over dictionary keys.
            if isinstance(value, RecordID):
                return [value]
            if isinstance(value, dict):
                return list(value.get("out") or [])
            if isinstance(value, (list, tuple)):
                found: list[Any] = []
                for item in value:
                    found.extend(_neighbours(item))
                return found
            return []

        lookup: dict[str, Hit] = {}
        for seed in seeds:
            try:
                rows = self._execute(
                    "SELECT ->?->? AS out FROM ONLY $id",
                    {"id": RecordID("card", seed.id.split(":", 1)[1])},
                )
                for item in _neighbours(rows):
                    if isinstance(item, RecordID):
                        lookup[str(item)] = seed
                    elif isinstance(item, dict) and item.get("id"):
                        lookup[str(item["id"])] = seed
            except Exception as exc:
                log.debug("graph boost: %s", exc)
        if not lookup:
            return
        if version:
            # Channel candidates were filtered before this stage; apply the same
            # rule to candidates introduced by the graph so version=... remains
            # a contract of the whole search, not of one channel (§1.2).
            rows = self._load_cards(lookup.keys())
            lookup = {
                record: seed
                for record, seed in lookup.items()
                if record in rows and self._in_version(rows[record], version)
            }
        peak = max((hit.score for hit in hits.values()), default=1.0) or 1.0
        for record, seed in lookup.items():
            hit = hits.setdefault(record, Hit(record))
            hit.score += 0.12 * (seed.score / peak)
            hit.sources = hit.sources or {}
            hit.sources["graph"] = round(0.12 * seed.score / peak, 6)

    @staticmethod
    def _mark_rank_over_score(payload: dict[str, Any]) -> None:
        """Recompute rank_over_score after any wrapper-side result reorder.

        _search_impl computes the flag on its own pre-promotion window; concept
        promotion in search() can later move a lower-scored card to rank1
        (audit R140/M-1: 'формат даты вывода', limit=8).
        """
        shown = payload.get("results") or []
        inverted = any(
            float(a.get("score") or 0.0) < float(b.get("score") or 0.0)
            for i, a in enumerate(shown)
            for b in shown[i + 1 :]
        )
        if inverted:
            payload["rank_over_score"] = True
        else:
            payload.pop("rank_over_score", None)

    # Audit R200/D: score=1.0 is reserved for answers whose top card repeats the
    # requested name; semantic winners are normalized below the ceiling.
    _IDENTITY_CEILING = 0.99
    # Audit R212/M-1: per-thread nesting of public search passes; only the
    # outermost one receives the deterministic 1.0 (see _ensure_weak_note).
    _answer_depth = threading.local()

    @staticmethod
    def _is_identity_top(row: dict[str, Any], query: str) -> bool:
        """True when the top card IS the requested name (audit R200/D/R201/N-2).

        Either the answer reached it through a name channel (exact/aka/synonym)
        or the card's own name repeats a whole token of a short, name-like
        query: at most two content words, with function words excluded the way
        the rest of this module counts them (short words and «which/however»
        stopwords are never content). The long-question homonym stays outside
        ('выборка из регистра сведений за период' -> 'Период' is not the
        requested name). Audit R212/M-1: extracted from _cap_semantic_ceiling
        so the deterministic 1.0 in _ensure_weak_note judges the same rule.
        """
        srcs = row.get("sources") or {}
        if {"exact", "aka", "synonym"} & set(srcs):
            return True
        lowered = str(query or "").lower().replace("ё", "е")
        tokens = set(re.findall(r"[A-Za-zА-Яа-я0-9_]+", lowered))
        content_words = {
            tok
            for tok in tokens
            if (len(tok) >= 4 and tok not in _CONCEPT_STOPWORDS)
            or (tok.isascii() and len(tok) >= 3 and tok not in _EN_STOPWORDS)
        }
        whole = str(query or "").strip().lower().replace("ё", "е")
        nm = str(row.get("name") or "").lower().replace("ё", "е")
        en = str(row.get("english_name") or "").lower().replace("ё", "е")
        if not nm or nm == whole:
            return bool(nm) and nm == whole
        return len(content_words) <= 2 and (nm in tokens or bool(en and en in tokens))

    @classmethod
    def _cap_semantic_ceiling(cls, payload: dict[str, Any], query: str) -> dict[str, Any]:
        """Keep score=1.0 meaning 'this is the name you asked for' (audit R200/D).

        RRF normalizes the winner of every answer to 1.0, so a purely semantic
        winner ('Книга записей добавить' -> 'Добавление', two of three words
        uncovered) read as a perfect match. Only an answer whose top card is
        the requested name (Searcher._is_identity_top) may reach the ceiling;
        other answers are rescaled by ONE factor, so rank order and score order
        stay identical (no new 'rank_over_score' inversion is born). Audit
        R212/M-1: the exemption here only skips the rescale; the promised
        score becomes exactly 1.0 for every identity winner in the finalizer
        _ensure_weak_note, so 'Массив' (0.968662) and 'Записать' (0.994922)
        no longer depend on who happened to own the RRF peak. Setting it last
        (after every score-gated weak branch has judged the honest value) also
        keeps those gates untouched — arming weak_answer at the cap position
        used to flip R85 ('get current date' lost its marker).

        Audit R201/N-2: repeating ONE token of a longer question is not repeating
        the requested name — 'выборка из регистра сведений за период' answered by
        the property 'Период' scored 1.0 while three of four content words were
        untouched. The whole-token exemption therefore needs a name-like query:
        at most two content words, with function words excluded the way the rest
        of this module counts them (short words and «which/however»-stopwords are
        never content).
        """
        rows = payload.get("results") or []
        if not rows:
            return payload
        if Searcher._is_identity_top(rows[0], query):
            return payload
        peak = max((float(row.get("score") or 0.0) for row in rows), default=0.0)
        if peak <= cls._IDENTITY_CEILING:
            return payload
        factor = cls._IDENTITY_CEILING / peak
        out = dict(payload)
        out["results"] = [
            dict(row, score=round(float(row.get("score") or 0.0) * factor, 6))
            for row in rows
        ]
        return out

    def _pure_picture_enumeration(self, query: str) -> bool:
        """True when a multi-name query is a pure enumeration of picture names.

        R203/C (leader F3): 'Печать ПечатьСразу Провести ПометитьНаУдаление
        УдалитьНепосредственно' consists only of exact standard-picture names;
        with the usual demotion every requested card sinks below the API noise
        and the picture hint never fires. When EVERY content token has exact
        hits and ALL those hits are picture-library rows, the query enumerates
        pictures, so the demotion lifts as in a picture context. A content
        token WITHOUT an exact hit fails _exact_picture_only and cancels the
        enumeration (audit R206/minor-1: 'НеПроводить …' has no card, so that
        query stays an ordinary demoted search). Memoized per query: the
        corpus is immutable for the process lifetime.
        """
        if _picture_context(query):
            return False
        memo = getattr(self, "_pure_pic_memo", None)
        if memo is None:
            memo = self._pure_pic_memo = {}
        key = str(query or "")
        if key not in memo:
            content = [norm for norm, _t in _picture_content_tokens(key)]
            pure = len(content) >= 2 and all(
                self._exact_picture_only(tok) for tok in content
            )
            # Audit R205/MAJOR-1: the same classification also names the token
            # identities (card names equal to the tokens, in query order) so
            # the head tier and the hint enumeration can list a requested
            # picture even when rerank pushed it outside the window.
            names: list[str] = []
            ids: list[str] = []
            if pure:
                for tok in content:
                    for cid in self._exact(tok):
                        if cid not in ids:
                            ids.append(cid)
                    for row in self._load_cards(self._exact(tok)).values():
                        nm = str(row.get("name") or "").strip()
                        if (
                            nm
                            and nm.lower().replace("ё", "е") == tok
                            and nm not in names
                        ):
                            names.append(nm)
            memo[key] = (pure, tuple(names), tuple(ids))
        pure = memo[key][0]
        return pure

    def _pure_picture_token_names(self, query: str) -> tuple[str, ...]:
        """Card names behind a pure picture enumeration, in query order.

        Empty unless _pure_picture_enumeration() is True for the query; the
        result rides on the same memo (audit R205/MAJOR-1).
        """
        return self._pure_picture_class(query)[1]

    def _pure_picture_token_ids(self, query: str) -> tuple[str, ...]:
        """Exact-hit card ids behind a pure picture enumeration (audit R205)."""
        return self._pure_picture_class(query)[2]

    def _pure_picture_class(self, query: str) -> tuple[bool, tuple[str, ...], tuple[str, ...]]:
        if _picture_context(query):
            return (False, (), ())
        memo = getattr(self, "_pure_pic_memo", None)
        key = str(query or "")
        if memo is None or key not in memo:
            self._pure_picture_enumeration(query)
            memo = self._pure_pic_memo
        return memo[key]

    def _exact_picture_only(self, token: str) -> bool:
        """True when the token has exact hits and every hit is a picture card."""
        ids = self._exact(token)
        # 40 is the _exact() cap: a truncated candidate list could hide a
        # non-picture hit behind it, so a capped token is never "pure".
        if not ids or len(ids) >= 40:
            return False
        cards = self._load_cards(ids)
        return len(cards) == len(ids) and all(
            _is_picture_lib_row(row) for row in cards.values()
        )

    def _picture_only_tokens(
        self, query: str
    ) -> tuple[tuple[str, ...], tuple[str, ...], int]:
        """Per-token picture view of a multi-name query (audit R210).

        _pure_picture_enumeration cancels on the FIRST token without an
        exact hit, so 'НеПроводить ПометитьНаУдаление …' demotes every
        picture and the answer never says that three of the requested names
        are picture-only. This view keeps the same per-token criterion as
        _exact_picture_only and the shared content rule, and returns
        (card names behind picture-only tokens, in query order; as-typed
        forms of zero-hit tokens; total content tokens). A token with
        exact hits that are not all pictures is a real term and lands in
        neither list; a capped (>=40) token proves nothing and is skipped.
        Memoized — the corpus is immutable for the process lifetime.
        """
        if _picture_context(query):
            return ((), (), 0)
        memo = getattr(self, "_pic_partial_memo", None)
        if memo is None:
            memo = self._pic_partial_memo = {}
        key = str(query or "")
        if key not in memo:
            content = _picture_content_tokens(key)
            names: list[str] = []
            unknown: list[str] = []
            for norm, typed in content:
                ids = self._exact(norm)
                if not ids:
                    unknown.append(typed)
                    continue
                # 40 is the _exact() cap — never judge a truncated hit list.
                if len(ids) >= 40:
                    continue
                cards = self._load_cards(ids)
                if len(cards) != len(ids) or not all(
                    _is_picture_lib_row(row) for row in cards.values()
                ):
                    continue
                nm = next(
                    (
                        str(row.get("name") or "").strip()
                        for row in cards.values()
                        if str(row.get("name") or "").strip().lower().replace("ё", "е")
                        == norm
                    ),
                    str(next(iter(cards.values())).get("name") or "").strip() or norm,
                )
                if nm and nm not in names:
                    names.append(nm)
            memo[key] = (tuple(names), tuple(unknown), len(content))
        return memo[key]

    def _annotate_format_mask(
        self, payload: dict[str, Any], query: str
    ) -> dict[str, Any]:
        """Name a pure date/time format mask as the reason for a weak answer.

        R202/N-3 blanks format masks out of the shape scan so 'дд.мм.гггг
        формат' reads as a term request; that also hid mask-only misses
        ('yyyy-mm-dd', 'dd.mm.yyyy', bare 'дд.мм.гггг') behind a generic
        zero/no-coverage note (audit R208/M-1). When EVERY content token of
        the query is a format mask, the request is domain text that the
        reference corpus cannot answer: carry the standard weak trio
        (weak/low_confidence/confidence_signals) plus an explicit note —
        deliberately WITHOUT the gibberish label, because a mask is not
        keyboard noise (R202 contract). Mixed mask+term queries keep the
        R202/N-3 behaviour (no marker from this branch). Idempotent: the
        payload may be replayed from the wrapper caches.
        """
        q = str(query or "").lower().replace("ё", "е")
        stripped = _strip_format_masks(q)
        if stripped == q or re.search(r"[A-Za-zА-Яа-я0-9_]", stripped):
            return payload  # no mask at all, or a real term survived the blank
        note = (
            "Запрос — маска формата даты/времени ('" + str(query).strip()
            + "'), а не термин справки 1С: карточек с таким именем нет и "
            "быть не может. Уточните запрос термином 1С (например 'Формат', "
            "'ФорматПредставленияДаты', 'ТекущаяДата') — маска не помечается "
            "как gibberish, потому что это не шумовой набор."
        )
        payload = dict(payload)
        signals = list(payload.get("confidence_signals") or [])
        if "format_mask" not in signals:
            signals.append("format_mask")
        payload["confidence_signals"] = signals
        payload["weak"] = True
        payload["low_confidence"] = True
        old_note = str(payload.get("weak_note") or "").strip()
        if note not in old_note:
            payload["weak_note"] = (note + " " + old_note).strip()
        hint = str(payload.get("hint") or "")
        if note not in hint:
            payload["hint"] = (hint + " " + note).strip()
        return payload

    def _annotate_picture_library(
        self, payload: dict[str, Any], query: str
    ) -> dict[str, Any]:
        """Name the picture-library cards an answer contains (audit R200/A).

        'Провести', 'РегистрНакопления', 'Печать' exist in the corpus only as
        properties of the picture library (standard picture names of type
        Картинка). Ranking already demotes them; the hint states it explicitly
        and points at the metadata twin when such a card exists, so an agent
        never reads a picture name as an API member.
        """
        if _picture_context(query):
            return payload
        hint = str(payload.get("hint") or "")
        # R203 follow-up: skip only when THIS note (strong claim or the
        # enumeration) is already present — other hints may name the library.
        if (
            _PICTURE_STRONG_NOTE in hint
            or _PICTURE_ENUM_NOTE in hint
            or _PICTURE_ENUM_WINDOW_NOTE in hint
            or _PICTURE_PARTIAL_NOTE in hint
        ):
            return payload

        def _twins(names_ru: list[str]) -> str:
            found: list[str] = []
            for nm in names_ru:
                try:
                    if self._exact(f"ОбъектМетаданных: {nm}"):
                        found.append(nm)
                except Exception as exc:  # pragma: no cover - advisory hint only
                    log.debug("picture library twin lookup: %s", exc)
            if not found:
                return ""
            return " Метаданные того же имени: " + ", ".join(
                f"object('ОбъектМетаданных: {t}')" for t in found[:3]
            ) + "."

        rows = payload.get("results") or []
        # Audit R202/N-6: the enumeration covers the WHOLE returned answer —
        # 'Печать' at limit=30 carries 'ПечатьСразу' at rank 13, and a 10-row cap
        # dropped it from the hint although the row itself was flagged.
        visible: list[str] = []
        for group in rows:
            if not group.get("picture_library"):
                continue
            nm = str(group.get("name") or "").strip()
            if nm and nm not in visible:
                visible.append(nm)
        # R209/M-1: the names physically present in the answer, before the
        # requested ones are prepended — the split wording needs this set.
        _rows_pic = list(visible)
        # Audit R205/MAJOR-1b: in a pure picture enumeration the hint must name
        # every requested token even when its card sits outside the returned
        # window (rerank pushed 'Печать' to rank 49 at limit=50 and off the
        # answer at limit=10). Requested identities lead the list, the rest of
        # the visible picture names follow; the «и ещё N» counter then covers
        # the union.
        requested = self._pure_picture_token_names(query)
        if requested:
            seen_norm = {nm.lower().replace("ё", "е") for nm in requested}
            visible = list(requested) + [
                nm for nm in visible if nm.lower().replace("ё", "е") not in seen_norm
            ]
        # Audit R201/N-1: whether the REQUESTED name is picture-only is a property
        # of the query, not of the visible window. 'Печать' at limit<=20 showed a
        # different picture ('ПечатьСразу'), took the generic branch and never
        # learned that its own exact name is not an API member at all.
        try:
            ids = self._exact(query or "")
            loaded = self._load_cards(ids) if ids else {}
        except Exception as exc:  # pragma: no cover - advisory hint only
            log.debug("picture library exact lookup: %s", exc)
            return payload
        pics = [row for row in loaded.values() if _is_picture_lib_row(row)]
        names_ru: list[str] = []
        for row in pics:
            nm = str(row.get("name") or "").strip()
            if nm and nm not in names_ru:
                names_ru.append(nm)
        strong_claim = False
        note = ""
        if pics and names_ru and len(pics) == len(loaded):
            # Audit R200/A (fb-8d2f6de16d53): the requested name exists ONLY as a
            # picture name — demotion then hides it, and the caller would read a
            # bare miss. Say that the exact name is a picture, not an API member.
            typed = str(query or "").strip()
            typed_norm = typed.lower().replace("ё", "е")

            def _folded(row: dict[str, Any]) -> set[str]:
                return {
                    str(row.get("name") or "").lower().replace("ё", "е"),
                    str(row.get("english_name") or "").lower(),
                } - {""}

            primary = next(
                (row for row in pics if typed_norm in _folded(row)), pics[0]
            )
            ru = str(primary.get("name") or "").strip() or names_ru[0]
            en = str(primary.get("english_name") or "").strip()
            # Audit R201/N-5: cite the name the caller typed. An English query
            # answered with a Russian-only citation read as advice about another
            # object; the corpus name stays in parentheses so the path is copyable.
            if not typed or typed_norm == ru.lower().replace("ё", "е"):
                cited = f"«{ru}»"
            elif en and typed_norm == en.lower():
                cited = f"«{typed}» (имя карточки — «{ru}»)"
            else:
                cited = f"«{typed}»"
            note = (
                "Точное имя " + cited + " носит только "
                "стандартная картинка БиблиотекаКартинок (тип Картинка) — "
                "отдельной карточки API с таким именем нет; карточка картинки: "
                f"object('БиблиотекаКартинок.{ru}')."
            ) + _twins(names_ru)
            extra = [nm for nm in visible if nm not in names_ru]
            if extra:
                # R203/B1 (leader F4): silent truncation read as "these are all";
                # name the first three and count the rest.
                note += (
                    " В выдаче есть и другие имена картинок: "
                    + ", ".join(extra[:3])
                    + (f" (и ещё {len(extra) - 3})" if len(extra) > 3 else "")
                    + " (помечены picture_library=true)."
                )
            strong_claim = True
        elif visible:
            # R203/B2: same counter as the exact branch — beyond three names
            # the hint says how many more picture names the answer carries.
            # R205/MAJOR-1b: names the query itself requested are always
            # spelled out (they are the subject of the answer); the three-name
            # cap and the «и ещё N» counter cover the remaining extras.
            # R209/M-1: a requested name that the answer window could not
            # carry (limit < number of requested names — head priority still
            # loses to a smaller limit) must not be claimed «в выдаче». The
            # note then splits into the query list, the window contents and
            # the names that did not fit; when every requested name is
            # visible the classic wording is kept unchanged.
            def _n(s: str) -> str:
                return str(s).lower().replace("ё", "е")

            _req_norms = {_n(nm) for nm in requested}
            _off = [nm for nm in requested if _n(nm) not in {_n(x) for x in _rows_pic}]
            if requested and _off:
                _req_rows = [nm for nm in _rows_pic if _n(nm) in _req_norms]
                _extra_rows = [nm for nm in _rows_pic if _n(nm) not in _req_norms]
                note = (
                    "Имена картинок из запроса: " + ", ".join(requested)
                    + "; в выдаче при limit=" + str(len(rows)) + ": "
                    + ", ".join(_req_rows + _extra_rows[:3])
                    + (
                        f" и ещё {len(_extra_rows) - 3}"
                        if len(_extra_rows) > 3
                        else ""
                    )
                    + "; не поместились в окно limit: " + ", ".join(_off)
                    + ". Это свойства БиблиотекаКартинок (имена стандартных "
                    "картинок, тип Картинка), а не члены API; такие карточки "
                    "помечены picture_library=true."
                ) + _twins(visible)
            else:
                _named = visible[: max(3, len(requested))]
                note = (
                    "Имена " + ", ".join(_named)
                    + (f" и ещё {len(visible) - len(_named)}" if len(visible) > len(_named) else "")
                    + " в выдаче — свойства "
                    "БиблиотекаКартинок (имена стандартных картинок, тип Картинка), "
                    "а не члены API; такие карточки помечены picture_library=true."
                ) + _twins(visible)
        if not strong_claim and not requested:
            # Audit R210: the enumeration is cancelled as soon as ONE content
            # token has no exact hit, and the whole-query exact branch only
            # owns the full typed name — so a multi-name query mixing real
            # picture names with an unknown ('НеПроводить …') or an API term
            # ('Печать Записать') used to answer with silence about the
            # picture-only part. Name the recognized picture-only tokens with
            # a copyable object() path and flag the zero-hit tokens; ranking
            # and demotion stay exactly as before. Skipped when the strong
            # claim or the pure enumeration already spelled things out.
            _pn, _unk, _tot = self._picture_only_tokens(query)
            if _pn and _tot >= 2:
                note = (note + " " if note else "") + (
                    "Имена " + ", ".join(_pn) + " из запроса носят только "
                    "стандартные картинки БиблиотекаКартинок (не члены API): "
                    + ", ".join(
                        f"object('БиблиотекаКартинок.{nm}')" for nm in _pn[:3]
                    )
                    + "."
                    + (
                        " Нераспознанные токены запроса: " + ", ".join(_unk) + "."
                        if _unk
                        else ""
                    )
                )
        if not note:
            return payload
        out = dict(payload)
        out["hint"] = (hint + " " + note).strip()
        return out

    @staticmethod
    def _keyword_coverage_weak_rule(
        payload: dict[str, Any], signals: list[str]
    ) -> None:
        """Rule (2) on the keyword-coverage promotion (audit R211/M-1).

        concept_promoted reason='query_keyword_coverage' says «это не точное
        имя», but its CamelCase parts made exact_name_hit true through
        _name_in_query, so the documented weak_answer rule (2) — partial
        coverage with score < 0.90 — silently never fired on that branch
        (repro 'output сообщение пользователю' -> СообщениеПользователю
        0.850, uncovered 'output', no markers). Mark only here: complete
        coverage, score >= 0.90, corrected answers, an already-armed
        low_confidence and rank1 with an exact/aka channel keep their
        exemptions. Ranking untouched.
        """
        cp = payload.get("concept_promoted") or {}
        top = (payload.get("results") or [{}])[0]
        if not (
            cp.get("reason") == "query_keyword_coverage"
            and payload.get("results")
            and not payload.get("low_confidence")
            and not payload.get("query_correction")
            and payload.get("uncovered_query_words")
            and float(top.get("score") or 0.0) < 0.90
            and not ({"exact", "aka"} & set(top.get("sources") or {}))
        ):
            return
        payload["weak"] = True
        payload["low_confidence"] = True
        if "weak_answer" not in signals:
            signals.append("weak_answer")
        payload["confidence_signals"] = sorted(set(signals or ["weak_answer"]))
        payload["weak_note"] = (
            "Низкая уверенность: карточка «" + str(cp.get("name"))
            + "» поднята по совпадению ключевых слов запроса (это не точное "
            "имя), её score "
            + f"{float(top.get('score') or 0.0):.2f}"
            + " < 0.90 и слова ("
            + ", ".join(payload["uncovered_query_words"][:4])
            + ") остались непокрыты — частичное покрытие при непройденном "
            "пороге; проверьте альтернативы через object()/search()."
        )
        payload["hint"] = (
            str(payload.get("hint") or "") + " " + payload["weak_note"]
        ).strip()

    @staticmethod
    def _ensure_weak_note(payload: dict[str, Any]) -> dict[str, Any]:
        """Every weak answer must carry a human-readable weak_note.

        Audit R191/D1 (fb-4093b3f6c10e): a payload cached before the R191
        weak_note fallback can be served from _positive_cache/_miss_cache or
        _correction_cache with weak=true and no explanation. Enforce the
        invariant on both fresh and cached exits.
        """
        # Audit R211/M-2: the documented contract of partial_coverage_note is
        # "score>=0.90 with uncovered words and NO low_confidence"
        # (help://schema covered_query_words section). Weak branches that arm
        # low_confidence AFTER _promote_concept_cover emitted the note
        # (R193/N-2 rank-token, R168 abbreviations) used to leave the pair
        # coexisting; the weak answer explains itself via weak_note and
        # uncovered_query_words stays machine-readable, so the note is dropped
        # on every fresh and cached exit (behavior moved to the documented
        # rule — the minimal reconciliation).
        if payload.get("low_confidence") and payload.get("partial_coverage_note"):
            payload = dict(payload)
            payload.pop("partial_coverage_note", None)
        # Audit R212/M-1: score=1.0 must mean 'the top card IS the requested
        # name' DETERMINISTICALLY. The cap only exempts such winners from the
        # 0.99 rescale, so the shown value still depended on who owned the RRF
        # peak: 'Массив' read 0.968662 and 'Записать' 0.994922 while 'Добавить'
        # read 1.0. Grant the promised 1.0 here — the last stage every fresh
        # and cached answer passes through — so all score-gated weak branches
        # (R85 partial prose, R125/3, R211 keyword coverage) keep judging the
        # honest pre-cap value. rank1 becomes the window maximum, so no
        # rank<->score inversion is born (_mark_rank_over_score uses strict
        # '<' and ran on the same window moments earlier).
        _rows212 = payload.get("results") or []
        if (
            _rows212
            and "score" in _rows212[0]
            and float(_rows212[0].get("score") or 0.0) != 1.0
            and getattr(Searcher._answer_depth, "value", 0) <= 1
            and Searcher._is_identity_top(_rows212[0], str(payload.get("query") or ""))
        ):
            payload = dict(payload)
            payload["results"] = [dict(_rows212[0], score=1.0)] + list(_rows212[1:])
        if not payload.get("weak") or payload.get("weak_note"):
            return payload
        out = dict(payload)
        _hint190 = str(out.get("hint") or "").strip()
        # Audit R195/D1 (fb-04c442b71d98): split on sentence boundaries while
        # KEEPING the terminator, otherwise the appended advice glues onto the
        # last word ('...полным английским именем Проверьте альтернативы...').
        _reason190 = (
            re.split(r"(?<=[.!?])\s+", _hint190, maxsplit=1)[0] if _hint190 else ""
        )
        if len(_reason190) > 260:
            _reason190 = _reason190[:257].rstrip(" .,;:") + "..."
        if _reason190 and not _reason190.endswith((".", "!", "?")):
            _reason190 += "."
        # Audit R192/N-8: weak_note carries the explanation, not a copy of
        # machine fields already present (low_confidence/confidence_signals).
        if not _reason190:
            out["weak_note"] = (
                "Нет точного совпадения: порядок построен близостью слов и "
                "семантикой, а не точным именем; уточните запрос или объект "
                "через object()/search()."
            )
        elif "object()" in _reason190.lower():
            # The first sentence already tells the agent how to verify.
            out["weak_note"] = _reason190
        else:
            out["weak_note"] = _reason190 + " Проверьте альтернативы через object()/search()."
        return out

    @staticmethod
    def _cache_hit(
        payload: dict[str, Any], started: float, echo_query: str | None = None
    ) -> dict[str, Any]:
        """A repeat call must not report the timing of the original computation."""
        out = Searcher._ensure_weak_note(copy.deepcopy(payload))
        out["served_from_cache"] = True
        if echo_query is not None and "query" in out and out.get("query") != echo_query:
            # The cache key ignores case, so a hit can carry the wording of the
            # call that filled it; the echo must describe this call (R112/L-5).
            old_echo = out["query"]
            out["query"] = echo_query
            if (
                isinstance(old_echo, str)
                and old_echo.strip().lower() == echo_query.strip().lower()
            ):
                # Audit R129/L-2: case/whitespace-only cache hit must not keep
                # the first caller's spelling inside prose hints either.
                for field in ("hint", "note", "error", "weak_note"):
                    val = out.get(field)
                    if isinstance(val, str) and f"'{old_echo}'" in val:
                        out[field] = val.replace(f"'{old_echo}'", f"'{echo_query}'")
        qc = out.get("query_correction")
        if (
            echo_query is not None
            and isinstance(qc, dict)
            and isinstance(qc.get("from"), str)
            and qc["from"] != echo_query
            and qc["from"].strip().lower() == echo_query.strip().lower()
        ):
            # Audit R129/L-2: a case-folded correction cache hit must echo
            # THIS call's exact spelling in query_correction.from, note and hint
            # as well, not the wording of the call that filled the cache.
            old_q, new_q = qc["from"], echo_query
            qc = dict(qc)
            qc["from"] = new_q
            out["query_correction"] = qc
            if isinstance(qc.get("note"), str):
                qc["note"] = qc["note"].replace(f"'{old_q}'", f"'{new_q}'")
            hint = out.get("hint")
            if isinstance(hint, str):
                out["hint"] = hint.replace(f"'{old_q}'", f"'{new_q}'")
        if isinstance(qc, dict) and qc.get("to") and "cache_scope" not in out:
            # Say which question the cached entry actually answers (R112/M-3):
            # otherwise a hit for a corrected query looks like a hit for the
            # caller's own string.
            out["cache_scope"] = (
                "served_from_cache=true относится к ответу на исправленный запрос "
                f"'{qc.get('to')}' (ключ кеша нормализован); запрос этого вызова — "
                f"'{qc.get('from')}'."
            )
        total = round((time.perf_counter() - started) * 1000, 3)
        out["took_ms"] = {
            "embedding": 0.0,
            "collect": 0.0,
            "rerank": 0.0,
            # On a cache hit there are no phases: all elapsed time is overhead.
            # The contract «overhead closes the remainder to total» stays true.
            "overhead": total,
            "total": total,
        }
        return out

    def _rerank(self, query: str, hits: dict[str, Hit], limit: int = 8) -> str:
        """Run the cross-encoder; return an honest status token (fb-bc9a9a5932dc).

        A bool could not distinguish "not attempted" from "attempted and
        timed out": an HTTP call that waited 3 s for a dead backend IS an
        attempt, while disabled/empty_pool are not.
        Statuses: disabled | empty_pool | no_scores | error:<text> | ok.
        """
        if not (self.rerank_enabled and self.embed):
            return "disabled"  # nothing to degrade: rerank was never part of this run
        # Score distinct real canonical objects (one representative state each)
        # up to the premium pool size: duplicate version states and junk
        # template cards ('<Имя', dropped from results by _is_junk_name) must
        # not crowd real objects out of the rerank window, which otherwise
        # leaves a chronic rerank_partial on a healthy backend (R108/F4;
        # keeps exact-name ranking stable for R107/N1, R84-2, R92-1).

        # Score distinct real canonical objects (one representative state each)
        # up to the premium pool size: duplicate version states and junk
        # template cards are excluded; shown groups promoted from deeper hits
        # get a post-ranking coverage score in _fill_shown_rerank, so ranking
        # stays identical while rerank_coverage is honest (audit R171/N-1).
        cap = min(max(self.rerank_pool, limit), 80 if limit > 24 else 40)
        probe = sorted(hits.values(), key=lambda hit: -hit.score)[:400 if limit > 24 else 80]
        rows = self._load_cards([hit.id for hit in probe])
        ql_tpl = str(query or "").lower().replace("ё", "е")
        pool: list[Hit] = []
        seen_canon: set[str] = set()
        for hit in probe:
            row = rows.get(hit.id)
            if row is None:
                continue
            if _is_junk_name(row.get("name")):
                # Keep exact parameterized-member matches in the rerank pool
                # so they do not look like an unscored junk card (R139/N-1).
                _d = _display_member(row)
                if not (
                    _d.get("parameterized")
                    and str(_d.get("name") or "").lower().replace("ё", "е") == ql_tpl
                ):
                    continue
                row = _d
            canon = str(row.get("canonical_id") or hit.id)
            if canon in seen_canon:
                continue
            seen_canon.add(canon)
            pool.append(hit)
            if len(pool) >= cap:
                break
        if not pool:
            return "empty_pool"
        candidates: list[tuple[str, str]] = []
        for hit in pool:
            row = rows.get(hit.id)
            if row is None:
                continue
            if _is_junk_name(row.get("name")):
                row = _display_member(row)
            text = " ".join(
                filter(
                    None,
                    [
                        row.get("name"),
                        row.get("type_name"),
                        row.get("syntax"),
                        _cut(row.get("description"), 300),
                    ],
                )
            )
            candidates.append((hit.id, text))
        try:
            scores = self.embed.rerank(query, candidates)
        except Exception as exc:
            log.warning("rerank failed: %s", exc)
            return "error:" + (str(exc) or type(exc).__name__)
        if scores is not None and len(scores) < len(candidates):
            # R104/F1 + audit R171/N-1: on a cold/saturated rerank backend only
            # part of the pool may get scores. Retry the missing candidates in
            # small chunks so an ordinary transient gap becomes complete
            # coverage; a remaining gap stays honestly marked via
            # rerank_coverage/degraded (never masked).
            missing = [(cid, text) for cid, text in candidates if cid not in scores]
            for _attempt in range(3):
                if not missing:
                    break
                _left = self.embed.budget_left() if hasattr(self.embed, "budget_left") else None
                if _left is not None and _left <= 0:
                    log.warning("rerank partial retry skipped: backend budget exhausted")
                    break
                chunk = missing[:12]
                try:
                    more = self.embed.rerank(query, chunk)
                except Exception as exc:
                    log.warning("rerank partial retry failed: %s", exc)
                    break
                if not more:
                    break
                scores = dict(scores)
                scores.update(more)
                missing = [(cid, text) for cid, text in candidates if cid not in scores]
        if not scores:
            return "no_scores"
        # Put every hit on the same 0..1 RRF scale before adding rerank.
        # Unscored hits outside the small premium pool kept raw RRF (~0.8..1.0)
        # and leapfrogged reranked hits (0.45*rrf + 0.55*rr), causing a chronic
        # rerank_partial on canonical-dense dotted misses (R108/F4) while the
        # premium pool and exact-name ranking stay unchanged.
        peak_rrf = max((hit.score for hit in pool), default=1.0) or 1.0
        peak_rerank = max(scores.values()) or 1.0
        for hit in hits.values():
            hit.score = 0.45 * (hit.score / peak_rrf)
        for hit in pool:
            score = scores.get(hit.id)
            if score is None:
                continue
            hit.sources = hit.sources or {}
            hit.sources["rerank"] = round(score / peak_rerank, 4)
            hit.score += 0.55 * (score / peak_rerank)
        return "ok"

    def _fill_shown_rerank(
        self, query: str, shown: list[dict[str, Any]]
    ) -> tuple[float, int]:
        """Score promoted shown groups missed by the rank-defining rerank pool.

        Audit R171/N-1: exact/intent promotion can surface a canonical group
        whose best hit sat deeper than the 10-card rerank window, leaving
        `rerank_partial` even when the backend is healthy. Score just those
        missing shown cards post-ranking and attach their real cross-encoder
        score to `sources.rerank` (normalized by the existing top score),
        WITHOUT changing `score` or order — so no precision gate shifts, and
        `rank_over_score` still tells the agent when order != rerank score.
        Returns (elapsed_ms, number_of_attached_scores).
        """
        if not (self.embed and self.rerank_enabled):
            return 0.0, 0
        _left = self.embed.budget_left() if hasattr(self.embed, "budget_left") else None
        if _left is not None and _left <= 0:
            return 0.0, 0
        missing = [r for r in shown if (r.get("sources") or {}).get("rerank") is None]
        if not missing:
            return 0.0, 0
        existing = [
            float(r["sources"]["rerank"])
            for r in shown
            if (r.get("sources") or {}).get("rerank") is not None
        ]
        peak = max(existing, default=1.0) or 1.0
        ids = [str(r.get("id")) for r in missing if r.get("id")]
        rows = self._load_cards(ids) if ids else {}
        candidates: list[tuple[str, str]] = []
        for r in missing:
            cid = str(r.get("id") or "")
            if not cid:
                continue
            row = rows.get(cid) or r
            text = " ".join(
                filter(
                    None,
                    [
                        row.get("name"),
                        row.get("type_name"),
                        row.get("syntax"),
                        _cut(row.get("description"), 300),
                    ],
                )
            )
            candidates.append((cid, text))
        if not candidates:
            return 0.0, 0
        t0 = time.perf_counter()
        try:
            scores = self.embed.rerank(query, candidates)
        except Exception as exc:
            log.warning("rerank coverage retry failed: %s", exc)
            return round((time.perf_counter() - t0) * 1000, 1), 0
        attached = 0
        if scores:
            for r in missing:
                val = scores.get(str(r.get("id") or ""))
                if val is None:
                    continue
                r.setdefault("sources", {})["rerank"] = round(float(val) / peak, 4)
                attached += 1
        return round((time.perf_counter() - t0) * 1000, 1), attached

    # -- loading ---------------------------------------------------------
    def _load_cards(self, ids: Iterable[str]) -> dict[str, dict[str, Any]]:
        clean_ids = [RecordID("card", item.split(":", 1)[1]) for item in ids if ":" in item]
        if not clean_ids:
            return {}
        rows = self._execute(
            f"SELECT {CARD_FIELDS} FROM $ids",
            {"ids": clean_ids},
        )
        out: dict[str, dict[str, Any]] = {}
        for row in rows[0] if rows else []:
            plain = _plain(row)
            out[plain["id"]] = plain
        return out

    def _compact_state(self, row: dict[str, Any]) -> dict[str, Any]:
        """Compact state view of one card — the shape search() rows emit.

        Audit R206/MAJOR-1: factored out of _group() so the identity-enrichment
        (which loads state cards object()/_history() would see) appends byte-
        equal entries; detail is available via object() by exact name.

        Compact states: omit empty fields and shorten prose. Five search
        results used to carry ~7 KB of mostly empty/duplicate state data
        (audit finding).
        """
        state = {
            "versions": row.get("versions") or [row.get("version")],
            "id": row["id"],
            # Audit R203/N-2: a parameterized-owner member card is stored
            # under the literal placeholder name '<Имя' (a junk name kept
            # out of the exact maps); its real name is the head of syntax.
            # The group was already restored via _display_member (R139/N-1)
            # while states[] still surfaced '<Имя'. _display_member is a
            # no-op for every ordinary name, so normal states are byte-equal.
            "name": _display_member(row)["name"],
        }
        for field in ("aka", "syntax", "min_version", "contexts", "returns", "params"):
            value = row.get(field)
            if value in (None, "", [], {}):
                continue
            state[field] = _dedup_params(value) if field == "params" else value
        description = _cut(row.get("description"), 200)
        if description:
            state["description"] = description
        # Same honesty marker as object(): a fully blank state is a gap in
        # the corpus, not an object fact (audit R61 / fb-f98f89bde1c2).
        blank_fields = self._empty_state_fields(row)
        if blank_fields:
            state["missing_content_fields"] = blank_fields
        return state

    def _identity_states_batch(
        self, canonical_ids: list[str]
    ) -> dict[str, list[dict[str, Any]]]:
        """Every state card of each identity, in _compact_state() shape.

        object() builds states/changed from the FULL timeline (_history:
        all card rows of the canonical_id), while a search() group only saw
        the states that came back as hits — so states[]/changed could
        contradict the row's own covered_versions (audit R206/MAJOR-1:
        'Очистить' k94e8bb274e9bee0d showed states=[[8.3.10]]/changed=false
        in search() but [[8.3.10]]+[[8.3.18,8.3.27]]/true via object()).
        One batched SELECT per search() call for all pending ids, memoized
        per process (the corpus is immutable); failures stay uncached.
        """
        memo = self._identity_states_memo
        missing = [cid for cid in canonical_ids if cid not in memo]
        if missing:
            try:
                rows = self._execute(
                    f"SELECT {CARD_FIELDS} FROM card"
                    " WHERE canonical_id IN $cids ORDER BY canonical_id, version",
                    {"cids": missing},
                )
            except Exception as exc:  # pragma: no cover - store failure
                log.debug("identity states enrich: %s", exc)
                return {}
            fetched: dict[str, list[dict[str, Any]]] = {cid: [] for cid in missing}
            for row in rows[0] if rows else []:
                plain = _plain(row)
                cid = str(plain.get("canonical_id") or "")
                if cid in fetched:
                    fetched[cid].append(self._compact_state(plain))
            for cid, states in fetched.items():
                states.sort(key=lambda st: _version_key((st.get("versions") or [""])[0]))
                if len(memo) >= 4096:
                    memo.clear()
                memo[cid] = states
        return {cid: memo.get(cid, []) for cid in canonical_ids}

    def _group(self, hits: list[Hit]) -> list[dict[str, Any]]:
        rows = self._load_cards([hit.id for hit in hits])
        groups: dict[str, dict[str, Any]] = {}
        signatures: dict[str, set[str]] = {}
        group_rerank: dict[str, float] = {}
        order: list[str] = []
        for hit in hits:
            row = rows.get(hit.id)
            if row is None:
                continue
            key = row.get("canonical_id") or row["id"]
            group = groups.get(key)
            if group is None:
                group = {
                    "canonical_id": key,
                    "id": row.get("id"),
                    "kind": row["kind"],
                    "name": row["name"],
                    "type": row.get("type_name"),
                    "type_name": row.get("type_name"),
                    "owner": row.get("type_name"),
                    "english_name": row.get("english_name"),
                    "score": min(1.0, round(hit.score, 6)),
                    "sources": {name: round(value, 6) for name, value in (hit.sources or {}).items()},
                    "versions": [],
                    "states": [],
                }
                if row.get("aka"):
                    group["aka"] = row.get("aka")
                if _is_picture_lib_row(row):
                    # Audit R200/A: a picture-library name must be identifiable
                    # by the caller, not only by its owner string.
                    group["picture_library"] = True
                groups[key] = group
                order.append(key)
            rr = (hit.sources or {}).get("rerank")
            if rr is not None:
                group_rerank[key] = max(group_rerank.get(key, 0.0), float(rr))
            if "aka" in (hit.sources or {}):
                # An aka hit can be an older version-state of the same canonical
                # card; mark the whole group, not just the matched row.
                group["alias_hit"] = True
                group.setdefault("sources", {})["aka"] = round(hit.sources["aka"], 6)
            for version in (row.get("versions") or [row.get("version")]):
                if version and version not in group["versions"]:
                    group["versions"].append(version)
            state = self._compact_state(row)
            if any(existing.get("id") == state["id"] for existing in group["states"]):
                continue
            # One definition of "changed" for search and object: the same
            # cards.CHANGE_FIELDS signature used when the graph was built.
            signatures.setdefault(key, set()).add(_content_signature(row))
            group["states"].append(state)
            # Representative = ONE physical card (audit R55 / fb-4f8d7595fafc):
            # id and name must come from the same row, preferring the newest
            # state seen, so object(result.id) always agrees with result.name.
            row_top = max(
                (str(v) for v in (row.get("versions") or [row.get("version")]) if v),
                default="0",
            )
            if row.get("id") and _version_key(row_top) >= _version_key(str(group.get("_rep_top") or "0")):
                group["id"] = row.get("id")
                group["name"] = row.get("name")
                group["english_name"] = row.get("english_name")
                group["_rep_top"] = row_top
            group["score"] = max(group["score"], min(1.0, round(hit.score, 6)))
            # Fill owner/type_name if missing (e.g. first seen state had no type_name).
            if not group.get("type_name") and row.get("type_name"):
                group["type_name"] = row.get("type_name")
                group["type"] = row.get("type_name")
                group["owner"] = row.get("type_name")
            # R17: example cards often share a title ("Напечатать — пример 1").
            # Resolve the owner and a short code snippet so identical titles are
            # distinguishable directly in search() without an extra object() call.
            if str(row.get("kind") or "") == "example":
                owner_id = str(row.get("owner") or "")
                if owner_id:
                    group["example_owner_id"] = (
                        owner_id if owner_id.startswith("card:") else f"card:{owner_id}"
                    )
                code = str(row.get("code") or "").strip()
                if code:
                    group["example_code"] = _cut(code, 80)
        # R107/N1: rerank scores physical card states, while _group collapses
        # states of one canonical card into one result. Carry the group's best
        # rerank score onto the representative so coverage is not falsely
        # reported as partial because an unscored state came first.
        for key, rr in group_rerank.items():
            group = groups.get(key)
            if group is not None and (group.get("sources") or {}).get("rerank") is None:
                group.setdefault("sources", {})["rerank"] = round(rr, 6)
        for group in groups.values():
            group["versions"].sort(key=_version_key)
            group["states"].sort(key=lambda item: _version_key(item["versions"][0]))
            # Deterministic ordering within equal scores (plateau): kind/name/type.
            if group.get("alias_hit") and group.get("states"):
                newest = max(
                    group["states"],
                    key=lambda item: _version_key(str((item.get("versions") or ["0"])[0])),
                )
                if newest.get("name"):
                    # A renamed card must show its current name even when the
                    # aka match happened on an older state (audit R45); the id
                    # moves with the name so it stays one card (audit R55).
                    group["name"] = newest["name"]
                    if newest.get("id"):
                        group["id"] = newest["id"]
                if newest.get("aka") and not group.get("aka"):
                    group["aka"] = newest["aka"]
            group["name"] = str(group.get("name") or "")
            group.pop("_rep_top", None)
            group["changed"] = len(signatures.get(group["canonical_id"], ())) > 1
        result = [groups[key] for key in order]

        # Stabilize versions/coverage for shown canonical groups (audit R38): search may
        # encounter only one state row, but agents need the canonical's covered versions.
        canonicals = [g.get("canonical_id") for g in result if g.get("canonical_id")]
        if canonicals:
            try:
                rows_cov = self._execute(
                    "SELECT canonical_id, version, versions FROM card WHERE canonical_id IN $cids",
                    {"cids": canonicals},
                )
                by_cid: dict[str, list[str]] = {}
                for row in (rows_cov[0] if rows_cov else []):
                    if not isinstance(row, dict):
                        continue
                    cid = str(row.get("canonical_id") or "")
                    if not cid:
                        continue
                    vals = row.get("versions") or [row.get("version")]
                    bucket = by_cid.setdefault(cid, [])
                    for v in (vals if isinstance(vals, list) else [vals]):
                        if v and v not in bucket:
                            bucket.append(v)
                pending: list[tuple[dict[str, Any], str]] = []
                for group in result:
                    cid = str(group.get("canonical_id") or "")
                    covered = by_cid.get(cid)
                    if covered:
                        covered.sort(key=_version_key)
                        group["covered_versions"] = covered
                        # Keep item.versions as union coverage (not just seen states).
                        group["versions"] = list(covered)
                        seen = {
                            v
                            for st in group["states"]
                            for v in (st.get("versions") or [])
                        }
                        if set(covered) - seen:
                            pending.append((group, cid))
                if pending:
                    # Audit R206/MAJOR-1: states[]/changed must not contradict
                    # the group's own covered_versions. Add the identity's
                    # other state cards (the same rows object()/_history()
                    # uses) and let changed reflect the full identity, so a
                    # row hit on one state no longer reports changed=false
                    # while object() reports true.
                    full = self._identity_states_batch([cid for _, cid in pending])
                    for group, cid in pending:
                        entries = full.get(cid) or []
                        if not entries:
                            continue
                        have = {st.get("id") for st in group["states"]}
                        group["states"].extend(
                            st for st in entries if st.get("id") not in have
                        )
                        group["states"].sort(
                            key=lambda st: _version_key((st.get("versions") or [""])[0])
                        )
                        if len(entries) > 1:
                            group["changed"] = True
            except Exception as exc:
                log.debug("version coverage enrich: %s", exc)
        # Same broken-stitch marker as object(), batched over shown groups only
        # whose coverage is incomplete (audit R61 / fb-54dc8385edab).
        if self.versions and len(self.versions) > 1:
            for group in result[:10]:
                covered_now = [str(v) for v in (group.get("covered_versions") or [])]
                if not covered_now or set(covered_now) == set(self.versions):
                    continue
                gap = self._identity_gap(
                    group.get("name"),
                    group.get("kind"),
                    group.get("type_name"),
                    group.get("canonical_id"),
                    covered_now,
                )
                if gap:
                    group["identity_gap"] = gap
        owner_ids = sorted({g["example_owner_id"] for g in result if g.get("example_owner_id")})
        if owner_ids:
            owner_rows = self._load_cards(owner_ids)
            for group in result:
                oid = group.get("example_owner_id")
                if not oid:
                    continue
                owner = owner_rows.get(oid) or {}
                name = str(owner.get("name") or "")
                tname = str(owner.get("type_name") or "")
                group["example_owner"] = (
                    f"{tname}.{name}" if tname and name else (name or oid)
                )
        # The final order is decided by rerank + intent boosts, while `score` is
        # the fused RRF value: making the position explicit removes the apparent
        # "score goes up while rank goes down" contradiction (audit finding).
        for position, group in enumerate(result, 1):
            group["rank"] = position
        return result

    # -- public API ------------------------------------------------------
    def _vocab_tokens(self) -> list[str]:
        # Corpus-derived vocabulary (names, type_names, aka), built once per
        # process, only when the junk gate needs it. One regular SELECT:
        # rows arrive as [[{...}, ...]].
        if self._vocab is None:
            self._exact_lower = {}
            self._english_lower = {}
            self._keys_lower = {}
            self._aka_lower = {}
            self._syntax_starts: set[str] = set()
            # R105/M1: syntax signatures indexed in memory (token before '('),
            # so "Тип.Член" lookups never need a full-card SQL scan.
            self._syntax_first: dict[str, list[str]] = {}
            # Audit R139/N-1: member cards of parameterized owners are stored
            # with literal name '<Имя'; their real name is the head of syntax.
            self._syntax_head_lower: dict[str, list[str]] = {}
            self._prefix_english: dict[str, str] = {}
            toks: set[str] = set()
            names: list[str] = []
            try:
                rows = self._execute(
                    "SELECT id, name, type_name, aka, english_name, keys, syntax FROM card"
                )
            except Exception as exc:  # pragma: no cover - gate degrades to pass-through
                log.debug("vocab build failed: %s", exc)
                self._exact_lower = {}
                self._english_lower = {}
                self._keys_lower = {}
                self._aka_lower = {}
                self._syntax_first = {}
                self._syntax_head_lower = {}
                return []
            for row in (rows[0] if rows and rows[0] else []):
                if not isinstance(row, dict):
                    continue
                for field in ("name", "type_name"):
                    value = row.get(field)
                    if value:
                        toks.update(_vocab_tokenize(str(value)))
                rid = str(row.get("id"))
                aka = row.get("aka")
                if isinstance(aka, str):
                    aka = [aka]
                if isinstance(aka, (list, tuple)):
                    for item in aka:
                        toks.update(_vocab_tokenize(str(item)))
                        akey = str(item).lower().replace("ё", "е")
                        if akey:
                            self._aka_lower.setdefault(akey, []).append(rid)
                nm = row.get("name")
                if nm and not _is_junk_name(str(nm)):
                    names.append(str(nm))
                    self._exact_lower.setdefault(str(nm).lower(), []).append(rid)
                en = row.get("english_name")
                if en:
                    self._english_lower.setdefault(str(en).lower(), []).append(rid)
                syn = row.get("syntax")
                if isinstance(syn, str) and "(" in syn:
                    head = syn.split("(", 1)[0].strip().lower()
                    if head:
                        self._syntax_first.setdefault(head, []).append(rid)
                        tail = head.rsplit(".", 1)[-1].lstrip("<")
                        if tail and tail != head:
                            self._syntax_first.setdefault(tail, []).append(rid)
                    if nm and str(nm).startswith("<"):
                        restored = _display_member({"name": nm, "syntax": syn})
                        if "(" not in str(restored.get("name") or "") and restored.get("name") != nm:
                            key = str(restored["name"]).lower().replace("ё", "е")
                            self._syntax_head_lower.setdefault(key, []).append(rid)
                keys = row.get("keys")
                if keys:
                    for key in (keys if isinstance(keys, (list, tuple)) else [keys]):
                        self._keys_lower.setdefault(str(key).lower(), []).append(rid)
            self._vocab = sorted(toks)
            self._vocab_names = sorted(set(names))
            prefix: dict[str, list[str]] = {}
            for nm in self._vocab_names:
                low = nm.lower()
                prefix.setdefault(low[:1], []).append(nm)
                if len(low) >= 2:
                    prefix.setdefault(low[:2], []).append(nm)
            self._vocab_prefix = prefix
        return self._vocab

    _STEM_ENDINGS = (
        "ировать", "овать", "ами", "ями", "ыми", "ого", "его", "ому", "ему", "ую", "юю", "ий",
        "ая", "ое", "ые", "ом", "ем", "ам", "ой", "ей", "а", "е", "и", "у",
        "ы", "о", "ь",
    )
    _VERB_PREFIXES = (
        "пере", "про", "под", "при", "от", "за", "вы", "до", "по", "на",
        "из", "об", "с",
    )

    @classmethod
    def _owner_hay(
        cls, row: dict[str, Any], query: str, words: list[str] | None = None
    ) -> str:
        """Owner/type text that legitimately covers a 'Владелец Член' query.

        Audit R132/M-1: 'ТаблицаЗначений НайтиСтроки' is answered by
        НайтиСтроки@ТаблицаЗначений; the owner word is covered by rank1's
        type_name, not a missed query word. To avoid crediting an unrelated
        owner, a space-separated query only gets owner coverage when one of
        its words actually names that owner (exact or by stem).
        """
        vals = [
            str(row.get(k) or "").lower().replace("ё", "е")
            for k in ("type_name", "owner", "type_english")
        ]
        dotted = "." in (query or "")
        if dotted:
            owner_q = (query or "").rsplit(".", 1)[0].lower().replace("ё", "е").strip()
            qtokens = [owner_q] if owner_q else []
            qwords = set(qtokens)
            combos: set[str] = set()
            owner_words = [owner_q] if owner_q else []
        else:
            if " " not in (query or ""):
                return ""
            qtokens = [
                t.lower().replace("ё", "е")
                for t in re.findall(r"[A-Za-zА-Яа-яЁё0-9_]+", query or "")
            ]
            qwords = set(qtokens)
            # A CamelCase owner split by spaces ('Таблица Значений' ->
            # 'ТаблицаЗначений') is still the owner named by the query.
            combos = {
                "".join(qtokens[i:j])
                for i in range(len(qtokens))
                for j in range(i + 2, min(i + 4, len(qtokens) + 1))
            }
            owner_words = words or qtokens
        qstems = {
            st
            for w in owner_words
            for st in cls._word_stems(w)
            if len(st) >= 5
        }
        # A space-separated owner word must name the owner as a whole token
        # (or an inflection of it), never a loose stem inside an unrelated
        # compound like 'ЗаписьУзловDOM' for the prose verb 'записать'.
        for v in vals:
            for tok in re.findall(r"[A-Za-zА-Яа-яЁё0-9_]+", v):
                tl = tok.lower().replace("ё", "е")
                if tl in qwords or tl in combos:
                    return v
                ostems = {st for st in cls._word_stems(tl) if len(st) >= 5}
                if any(os_ in qstems for os_ in ostems):
                    # Audit R137/F-1: a misspelled owner ('ТаблицаЗний') can share
                    # a stem with the real owner but must NOT be counted as
                    # covered when there is no dotted correction; treat a
                    # near-whole-token typo of the owner as uncovered.
                    typo_like = any(
                        qw != tl
                        and difflib.SequenceMatcher(None, qw, tl).ratio() >= 0.78
                        and abs(len(qw) - len(tl)) <= 4
                        for qw in qwords
                    )
                    if typo_like:
                        continue
                    return v
        return ""

    @staticmethod
    def _owner_name_words(row: dict[str, Any]) -> list[str]:
        """Words of rank1's owner names (lowercased, CamelCase split apart).

        'Табличная часть', 'ТабличнаяЧасть' and 'TablePart' all yield their
        individual words — _owner_hay() lowercases and concatenates, so the
        word split must happen on the raw values (audit R211/M-3).
        """
        words: list[str] = []
        for key in ("type_name", "owner", "type_english"):
            raw = str(row.get(key) or "")
            for part in re.findall(
                r"[A-ZА-ЯЁ][a-zа-яё0-9]+|[A-Z]+(?![a-z])|[a-zа-яё0-9]+", raw
            ):
                w = part.lower().replace("ё", "е")
                if len(w) >= 4 and w not in words:
                    words.append(w)
        return words

    @staticmethod
    def _owner_atomic_extra(
        words: list[str], covered: list[str], row: dict[str, Any]
    ) -> list[str]:
        """Owner-name coverage is atomic (audit R211/M-3).

        'как обойти все строки табличной части документа' answered by
        Очистить@Табличная часть: 'табличной' matched an owner word while its
        twin 'части' did not (stem 'част' is under the 5-char floor of
        _stem_covers), so uncovered split one owner phrase apart. When ANY
        covered query word is a word-form of an owner-name word, EVERY query
        word that is a word-form of an owner-name word counts as covered —
        the owner segment is credited together or not at all. Other query
        words ('обойти', 'документа') stay judged by the ordinary rules.
        """
        owner_words = Searcher._owner_name_words(row)
        if not owner_words:
            return []

        def _is_owner_form(word: str) -> bool:
            word_stems = set(Searcher._word_stems(word))
            return any(
                word == ow
                or word in ow
                or ow in word
                or word_stems & set(Searcher._word_stems(ow))
                or (
                    abs(len(word) - len(ow)) <= 2
                    and difflib.SequenceMatcher(None, word, ow).ratio() >= 0.8
                )
                for ow in owner_words
            )

        cov = set(covered)
        if not any(w in cov and _is_owner_form(w) for w in words):
            return []
        return [w for w in words if w not in cov and _is_owner_form(w)]

    @classmethod
    def _word_stems(cls, word: str) -> list[str]:
        """Base forms of a Russian word for near-exact name lookup.

        «гистограмму» → гистограмм, «отформатировать» → формат. Only a short,
        bounded list of endings/prefixes is used: this is a lexical hint, not a
        morphology engine (external audit finding R8).
        """
        base = word.lower().replace("ё", "е")
        variants = [base]
        for prefix in cls._VERB_PREFIXES:
            rest = base[len(prefix):]
            if base.startswith(prefix) and len(rest) >= 6:
                variants.append(rest)
        out: list[str] = []
        for variant in variants:
            for ending in cls._STEM_ENDINGS:
                stem = variant[:-len(ending)] if ending else variant
                if len(stem) >= 4 and stem not in out:
                    out.append(stem)
        return out

    @staticmethod
    def _stem_covers(word: str, hay: str) -> bool:
        """Lexical coverage by a stem of *word* present in *hay*.

        A short generic prefix must not declare a long CamelCase compound
        covered by an unrelated name: 'установить' inside 'УстановитьПараметр'
        is NOT evidence for 'УстановитьТекст' (audit R139/N-4).
        """
        min_len = max(5, -(-len(word) * 72 // 100)) if len(word) >= 10 else 5
        return any(len(st) >= min_len and st in hay for st in Searcher._word_stems(word))

    def _stem_ids(self, query: str, limit: int = 8) -> list[str]:
        """Cards whose name starts with a query word's stem, base names first.

        The exact channel only matches the literal declined form, so a card
        named «Гистограмма» was invisible for «построить гистограмму» while its
        derivatives surfaced. This channel makes the near-exact base visible
        without dropping the existing lexical/dense evidence.
        """
        vocab = self._vocab_tokens()
        if not vocab:
            return []
        # (stem length, name length, name, id): longer stems are more specific,
        # shorter names are the base cards («Гистограмма» before its variants).
        names_found: list[tuple[int, int, str, str]] = []
        seen: set[str] = set()
        for word in re.findall(r"[A-Za-zА-Яа-я0-9]+", query.lower().replace("ё", "е")):
            if len(word) < 5:
                continue
            for stem in self._word_stems(word):
                i = bisect.bisect_left(vocab, stem)
                while i < len(vocab):
                    name = vocab[i]
                    if not name.startswith(stem):
                        break
                    for rid in (self._exact_lower or {}).get(name, [])[:2]:
                        if rid not in seen:
                            seen.add(rid)
                            names_found.append((len(stem), len(name), name, rid))
                    i += 1
        names_found.sort(key=lambda item: (-item[0], item[1], item[2]))
        return [item[3] for item in names_found[:limit]]

    @staticmethod
    def _name_in_query(name: str, query: str) -> bool:
        """True when a multi-part card name is literally asked for in the query.

        «ЧислоПрописью» answers «сформировать текст числа прописью» even if its
        RRF score is modest; such an exact hit must not be marked weak.
        """
        # CamelCase parts only: _vocab_tokenize also emits the whole name, so
        # a single-word card would falsely look like a two-token exact hit.
        parts = [
            part.lower().replace("ё", "е")
            for part in re.sub(r"(?<!^)(?=[А-ЯЁ])", " ", name).split()
            if len(part) >= 3
        ]
        if len(parts) < 2:
            return False
        tokens = re.findall(r"[A-Za-zА-Яа-я0-9_]+", query.lower().replace("ё", "е"))
        if len(tokens) < len(parts):
            return False

        def _wmatch(part: str, word: str) -> bool:
            return (
                part == word
                or Searcher._similar(part, word) >= 0.8
                or (part[:4] == word[:4] and abs(len(part) - len(word)) <= 3)
            )

        # R98 / fb-f4fb0208bed3: the parts must appear as a CONTIGUOUS phrase
        # («числа прописью» literally cites «ЧислоПрописью»). Scattered parts let
        # «получить количество строк таблицы значений» claim «ПолучитьСтроки»
        # verbatim and silence the marker for a wrong rank1.
        return any(
            all(_wmatch(part, tokens[start + i]) for i, part in enumerate(parts))
            for start in range(len(tokens) - len(parts) + 1)
        )

    def _concept_candidates_detail(self, stem: str, limit: int = 3) -> list[dict[str, str]]:
        """Real cards named after the artifact a conceptual query asks for."""
        if not stem or self._exact_lower is None:
            return []
        ids: list[str] = []
        for key in sorted(self._exact_lower, key=lambda k: (len(k), k)):
            if not key.lower().replace("ё", "е").startswith(stem):
                continue
            for rid in self._exact_lower[key]:
                if rid not in ids:
                    ids.append(rid)
        if not ids:
            return []
        rows = self._load_cards(ids[: limit * 4])
        out: list[dict[str, str]] = []
        names: set[str] = set()
        for rid in ids:
            row = rows.get(rid) or {}
            name = str(row.get("name") or "")
            if not name or " — пример" in name or name in names:
                continue
            names.add(name)
            out.append({
                "name": name,
                "kind": str(row.get("kind") or ""),
                "type_name": str(row.get("type_name") or ""),
            })
            if len(out) >= limit:
                break
        return out

    def _concept_candidates(self, stem: str, limit: int = 3) -> list[str]:
        return [item["name"] for item in self._concept_candidates_detail(stem, limit)]

    def _type_names(self) -> list[str]:
        """Sorted lowercase type names for the topic/owner cross-check."""
        if self._type_names_cache is None:
            try:
                rows = self._execute("SELECT name FROM card WHERE kind = 'type'")
                names = [
                    str(row["name"]).lower().replace("ё", "е")
                    for row in (rows[0] if rows else [])
                    if isinstance(row, dict) and row.get("name")
                ]
                self._type_names_cache = sorted(set(names))
            except Exception as exc:  # pragma: no cover - diagnostic enhancement
                log.debug("type-name list failed: %s", exc)
                self._type_names_cache = []
        return self._type_names_cache

    def _type_names_camel(self) -> list[str]:
        """Original-case type names so CamelCase parts ('ТаблицаЗначений') can split."""
        if self._type_names_camel_cache is None:
            try:
                rows = self._execute("SELECT name FROM card WHERE kind = 'type'")
                self._type_names_camel_cache = sorted({
                    str(row["name"]) for row in (rows[0] if rows else [])
                    if isinstance(row, dict) and row.get("name")
                })
            except Exception:  # pragma: no cover - diagnostic enhancement
                self._type_names_camel_cache = []
        return self._type_names_camel_cache

    @staticmethod
    def _word_similarity(word: str, vocab: list[str]) -> float:
        """Best similarity to a corpus term, searched by progressively shorter stem.

        Using the whole sorted vocabulary (rather than the first 300 names of a
        letter bucket) avoids calling an ordinary Russian word «gibberish» just
        because the matching term sorts late in the bucket.
        """
        best = 0.0
        for length in (4, 3, 2, 1):
            stem = word[:length]
            i = bisect.bisect_left(vocab, stem)
            bucket: list[str] = []
            while i < len(vocab) and vocab[i].startswith(stem) and len(bucket) < 400:
                bucket.append(vocab[i])
                i += 1
            if bucket:
                best = max(
                    difflib.SequenceMatcher(None, word, term).ratio() for term in bucket
                )
                if best >= 0.55:
                    break
        return best

    @staticmethod
    def _help_word(word: str, vocab: list[str]) -> bool:
        # True when the word could be a declined form of some help term:
        # some vocab token starts with the word minus its ending (or equals it).
        stem = word[:-1]
        if len(stem) < 4:
            return True
        i = bisect.bisect_left(vocab, stem)
        return i < len(vocab) and vocab[i].startswith(stem)

    def _vocab_suggest(self, words: list[str], limit: int = 5) -> list[str]:
        # difflib over prefix buckets of the already-built name list: gate
        # misses must stay fast — difflib over all 44k names costs hundreds of
        # milliseconds per word, and the DB-trigram _suggest path costs seconds
        # on junk phrases.
        prefix = self._vocab_prefix
        if not prefix:
            return []
        out: list[str] = []
        for word in words:
            cands = prefix.get(word[:1], [])
            # Gate words are lowercase, help names are capitalized: compare on
            # the lowered copy, return the original spelling.
            lowered = {c.lower(): c for c in cands}
            for cand in difflib.get_close_matches(word, list(lowered), n=3, cutoff=0.66):
                orig = lowered[cand]
                if orig not in out:
                    out.append(orig)
        return out[:limit]

    def _lexical_probe(self, query: str) -> tuple[bool, bool]:
        """Cheap lexical probe: (any candidate, strong exact/FTS candidate). No embeddings."""
        if not query:
            return False, False
        strong = bool(self._exact(query) or self._synonym_ids(query))
        for field, index in (
            ("keys", "card_keys_fts"),
            ("name_words", "card_words_fts"),
            ("search_text", "card_text"),
        ):
            try:
                if self._fts(field, index, query, limit=10):
                    strong = True
                    break
            except Exception as exc:
                log.debug("lexical probe %s: %s", index, exc)
        if strong:
            return True, True
        try:
            return bool(self._fts("keys_trigram", "card_trigram_fts", query, limit=10)), False
        except Exception as exc:
            log.debug("trigram probe: %s", exc)
            return False, False

    def _void_hint_suffix(self, name: str) -> str:
        # Explain WHY the suggestion list is empty and where to go next
        # (audit R65; symmetric with object()'s miss paths).
        try:
            any_lex, strong_lex = self._lexical_probe(name)
        except Exception:  # pragma: no cover - probe is best effort
            return ""
        if strong_lex:
            return (
                " Термин встречается в карточках (описания/тексты) — возьмите "
                "точное имя или canonical_id из выдачи search()."
            )
        if not any_lex:
            return (
                " Термин не встречается ни в именах, ни в описаниях корпуса — "
                "поищите в search() другими словами."
            )
        return ""

    def _weak_candidate_score(self, query: str) -> float:
        """Similarity of a trigram-only identifier to its nearest known name."""
        import difflib
        ql = query.lower().replace("ё", "е")
        return max((difflib.SequenceMatcher(None, ql, n.lower().replace("ё", "е")).ratio() for n in self._suggest(query)), default=0.0)

    def _suggest_timed(self, query: str) -> tuple[list[str], float]:
        # The near-name path is a real DB-trigram phase (20 queries, ~1s on
        # junk). Callers must account for it in took_ms under "suggest"
        # instead of letting it vanish into "overhead" (audit R65).
        t = time.perf_counter()
        out = self._suggest(query)
        return out, (time.perf_counter() - t) * 1000.0

    def _miss_key(self, name: str, kind: str | None = None, version: str | None = None) -> str:
        return f"{kind or '*'}|{version or '*'}|{(name or '').strip().lower()}"

    def _remember_miss(self, key: str, payload: dict[str, Any]) -> dict[str, Any]:
        if key.endswith("|lex"):
            # force_lexical answers are diagnostics: always marked, never
            # cached (audit R58 / fb-96e7d1a06413) — even an empty result keeps
            # the degraded marker instead of a silent cached miss.
            payload = dict(payload)
            payload.setdefault("degraded", ["requested_lexical_only"])
            payload.setdefault(
                "degraded_note",
                "Запрос выполнен только лексическими каналами (force_lexical=true)."
            )
            return payload
        # R87 / fb-a3dcab1773c5: a miss computed while embedding/rerank was
        # degraded used to stick in the negative cache even after the backend
        # recovered — the audit saw an empty degraded answer served minutes
        # later. Like degraded positives, retry on the next call.
        if payload.get("degraded"):
            return payload
        # Even an intentional miss must tell the agent how to report it (audit R46).
        payload.setdefault(
            "feedback_hint",
            "Если результат не устраивает или нашли неточность — вызовите "
            "feedback(message='что не так', category='wrong_answer', "
            "query='...', expected='...'); отзыв сохраняется для разработчиков.",
        )
        # Keep a bounded cache of negative lookups to avoid repeated expensive fallback work.
        with self._cache_lock:
            if len(self._miss_cache) > 512:
                # Mass clear evicted HOT entries too: the next repeat
                # recomputed with float jitter and re-cached a different
                # answer (audit R75 / fb-5c71e44228a7). Evict the oldest
                # third LRU-style instead.
                for _k in list(self._miss_cache)[:192]:
                    self._miss_cache.pop(_k, None)
            # Store a copy: callers (the public search wrapper) annotate their own
            # answer with request-specific meta fields, which must not leak into
            # later cache hits with a different limit.
            self._miss_cache[key] = dict(payload)
        return payload

    def _remember_positive(self, key: str, payload: dict[str, Any]) -> dict[str, Any]:
        if key.endswith("|lex"):
            # Diagnostic (force_lexical) answers must not poison any cache
            # (audit R58 / fb-96e7d1a06413).
            return payload
        # R96 / TrimAll-cache incident: with a cold rerank backend only one
        # candidate gets scored (rerank_coverage.scored_results=1, complete=false),
        # and that lone score can crown a random title match — the garbage answer
        # then sticks in the positive cache after the backend recovers. Recompute
        # instead of caching such thin-rerank answers.
        _cov = payload.get("rerank_coverage") or {}
        if (
            _cov.get("attempted")
            and not _cov.get("complete")
            and int(_cov.get("scored_results") or 0) < 3
        ):
            return payload
        # Fresh searches are expensive (embeddings + cross-encoder). Exact repeats are cheap.
        with self._cache_lock:
            if len(self._positive_cache) > 256:
                # LRU eviction, not clear(): see audit R75 / fb-5c71e44228a7.
                for _k in list(self._positive_cache)[:96]:
                    self._positive_cache.pop(_k, None)
            self._positive_cache[key] = dict(payload)
        return payload

    @staticmethod
    def _similar(a: str, b: str) -> float:
        import difflib
        return difflib.SequenceMatcher(None, a.lower().replace('ё', 'е'), b.lower().replace('ё', 'е')).ratio()

    def _dl1_names(self, word: str, limit: int = 5) -> list[str]:
        """Card names within ONE Damerau-Levenshtein edit of a bare word,
        adjacent transposition included: trigram FTS cannot cross
        'наити'→'Найти' (audit R76 / fb-1d225ca4c601). Only names of
        comparable length are pair-checked, so the scan stays cheap."""
        w = (word or "").lower().replace("ё", "е")
        if len(w) < 3 or self._exact_lower is None:
            return []
        out: list[tuple[int, str]] = []
        for name in self._exact_lower:
            if name == w or abs(len(name) - len(w)) > 1:
                continue
            if _edit_within_one(w, name):
                out.append((abs(len(name) - len(w)), name))
        out.sort()
        return [n[:1].upper() + n[1:] for _, n in out[:limit]]

    def _parameterized_card_names(self) -> set[str]:
        """Cached set of card names containing '<' (parameterized owners/members).

        Audit R156/D-1: object() needs to know whether a type has members
        described only in parameterized forms. Checking these cached card
        names answers the same question as scanning has_method/has_property
        with string::starts_with(in.name, '<Type>.<'), without the ~3 s cold
        full-edge scans (~18 ms once for the whole corpus).
        """
        if self._param_card_names is None:
            try:
                rows = self._execute(
                    "SELECT VALUE name FROM card WHERE name CONTAINS '<' GROUP BY name"
                ) or []
                self._param_card_names = {
                    str(n)
                    for group in rows
                    for n in (group or [])
                    if isinstance(n, str) and "<" in n
                }
            except Exception:
                self._param_card_names = set()
        return self._param_card_names

    def _template_cards(self, parent: str | None) -> list[dict[str, Any]]:
        """Parameterized cards 'Шаблон.<Плейсхолдер>' for a resolved parent
        (audit R109/1). The corpus stores the literal placeholder, never real
        metadata names like 'СправочникСсылка.Номенклатура'."""
        p = str(parent or "").strip()
        if not p:
            return []
        # R110/N6: the corpus is static at runtime, and this SQL CONTAINS scan
        # costs ~46 ms on every dotted-miss search — including cache hits.
        tcache = getattr(self, "_template_cache", None)
        if tcache is None:
            tcache = {}
            self._template_cache = tcache
        if p in tcache:
            return list(tcache[p])
        try:
            rows = self._execute(
                "SELECT name, kind FROM card WHERE name CONTAINS $p "
                "AND name CONTAINS '<' LIMIT 30",
                {"p": p + ".<"},
            ) or []
            ppl = p.lower().replace("ё", "е") + ".<"
            out: list[dict[str, Any]] = []
            seen: set[tuple[str, str]] = set()
            for group in rows:
                for row in (group or []):
                    n = str(row.get("name") or "")
                    if not n.lower().replace("ё", "е").startswith(ppl):
                        continue
                    key = (n, str(row.get("kind") or ""))
                    if key in seen:
                        continue
                    seen.add(key)
                    out.append({"name": n, "kind": row.get("kind")})
            out.sort(
                key=lambda r: (
                    {"type": 0, "constructor": 1}.get(str(r.get("kind")), 2),
                    r["name"],
                )
            )
            if len(tcache) >= 512:
                tcache.clear()
            tcache[p] = list(out)
            return out
        except Exception as exc:  # pragma: no cover - diagnostics only
            log.debug("template cards lookup: %s", exc)
            return []

    @staticmethod
    def _align_coverage_with_query(payload: dict[str, Any], original_query: str) -> None:
        """Recalculate lexical coverage against the caller's original words.

        On query_correction branches the answer is computed for the corrected
        name, so the nested coverage judge would otherwise report the
        correction's own tokens as 'covered' for a different user query
        (audit R123/M-1: 'ПолучитьВнешнююКомпоненту' -> 'Подключить...' had
        covered=['подключитьвнешнююкомпоненту'], uncovered=[]). The correction
        marker itself is the honesty signal; low_confidence is not added here.
        """
        if not payload.get("results"):
            payload.pop("covered_query_words", None)
            payload.pop("uncovered_query_words", None)
            payload.pop("partial_coverage_note", None)
            return
        ql = (original_query or "").lower().replace("ё", "е")
        words = [w for w in re.findall(r"[а-яё]{4,}", ql) if w not in _CONCEPT_STOPWORDS]
        words += [w for w in re.findall(r"[a-z]{3,}", ql) if w not in _EN_STOPWORDS]
        # Audit R128/N-3: repeated words are one query term, not hundreds of
        # 'covered' entries; preserve order of first occurrence.
        words = list(dict.fromkeys(words))
        first = payload["results"][0]
        name_l = str(first.get("name") or "").lower().replace("ё", "е")
        en_l = str(first.get("english_name") or "").lower()
        hay = name_l + " " + en_l
        # Audit R128/N-4 ('Тип.Член') and R132/M-1 ('Владелец Член' through a
        # space): the owner segment is covered by rank1's owner, so
        # partial_coverage_note must not call it missed.
        hay += " " + Searcher._owner_hay(first, original_query, words)
        # Audit R212/M-2: same english_substr rule as _covers_row — on a row
        # reached through that channel, a glued English-name substring is not
        # coverage (the full English name still is).
        _es_first = "english_substr" in (first.get("sources") or {})
        _hay_noen_f = name_l + " " + Searcher._owner_hay(first, original_query, words)

        def _covered_w(w: str) -> bool:
            if not (w == name_l or w == en_l or w in hay or Searcher._stem_covers(w, hay)):
                return False
            if (
                _es_first
                and w.isascii()
                and w != en_l
                and not (w in _hay_noen_f or Searcher._stem_covers(w, _hay_noen_f))
            ):
                return False
            return True

        covered = [w for w in words if _covered_w(w)]
        # R211/M-3: the owner phrase is credited atomically here too.
        covered += Searcher._owner_atomic_extra(words, covered, first)
        payload["covered_query_words"] = covered
        payload["uncovered_query_words"] = [w for w in words if w not in covered]
        payload.pop("partial_coverage_note", None)

    @staticmethod
    def _clear_correction_weak(payload: dict[str, Any]) -> None:
        """Do not stack a generic weak_answer marker on an explicit correction.

        query_correction already names the exact substitution; a generic
        zero-coverage weak_answer and its "подобран только семантически" hint
        contradict it (audit R124/low: 'Массив.Даабвить' -> 'Массив.Добавить').
        Only a lone weak_answer is removed — other signals (gibberish,
        degraded, suspicious_owner) stay intact.
        """
        if not payload.get("low_confidence"):
            return
        if list(payload.get("confidence_signals") or []) not in (["weak_answer"], []):
            return
        payload.pop("low_confidence", None)
        payload.pop("weak", None)
        payload.pop("weak_note", None)
        payload.pop("confidence_signals", None)
        hint = re.sub(
            r"\s*Имя верхнего результата «[^»]+» не разделяет ни одного "
            r"содержательного слова запроса — он подобран только семантически\. "
            r"Проверьте альтернативы через object\(\)/graph\(\) и не выполняйте "
            r"найденные операции \(особенно деструктивные\) без подтверждения\.",
            "",
            str(payload.get("hint") or ""),
        ).strip()
        if hint:
            payload["hint"] = hint

    @staticmethod
    def _strip_stale_low_score_hint(payload: dict[str, Any]) -> None:
        """Remove a low-confidence sentence once its signal was retracted.

        Audit R128/N-2: concept/near-exact promotion may legitimately drop
        low_confidence, but the earlier prose «Низкая уверенность: лучший
        score … (порог 0.90 не пройден)» stayed in hint and contradicted
        the machine signals.
        """
        hint = str(payload.get("hint") or "")
        cleaned = re.sub(
            r"\s*Низкая уверенность: лучший score.*?начните с object\('Тип'\)\.",
            "",
            hint,
            count=1,
            flags=re.S,
        ).strip()
        if cleaned != hint.strip():
            payload["hint"] = cleaned

    @staticmethod
    def _id_query_hint(query: str) -> str:
        """Teach that record/canonical IDs go to object()/graph(), not search().

        Audit R128/N-5: search('card:...') and search('k<hex>') are ID lookups,
        not prose or mistyped names.
        """
        q = str(query or "").strip()
        if not (
            re.fullmatch(r"card:[A-Za-z0-9_-]+", q)
            or re.fullmatch(r"k[0-9a-f]{16}", q)
        ):
            return ""
        return (
            f"Похоже на идентификатор карточки ('{q}' — card:... или "
            "canonical_id): search() ищет по именам и ключевым словам. "
            f"Передайте этот ID напрямую в object('{q}') (или graph())."
        )

    def _promote_concept_cover(
        self,
        payload: dict[str, Any],
        query: str,
        signals: list[str],
        *,
        ordered_hits: list[Any] | None = None,
    ) -> None:
        """Rank prose questions by how much of their content the candidate
        names actually cover (audit R76 / fb-bb4129332863), refuse promotions
        that skip a keyword which is itself a card name (audit R77 /
        fb-e2920ad1288f), and warn when rank1 has zero lexical support
        (audit R77 / fb-2c25f43d6988).

        «как записать в журнал регистрации сообщение об ошибке при закрытии
        сеанса» lifted the bare stem match «Закрыть» (1 word) over
        «ЗаписьЖурналаРегистрации» (записать+журнал+регистрации) — promote the
        candidate covering >=2 more content words. «как вывести пользователю
        вопрос...» promoted an off-topic data-composer name while the global
        function «Вопрос» was never retrieved — do not trust coverage then.
        «как обойти все строки табличной части» lifted the destructive
        «Очистить» with zero shared words — a zero-coverage rank1 must carry
        a marker, not silent trust.
        """
        ql = (query or "").lower().replace("ё", "е")
        results = payload.get("results") or []
        # The coverage judge must see the wider group pool, not only the shown
        # slice: at limit=4 the right card was never visible to the heuristic
        # and the M3 promotion silently died (audit R81 / fb-15f244b79a80).
        # fb-298985ca3f63: widen at every limit below the pool, not only when
        # the page was tiny — otherwise the same query promotes at limit=11
        # and stays un promoted at limit=10, which reads as a stale cache.
        scan = list(results)
        if ordered_hits is not None and len(scan) < 30:
            try:
                seen_keys = {
                    str(row.get("canonical_id") or row.get("name") or "") for row in scan
                }
                for row in self._group(ordered_hits[:30]):
                    key = str(row.get("canonical_id") or row.get("name") or "")
                    if key and key not in seen_keys:
                        seen_keys.add(key)
                        scan.append(row)
            except Exception as exc:  # pragma: no cover - heuristic extra pass
                log.debug("concept-cover widen failed: %s", exc)
        prose_words = [
            w for w in re.findall(r"[а-яё]{4,}", ql) if w not in _CONCEPT_STOPWORDS
        ]
        # R87 / fb-c62d4d938bf1: «get current date» trusted the false-friend
        # card «Текущая@ПозицияВПотоке» (0.54) unmarked — only Cyrillic words
        # were counted. English content words join the judge and match the
        # rows' english_name below.
        prose_words += [
            w for w in re.findall(r"[a-z]{3,}", ql) if w not in _EN_STOPWORDS
        ]
        # Audit R128/N-3: deduplicate repeated query words, keep first order.
        prose_words = list(dict.fromkeys(prose_words))
        # fb-5db5b0e83e91 / fb-3c98336af3de: even ONE content word is enough
        # for the zero-coverage marker («Как дела» let a confidently reranked
        # speech card pass unmarked although rank1 shares no stem with the
        # question); the promotion path below still needs 6+.
        if not results or not prose_words:
            return
        raw_tokens = set(re.findall(r"[A-Za-zА-Яа-яЁё0-9_]+", query or ""))
        first_row = results[0]
        first_name = str(first_row.get("name") or "")
        _qtoks_pre = {
            t.lower().replace("ё", "е") for t in raw_tokens
        }
        # A literal card-name token in a multi-word prose query is not proof
        # of a complete answer ('PNG' for 'сохранить картинку в файл png'):
        # let the narrow literal-anchor check below judge it (audit R121/2).
        _anchor_l = first_name.lower().replace("ё", "е")
        # A literal verb/intent token ('Существует' in 'проверить существует ли файл')
        # already answers the action; only noun/entity literal anchors ('PNG')
        # can be a false-complete answer (audit R121/2, R88-2).
        _anchor_is_verb = (
            _anchor_l in _EN_VERB_WORDS
            or _anchor_l.endswith(("ть", "ет", "ит", "ут", "ют", "ла", "ли"))
        )
        _literal_probe = bool(
            first_name
            and not _anchor_is_verb
            and _anchor_l in _qtoks_pre
            and len(prose_words) >= 3
            and float(first_row.get("score") or 0.0) < 0.95
            # Audit R207/M-1: a pure enumeration of БиблиотекаКартинок names
            # is not prose — every content token IS a requested card, so a
            # rank1 carrying the exact token name answers part of the query
            # directly (the documented enumeration rights). Without this the
            # same query lost the exemption only when rerank pulled the score
            # under 0.95 (limit=50: rank1 'ПометитьНаУдаление' 0.886 ->
            # weak_answer, while limit 5/10/30 scored 1.0 and stayed clean),
            # contradicting the documented unconditional rule. Genuine prose
            # ('сохранить картинку в файл png') keeps the literal-anchor
            # probe and its partial marker.
            and not self._pure_picture_enumeration(query or "")
        )
        # High-scoring Russian prose with near-zero lexical overlap is another
        # overconfidence zone ('найти элемент справочника по строке' -> 0.951794
        # on a construct with only 'строке' covered; audit R121/2).

        # R123/M-1: a bare CamelCase compound ('НайтиПоНаименованию') must not
        # be declared fully covered by a short shared prefix ('НайтиПоИмени' ->
        # stem 'найтипо'). For single-token compound queries require a long
        # shared stem so inflections still match but distinct methods do not.
        bare_compound = len(raw_tokens) == 1 and len(ql) >= 10

        def _covers_row(row: dict[str, Any]) -> list[str]:
            name_l = str(row.get("name") or "").lower().replace("ё", "е")
            if not name_l:
                return []
            # fb-c62d4d938bf1: English query words match the card's English
            # name too («current» ⊂ CurrentDate).
            en_l = str(row.get("english_name") or "").lower()
            hay = name_l + " " + en_l
            # Audit R128/N-4 ('Тип.Член') and R132/M-1 ('Владелец Член'
            # through a space): the owner segment is covered by rank1's
            # owner/type, not an uncovered query word.
            hay += " " + self._owner_hay(row, query, prose_words)
            # Audit R212/M-2: coverage bought through the english_substr
            # channel is not lexical coverage. 'message box' -> rank1 via
            # english_substr credited 'message'/'box' as covered from the
            # glued 'showmessagebox', contradicting the documented rule that
            # a substring-matched query word "не считается покрытым"
            # (audit R140/L-3) — the bare-token branch (R123/M-1) already
            # ruled 'messagebox' uncovered. When THIS row carries the
            # english_substr channel, an ASCII word counts only if it is
            # covered without that glued English name (equal name, Russian
            # name/owner text).
            _es_row = "english_substr" in (row.get("sources") or {})
            _hay_noen = name_l + " " + self._owner_hay(row, query, prose_words)
            # R123/M-1: a bare CamelCase compound must match the FULL name (or
            # a 1-2 char typo of it), never a shared stem/prefix: 'НайтиПоИмени'
            # vs 'НайтиПоНаименованию', 'НайтиПоСсылкам' vs 'НайтиПоСсылке',
            # 'ПодключитьВнешнююКомпоненту' vs 'ПолучитьВнешнююКомпоненту'.
            if bare_compound and len(prose_words) == 1:
                word = prose_words[0]
                full_match = word == name_l or word == en_l
                typo_match = (
                    abs(len(word) - len(name_l)) <= 2
                    and difflib.SequenceMatcher(None, word, name_l).ratio() >= 0.92
                )
                return [word] if full_match or typo_match else []
            name_stems = [st for st in self._word_stems(name_l) if len(st) >= 5]
            covered: list[str] = []
            for word in prose_words:
                if (
                    word in hay
                    or self._stem_covers(word, hay)
                    or any(ns in word for ns in name_stems)
                ):
                    if (
                        _es_row
                        and word.isascii()
                        and word != en_l
                        and not (
                            word in _hay_noen
                            or self._stem_covers(word, _hay_noen)
                        )
                    ):
                        continue
                    covered.append(word)
            covered += Searcher._owner_atomic_extra(prose_words, covered, row)
            return covered

        def _covers(name_l: str) -> list[str]:
            return _covers_row({"name": name_l})

        first_cover = _covers_row(first_row)
        # Expose exact lexical coverage for prose queries even when the
        # normalized score is high: rank1 can be a literal token ('PNG')
        # while the action/object words remain uncovered (audit R121/2).
        payload["covered_query_words"] = list(first_cover)
        payload["uncovered_query_words"] = [
            w for w in prose_words if w not in first_cover
        ]
        _shallow_probe = _literal_probe
        # Exact EN identity of the top card ('value table' -> ValueTable) is a
        # name-backed answer, not a fuzzy guess: do not mark it low_confidence.
        # Multi-word only: a single-word query already has its own exact-name gates.
        _en_top_key = (
            _en_phrase_key(ql)
            if len(re.findall(r"[a-z0-9_]+", ql)) >= 2
            else None
        )
        _is_generic_lift = False
        _exact_name_hit = bool(
            first_name and not _literal_probe and (
                first_name.lower() in {t.lower() for t in raw_tokens}
                or self._name_in_query(first_name, query or "")
                or (_en_top_key and _en_top_key in _row_en_exact_keys(first_row))
            )
        )
        if _exact_name_hit:
            # Audit R125/4: generic-verb exact-name hit on prose is not a
            # reliable anchor when score is low; keep weak marker path.
            for w in re.findall(r"[а-яёa-z]{3,}", ql):
                if not _near_exact_word(w, first_name):
                    continue
                wl = w.lower().replace("ё", "е")
                for gv in _GENERIC_VERB_LIFTS:
                    gvs = next(iter(self._word_stems(gv)), "")
                    if gvs and gvs in wl:
                        _is_generic_lift = True
                        break
                if _is_generic_lift:
                    break
            if not (_is_generic_lift and float(first_row.get("score") or 0.0) < 0.75 and len(prose_words) >= 2 and 0 < len(first_cover) < len(prose_words)):
                return

        def _lift_evidence() -> str:
            # fb-ee8ba1a3e94c: a near-exact rank1 keeps its exemption only
            # while the lift has inflection evidence («гистограмму» ->
            # Гистограмма). English alias matches carry no case evidence at
            # all; generic verb forms picked up from a subordinate clause
            # («закрытии» -> Закрыть) lose the exemption under 0.75.
            for w in re.findall(r"[а-яё]{4,}", ql):
                if not _near_exact_word(w, first_name):
                    continue
                for gv in _GENERIC_VERB_LIFTS:
                    gvs = next(iter(self._word_stems(gv)), "")
                    if gvs and gvs in w:
                        return "generic"
            if any(
                _near_exact_word(w, first_name)
                for w in re.findall(r"[a-z]{3,}", ql)
                if w not in _EN_STOPWORDS
            ):
                return "en"
            return ""
        _lift = _lift_evidence()
        # R85 / fb-757ad4c8ffd6: «получить полный путь» trusted a false-friend
        # card (ПолучитьРежимПолнотекстовогоПоиска, score 0.727 under the
        # documented 0.90 threshold, rerank returned no scores) with no
        # marker at all: a prose rank1 covering <=1 content word below the
        # threshold must carry weak_answer whatever the promotion heuristic
        # decides next (retracted if a promotion follows). Zero-coverage (0
        # shared words) stays with its own note below; a near-exact promoted
        # name is a name-backed answer and stays unmarked (audit R19 tests).
        near_exact_hit = str((payload.get("near_exact_promoted") or {}).get("name") or "")
        if (
            len(prose_words) >= 2
            and 0 < len(first_cover) < len(prose_words)
            and float(first_row.get("score") or 0.0) < 0.90
            # fb-ee8ba1a3e94c: a near-exact lift survives a low score only
            # when the lifted name is the artifact itself («Гистограмма» from
            # «построить гистограмму»); when rank1 is a generic verb form
            # picked up from a subordinate clause («Закрыть» at 0.58 from
            # «при закрытии формы»), the marker stays.
            and (
                near_exact_hit != first_name
                or _lift == "en"
                or (_lift == "generic" and float(first_row.get("score") or 0.0) < 0.75)
                # Audit R125/4: generic verb is the same as rank1 name and
                # score is low on prose — keep partial marker.
                or (_is_generic_lift and float(first_row.get("score") or 0.0) < 0.75)
            )
        ):
            payload["low_confidence"] = True
            if "weak_answer" not in signals:
                signals.append("weak_answer")
            # Verbs are intent, not artifact: 'get'/'write' need not appear
            # in a card name for the answer to be complete (fb-5919c4dd9f8c
            # follow-up); they stay in the coverage denominator (an uncovered
            # verb still tells the zero-coverage story) but never in 'missing'.
            missing = [
                w for w in prose_words
                if w not in first_cover and w not in _EN_VERB_WORDS
            ][:3]
            partial_note = (
                "Верхний результат «" + first_name + "» покрывает только «"
                + "/".join(first_cover) + "» из содержательных слов запроса («"
                + ", ".join(prose_words) + "»), а его score "
                + "не достигает порога уверенности 0.900"
                + f" (не поддержано: {', '.join(missing)}). Проверьте альтернативы "
                "через object()/graph()."
            )
            # R93 / fb-271c91417e81: name the pool candidates that DO cover a
            # missing word, so a marked query still steers the agent to the
            # right card instead of leaving the true target off the page.
            leads: list[str] = []
            for w in missing[:2]:
                for row in scan[1:20]:
                    nm = str(row.get("name") or "")
                    if not nm or nm == first_name or w not in _covers_row(row):
                        continue
                    own = str(row.get("type_name") or "").strip()
                    leads.append(
                        "'" + nm + ("@" + own if own else "") + "' покрывает '" + w + "'"
                    )
                    break
            if leads:
                partial_note += " Покрыть пропущенное слово могут: " + "; ".join(leads) + "."
            payload["partial_low_score_note"] = partial_note
            payload["hint"] = (str(payload.get("hint") or "") + " " + partial_note).strip()
        # R98 / fb-f4fb0208bed3: intent-verb coverage. A prose query whose
        # ACTION (close/закрыть/…) is absent from the whole rank1 context is
        # answered by a noun, not by a doer. English side: rerank 1.0 must not
        # pass it unmarked. Russian side additionally requires a MODIFIER-only
        # compound («ДляТекущегоРезультата»): «МакетИерархии» has a novel
        # non-modifier part and a legitimate noun answer stays silent
        # (test_legitimate_prose_with_strong_hit_has_no_low_confidence).
        ru_intents: list[tuple[str, tuple[str, ...]]] = []
        for inf, stems_v in _RU_INTENT_VERBS.items():
            if any(tok.startswith(inf[:6]) for tok in re.findall(r"[а-яё]{6,}", ql)):
                ru_intents.append((inf, stems_v))
        en_intents: list[tuple[str, tuple[str, ...]]] = []
        for tok in re.findall(r"[a-z]{4,}", ql):
            key = tok if tok in _EN_INTENT_VERBS else (tok[:-1] if tok[:-1] in _EN_INTENT_VERBS else None)
            if key:
                en_intents.append((key, _EN_INTENT_VERBS[key]))
        _modifier_parts = ("для", "текущ", "нов", "данн", "этот", "проч", "иной", "соотв", "выбран")
        _name_parts = [
            p.lower().replace("ё", "е")
            for p in re.sub(r"(?<!^)(?=[А-ЯЁ])", " ", first_name).split()
            if len(p) >= 2
        ]

        def _is_modifier(part: str) -> bool:
            return any(part == m or part.startswith(m) for m in _modifier_parts)

        def _part_covered(part: str) -> bool:
            if len(part) < 4 or _is_modifier(part):
                return True
            return any(
                st in ql for st in self._word_stems(part) if len(st) >= 4
            ) or part in ql

        if (ru_intents or en_intents) and len(prose_words) >= 3:
            # R98: verb intent is checked against name+english only.
            # Owner/description often contain the action as a noun
            # («СохранениеОформления…», «без сохранения…») and would hide a
            # missing verb; description is also noisy for false friends.
            ctx_parts = [
                first_name,
                str(first_row.get("english_name") or ""),
            ]
            _ctx = re.sub(r"[^a-zа-я0-9]+", "", " ".join(ctx_parts).lower().replace("ё", "е"))
            uncovered_v: list[str] = [
                inf for inf, stems_v in (en_intents if re.search(r"[a-z]{4,}", ql) else [])
                if not any(st in _ctx for st in stems_v)
            ] + [
                inf for inf, stems_v in ru_intents
                if not any(st in _ctx for st in stems_v)
            ]
            ru_fire = bool(ru_intents) and len(_name_parts) >= 2 and all(
                _part_covered(p) for p in _name_parts
            )
            if len(uncovered_v) >= (len(en_intents) + len(ru_intents) if not ru_fire else len(ru_intents)) and (
                len(uncovered_v) == len(en_intents) + len(ru_intents)
            ) and (
                en_intents or ru_fire
            ):
                payload["low_confidence"] = True
                if "weak_answer" not in signals:
                    signals.append("weak_answer")
                vnames = ", ".join(uncovered_v[:3])
                note = (
                    "Действие запроса («" + vnames + "») не встречается в имени, описании и"
                    " владельце верхнего результата «" + first_name + "» — это существительное"
                    " рядом с темой, а не исполнитель; проверьте альтернативы через"
                    " object()/search() с формой глагола."
                )
                payload["hint"] = (str(payload.get("hint") or "") + " " + note).strip()
        if len(scan) >= 3 and len(prose_words) >= 6:
            # Coverage may not outrank a keyword that is itself a card name
            # (nouns only — verb forms like «записать» are covered by stems,
            # not retrieved by name): if nobody in the pool covers it, the
            # retrieval already missed the point and the heuristic must
            # shuffle nothing (audit R77 / fb-e2920ad1288f).
            pool_cover: set[str] = set()
            for row in scan[:20]:
                pool_cover.update(_covers_row(row))
            def _is_answer_name(word: str) -> bool:
                # Global-function names only («Вопрос»): _exact() also answers
                # via keys/english, and a PROPERTY named «Сообщение» is an
                # argument of the question, not its answer (M3 stays
                # promoted). Warm map; one indexed probe when cold.
                if self._exact_lower is not None:
                    if self._card_kind_lower is None:
                        rows = self._execute(
                            "SELECT kind, name FROM card"
                            " WHERE kind = 'global_function' LIMIT 4000"
                        ) or []
                        mapping: dict[str, None] = {}
                        for row in (rows[0] if rows else []):
                            nm = str(row.get("name") or "").lower()
                            if nm:
                                mapping.setdefault(nm, None)
                        self._card_kind_lower = mapping
                    return word in self._card_kind_lower
                rows = self._execute(
                    "SELECT id FROM card WHERE name = $w AND kind = 'global_function'"
                    " LIMIT 1",
                    {"w": word},
                ) or []
                return bool(rows[0] if rows else [])
            missed_names = [
                w for w in prose_words
                if w not in pool_cover and not w.endswith(("ть", "ти", "чь", "сть"))
                and _is_answer_name(w)
            ]
            if missed_names:
                return
            best_row, best_cover = None, first_cover
            for row in scan[1:21]:
                cover = _covers_row(row)
                if len(cover) > len(best_cover):
                    best_row, best_cover = row, cover
            if best_row is not None and len(best_cover) >= len(first_cover) + 2:
                if best_row in results:
                    results.remove(best_row)
                    results.insert(0, best_row)
                else:
                    # The winner lives only in the wider pool: it takes the
                    # first shown slot and the last shown group leaves the
                    # page (more_results already says the pool is longer).
                    results.insert(0, best_row)
                    if len(results) > 1:
                        results.pop()
                for index, row in enumerate(results, 1):
                    row["rank"] = index
                payload["low_confidence"] = True
                if "conceptual_intent" not in signals:
                    signals.append("conceptual_intent")
                promoted_name = str(best_row.get("name") or "")
                # A near-exact label left on the displaced card would claim
                # rank1 for a name that just lost it (audit R81 repro check).
                marker = payload.get("near_exact_promoted") or {}
                if marker and str(marker.get("canonical_id") or "") != str(
                    best_row.get("canonical_id") or ""
                ):
                    payload.pop("near_exact_promoted", None)
                    hint_text = str(payload.get("hint") or "")
                    hint_text = re.sub(
                        r"\s*Карточка «[^»]*» поднята как точное совпадение "
                        r"по словоформе из запроса[^.]*\. "
                        r"Передайте canonical_id в object\(\)/graph\(\), "
                        r"чтобы уточнить объект\.",
                        "",
                        hint_text,
                    )
                    hint_text = re.sub(
                        r"\s*Точное совпадение найдено, но score.*?"
                        r"near_exact_promoted\.",
                        "",
                        hint_text,
                    )
                    if "promotion_caveat" in payload:
                        payload.pop("promotion_caveat", None)
                    payload["hint"] = hint_text.strip()
                # «Уточните владельца» advice was about the displaced cards,
                # not about the promoted answer — and with the near-exact
                # label suppressed on prose there is no marker to anchor the
                # cleanup, so strip it whenever promotion succeeds
                # (audit R81 / gate R82-8).
                payload["hint"] = re.sub(
                    r"\s*Методы .*? определены у нескольких типов;.*?"
                    r"для конкретного типа\.\s*",
                    " ",
                    str(payload.get("hint") or ""),
                ).strip()
                # The promoted card answers the partial-coverage complaint —
                # do not leave the retracted doubt in the hint (fb-757ad4c8ffd6).
                stale_partial = payload.pop("partial_low_score_note", None)
                if stale_partial:
                    payload["hint"] = re.sub(
                        r"\s{2,}",
                        " ",
                        str(payload.get("hint") or "").replace(stale_partial, ""),
                    ).strip()
                # Audit R136/N-1: after promotion rank1 changed, so top-level
                # coverage/partial note must describe the NEW rank1, not the
                # displaced one (concept_promoted keeps the comparison).
                new_first_cover = _covers_row(best_row)
                payload["covered_query_words"] = list(new_first_cover)
                payload["uncovered_query_words"] = [
                    w for w in prose_words if w not in new_first_cover
                ]
                stale_partial = payload.pop("partial_coverage_note", None)
                if stale_partial:
                    payload["hint"] = re.sub(
                        r"\s{2,}", " ",
                        str(payload.get("hint") or "").replace(stale_partial, ""),
                    ).strip()
                payload["concept_promoted"] = {
                    "name": promoted_name,
                    "covered_words": best_cover,
                    "previous_top": first_name,
                    "previous_top_words": first_cover,
                }
                if (
                    payload.get("uncovered_query_words")
                    and float(best_row.get("score") or 0.0) >= 0.90
                    and not payload.get("low_confidence")
                ):
                    payload["partial_coverage_note"] = (
                        "Верхний результат «" + promoted_name + "» не покрывает слова запроса ("
                        + ", ".join(payload["uncovered_query_words"][:4])
                        + "); см. covered_query_words / uncovered_query_words."
                    )
                note = (
                    f"Запрос похож на смысловой вопрос: карточка «{promoted_name}» покрывает "
                    f"больше его ключевых слов ({', '.join(best_cover[:4])}), чем прежняя rank1 "
                    f"«{first_name}»"
                    + (f" ({', '.join(first_cover[:2])})" if first_cover else " (ни одного)")
                    + ". Проверьте объект через object()/graph() — смысловое ранжирование может ошибаться."
                )
                payload["hint"] = (str(payload.get("hint") or "") + " " + note).strip()
                return
        # Zero-coverage rank1: purely semantic pick, no shared stem with the
        # question. The answer may still be right, but a rank1 the agent
        # trusts — possibly a destructive method — must say so (R77).
        if not first_cover and not payload.get("low_confidence"):
            payload["low_confidence"] = True
            if "weak_answer" not in signals:
                signals.append("weak_answer")
            if bare_compound and ql in first_name.lower().replace("ё", "е"):
                # Audit R126/F4: the whole requested token is literally inside
                # the rank1 name ('ФормаПоиска' -> 'ОсновнаяФормаПоиска'):
                # saying 'shares no content word' would be factually wrong.
                note = (
                    f"Запрошенное имя «{query.strip()}» целиком входит в более "
                    f"длинное имя «{first_name}», но точной карточки с таким "
                    "именем нет — это ближайшая кандидатура, а не точное "
                    "совпадение. Проверьте альтернативы через object()/graph() "
                    "и не выполняйте найденные операции без подтверждения."
                )
            else:
                note = (
                    f"Имя верхнего результата «{first_name}» не разделяет ни одного "
                    "содержательного слова запроса — он подобран только семантически. "
                    "Проверьте альтернативы через object()/graph() и не выполняйте "
                    "найденные операции (особенно деструктивные) без подтверждения."
                )
            payload["hint"] = (str(payload.get("hint") or "") + " " + note).strip()

        # R121/2: a normalized score >=0.90 must not hide an unaddressed
        # content word when rank1's own context does not cover it either
        # (repro: 'сохранить картинку в файл png' -> 'PNG'@ФорматКартинки).
        if (
            _shallow_probe
            and len(prose_words) >= 3
            and float(first_row.get("score") or 0.0) < 0.95
            and not str((payload.get("near_exact_promoted") or {}).get("name") or "")
            and not payload.get("low_confidence")
        ):
            _ctx_parts = [
                first_name,
                str(first_row.get("english_name") or ""),
                str(first_row.get("type_name") or ""),
                str(first_row.get("owner") or ""),
            ]
            for _st in (first_row.get("states") or [])[:2]:
                if isinstance(_st, dict):
                    _ctx_parts.extend([
                        str(_st.get(k) or "")
                        for k in ("description", "syntax", "name")
                    ])
            try:
                _extra = self._execute(
                    "SELECT description, notes FROM ONLY $id",
                    {"id": RecordID("card", str(first_row.get("id") or "").split(":", 1)[-1])},
                )
                if _extra and _extra[0]:
                    _ctx_parts.extend([
                        str(_extra[0].get(k) or "") for k in ("description", "notes")
                    ])
            except Exception:
                pass
            _ctx121 = " ".join(_ctx_parts).lower().replace("ё", "е")
            _hard121 = []
            for w in payload["uncovered_query_words"]:
                if w in _EN_VERB_WORDS or w.endswith(("ть", "ти", "чь", "сть")):
                    continue
                _ru121 = _EN_TOPIC_TRANSLATIONS.get(w, "")
                _syn121 = _TOPIC_SYNONYMS.get(_ru121, ())
                if (
                    w not in _ctx121
                    and (_ru121 or "zzz") not in _ctx121
                    and not any(s[:4] in _ctx121 for s in _syn121 if len(s) >= 4)
                ):
                    _hard121.append(w)
            if _hard121:
                payload["low_confidence"] = True
                if "weak_answer" not in signals:
                    signals.append("weak_answer")
                _note121 = (
                    "Верхний результат «" + first_name + "» не покрывает содержательные "
                    "слова запроса (" + ", ".join(_hard121[:4]) + ") ни в имени, ни в "
                    "описании/владельце; проверьте альтернативы через object()/search()."
                )
                payload["weak"] = True
                payload["weak_note"] = _note121
                payload["hint"] = (str(payload.get("hint") or "") + " " + _note121).strip()
            # Exact card name / literal-anchor miss disables further
            # promotion; coverage keys above tell the agent what was missed.
            if _literal_probe:
                return
        # R188: state-vs-action caveat. A Russian action infinitive plus a
        # same-root short/passive property ('провести документ' -> 'Проведен')
        # is a state flag, not the method that performs the action. Do not rank
        # it as an unqualified confident answer; point the agent to methods.
        if (
            not payload.get("low_confidence")
            and str(first_row.get("kind") or "") == "property"
            and len(prose_words) >= 2
        ):
            _state_name = first_name.lower().replace("ё", "е")
            _action_inf = [
                w for w in prose_words
                if len(w) >= 5 and w.endswith(("ть", "ти", "чь"))
                and w[:4] in _state_name
            ]
            if _action_inf and _state_name.endswith(("ен", "ан", "ат", "ит", "ут", "ыт")):
                payload["low_confidence"] = True
                payload["weak"] = True
                if "weak_answer" not in signals:
                    signals.append("weak_answer")
                _note_st = (
                    "Действие запроса («" + _action_inf[0] + "») и верхний результат «"
                    + first_name + "» имеют общий корень, но найденное — свойство-состояние, "
                    "а не метод, выполняющий действие. Проверьте методы через "
                    "search(..., kind='method') или уточните владельца через object()."
                )
                payload["weak_note"] = _note_st
                payload["hint"] = (str(payload.get("hint") or "") + " " + _note_st).strip()
        # Honest transparency for high-score prose where some content words
        # remain uncovered but no weak gate fired (audit R121/2): expose a
        # non-alarming machine-readable note instead of hiding the gap.
        # Keep it visible on promotion/correction branches too: uncovered
        # words are still real context for the agent (audit R125/3).
        if (
            not payload.get("low_confidence")
            and payload.get("uncovered_query_words")
            and float(first_row.get("score") or 0.0) >= 0.90
        ):
            payload["partial_coverage_note"] = (
                "Верхний результат «" + first_name + "» не покрывает слова запроса ("
                + ", ".join(payload["uncovered_query_words"][:4])
                + "); см. covered_query_words / uncovered_query_words."
            )

    def _search_impl(
        self,
        query: str,
        *,
        limit: int = 10,
        version: str | None = None,
        kind: str | None = None,
        force_lexical: bool = False,
        _anchor_probe: bool = False,
        _skip_rerank: bool = False,
    ) -> dict[str, Any]:
        query = " ".join((query or "").split())
        t_start = time.perf_counter()
        requested_limit = limit
        try:
            limit = max(0, min(int(limit), 50))
        except (TypeError, ValueError):
            limit = 10
        truncated_limit = isinstance(requested_limit, int) and requested_limit > limit
        if not query:
            return {
                "query": query, "results": [], "versions": self.versions, "truncated": truncated_limit,
                "hint": "Пустой запрос. Укажите имя объекта, путь 'Тип.Метод', фрагмент кода или ключевые слова 1С, например 'ТаблицаЗначений НайтиСтроки'.",
            }
        if limit == 0:
            return {
                "query": query, "results": [], "versions": self.versions, "truncated": truncated_limit,
                "hint": f"limit={requested_limit} — возвращено 0 объектов. Укажите limit >= 1.",
            }
        # Reject a version outside the loaded manifest before paying for
        # embeddings/rerank: an unknown version can never match any card.
        if version and self.versions and version not in self.versions:
            available = list(self.versions)
            chosen = max(available, key=_version_key) if available else None
            total_ms = round((time.perf_counter() - t_start) * 1000, 1)
            return self._remember_miss(
                self._miss_key(query, kind=kind, version=version)
                + ("|lex" if force_lexical else ""), {
                "query": query,
                "results": [],
                "suggestions": [],
                "versions": available,
                "available_versions": available,
                "version_note": {
                    "requested": version,
                    "available_versions": available,
                    "chosen_version": None,
                    "note": "Запрошенная версия отсутствует в базе; доступные версии перечислены в available_versions.",
                },
                "hint": (
                    f"Версия '{version}' не найдена. Доступные версии: {', '.join(available)}. "
                    "Уберите фильтр version или укажите одну из перечисленных."
                ),
                "took_ms": {"embedding": 0.0, "collect": 0.0, "rerank": 0.0, "overhead": total_ms, "total": total_ms},
                "rerank_applied": False,
            })
        # A known name that simply does not exist in the requested version is a
        # version mismatch, not a weak/muddy search (audit R47 / fb-7048fb1a0f9f).
        # object() already says this; search() must not hide it behind a generic
        # "similarity too weak" hint.
        if version and "." not in query:
            exact_rows = self._find_object(query)
            # _find_object caps at 40 rows ordered by version DESC, so the
            # versions of its rows alone are biased toward the newest state.
            # The «does not exist in this version» claim needs the answer over
            # ALL same-name cards (audit R81 / fb-94e65d639bc0:
            # search('найти', version='8.3.10.2772', kind='method') asserted
            # absence while 101 method cards carry that version — the request
            # must fall through to the normal version-filtered search then).
            name_rows, covered = self._name_version_coverage(query, kind)
            if exact_rows and not name_rows:
                # Coverage probe came back empty (degraded query): keep the
                # old row-based answer rather than silently asserting nothing.
                name_rows, covered = len(exact_rows), {
                    v
                    for row in exact_rows
                    for v in (
                        row.get("versions")
                        or ([row["version"]] if row.get("version") else [])
                    )
                }
            if exact_rows and name_rows and version not in covered:
                # R111/1: available_versions is the SERVER list (help://schema);
                # the identity's own versions go into version_note, like object().
                identity_versions = sorted(
                    set(covered)
                    | {
                        v
                        for st in self._history(exact_rows[0].get("canonical_id"))
                        for v in (st.get("versions") or [])
                        if v
                    },
                    key=_version_key,
                )
                available = identity_versions
                first_state = available[0] if available else None
                note = (
                    f"Объект '{query}' существует, но не в версии '{version}'; "
                    f"первое состояние — {first_state}."
                )
                alt_state = self._state_in_version(
                    exact_rows[0].get("canonical_id"), version
                )
                alt_name = str(alt_state.get("name") or "") if alt_state else ""
                renamed_in_version = bool(alt_name) and alt_name.lower().replace("ё", "е") != str(
                    query
                ).lower().replace("ё", "е")
                if renamed_in_version:
                    # The identity IS in this version under its old/new name.
                    note = (
                        f"Объект '{query}' в версии '{version}' известен под именем "
                        f"'{alt_name}' (переименование той же личности)."
                    )
                return self._remember_miss(
                self._miss_key(query, kind=kind, version=version)
                + ("|lex" if force_lexical else ""), {
                    "query": query,
                    "results": [],
                    "suggestions": [],
                    "versions": [version],
                    "available_versions": list(self.versions),
                    "requested_version": version,
                    "version_note": {
                        "requested": version,
                        "available_versions": available,
                        "version_in_database": version in self.versions,
                        "first_state_version": first_state,
                        "chosen_version": None,
                        "note": note,
                        **(
                            {
                                "name_in_requested_version": str(alt_state.get("name")),
                                "state_id_in_requested_version": alt_state.get("id"),
                            }
                            if renamed_in_version
                            else {}
                        ),
                    },
                    "hint": (
                        note
                        + (
                            f" Запросите '{alt_state.get('name')}' в этой версии или "
                            "уберите фильтр version."
                            if renamed_in_version
                            else " Уберите фильтр version или уточните запрос; "
                            "это не промах поиска, а отсутствие объекта в версии."
                        )
                    ),
                    **(
                        {
                            "promotion_caveat": (
                                f"Имя '{query}' в версии '{version}' не совпадает ни с одной "
                                f"карточкой: личность существует под именем '{alt_state.get('name')}'. "
                                "Пустая выдача вызвана фильтром version и переименованием, "
                                "а не отсутствием объекта."
                            )
                        }
                        if renamed_in_version else {}
                    ),
                    "took_ms": {
                        "embedding": 0.0, "collect": 0.0, "rerank": 0.0,
                        "overhead": round((time.perf_counter() - t_start) * 1000, 1),
                        "total": round((time.perf_counter() - t_start) * 1000, 1),
                    },
                    "rerank_applied": False,
                })
        miss_key = self._miss_key(query, kind=kind, version=version)
        pos_key = f"{miss_key}|{limit}"
        if force_lexical:
            # A diagnostic answer must never poison the normal cache.
            miss_key += "|lex"
            pos_key += "|lex"
        if _skip_rerank:
            # Trial probes for query_correction must not cache an answer
            # without rerank scores under the normal key (R107/N1/N2).
            miss_key += "|trial"
            pos_key += "|trial"
        with self._cache_lock:
            cached_ok = self._positive_cache.get(pos_key)
            if cached_ok is not None:
                # LRU touch (getattr: stubs in unit tests may lack it).
                getattr(self._positive_cache, "move_to_end", lambda _k: None)(pos_key)
                return self._cache_hit(cached_ok, t_start, query)
            cached_miss = self._miss_cache.get(miss_key)
            if cached_miss is not None:
                getattr(self._miss_cache, "move_to_end", lambda _k: None)(miss_key)
                return self._cache_hit(cached_miss, t_start, query)
        # Cheap, data-driven misses. No fixed whitelist of «known words»: valid 1С names
        # are checked against the database itself (exact/FTS/trigram), and only an
        # identifier-shaped query with zero lexical candidates is rejected early.
        ql = query.lower().replace('ё', 'е')
        qtokens = re.findall(r"[A-Za-zА-Яа-я0-9_]+", ql)
        bare_identifier = len(qtokens) == 1 and " " not in query
        if not qtokens:
            # Pure punctuation has no lexical or semantic signal: dense-only
            # hits (e.g. '???' -> 'Неопределено' at 0.96) look like success
            # and must not be served as one (audit R59 / fb-9b766e8ed7dd).
            total_ms = round((time.perf_counter() - t_start) * 1000, 1)
            return self._remember_miss(miss_key, {
                "query": query, "results": [], "suggestions": [],
                "versions": [version] if version else self.versions,
                "available_versions": self.versions,
                "hint": (
                    "Запрос не содержит слов на поддерживаемых языках "
                    "(кириллица/латиница), а состоит лишь из знаков препинания, эмодзи, "
                    "спецсимволов или иероглифов, и не содержит терминов 1С. "
                    "Опишите задачу словами или используйте точное имя объекта."
                ),
                "took_ms": {"embedding": 0.0, "collect": 0.0, "rerank": 0.0, "overhead": total_ms, "total": total_ms},
                "rerank_applied": False,
            })
        if bare_identifier and len(qtokens[0]) <= 3 and not self._exact(query):
            total_ms = round((time.perf_counter() - t_start) * 1000, 1)
            # A digits-only query is not a truncated Latin acronym, so the
            # 'ТЗ' wording sends the agent hunting for the wrong thing
            # (audit R114 finding 8).
            if re.fullmatch(r"[0-9]+", qtokens[0]):
                short_hint = (
                    f"Запрос '{query}' состоит только из цифр: карточек справки "
                    "с цифровыми именами нет. Опишите задачу словами ('получить "
                    "из строки число') или передайте точное имя вида 'Тип.Метод'."
                )
            else:
                # Audit R169/N-5: name the abbreviation actually typed, not a
                # boilerplate 'ТЗ' example that sends the agent looking elsewhere.
                short_hint = self._short_abbrev_hint(qtokens[0])
            return self._remember_miss(miss_key, {
                "query": query, "results": [], "suggestions": [], "versions": [version] if version else self.versions,
                "available_versions": self.versions,
                "hint": short_hint,
                "took_ms": {"embedding": 0.0, "collect": 0.0, "rerank": 0.0, "overhead": total_ms, "total": total_ms},
                "rerank_applied": False,
            })
        if bare_identifier and not self._english_substring_ids(query):
            # Audit R140/L-3: a bare Latin token that is a substring of a real
            # english_name ('messagebox' -> 'DoMessageBox') must reach the weak
            # english_substr channel instead of being short-circuited as a miss.
            any_lex, strong_lex = self._lexical_probe(query)
            miss_shape = _shape_junk_tokens(query)
            # Audit R154/N-4: bare Latin-layout typos ('Masyive' -> 'Массив',
            # 'Arrray' -> 'Array') have no lexical candidate either; give them
            # the same unambiguous query_correction as Russian typos.
            is_mixed_script = bool(re.search(r"[А-Яа-яЁё]", query)) and bool(re.search(r"[A-Za-z]", query))
            latin_typo_probe = self._latin_layout_token(query) and (not any_lex or is_mixed_script)

            def _typo_miss(cand: str, typo_ms: float) -> dict[str, Any]:
                total_ms = round((time.perf_counter() - t_start) * 1000, 1)
                return self._remember_miss(miss_key, {
                    "query": query, "results": [], "suggestions": [cand],
                    "versions": [version] if version else self.versions,
                    "available_versions": self.versions,
                    "low_confidence": True,
                    "confidence_signals": ["weak_answer"],
                    "query_correction": {
                        "from": query,
                        "to": cand,
                        "note": (
                            f"Точного совпадения для '{query}' нет; проверьте "
                            f"'{cand}' через object()/graph() или повторите search()."
                        ),
                    },
                    "hint": (
                        f"Возможно, опечатка в имени: '{query}' близко к '{cand}' "
                        "(см. query_correction)."
                    ),
                    "took_ms": {"embedding": 0.0, "collect": 0.0, "rerank": 0.0, "suggest": typo_ms, "overhead": total_ms - typo_ms, "total": total_ms},
                    "rerank_applied": False,
                })

            if miss_shape and not any_lex:
                # R144/M-1: a plausible typo of a real 1С name ('Масссив' ->
                # 'Массив') can trip the shape-junk rule on a doubled letter.
                # Rescue an unambiguous close vocabulary name instead of a
                # dead-end gibberish miss; real keyboard noise has no close
                # match and stays gibberish (audit R74 / fb-ba51813c9583).
                _t_typo = time.perf_counter()
                _typo_cand = None
                if len(query) >= 4:
                    _vs = self._vocab_suggest([query.lower()], limit=5)
                    _close, _ = self._graph_close_candidates(query, _vs)
                    if len(_close) == 1 and self._find_object(_close[0]):
                        _typo_cand = _close[0]
                    elif not _typo_cand:
                        _typo_cand = self._latin_typo_candidate(query)
                _typo_ms = round((time.perf_counter() - _t_typo) * 1000, 1)
                if _typo_cand:
                    return _typo_miss(_typo_cand, _typo_ms)
                total_ms = round((time.perf_counter() - t_start) * 1000, 1)
                return self._remember_miss(miss_key, {
                    "query": query, "results": [], "suggestions": [],
                    "versions": [version] if version else self.versions,
                    "available_versions": self.versions,
                    "low_confidence": True,
                    "confidence_signals": ["gibberish"],
                    "junk_tokens": miss_shape[:5],
                    "hint": (
                        "Запрос не содержит узнаваемых терминов справки 1С ("
                        + (
                            "повторяющиеся буквы"
                            if any(_SHAPE_REPEAT.search(t) for t in miss_shape[:3])
                            else "набор клавиш/согласных без гласных"
                        )
                        + ": '" + ", ".join(miss_shape[:3])
                        + "'). Укажите точное имя объекта/метода или ключевые "
                        "слова 1С (например 'ТаблицаЗначений НайтиСтроки')."
                    ),
                    "took_ms": {"embedding": 0.0, "collect": 0.0, "rerank": 0.0, "suggest": 0.0, "overhead": total_ms, "total": total_ms},
                    "rerank_applied": False,
                })
            if latin_typo_probe:
                # Audit R155/M-1 (fb-d884e7f6d14f): an ordinary English word
                # ('kangaroo', 'philosophy') has no junk shape and must NOT be
                # short-circuited as gibberish with junk_tokens=[] and an empty
                # hint insertion. Try the Latin-layout typo rescue; otherwise
                # fall through to the normal channels.
                _t_typo = time.perf_counter()
                _typo_cand = self._latin_typo_candidate(query)
                _typo_ms = round((time.perf_counter() - _t_typo) * 1000, 1)
                if _typo_cand:
                    return _typo_miss(_typo_cand, _typo_ms)
            # Measure the near-name phase once (it used to run twice: once
            # inside _weak_candidate_score, once for the payload).
            sugg: list[str] = []
            sugg_ms = 0.0
            need_miss = not any_lex
            if need_miss or not strong_lex:
                sugg, sugg_ms = self._suggest_timed(query)
                if not need_miss:
                    need_miss = max(
                        (self._similar(query, sn) for sn in sugg), default=0.0
                    ) < 0.5
            if need_miss:
                # Audit R204/N-1 (fb-e7b926baffe6): object() has resolved the
                # documented English alias ('TableOfValues') through
                # _EN_OBJECT_ALIASES since R192/N-3, but this zero-hit path
                # ignored the table and named a semantic suggestion
                # ('ВсеЗначения') instead of the identity. Parity fix: consult
                # the same table right before the miss is returned — never
                # inventing a card (the target must resolve), touching neither
                # ranking nor the honest junk/gibberish branches above.
                _en_alias_key = str(query).strip().lower()
                if _en_alias_key in _EN_OBJECT_ALIASES:
                    _alias_target = _EN_OBJECT_ALIASES[_en_alias_key]
                    _alias_rows = self._find_object(_alias_target, version=version)
                    if _alias_rows:
                        _canonical = str(_alias_rows[0].get("name") or _alias_target)
                        _alias_note = (
                            f"Английское обращение '{query}' не является точным "
                            f"именем карточки; ближайшее точное имя — '{_canonical}' "
                            f"(английское имя '{_alias_target}'); повторите search() "
                            "или object() с этим именем."
                        )
                        total_ms = round((time.perf_counter() - t_start) * 1000, 1)
                        return self._remember_miss(miss_key, {
                            "query": query, "results": [], "suggestions": [_canonical],
                            "versions": [version] if version else self.versions,
                            "available_versions": self.versions,
                            "low_confidence": True,
                            "confidence_signals": ["weak_answer"],
                            "query_correction": {
                                "from": query,
                                "to": _canonical,
                                "note": _alias_note,
                            },
                            "hint": _alias_note,
                            "took_ms": {"embedding": 0.0, "collect": 0.0, "rerank": 0.0, "suggest": sugg_ms, "overhead": round(max(0.0, total_ms - sugg_ms), 1), "total": total_ms},
                            "rerank_applied": False,
                        })
                _id_hint = self._id_query_hint(query)
                if _id_hint:
                    total_ms = round((time.perf_counter() - t_start) * 1000, 1)
                    return self._remember_miss(miss_key, {
                        "query": query, "results": [], "suggestions": [],
                        "versions": [version] if version else self.versions,
                        "available_versions": self.versions,
                        "hint": _id_hint,
                        "took_ms": {"embedding": 0.0, "collect": 0.0, "rerank": 0.0, "overhead": total_ms, "total": total_ms},
                        "rerank_applied": False,
                    })
                if not sugg and bare_identifier and re.search(r"[А-Яа-яЁё]", query):
                    # A single mistyped word ('наити') shares no trigram with
                    # its base form, so the trigram suggest stays silent and the
                    # hint told the agent to shorten an already-bare word (audit
                    # R76 / fb-1d225ca4c601). One-edit candidates fix both.
                    sugg = self._dl1_names(qtokens[0])
                if sugg and bare_identifier:
                    # Audit R138/B: suggestions can come from semantic/translation
                    # matching with ~0% spelling overlap ('messagebox' →
                    # 'Предупреждение'). Only call those a typo when at least one
                    # candidate really shares the spelling.
                    _spelling_like = max(
                        (self._similar(query, sn) for sn in sugg), default=0.0
                    ) >= 0.5
                    miss_hint = (
                        (
                            "Похоже на опечатку (одна заменённая, вставленная, пропущенная "
                            f"или переставленная буква): ближайшие имена справки — "
                            f"{', '.join(sugg)}; повторите search() или object() с этим именем."
                        )
                        if _spelling_like else
                        "Ближайшие имена справки (по смыслу/переводу, написание не "
                        f"совпадает) — {', '.join(sugg)}. Точного совпадения для "
                        f"'{query}' нет; уточните термин 1С или опишите задачу словами."
                    )
                elif bare_identifier:
                    miss_hint = (
                        "Имя не найдено в справке. Проверьте написание; для точного "
                        "объекта используйте object('Тип.Метод'), для поиска — "
                        "ключевые слова 1С."
                    )
                    # R109/5: long CamelCase merges ('ПереместитьСтрокуТаблицыЗначенй')
                    # have no trigram hits as one token; suggest splitting them.
                    # R111/3: short merges behave the same ('ПроведтиДокумент' is a
                    # dead end, while 'Проведти Документ' resolves immediately), so
                    # two humps are enough — the old >=3/>=18 gate hid the advice.
                    parts = _camel_words(query)
                    if len(parts) >= 2 and len(query or "") >= 10:
                        example = _camel_split_example(parts, self._exact)
                        if example:
                            miss_hint += (
                                " Похоже на слитное составное имя: разбейте его на "
                                f"слова через пробел, например search('{example}'), "
                                "и уточните опечатку в отдельном слове."
                            )
                        else:
                            miss_hint += (
                                " Похоже на слитное составное имя: разбейте его на "
                                "слова через пробел (не дробя аббревиатуры вроде JSON/XML/МСК) "
                                "и проверьте их через object(); для точного имени или "
                                "card:/canonical ID используйте object()/graph()."
                            )
                    else:
                        miss_hint += " Для card:/canonical ID используйте object()/graph()."
                else:
                    miss_hint = (
                        "Имя не найдено в справке. Проверьте написание или используйте "
                        "search() с более коротким фрагментом/ключевыми словами 1С; "
                        "card:/canonical ID передавайте в object()/graph()."
                    )
                total_ms = round((time.perf_counter() - t_start) * 1000, 1)
                return self._remember_miss(miss_key, {
                    "query": query, "results": [], "suggestions": sugg,
                    "versions": [version] if version else self.versions,
                    "available_versions": self.versions,
                    "hint": miss_hint,
                    "took_ms": {"embedding": 0.0, "collect": 0.0, "rerank": 0.0, "suggest": round(sugg_ms, 1), "overhead": round(max(0.0, total_ms - sugg_ms), 1), "total": total_ms},
                    "rerank_applied": False,
                })
        glue_used = False
        cross_terms = _cross_lang_terms(query)
        # Non-Russian queries need a lexical anchor (exact/FTS/trigram) or a known
        # EN→RU bridge. Otherwise dense-only similarity returns confident junk.
        latin_anchor_tokens: list[str] = []
        if not re.search(r"[А-Яа-яЁё]", query) and not cross_terms:
            # Multi-word English prose ('MessageBox show text') died on both
            # gates below even though every real English 1С name resolves on
            # its own — while the hint itself advised English names (audit R76
            # / fb-06a7557d62fa). Keep the anti-junk gate, but a query that
            # contains exact names/keys is routed through those anchors.
            anchor_seen: set[str] = set()
            # R175: 3-letter English 1С names ('get', 'box') are valid anchors;
            # {3,} (>=4 chars) missed them and split the recognized set from
            # latin_words ({2,}), losing confidence markers on EN prose.
            for tok in re.findall(r"[A-Za-z][A-Za-z0-9_]{2,}", query):
                if tok.lower() not in anchor_seen and self._exact(tok):
                    anchor_seen.add(tok.lower())
                    latin_anchor_tokens.append(tok)
            # fb-4f5a8cd4105c: when EVERY token is a name ('message show
            # error'), the joined anchor equals the query and the guard above
            # would still answer 0 — retry strictly shorter anchor subsets
            # before the zero, and never claim «unrecognizable terms» while
            # anchors exist.
            # R177 (audit R176/D-1): bare HTTP-method constants (GET, DELETE,
            # LOCK, ...) are exact property names, so a leading English verb in
            # prose ('get current date', 'delete file') hijacks the anchor probe
            # and gets score 1.0 while the topical words vanish. Keep them in
            # recognized_names for honest reporting, but build attempts from the
            # remaining topical anchors when those exist.
            # R187/N-1: an exact glued English compound ('get form' ->
            # 'getform' = ПолучитьФорму) must be probed before stripping a
            # leading HTTP-method verb ('get') from the anchor list. Otherwise
            # the verb is dropped as an HTTPМетод constant and the answer
            # collapses to a generic noun ('Форма').
            attempts: list[str] = []
            if len(latin_anchor_tokens) >= 2:
                _pre_glued = "".join(latin_anchor_tokens[:2]).lower()
                if _pre_glued != ql.strip() and self._exact(_pre_glued):
                    attempts.append(_pre_glued)
                    glue_used = True
            probe_tokens = list(latin_anchor_tokens)
            if " " in (query or "").strip() and len(probe_tokens) > 1:
                _http_consts: set[str] = set()
                for _tok in probe_tokens:
                    _ids = self._exact(_tok) or []
                    _cards = self._load_cards([str(i) for i in _ids])
                    if any(
                        str(c.get("type_name") or "") == "HTTPМетод"
                        and str(c.get("name") or "").lower() == _tok.lower()
                        for c in _cards.values()
                    ):
                        _http_consts.add(_tok.lower())
                if _http_consts and len(probe_tokens) > len(_http_consts):
                    probe_tokens = [t for t in probe_tokens if t.lower() not in _http_consts]
            # R178/N-1 (audit R177/N-1): English prose splits a glued 1С EN
            # name/key ('current user' -> english_name 'CurrentUser', key
            # 'currentuser'). Probe that exact glued form first, before single
            # anchor words, while recognized_names keeps the original tokens.
            if len(probe_tokens) >= 2:
                _glued = "".join(probe_tokens[:2]).lower()
                if _glued != ql.strip() and _glued not in attempts and self._exact(_glued):
                    attempts.append(_glued)
                    glue_used = True
                # R190/N-1 ('message box' -> DoMessageBox/ShowMessageBox): a
                # glued EN compound may be a suffix of an official English name
                # rather than the whole name. Probe it only when a real English
                # substring hit exists, never on arbitrary prose.
                elif (
                    len(_glued) >= 8
                    and _glued != ql.strip()
                    and _glued not in attempts
                    and self._english_substring_ids(_glued)
                ):
                    attempts.append(_glued)
                    glue_used = True
            if not glue_used and len(probe_tokens) < 2:
                # A second word may not be a standalone exact anchor ('box'),
                # yet 'message' + 'box' still forms the corpus suffix
                # 'MessageBox' inside DoMessageBox/ShowMessageBox (R190/N-1).
                _latin2 = re.findall(r"[A-Za-z][A-Za-z0-9_]*", query)
                if len(_latin2) >= 2:
                    _glued2 = "".join(_latin2[:2]).lower()
                    if (
                        len(_glued2) >= 8
                        and _glued2 != ql.strip()
                        and _glued2 not in attempts
                        and not self._exact(_glued2)
                        and self._english_substring_ids(_glued2)
                    ):
                        attempts.append(_glued2)
                        glue_used = True
            if True:
                for cand in (
                    " ".join(probe_tokens[:3]),
                    " ".join(probe_tokens[:2]),
                    probe_tokens[0] if probe_tokens else "",
                ):
                    cand = cand.strip()
                    if cand and cand.lower() != ql.strip() and cand not in attempts:
                        attempts.append(cand)
            for cand in attempts:
                inner = self.search(
                    cand, limit=limit, version=version, kind=kind,
                    force_lexical=force_lexical, _anchor_probe=True,
                )
                if inner.get("results"):
                    if _anchor_probe:
                        # fb-e426a1453329: nested probe levels return the raw
                        # payload — only the level that holds the user's
                        # original query owns the correction marker and the
                        # single hint sentence.
                        return inner
                    # A cache hit shares nested result rows with the cached
                    # entry: deep-copy before renumbering ranks, otherwise the
                    # correction branch corrupts the cached answer for direct
                    # repeats (audit R118/F-1).
                    inner = copy.deepcopy(inner)
                    prev_qc = inner.get("query_correction")
                    resolved_to = (
                        str(prev_qc.get("to")) if isinstance(prev_qc, dict) and prev_qc.get("to")
                        else cand
                    )
                    # The nested probe echoes the text it really searched; keep
                    # it before the outer echo is restored (audit R115/N-2).
                    executed = (
                        str(inner.get("query"))
                        if isinstance(inner.get("query"), str) and inner.get("query")
                        else str(resolved_to or cand)
                    )
                    # Audit R130/F-3: 'to' and query_executed name the ONE text
                    # that actually ran; 'cand' is only the attempted sub-query.
                    anchor_hit_note = (
                        f"Запрос '{query}' целиком совпадений не дал; поиск выполнен "
                        f"по тексту '{executed}' (в запросе распознаны имена 1С: "
                        f"{', '.join(latin_anchor_tokens)})"
                        + (f", пробовался подзапрос '{cand}'" if cand != executed else "")
                        + (
                            f", уточнённый до '{resolved_to}'"
                            if resolved_to != cand and resolved_to != executed else ""
                        )
                        + ". Проверьте карточки или вызовите object() с точным именем."
                    )
                    # Audit R192/D1 (fb-361b97d2118b): query_correction.to is
                    # contractually an object() resolvable name. A rewritten
                    # anchor probe ('message box' -> 'messagebox') is only prose
                    # text, not a card identity; report it in query_executed and
                    # hint, but never in query_correction.to.
                    if self._exact(executed):
                        correction: dict[str, Any] = {
                            "from": query, "to": executed, "note": anchor_hit_note,
                            "recognized_names": list(latin_anchor_tokens),
                        }
                        if (
                            isinstance(prev_qc, dict)
                            and prev_qc.get("from") != query
                            and self._exact(str(prev_qc.get("to") or ""))
                        ):
                            correction["probe_correction"] = prev_qc
                        inner["query_correction"] = correction
                    else:
                        inner.pop("query_correction", None)
                    # R146/L-1: keep recognized_names also top-level so a
                    # marker scan of the response sees it directly, matching
                    # the help://schema note for EN anchors.
                    inner["recognized_names"] = list(latin_anchor_tokens)
                    inner["hint"] = (str(inner.get("hint") or "") + " " + anchor_hit_note).strip()
                    # help://schema keeps `query` as the echo of the caller's request;
                    # the text that actually ran gets its own field, the same way
                    # sql() reports query_executed (audit R115/N-2).
                    if executed != query:
                        inner["query_executed"] = executed
                    inner["query"] = query
                    self._align_coverage_with_query(inner, query)
                    self._clear_correction_weak(inner)
                    if inner.get("served_from_cache"):
                        # A cached hit belongs to the executed sub-query, not to
                        # this call's wording (same rule as R112/M-3).
                        inner["cache_scope"] = (
                            "served_from_cache=true относится к ответу на исполненный "
                            f"подзапрос '{executed}' (ключ кеша нормализован); запрос "
                            f"этого вызова — '{query}'."
                        )
                    # R87 / fb-c62d4d938bf1: the inner search judged only the
                    # anchor subquery («current»), where rank1 was a name hit
                    # and stayed unmarked. Re-run the judge on the user's
                    # full query: «get current date» covering 1 of 3 words
                    # at 0.54 must not pass as a confident answer.
                    if inner.get("results"):
                        # R111/N1: inside the anchor probe the sub-query is a
                        # bare name, where exact-name precedence is correct —
                        # but the user asked a prose question, and the
                        # documented "for prose the cross-encoder decides" rule
                        # must still hold for the returned rank1
                        # (gate R96-1: 'get current date' crowned 'Текущая'
                        # with rerank 0.04 while 'ТекущаяДата' scored 1.00).
                        shown_rows = inner.get("results") or []
                        if " " in (query or "").strip() and len(shown_rows) > 1:
                            def _rr_of(row: dict[str, Any]) -> float:
                                try:
                                    return float((row.get("sources") or {}).get("rerank") or 0.0)
                                except (TypeError, ValueError):
                                    return 0.0

                            best_rr, best_row = max(
                                ((_rr_of(row), row) for row in shown_rows),
                                key=lambda item: item[0],
                            )
                            # Audit R152/O-2: an exact English identity hit
                            # ('Окр', english_name='Round') from the anchor
                            # subquery must not be displaced by a rerank
                            # outlier with ZERO lexical evidence ('Неопределено'
                            # on 'round a number'). Apply only when the user's
                            # full query is English prose with >=2 ASCII words.
                            _q_ascii = {t.lower() for t in re.findall(r"[a-z]{3,}", query or "")}
                            _top_row = shown_rows[0]
                            _top_card = self._load_cards([str(_top_row.get("id"))]).get(str(_top_row.get("id"))) or {}
                            _top_names = {str(_top_card.get("english_name") or "").strip().lower()}
                            _top_keys = _top_card.get("keys") or []
                            if isinstance(_top_keys, str):
                                _top_keys = _top_keys.split(",")
                            _top_names.update(str(k).strip().lower() for k in _top_keys if str(k).isascii())
                            _exact_en_top = bool(
                                len(_q_ascii) >= 2
                                and float((_top_row.get("sources") or {}).get("exact") or 0.0) > 0
                                and (_q_ascii & {n for n in _top_names if n})
                            )
                            _best_no_lex = not any(
                                float((best_row.get("sources") or {}).get(c) or 0.0) > 0
                                for c in ("exact", "ident", "words", "text", "trigram", "synonym", "template_member")
                            )
                            if best_rr - _rr_of(shown_rows[0]) >= 0.25 and not (_exact_en_top and _best_no_lex):
                                inner["results"] = [
                                    best_row,
                                    *[row for row in shown_rows if row is not best_row],
                                ]
                                # The array order IS the rank order: renumber the
                                # moved row and expose a machine-readable marker,
                                # or agents see results[0].rank != 1 (R116/M-1).
                                for _idx, _row in enumerate(inner["results"], 1):
                                    _row["rank"] = _idx
                                _prev = shown_rows[0]
                                inner["concept_promoted"] = {
                                    "name": best_row.get("name"),
                                    "canonical_id": best_row.get("canonical_id"),
                                    "covered_words": [
                                        w for w in re.findall(r"[A-Za-zА-Яа-яЁё0-9_]{3,}", str(cand or "").lower())
                                        if w in str(best_row.get("name") or "").lower()
                                    ],
                                    "previous_top": _prev.get("name"),
                                    "previous_top_words": [
                                        w for w in re.findall(r"[A-Za-zА-Яа-яЁё0-9_]{3,}", str(cand or "").lower())
                                        if w in str(_prev.get("name") or "").lower()
                                    ],
                                    "reason": "cross_encoder_rerank",
                                    "rerank": _rr_of(best_row),
                                    "previous_top_rerank": _rr_of(_prev),
                                }
                                inner["hint"] = (
                                    str(inner.get("hint") or "")
                                    + " rank1 поднят по оценке cross-encoder для прозового "
                                    "запроса, а не по точному совпадению имени из подзапроса "
                                    "(см. concept_promoted)."
                                ).strip()
                        # R93 / fb-44bc6ebcff38: the anchor rescued 'table
                        # znacheniy' from an otherwise-junk sentence and the
                        # junk words vanished with it — say which tokens the
                        # справочник does not know even when the probe worked.
                        junk_anchor = _shape_junk_tokens(query)
                        if junk_anchor:
                            inner["junk_tokens"] = junk_anchor[:5]
                            inner["hint"] = (
                                (inner.get("hint") or "") + " Слова '"
                                + ", ".join(junk_anchor[:3])
                                + "' не являются терминами справки и в подборе "
                                "не участвовали."
                            ).strip()
                        anchor_signals: list[str] = []
                        self._promote_concept_cover(inner, query, anchor_signals)
                        # The signals list is normally frozen into the payload
                        # at the end of _search_impl; this early return must
                        # materialize them itself.
                        if inner.get("low_confidence") and anchor_signals:
                            sig = list(inner.get("confidence_signals") or [])
                            inner["confidence_signals"] = sig + [
                                x for x in anchor_signals if x not in sig
                            ]
                        # fb-82cfbbcc54aa: owner vs translated topic must be
                        # judged here too — the anchor subquery knew nothing
                        # about «form»/«file» from the user's wording.
                        if not re.search(r"[А-Яа-яЁё]", query or ""):
                            top_row = (inner.get("results") or [{}])[0]
                            if isinstance(top_row, dict):
                                absent_en = _en_owner_topic_absent(self, top_row, query or "")
                                sig = list(inner.get("confidence_signals") or [])
                                if absent_en and "context_mismatch" not in sig:
                                    inner["context_mismatch"] = absent_en[:4]
                                    inner["low_confidence"] = True
                                    inner["weak"] = True
                                    inner["confidence_signals"] = sig + ["context_mismatch"]
                                    inner["hint"] = (
                                        (inner.get("hint") or "") + " "
                                        + "Владелец верхнего результата не совпадает "
                                        "с переводом темы английского запроса ("
                                        + ", ".join(absent_en[:4])
                                        + "): проверьте object('Тип.Метод') или "
                                        "опишите запрос терминами 1С."
                                    ).strip()
                    # F-7 (audit R118): a subquery rewrite may silently drop
                    # content words ('insert row' -> 'insert'). Mark partial
                    # coverage even when the surviving hit scores high.
                    _exec_words = set(re.findall(
                        r"[a-zа-яё0-9_]{3,}", (executed or "").lower().replace("ё", "е")
                    ))
                    # Do not cry wolf when the winning card's own context really
                    # covers the dropped word (or its EN->RU topic translation):
                    # 'send an email message' -> 'Послать@СредстваПочты' is right.
                    _top7 = (inner.get("results") or [{}])[0]
                    _st7 = (_top7.get("states") or [{}])[0]
                    _ctx7 = " ".join(
                        [str(_top7.get(k) or "") for k in (
                            "name", "english_name", "type_name", "type_english", "description", "syntax",
                        )]
                        + [str(_st7.get(k) or "") for k in ("description", "syntax")]
                        + [
                            str(p.get(k) or "")
                            for p in (_st7.get("params") or _top7.get("params") or [])
                            if isinstance(p, dict)
                            for k in ("name", "type", "description")
                        ]
                    ).lower().replace("ё", "е")
                    _dropped = []
                    for w in re.findall(
                        r"[a-zа-яё0-9_]{3,}", (query or "").lower().replace("ё", "е")
                    ):
                        if w in _EN_STOPWORDS or w in _EN_VERB_WORDS or w in _exec_words:
                            continue
                        _ru7 = _EN_TOPIC_TRANSLATIONS.get(w, "")
                        _syn7 = _TOPIC_SYNONYMS.get(_ru7, ())
                        _covers7 = (
                            w in _ctx7
                            or (_ru7 and (_ru7 in _ctx7 or _ru7[:4] in _ctx7))
                            or any(s[:4] in _ctx7 for s in _syn7 if len(s) >= 4)
                        )
                        if not _covers7:
                            _dropped.append(w)
                    if _dropped and inner.get("results"):
                        inner["low_confidence"] = True
                        inner["weak"] = True
                        _sig7 = list(inner.get("confidence_signals") or [])
                        # Audit R192/N-1: dropped content words are a concrete
                        # reason, not an "unspecified" catch-all.
                        if "non_term_words" not in _sig7:
                            _sig7.append("non_term_words")
                        inner["confidence_signals"] = _sig7
                        _note7 = (
                            f"Подзапрос '{executed}' не включил слова запроса: "
                            + ", ".join(_dropped[:4])
                            + "; проверьте объект через object()/search() с полной формулировкой."
                        )
                        inner["weak_note"] = (str(inner.get("weak_note") or "") + " " + _note7).strip()
                        inner["hint"] = (str(inner.get("hint") or "") + " " + _note7).strip()
                    if inner.get("low_confidence") and inner.get("results"):
                        inner["weak"] = True
                    if glue_used and inner.get("results") and not inner.get("low_confidence"):
                        # R178/N-1 / R187: a glued EN substitution ('get current date'
                        # -> 'currentdate') can hit the exact 1С card, but when it
                        # drops words of the prose query, never present that as
                        # unqualified confidence (gate R88-1). All words consumed by
                        # an exact glued name ('current date' -> CurrentDate,
                        # 'get form' -> GetForm) are a genuine exact hit, not a
                        # partial rewrite.
                        _exec_l = (executed or "").lower()
                        _glue_dropped = [
                            w for w in re.findall(r"[a-z]{3,}", ql)
                            if w not in _EN_STOPWORDS and w not in _exec_l
                        ]
                        if _glue_dropped:
                            inner["low_confidence"] = True
                            inner["weak"] = True
                            _gsig = list(inner.get("confidence_signals") or [])
                            if "weak_answer" not in _gsig:
                                _gsig.append("weak_answer")
                            inner["confidence_signals"] = _gsig
                            _gnote = (
                                f"Слитное совпадение '{executed}' собрано из распознанных "
                                f"слов запроса ({', '.join(latin_anchor_tokens)}), но в "
                                f"подзапрос не вошли слова: {', '.join(_glue_dropped[:4])} "
                                "— проверьте карточку через object()."
                            )
                            inner["weak_note"] = (str(inner.get("weak_note") or "") + " " + _gnote).strip()
                    return inner
            if latin_anchor_tokens:
                zero_hint = (
                    f"Слова запроса по отдельности являются именами 1С "
                    f"({', '.join(latin_anchor_tokens[:3])}), но ни одна их комбинация "
                    "карточек не нашла — повторите search() с одним именем за раз или "
                    "object('Тип.Метод') для точного объекта."
                )
            else:
                _id_hint = self._id_query_hint(query)
                zero_hint = _id_hint or "Запрос не содержит узнаваемых терминов справки 1С. Используйте search() с точным именем объекта/метода, английским именем или ключевыми словами 1С (например 'ТаблицаЗначений НайтиСтроки' / 'ValueTable.FindRows')."
                if not _id_hint and re.match(r"^\s*card:", query or ""):
                    zero_hint += " Для card:/canonical ID используйте object()/graph()."
            any_lex, _ = self._lexical_probe(query)
            if not any_lex:
                total_ms = round((time.perf_counter() - t_start) * 1000, 1)
                _jt0 = _shape_junk_tokens(query)
                return self._remember_miss(miss_key, {
                    "query": query, "results": [], "suggestions": [],
                    "versions": [version] if version else self.versions,
                    "available_versions": self.versions,
                    "hint": zero_hint,
                    # R98 / fb-3deedc24b562: docs tie junk_tokens to the
                    # gibberish signal — emit them together or not at all.
                    **(
                        {
                            "junk_tokens": _jt0[:5],
                            "low_confidence": True,
                            "confidence_signals": ["gibberish"],
                        }
                        if _jt0
                        else {}
                    ),
                    "took_ms": {"embedding": 0.0, "collect": 0.0, "rerank": 0.0, "overhead": total_ms, "total": total_ms},
                    "rerank_applied": False,
                })
        # English prose with no 1С terms and no cross-language bridge is almost always
        # junk; Russian prose is never gated here (it may legitimately need dense search).
        if (
            len(qtokens) >= 3
            and not re.search(r"[А-Яа-яЁё]", query)
            and not cross_terms
            and not latin_anchor_tokens
        ):
            total_ms = round((time.perf_counter() - t_start) * 1000, 1)
            miss_doc: dict[str, Any] = {
                "query": query, "results": [], "suggestions": [],
                "versions": [version] if version else self.versions,
                "available_versions": self.versions,
                "hint": "Запрос не содержит узнаваемых терминов справки 1С. Используйте search() с точным именем объекта/метода или ключевыми словами 1С (например 'ТаблицаЗначений НайтиСтроки')." + (
                    f" Точные английские имена в запросе есть ({', '.join(latin_anchor_tokens[:3])})"
                    " — вызовите search() только по одному имени за раз."
                    if latin_anchor_tokens else ""
                ),
                "took_ms": {"embedding": 0.0, "collect": 0.0, "rerank": 0.0, "overhead": total_ms, "total": total_ms},
                "rerank_applied": False,
            }
            _jt = _shape_junk_tokens(query)[:5]
            if _jt:
                miss_doc["junk_tokens"] = _jt
                # R98 / fb-3deedc24b562: zero-hit junk path must carry the same
                # gibberish marker as other junk-miss branches.
                miss_doc["low_confidence"] = True
                miss_doc["confidence_signals"] = ["gibberish"]
            return self._remember_miss(miss_key, miss_doc)
        # Russian prose is not gated by language alone (valid queries can lack
        # any single known term), but when NO content word of the query resembles
        # any card name/alias AND full-text stays silent, dense/colbert reliably
        # return unrelated cards with confident scores (~0.9 «Вставить» for a
        # query about aquariums). Treat as confident miss: no embeddings, no rerank.
        # Junk confidence signal. A single generic word («объекта») can make a
        # gibberish query reach dense channels and return cards with score ~0.97.
        # Zero anchors with silent FTS is a hard miss; a low *share* of anchored
        # words is surfaced as low_confidence instead of dropping possibly valid
        # prose (audit finding: don't trade recall for a cleaner score).
        anchored: int | None = None
        junk_content: list[str] = []
        junk_ratio: float | None = None
        vocab: list[str] | None = None
        if re.search(r"[А-Яа-яЁё]", query):
            content = [t for t in qtokens if len(t) >= 5 and re.search(r"[А-Яа-яЁё]", t)]
            if len(content) >= 2:
                vocab = self._vocab_tokens()
                junk_content = content
                anchored = sum(1 for w in content if self._help_word(w, vocab)) if vocab else 0
                junk_ratio = anchored / len(content) if content else None
                if vocab and anchored == 0 and len(content) >= 2:
                    # Only a NAMES-level anchor rescues the query: prose FTS on
                    # card_text matches filler like «сколько» and previously let
                    # «сколько звёзд на небе зимой» return «Число» at score 0.84.
                    if not (
                        self._exact(query)
                        or self._synonym_ids(query)
                        or self._fts("name_words", "card_words_fts", query, limit=10)
                    ):
                        _jt_miss = _shape_junk_tokens(query)[:5]
                        return self._remember_miss(miss_key, {
                            "query": query,
                            "results": [],
                            "suggestions": self._vocab_suggest(content),
                            **(
                                {
                                    "junk_tokens": _jt_miss,
                                    "low_confidence": True,
                                    "confidence_signals": ["gibberish"],
                                }
                                if _jt_miss
                                # R112/L-1: the hint already states that no word
                                # looks like a 1С term, so the machine marker must
                                # say the same (non_term_words is a documented
                                # signal) instead of leaving an unmarked miss.
                                else {
                                    "low_confidence": True,
                                    "confidence_signals": ["non_term_words"],
                                }
                            ),
                            "versions": self.versions,
                            "available_versions": self.versions,
                            "hint": (
                                "Ни одно содержательное слово запроса не похоже на термины справки 1С, "
                                "полнотекстовый поиск тоже молчит: это осознанный промах, векторные "
                                "кандидаты не выдаются. Уточните запрос терминами 1С (например "
                                "'ТаблицаЗначений НайтиСтроки') или начните с object('Тип') и "
                                "graph(mode='neighbors')."
                            ),
                            "took_ms": {"embedding": 0.0, "collect": 0.0, "rerank": 0.0, "overhead": round((time.perf_counter() - t_start) * 1000, 1), "total": round((time.perf_counter() - t_start) * 1000, 1)},
                            "rerank_applied": False,
                        })
        with self._cache_lock:
            cached = self._miss_cache.get(miss_key)
            if cached is not None:
                return self._cache_hit(cached, t_start, query)
        t_collect = time.perf_counter()
        hits, vectors = self._collect(query, version=version, force_lexical=force_lexical)
        # Audit R205/MAJOR-1a: in a pure picture enumeration every requested
        # name is an exact-map hit of one content token — exactly what a
        # single-name query gets through the exact channel. A 4-token phrase
        # dilutes BM25/trigram profiles, so those cards can fall out of the
        # per-channel caps before ranking ever sees them ('Печать' vanished
        # from all 50 rows). Re-inject them as genuine rank-0 exact-channel
        # candidates; the head tier then pins them like dotted_exact.
        for _pic_id in self._pure_picture_token_ids(query):
            _pic_hit = hits.setdefault(_pic_id, Hit(_pic_id))
            _pic_hit.sources = _pic_hit.sources or {}
            if "exact" not in _pic_hit.sources:
                _pic_w = WEIGHTS["exact"] / RRF_K
                _pic_hit.sources["exact"] = _pic_w
                _pic_hit.score += _pic_w
        # Embedding is a nested phase of `_collect`; report it once, in the
        # `embedding` field, and keep the other phases additive to `total`.
        collect_ms = round(
            (time.perf_counter() - t_collect) * 1000 - float(vectors.get("_ms") or 0.0), 1
        )
        # Lexical NAME channels remain visible in each hit's `sources`; semantic
        # channels alone are not treated as confidence about a requested name.
        # Cross-language lexical bridge: add exact/FTS channels for frequent EN->RU terms.
        if cross_terms:
            for i, term in enumerate(cross_terms):
                # Earlier/high-signal bridges (select rows -> НайтиСтроки) rank above generic ones.
                w = WEIGHTS["exact"] / (RRF_K + i * 4)
                for record in self._exact(term):
                    hit = hits.setdefault(record, Hit(record))
                    hit.sources = hit.sources or {}
                    hit.sources["cross_lang"] = w
                    hit.score += w
                for record in self._fts("name_words", "card_words_fts", term, limit=30):
                    hit = hits.setdefault(record, Hit(record))
                    hit.sources = hit.sources or {}
                    hit.sources["cross_lang"] = WEIGHTS["ident"] / (RRF_K + 10)
                    hit.score += WEIGHTS["ident"] / (RRF_K + 10)
        if not hits:
            # No channel produced candidates at all: cheap miss (no expensive rerank happened).
            sugg, sugg_ms = self._suggest_timed(query)
            miss_shape = _shape_junk_tokens(query)
            total_ms = round((time.perf_counter() - t_start) * 1000, 1)
            embedding_ms = float(vectors.get("_ms") or 0.0)
            payload = {
                "query": query,
                "results": [],
                "suggestions": sugg,
                # A shape-garbage query must not be hinted as a typo
                # (audit R73 / fb-b2f6252d47b6).
                "hint": (
                    "Запрос не содержит узнаваемых терминов справки 1С: "
                    + ", ".join(f"'{t}'" for t in miss_shape[:4])
                    + ". Используйте точное имя объекта/метода, английское имя "
                    "или ключевые слова 1С (например 'ТаблицаЗначений НайтиСтроки')."
                    if miss_shape else
                    "Совпадений не найдено. Уточните имя/Type.Member или используйте search() с более коротким/точным запросом."
                ),
                **({"low_confidence": True,
                    "confidence_signals": ["gibberish"],
                    "junk_tokens": miss_shape[:8]}
                   if miss_shape else {}),
                "versions": [version] if version else self.versions,
                "available_versions": self.versions,
                "took_ms": {
                    "embedding": embedding_ms,
                    "collect": collect_ms,
                    "rerank": 0.0,
                    "suggest": round(sugg_ms, 1),
                    "collect_detail": vectors.get("_collect_detail") or {},
                    "overhead": round(max(0.0, total_ms - embedding_ms - collect_ms - sugg_ms), 1),
                    "total": total_ms,
                },
                "rerank_applied": False,
            }
            if vectors.get("_degraded"):
                payload["degraded"] = ["embedding"]
                payload["degraded_note"] = (
                    "Сервис эмбеддингов недоступен или отвечает слишком долго: "
                    "ответ построен лексическими каналами и RRF. Это честная деградация, "
                    "а не отказ сервиса. Типографические подсказки ниже — только "
                    "лексические (trigram/DL1)."
                )
            if not payload.get("suggestions"):
                # fb-9a2f2575d8bf: an empty answer used to carry neither
                # suggestions nor a hint about the silent vector channels;
                # DL1 names are lexical and available even when degraded.
                tried: list[str] = []
                for tok in qtokens[:3]:
                    tried.extend(self._dl1_names(tok, limit=2))
                tried = [t for t in tried if t][:5]
                if tried:
                    payload["suggestions"] = tried
                    payload["hint"] = (
                        str(payload.get("hint") or "")
                        + " Близкие по написанию имена: " + ", ".join(tried) + "."
                    ).strip()
            return self._remember_miss(miss_key, payload)
        if version:
            rows = self._load_cards(list(hits))
            for record, row in rows.items():
                if not self._in_version(row, version):
                    hits.pop(record, None)
            if not hits:
                # The name resolved; only the version filter failed. Spelling
                # suggestions would be misleading here.
                available = list(self.versions)
                version_in_db = not self.versions or version in self.versions
                if version_in_db:
                    hint = f"В версии '{version}' совпадений нет (версия есть в базе). Попробуйте без фильтра version."
                    note = f"Версия '{version}' есть в базе, но подходящих карточек в ней нет."
                else:
                    hint = f"Версия '{version}' отсутствует в базе. Попробуйте без фильтра version."
                    note = "Запрошенная версия отсутствует в базе; доступные версии перечислены в available_versions."
                if available:
                    hint += f" Доступные версии: {', '.join(available)}."
                total_ms = round((time.perf_counter() - t_start) * 1000, 1)
                embedding_ms = float(vectors.get("_ms") or 0.0)
                return self._remember_miss(miss_key, {
                    "query": query, "results": [], "suggestions": [],
                    "versions": [version], "available_versions": available,
                    "requested_version": version,
                    "version_note": {"requested": version, "available_versions": available, "chosen_version": None, "version_in_database": version_in_db, "note": note},
                    "hint": hint,
                    "took_ms": {"embedding": embedding_ms, "collect": collect_ms, "rerank": 0.0, "collect_detail": vectors.get("_collect_detail") or {}, "overhead": round(max(0.0, total_ms - embedding_ms - collect_ms), 1), "total": total_ms},
                    "rerank_applied": False,
                })

        # Fast negative path: if only weak dense/vector channels matched and there is no
        # lexical/exact/synonym evidence, avoid expensive rerank and return a clear miss.
        lexical_channels = {"exact","synonym","stem","ident","words","text","syntax","trigram","code","cross_lang","template_member","english_substr"}
        has_lexical = any(
            lexical_channels.intersection((hit.sources or {}).keys())
            for hit in hits.values()
        )
        if not has_lexical:
            top = max((hit.score for hit in hits.values()), default=0.0)
            if top < 0.03:
                dense_miss_shape = _shape_junk_tokens(query)
                total_ms = round((time.perf_counter() - t_start) * 1000, 1)
                embedding_ms = float(vectors.get("_ms") or 0.0)
                payload = {
                    "query": query,
                    "results": [],
                    "suggestions": [],
                    "hint": (
                        "Запрос не содержит узнаваемых терминов справки 1С: "
                        + ", ".join(f"'{t}'" for t in dense_miss_shape[:4])
                        + ". Используйте точное имя объекта/метода или ключевые "
                        "слова 1С (например 'ТаблицаЗначений НайтиСтроки')."
                        if dense_miss_shape else
                        "Сходство слишком слабое (возможен мусорный/нерелевантный запрос). Используйте search() с точным именем или ключевыми словами 1С (например 'ТаблицаЗначений НайтиСтроки')."
                    ),
                    **({"low_confidence": True,
                        "confidence_signals": ["gibberish"],
                        "junk_tokens": dense_miss_shape[:8]}
                       if dense_miss_shape else {}),
                    "versions": [version] if version else self.versions,
                    "available_versions": self.versions,
                    "took_ms": {
                        "embedding": embedding_ms,
                        "collect": collect_ms,
                        "rerank": 0.0,
                        "collect_detail": vectors.get("_collect_detail") or {},
                        "overhead": round(max(0.0, total_ms - embedding_ms - collect_ms), 1),
                        "total": total_ms,
                    },
                    "rerank_applied": False,
                }
                if vectors.get("_degraded"):
                    payload["degraded"] = ["embedding"]
                    payload["degraded_note"] = (
                        "Сервис эмбеддингов недоступен или отвечает слишком долго: "
                        "ответ построен лексическими каналами и RRF. Это честная деградация, "
                        "а не отказ сервиса."
                    )
                return self._remember_miss(miss_key, payload)

        if vectors.get("colbert"):
            self._apply_colbert(vectors["colbert"], hits)
        self._graph_boost(hits, version)
        if force_lexical or _skip_rerank:
            rerank_status = "disabled"
            rerank_ms = 0.0
        else:
            t_rerank = time.perf_counter()
            rerank_status = self._rerank(query, hits, limit=limit)
            rerank_ms = round((time.perf_counter() - t_rerank) * 1000, 1)
            if not isinstance(rerank_status, str):
                # defensive mapping for bool-ish test doubles of _rerank
                rerank_status = "ok" if rerank_status else "disabled"
        rerank_ok = rerank_status == "ok"
        # fb-bc9a9a5932dc: every status except disabled/empty_pool means the
        # rerank backend was really called — attempted must say so even when
        # the call died on its 3-second timeout.
        rerank_attempted = not force_lexical and rerank_status not in (
            "disabled",
            "empty_pool",
        )
        rerank_error = (
            rerank_status[len("error:"):]
            if rerank_status.startswith("error:")
            else None
        )
        degraded: list[str] = []
        if force_lexical:
            degraded.append("requested_lexical_only")
        if vectors.get("_degraded"):
            degraded.append("embedding")
        if rerank_attempted and not rerank_ok:
            degraded.append("rerank")
        # True only when rerank score is present on cards that can actually be shown.
        rerank_ran = bool(rerank_ok and any((hit.sources or {}).get("rerank") is not None for hit in hits.values()))
        ordered = sorted(hits.values(), key=lambda hit: -hit.score)
        ql = query.lower().replace('ё','е')
        bare = "." not in query and " " not in query.strip()
        # Audit R200/A: picture-library cards are demoted unless the query
        # itself talks about pictures/libraries.
        pic_ctx = _picture_context(query)
        # R203/C2 (leader F3): a multi-word query made ONLY of exact picture
        # names enumerates those pictures; unlike pic_ctx it does not switch
        # off the annotation — the enumeration and the strong hint keep working.
        pic_list_ctx = not pic_ctx and not bare and self._pure_picture_enumeration(query)
        # Audit R205/MAJOR-1a: in a pure picture enumeration the cross-encoder
        # can drown the very names the query asked for ('Печать' fell out of 50
        # rows of 'Печать ПечатьСразу Провести ПометитьНаУдаление'). A picture
        # row whose name IS a content token of the query is an identity hit —
        # it joins the pinned head tier like dotted_exact/full_name_exact.
        _pic_tok_norm = (
            {n.lower().replace("ё", "е") for n in self._pure_picture_token_names(query)}
            if pic_list_ctx else frozenset()
        )
        # R106/F1: 'Новый <Тип>' is an explicit constructor request; the
        # matching constructor card must lead even on partial rerank.
        ctor_match = re.fullmatch(r"новый\s+([a-zа-яё0-9_]+)", ql) if not bare else None
        ctor_target = ctor_match.group(1) if ctor_match else None
        zero_rr = bool(
            rerank_attempted
            and not force_lexical
            and not any((h.sources or {}).get("rerank") is not None for h in hits.values())
        )
        method_intent = _method_intent(query)
        concept = _CONCEPT_INTENT_RE.search(ql)
        # An explicit «отформатировать» is a direct method request, not a
        # conceptual artifact query: keep the near-exact path for it.
        format_intent = (
            None if re.search(r"форматирова\w*", ql) else _FORMAT_INTENT_RE.search(ql)
        )
        if format_intent:
            concept = format_intent  # dominant intent, not the incidental phrase
        concept_card_stem = (
            "формат" if format_intent else (concept.group(1)[:5] if concept else None)
        )

        def _mark_near_exact(row: dict[str, Any]) -> None:
            payload["near_exact_promoted"] = {
                "name": row.get("name"),
                "canonical_id": row.get("canonical_id"),
                "kind": row.get("kind"),
                "type_name": row.get("type_name"),
            }

        # A bare exact name like «ОриентацияМетокДиаграммы» must keep its
        # rank1: near-exact promotion applies to prose only (audit R8).
        concept_stem = concept_card_stem if concept and " " in query else None
        get_intent = bool(re.search(r"(?<![A-Za-zА-Яа-яЁё0-9_])получить(?![A-Za-zА-Яа-яЁё0-9_])", ql))
        # A bare method «Получить» is a member request, not a Get-profile
        # function: it must not ride the get-intent boost (audit R81 /
        # fb-3cd515614ff5: «получить адрес интернет прокси» surfaced
        # Получить.ИнтернетПочтовыеАдреса). Named functions like
        # «ПолучитьИмяВременногоФайла» keep the documented behaviour.
        if method_intent:
            # Method cards often score low on the first pass; they must be
            # visible to the intent-aware sort instead of being cut at 80.
            rows_for_order = self._load_cards([hit.id for hit in ordered])
        else:
            window = ordered[:80]
            rows_for_order = self._load_cards([hit.id for hit in window])
            # Audit R200/B: a full exact name can fall out of that 80-card window
            # because hundreds of its OWN member cards carry more channels
            # ('ОбъектМетаданных: РегистрНакопления'). Without its row the
            # identity tiers read an empty name and the requested card vanishes
            # from the answer, so exact-channel hits stay loadable.
            if len(ordered) > len(window):
                _win_ids = {hit.id for hit in window}
                _exact_outside = [
                    hit.id
                    for hit in ordered[len(window):]
                    if hit.id not in _win_ids
                    and float((hit.sources or {}).get("exact") or 0.0) > 0
                ][:60]
                if _exact_outside:
                    rows_for_order.update(self._load_cards(_exact_outside))
        # R105/M3: natural-language owner hint ('таблица значений') + member
        # intent ('найти строки') must survive partial cross-encoder coverage.
        # (owner named verbatim as one CamelCase token — then one member stem is
        # all the evidence the owner was asked for, because the owner's own
        # stems are inside that same token).
        owner_verbatim_tokens = {
            w for w in re.findall(r"[a-zа-я0-9]+", ql)
        }
        owner_types = _query_owner_types(query, self._type_names_camel()) if not bare else []
        owner_named_verbatim = bool(
            owner_types and any(ot in owner_verbatim_tokens for ot in owner_types)
        )

        # R110/N1: an explicit 'Владелец.Член' must not lose rank1 to a
        # same-named member of another owner on a noisy cross-encoder score.
        d_owner = d_member = ""
        if not bare and not _anchor_probe and query.count(".") == 1:
            d_owner, d_member = (
                part.strip().lower().replace('ё', 'е') for part in query.split(".")
            )

        _qtok_boost = {
            t.lower().replace('ё', 'е')
            for t in re.findall(r"[A-Za-zА-Яа-яЁё0-9_]+", query or "")
        }

        # R147/O-2: precompute rerank evidence before _rank_boost (the sort
        # key closure reads it, so it must be bound before sorted() runs).
        _rr_vals = [
            float((hit.sources or {}).get("rerank"))
            for hit in ordered
            if (hit.sources or {}).get("rerank") is not None
        ]
        _rr_best = max(_rr_vals) if _rr_vals else None
        # Audit R152/O-2: when the cross-encoder crowns a card with NO lexical
        # support at all (e.g. 'round a number' -> Неопределено), an exact
        # English identity match ('Окр', english_name='Round', keys=['round'])
        # must not be buried by that outlier. Narrowly scoped to ASCII prose
        # with >=3 rerank scores; never rewrites score or hides degraded.
        _q_ascii_words = {t.lower() for t in re.findall(r"[a-z]{3,}", query or "")}
        _lex_channels = ("exact", "ident", "words", "text", "trigram", "synonym", "template_member")
        _top_rr_hit = max(
            (h for h in ordered if (h.sources or {}).get("rerank") is not None),
            key=lambda h: float((h.sources or {}).get("rerank") or 0.0),
            default=None,
        )
        _top_rr_no_lex = bool(
            _top_rr_hit is not None
            and len(_rr_vals) >= 3
            and not any(float((_top_rr_hit.sources or {}).get(c) or 0.0) > 0 for c in _lex_channels)
        )

        def _en_identity_tier(hit: Hit) -> int:
            if not _top_rr_no_lex or len(_q_ascii_words) < 2 or " " not in ql:
                return 1
            if not float((hit.sources or {}).get("exact") or 0.0):
                return 1
            row = rows_for_order.get(hit.id) or {}
            names = {str(row.get("english_name") or "").strip().lower()}
            keys = row.get("keys") or []
            if isinstance(keys, str):
                keys = keys.split(",")
            names.update(str(k).strip().lower() for k in keys if str(k).isascii())
            return 0 if (_q_ascii_words & {n for n in names if n}) else 1

        # Audit R152/O-3: best rerank among CONCRETE exact bare-name hits.
        _concrete_best_rr: float | None = None
        if bare:
            for _h in ordered:
                _c = rows_for_order.get(_h.id) or {}
                if (
                    "<" in str(_c.get("type_name") or "")
                    or str(_c.get("name") or "").startswith("<")
                ):
                    continue
                if str(_c.get("name") or "").lower().replace("ё", "е") != ql:
                    continue
                _rv = (_h.sources or {}).get("rerank")
                if _rv is not None:
                    _concrete_best_rr = max(_concrete_best_rr or 0.0, float(_rv))

        def _param_owner_tier(hit: Hit, row: dict[str, Any], exact_flag: bool) -> int:
            """Prefer a concrete owner ('ТаблицаЗначений.НайтиСтроки') over a
            parameterized template owner ('<Имя плана видов расчета>') for a
            bare exact name only when a concrete exact hit is at least as well
            rated by rerank (within 0.05), so template_member RRF noise does
            not displace a better concrete card (audit R152/O-3)."""
            if not (bare and exact_flag and _concrete_best_rr is not None):
                return 0
            rv = (hit.sources or {}).get("rerank")
            if rv is None or float(rv) > _concrete_best_rr + 0.05:
                return 0
            is_param = (
                "<" in str(row.get("type_name") or "")
                or str(row.get("name") or "").startswith("<")
            )
            return 1 if is_param else 0

        def _rank_boost(hit: Hit) -> tuple:
            row = rows_for_order.get(hit.id) or {}
            if str(row.get('name') or '').startswith('<'):
                # Audit R139/N-1: judge a parameterized-owner method by its
                # syntax-recovered name, but only when the query actually
                # names it (generic prose must not boost junk placeholders).
                _disp = _display_member(row)
                _dn = str(_disp.get('name') or '').lower().replace('ё', 'е')
                if _dn and _dn in _qtok_boost:
                    row = _disp
            name = str(row.get('name') or '')
            nl = name.lower().replace('ё','е')
            kindv = str(row.get('kind') or '')
            exact = nl == ql
            row_owners = {
                str(row.get(k) or '').lower().replace('ё', 'е')
                for k in ('type_name', 'type_english', 'owner')
            }
            dotted_exact = bool(
                d_owner and d_member
                and (nl == d_member or str(row.get('english_name') or '').lower().replace('ё', 'е') == d_member)
                and d_owner in row_owners
            )
            # An exact English name is exact too: object('TrimAll') resolves it
            # as exact_match=true, search must not bury it under rerank noise
            # (audit R57 / fb-402d31d8dcbd).
            # R122/N-1: multi-word English spelling of an exact EN identity
            # ('value table' -> ValueTable) must beat a member of that same
            # owner, unless the cross-encoder clearly disagrees (_exact_tier).
            en_phrase_key = None if bare or _anchor_probe else _en_phrase_key(ql)
            en_phrase_exact = bool(
                en_phrase_key and en_phrase_key in _row_en_exact_keys(row)
            )
            en_exact = (
                not exact
                and (
                    str(row.get('english_name') or '').lower().replace('ё', 'е') == ql
                    # R96: 'TrimAll' is the EN identity of 'СокрЛП' stored in
                    # the keys field (english_name may be empty) — object()
                    # resolves it as exact_match=true, a bare query must not
                    # lose it to a noisy colbert match ('Все', english 'All')
                    # when the rerank backend scores only a couple of cards.
                    or ql in {
                        str(k).strip().lower()
                        for k in (
                            str(row.get("keys") or "").split(",")
                            if isinstance(row.get("keys"), str)
                            else (row.get("keys") or [])
                        )
                        if str(k).isascii()
                    }
                )
            )
            near_exact = bool(
                concept_stem
                and " — пример" not in name
                and nl.startswith(concept_stem)
            )
            junk = _is_junk_name(name)
            # Audit R200/A: standard picture names never lead a non-picture query.
            # R203/C3: except when the query itself enumerates them (F3).
            pic_demote = _is_picture_lib_row(row) and not pic_ctx and not pic_list_ctx
            # Audit R200/B: a multi-word query that IS a full card name
            # ('ОбъектМетаданных: РегистрНакопления') names one object; the
            # cross-encoder never scores that card when hundreds of its own
            # members flood the rerank pool, so its identity may not depend on
            # a rerank value it never got.
            full_name_exact = bool(exact and " " in (query or "").strip())
            head = (
                -1 if (
                    dotted_exact or full_name_exact
                    or (pic_list_ctx and nl and nl in _pic_tok_norm)
                ) and not junk and not pic_demote
                else 2 if pic_demote
                else 1 if junk
                else 0
            )
            kind_pri = {'type':0,'global_function':1,'method':2,'property':2,'constructor':3,'example':4}.get(kindv,5)
            if near_exact:
                near_key = (len(name), -_topic_overlap(row, query))
            elif get_intent and nl != "получить" and nl.startswith("получить"):
                # «получить путь/имя»: the profile Get… function outranks a
                # generic property even when cross-encoder prefers the latter.
                near_key = (1, -_topic_overlap(row, query))
            else:
                near_key = (10000, 0)
            # For bare-name exact queries prefer type/global_function; for any junk push down.
            if bare:
                if exact and not junk:
                    exact_tier = 0
                elif en_exact and not junk:
                    exact_tier = 1
                else:
                    exact_tier = 2
                if exact_tier < 2 and not pic_ctx and _is_picture_lib_row(row):
                    # 'Провести' / 'РегистрНакопления' are picture names: keep
                    # the exact card visible, below every other candidate.
                    exact_tier += 3
                if exact_tier < 2 and _anchor_probe and _exact_tier(hit) == 0:
                    # fb-5919c4dd9f8c: bare 'current' (anchor subprobe of
                    # 'get current date') pinned the EN-exact property
                    # 'Текущая' (rerank 0.18) above 'ТекущаяДата' (1.00) —
                    # first via the exact tier, then (after demotion) via the
                    # kind-priority slot, which must see the gated status too.
                    exact_tier = 2
                    exact = en_exact = False
                return (exact_tier, _param_owner_tier(hit, row, exact or en_exact), 1 if junk else 0, kind_pri if (exact or en_exact) else 9, -hit.score, name.lower(), str(row.get('type_name') or '').lower())
            # For prose, the cross-encoder is the strongest relevance signal:
            # never let a generic kind priority (type > method) bury a top rerank hit.
            rerank = -float((hit.sources or {}).get("rerank") or 0.0)
            if method_intent:
                # Explicit «методы X»: methods must outrank properties even when the
                # cross-encoder preferred a property description.
                kind_group = 0 if kindv == 'method' else 2 if kindv == 'property' else 1
                return (head, (1 if exact else 0) if bare else (1 if (exact and _exact_tier(hit)) or full_name_exact else 0), _near_gate(near_key, hit), kind_group, rerank, -hit.score, kind_pri, name.lower(), str(row.get('type_name') or '').lower())
            ctor_tier = (
                0
                if ctor_target and kindv == "constructor" and nl == ctor_target and not junk
                else 1
            )
            # R147/O-2: when the cross-encoder scored >=3 candidates of this
            # pool, an UNSCORED hit must not leapfrog a strong rerank hit just
            # because its name/owner repeats query words ('Закрыть' of
            # 'ЗаписьДанных' above 'БлокироватьДляИзменения' rr=1.0).
            _unscored_blocked = _unscored_should_yield(
                (hit.sources or {}).get("rerank"), _rr_best, len(_rr_vals)
            )
            name_tier = (
                0 if zero_rr and not junk and not _unscored_blocked
                and _name_stem_hits(row, query) >= 2 else 1
            )
            owner_tier = (
                0
                if not _unscored_blocked
                and owner_types
                and _owner_member_strength(
                    row, query, owner_types
                ) >= (1 if owner_named_verbatim else 2)
                else 1
            )
            # Audit R196/D1 (fb-1167fd04611f): in prose, a whole query token
            # that is the EXACT name of a global_function ('Формат' in
            # 'Формат даты') must not sit below properties like ISO/Microsoft
            # whose names share no query token and only mention it in prose.
            # Gate on a strong rerank score (within 0.25 of pool best via
            # _exact_tier) so a genuinely poor exact-name hit stays demoted.
            _exact_gf_tok = bool(
                not bare and not _anchor_probe
                and kindv == 'global_function'
                and nl in _qtok_boost and len(nl) >= 4
                and not junk and _exact_tier(hit)
            )
            return (head, (1 if exact else 0) if bare else (1 if (exact and _exact_tier(hit)) or full_name_exact else -1 if (en_phrase_exact and _exact_tier(hit)) else 0), _near_gate(near_key, hit), ctor_tier, name_tier, owner_tier, _en_identity_tier(hit), 0 if _exact_gf_tok else 1, rerank, -hit.score, kind_pri, name.lower(), str(row.get('type_name') or '').lower())
        # fb-5919c4dd9f8c: the concept-stem near-exact tier used to sit above
        # the rerank tier unconditionally — with the cross-encoder awake a
        # short prefix name ('Текущая', rerank 0.18) beat the full-phrase hit
        # ('ТекущаяДата', rerank 1.00), contradicting the documented "rerank
        # decides for prose". The tier now applies only when the near-exact
        # candidate is not clearly worse in rerank than the pool best (or the
        # rerank never scored the pool at all).
        # R96 'TrimAll' follow-up: a cold rerank backend scored 1-2 candidates
        # and crowned 'Все' with 1.0 — an inversion guard built on such thin
        # evidence demoted the true EN-exact card 'СокрЛП'. Trust the guard
        # only when the pool carries at least 3 rerank scores; otherwise the
        # documented exact-name precedence stays.
        if _rr_best is not None and len(_rr_vals) >= 3:
            def _near_gate(near_key_value: tuple[int, int], hit) -> tuple[int, int]:
                rv = (hit.sources or {}).get("rerank")
                if rv is not None and float(rv) < _rr_best - 0.25:
                    return (10000, 0)
                return near_key_value

            def _exact_tier(hit) -> int:
                # fb-5919c4dd9f8c: an exact name hit inside a prose query used
                # to outrank the pool regardless of the cross-encoder — the
                # property 'Текущая' (rerank 0.18) beat 'ТекущаяДата' (1.00)
                # for 'get current date'. Exact names still win whenever they
                # are not clearly worse in rerank (and unscored hits, e.g.
                # English exact names, keep the old precedence).
                rv = (hit.sources or {}).get("rerank")
                if rv is not None and float(rv) < _rr_best - 0.25:
                    return 0
                return 1
        else:
            def _near_gate(near_key_value: tuple[int, int], hit) -> tuple[int, int]:
                return near_key_value

            def _exact_tier(hit) -> int:
                return 1
        ordered = sorted(ordered, key=_rank_boost)

        if kind:
            rows = self._load_cards([hit.id for hit in ordered])
            ordered = [hit for hit in ordered if (rows.get(hit.id) or {}).get("kind") == kind]
            if not ordered:
                sugg, sugg_ms = self._suggest_timed(query)
                total_ms = round((time.perf_counter() - t_start) * 1000, 1)
                embedding_ms = float(vectors.get("_ms") or 0.0)
                return self._remember_miss(miss_key, {
                    "query": query, "results": [], "suggestions": sugg,
                    "versions": [version] if version else self.versions,
                    "available_versions": self.versions,
                    "hint": f"Совпадений с kind='{kind}' не найдено. Попробуйте без фильтра kind.",
                    "took_ms": {"embedding": embedding_ms, "collect": collect_ms, "rerank": rerank_ms, "suggest": round(sugg_ms, 1), "collect_detail": vectors.get("_collect_detail") or {}, "overhead": round(max(0.0, total_ms - embedding_ms - collect_ms - rerank_ms - sugg_ms), 1), "total": total_ms},
                    "rerank_applied": rerank_ran,
                })
        results = self._group(ordered[: max(limit * 3, 12)])
        # Programmatic hygiene: junk data cards (<...>, ;artifacts) never appear
        # in top results — EXCEPT parameterized-owner member cards whose syntax
        # recovers the exact bare name asked by the query (audit R139/N-1).
        _qtok_res = {
            t.lower().replace('ё', 'е')
            for t in re.findall(r"[A-Za-zА-Яа-яЁё0-9_]+", query or "")
        }
        _junk_ids = [
            str(_r.get("id")) for _r in results
            if _is_junk_name(_r.get("name")) and str(_r.get("name") or "").startswith("<")
        ]
        _junk_rows = self._load_cards(_junk_ids) if _junk_ids else {}
        _clean_results: list[dict[str, Any]] = []
        for _r in results:
            if _is_junk_name(_r.get("name")):
                # _group() keeps syntax in states[], not on the group dict;
                # recover the member name from the stored card row.
                _d = _display_member(_junk_rows.get(str(_r.get("id"))) or _r)
                _dn = str(_d.get("name") or "").lower().replace("ё", "е")
                if _d.get("parameterized") and _dn in _qtok_res:
                    _r = dict(_r)
                    _r["name"] = _d["name"]
                    _r["parameterized"] = True
                    if _d.get("name_template"):
                        _r["name_template"] = _d["name_template"]
                    _clean_results.append(_r)
            else:
                _clean_results.append(_r)
        results = _clean_results
        # R106/F3: rank is assigned on the returned window (1..N) even when
        # junk cards were dropped from the larger ranked pool before this.
        for _i, _r in enumerate(results, 1):
            _r["rank"] = _i
        # Audit R140/L-3: a bare Latin token with no exact match but a real
        # english_name substring ('messagebox' -> 'DoMessageBox') must show only
        # the true substring cards instead of diluting them with unrelated
        # semantic neighbours. The wrapper marks the answer weak via coverage.
        _substr_only = False
        _q_s = str(query or "").strip().lower()
        if (
            re.fullmatch(r"[a-z][a-z0-9_]{5,}", _q_s)
            and not self._exact(query)
            and results
        ):
            _sub = [
                _r for _r in results
                if _q_s in str(_r.get("english_name") or "").lower()
            ]
            if _sub:
                results = _sub
                for _i, _r in enumerate(results, 1):
                    _r["rank"] = _i
                _substr_only = True
        embedding_ms = float(vectors.get("_ms") or 0.0)
        total_ms = round((time.perf_counter() - t_start) * 1000, 1)
        shown = results[:limit]
        _neg_promoted: dict[str, Any] | None = None
        _neg_note = ""
        # Audit R174/N-1: a cross-encoder winner that merely negates an exact
        # query token ('строка содержит подстроку' -> 'НеСодержит' while exact
        # 'Содержит' is shown) inverts the user's intent. When the query has no
        # negation word, promote the exact positive card to rank1 without
        # rewriting scores; rank_over_score stays honest.
        _ql_neg = str(query or "").lower().replace('ё', 'е')
        if (
            shown
            and not re.search(r"(?<![A-Za-zА-Яа-яЁё0-9_])не[A-Za-zА-Яа-яЁё0-9_]*", _ql_neg)
        ):
            _top_neg = str(shown[0].get("name") or "").lower().replace('ё', 'е')
            _pos_stem = _top_neg[2:] if _top_neg.startswith("не") and len(_top_neg) > 5 else ""
            _qtok_neg = {
                t.lower().replace('ё', 'е')
                for t in re.findall(r"[A-Za-zА-Яа-яЁё0-9_]+", _ql_neg)
                if len(t) >= 4
            }
            _first_src_neg = shown[0].get("sources") or {}
            if _pos_stem and _pos_stem in _qtok_neg and not any(
                k in _first_src_neg for k in ("exact", "aka", "synonym")
            ):
                _pos_idx = next(
                    (
                        i for i, r in enumerate(shown[1:], start=1)
                        if str(r.get("name") or "").lower().replace('ё', 'е') == _pos_stem
                    ),
                    None,
                )
                if _pos_idx is not None:
                    _pos_card = shown.pop(_pos_idx)
                    shown.insert(0, _pos_card)
                    results = shown + results[limit:]
                    for _i, _r in enumerate(results, 1):
                        _r["rank"] = _i
                    _neg_promoted = {
                        "name": _pos_card.get("name"),
                        "canonical_id": _pos_card.get("canonical_id"),
                        "kind": _pos_card.get("kind"),
                        "type_name": _pos_card.get("type_name"),
                    }
                    _neg_note = (
                        "В запросе нет отрицания, поэтому точное имя «"
                        + str(_pos_card.get("name") or "")
                        + "» поставлено выше «"
                        + str(shown[1].get("name") or "")
                        + "» (audit R174/N-1); порядок расходится с cross-encoder "
                        "(rank_over_score)."
                    )
        shown = results[:limit]
        if rerank_ran and rerank_ok and len(shown) > 1:
            _cov_ms, _cov_n = self._fill_shown_rerank(query, shown)
            rerank_ms = round(rerank_ms + _cov_ms, 1)
        # Honest "there are more matches" signal (audit R62 / fb-d3dc5054870a):
        # `truncated` keeps its cap-only convention, this says groups remain.
        more_results = len(results) > limit
        rerank_hits = [r for r in shown if (r.get("sources") or {}).get("rerank") is not None]
        rerank_partial = bool(rerank_ran and 0 < len(rerank_hits) < len(shown))
        rerank_applied = bool(rerank_ran and len(rerank_hits) == len(shown) and len(shown) > 0)
        rerank_coverage = {
            "returned_scores": bool(rerank_ran and len(rerank_hits) > 0),
            "attempted": bool(rerank_attempted),
            "scored_results": len(rerank_hits),
            "shown_results": len(shown),
            "complete": bool(rerank_ran and len(rerank_hits) == len(shown) and len(shown) > 0),
            "partial": rerank_partial,
        }
        rerank_note = None
        if rerank_partial:
            rerank_note = (
                f"Cross-encoder rerank применён частично: оценено {len(rerank_hits)} из {len(shown)} показанных результатов. "
                "Для результатов без sources.rerank порядок определён RRF/boost; rerank_applied=false означает неполное покрытие."
            )
        elif rerank_attempted and not rerank_hits and shown:
            if rerank_error:
                low_err = rerank_error.lower()
                timed_out = "timeout" in low_err or "timed out" in low_err
                if "request_budget_exhausted" in low_err:
                    # Audit R178/D-1: the local wall budget was eaten by an
                    # earlier channel; the backend was never waited on.
                    detail = (
                        "бюджет одного search() на внешние вызовы исчерпан "
                        "предыдущими каналами, ожидания ответа бэкенда не было"
                    )
                else:
                    detail = (
                        "превышен лимит ожидания ответа бэкенда (таймаут)"
                        if timed_out
                        else "ошибка бэкенда: " + rerank_error[:120]
                    )
                rerank_note = (
                    "Cross-encoder rerank был запущен "
                    "(rerank_coverage.attempted=true), но не вернул оценок: "
                    + detail
                    + "; порядок определён RRF/boost, rerank_applied=false."
                )
            else:
                rerank_note = (
                    "Cross-encoder rerank был запущен, но не вернул оценок для показанных результатов; порядок определён RRF/boost."
                )
        elif not rerank_attempted and force_lexical and shown:
            # R111/5: the documented invariant is attempted=false ⇒ rerank_note;
            # the lexical mode explained itself only via degraded_note.
            rerank_note = (
                "Cross-encoder rerank не запускался: запрошен только лексический "
                "поиск (force_lexical=true, rerank_coverage.attempted=false); порядок "
                "определён лексическими каналами и RRF/boost."
            )
        elif not rerank_attempted and not force_lexical and shown:
            # R110/N4: attempted=false without an explanation looked like a
            # silent skip. Say why (trial correction probe or empty pool) so
            # the absence of sources.rerank is self-describing.
            if rerank_status == "empty_pool":
                rerank_note = (
                    "Cross-encoder rerank не запускался: пул кандидатов для оценки пуст "
                    "(rerank_coverage.attempted=false); порядок определён RRF/boost."
                )
            else:
                rerank_note = (
                    "Cross-encoder rerank не запускался: ответ построен быстрой проверкой "
                    "исправления запроса (rerank_coverage.attempted=false); порядок "
                    "определён лексическими/векторными каналами и RRF/boost."
                )
        rerank_timed_out = False
        rerank_budget_exhausted = bool(
            rerank_error and "request_budget_exhausted" in rerank_error.lower()
        )
        if rerank_attempted and not rerank_hits and shown and rerank_error:
            low_err = rerank_error.lower()
            rerank_timed_out = "timeout" in low_err or "timed out" in low_err
        ranking_unstable_reason = None
        if rerank_partial:
            # Any partial scoring is a degraded channel state and must carry
            # the same marker (a few scored cards can flip rank1). Instability
            # warning is stronger when coverage is critically low (<3 scores).
            degraded = degraded + ["rerank_partial"]
            if len(rerank_hits) < 3 and len(shown) >= 3:
                ranking_unstable_reason = "rerank_partial_low_coverage"
            elif shown and (shown[0].get("sources") or {}).get("rerank") is None and any(
                float((row.get("sources") or {}).get("rerank") or 0.0) >= 0.9
                for row in shown[1:]
            ):
                # Audit R125/5: unscored rank1 above a rerank>=0.9 card under
                # partial scoring can flip on a repeat — warn explicitly.
                ranking_unstable_reason = "rerank_partial_top_unscored"
        elif rerank_attempted and not rerank_hits and shown:
            # R105/M9: zero scored results is the extreme case of partial
            # coverage; emit rerank_partial only when the backend did not
            # already fail as a whole ('rerank'), so the degraded vocabulary
            # stays unambiguous (R109/3).
            if "rerank" not in degraded:
                degraded = degraded + ["rerank_partial"]
            ranking_unstable_reason = (
                "rerank_budget_exhausted"
                if rerank_budget_exhausted
                else ("rerank_timeout" if rerank_timed_out else "rerank_zero_scores")
            )
        elif rerank_timed_out:
            ranking_unstable_reason = "rerank_timeout"
        # Audit R135/1: when rank promotes a card above a higher-scored one
        # (exact/intent/identity grouping), state it as a machine flag instead
        # of forcing the agent to compare 8 float scores by eye.
        rank_over_score = any(
            float(a.get("score") or 0.0) < float(b.get("score") or 0.0)
            for i, a in enumerate(shown)
            for b in shown[i + 1 :]
        )
        payload = {
            "query": query,
            "results": shown,
            **({"rank_over_score": True} if rank_over_score else {}),
            "rerank_coverage": rerank_coverage,
            **({"rerank_note": rerank_note} if rerank_note else {}),
            # Server-side phase timings. Client/network time is NOT included:
            # an external caller can now compare its wall clock to these values.
            # `overhead` closes the accounting gap (group/cards/hints) instead
            # of hiding it between phases (external audit finding).
            "took_ms": {
                "embedding": embedding_ms,
                "collect": collect_ms,
                "rerank": rerank_ms,
                "collect_detail": vectors.get("_collect_detail") or {},
                "overhead": round(max(0.0, total_ms - embedding_ms - collect_ms - rerank_ms), 1),
                "total": total_ms,
            },
            # With a version filter, `versions` is the scope of THIS answer, not
            # every version the server knows (audit finding). The full list stays
            # in `available_versions` so the agent can widen the query.
            "versions": [version] if version else self.versions,
            "available_versions": self.versions,
            "truncated": truncated_limit,
            "more_results": more_results,
            "ranking": (
                "Порядок: rank (1 — лучший) обычно определяется cross-encoder rerank "
                "(поле sources.rerank), затем score (взвешенный RRF) и подсказками "
                "по типу/имени. score и rank — разные шкалы; сортировка идёт не только по score. "
                "Если rerank недоступен/деградировал или сработал near-exact/intent-подъём, "
                "порядок задаётся доступными сигналами (см. sources и hint). "
                "rank присваивается до отсева мусорных карточек, поэтому в окне возможен пропуск номера."
            ),
            "score_note": (
                "score — взвешенный RRF-балл, откалиброванный внутри одного запроса "
                "(приведён к шкале 0..1): сравнивайте его только между результатами этого "
                "же ответа. "
                + (
                    "Пороги берите по rank и sources.rerank (cross-encoder), не по score."
                    if rerank_applied
                    else "Пороги берите по rank и name/exact "
                    "(sources.rerank в этом ответе отсутствует), не по score."
                )
            ),
            "rerank_applied": rerank_applied,
            **({"ranking_unstable": True, "ranking_unstable_reason": ranking_unstable_reason} if ranking_unstable_reason else {}),
        }
        if _neg_promoted:
            payload["near_exact_promoted"] = _neg_promoted
            payload["hint"] = (str(payload.get("hint") or "") + " " + _neg_note).strip()
        if ranking_unstable_reason:
            payload.setdefault("feedback_hint", (
                "Если результат не устраивает или нашли неточность — вызовите "
                "feedback(message='что не так', category='wrong_answer', "
                "query='...', expected='...'); отзыв сохраняется для разработчиков."
            ))
            payload["ranking_note"] = (
                (str(payload.get("ranking_note") or payload.get("rerank_note") or "").strip() + " ") if (payload.get("ranking_note") or payload.get("rerank_note")) else ""
            ) + (
                "Порядок может быть нестабилен при повторе запроса: rerank деградировал (" + ranking_unstable_reason + "). "
                "Сравнивайте результаты по sources.rerank/name/exact и при необходимости повторите запрос."
            )
        if _substr_only:
            payload["weak_note"] = (
                f"Совпадение найдено только как подстрока английского имени "
                f"('{_q_s}' внутри english_name), точного имени в запросе нет; "
                "проверьте карточку через object() или search() с полным английским именем."
            )
            payload["hint"] = (
                str(payload.get("hint") or "") + " " + payload["weak_note"]
            ).strip()
        if degraded:
            payload["degraded"] = degraded
            if "requested_lexical_only" in degraded:
                what = "Лексический режим"
                how = (
                    "запрошена явно (force_lexical=true): embedding и rerank намеренно "
                    "не используются; ответ построен лексическими каналами и RRF"
                )
            elif set(degraded) == {"rerank_partial"}:
                what = "cross-encoder rerank"
                how = (
                    "оценена лишь часть или ни одного из показанных кандидатов "
                    "(холодный/перегруженный бэкенд): одинокий балл rerank может "
                    "венчать случайную карту, доверять такому порядку без "
                    "sources.rerank у остальных нельзя"
                )
            elif set(degraded) == {"rerank"}:
                what = "rerank"
                how = "ответ построен без cross-encoder rerank (лексические/векторные каналы + RRF)"
            elif set(degraded) == {"embedding"}:
                what = "сервис эмбеддингов"
                how = "ответ построен лексическими каналами и RRF без векторных каналов"
            else:
                what = "сервис эмбеддингов/rerank"
                how = "ответ построен лексическими каналами и RRF"
            _vec_err = str((vectors.get("_backend_calls") or {}).get("error") or "")
            if "request_budget_exhausted" in (rerank_error or "").lower() or (
                "request_budget_exhausted" in _vec_err.lower()
            ):
                payload["degraded_note"] = (
                    f"Бюджет одного search() на внешние вызовы ({REQUEST_BACKEND_BUDGET:g} с) "
                    f"исчерпан предыдущими каналами до обращения к сервису: {how}. "
                    "Это честная деградация по локальному бюджету, а не отказ бэкенда."
                )
            elif "requested_lexical_only" in degraded:
                payload["degraded_note"] = (
                    f"{what}: {how}. Это честная деградация по запросу клиента, "
                    "а не отказ сервиса и не ошибка."
                )
            else:
                payload["degraded_note"] = (
                    f"{what.capitalize()} недоступен или отвечает слишком долго: "
                    f"{how}. Это честная деградация, а не отказ сервиса."
                )
            # R203/A3: right after a restart/idle the same degraded answer
            # usually means "backend is cold", not "backend is broken". The
            # keepalive probe knows what the backend actually said; when it
            # cannot vouch for the failing channel (no state yet, or *_ok=false),
            # tell the caller to retry in a few seconds. The budget/lexical
            # notes describe non-backend causes and stay untouched.
            _budget_note = (
                "request_budget_exhausted" in (rerank_error or "").lower()
                or "request_budget_exhausted" in _vec_err.lower()
            )
            if (
                set(degraded) & {"rerank", "rerank_partial", "embedding"}
                and "requested_lexical_only" not in degraded
                and not _budget_note
            ):
                _keep = getattr(self, "keepalive_state", None)
                _rel = []
                if "embedding" in degraded:
                    _rel += ["embedding_ok", "colbert_ok"]
                if "rerank" in degraded or "rerank_partial" in degraded:
                    _rel.append("rerank_ok")
                if _keep is None or any(_keep.get(_k) is False for _k in _rel):
                    payload["degraded_note"] += (
                        " Бэкенд, вероятно, холоден после рестарта/простоя:"
                        " см. help://stats (backend_keepalive);"
                        " повторите запрос через несколько секунд."
                    )
        # Calibration: scores are relative to the strongest hit of THIS query
        # (rerank normalization), so a top below 0.9 means every candidate is a
        # weak match — even if some vector channel rates it "high". Say so
        # explicitly; the keys appear ONLY on weak answers, normal payloads stay
        # byte-compatible with earlier releases.
        # An example card is a supplement, not an answer: a high score there
        # must not silence weak_answer for the actual ranked results (audit R10).
        # Stable pool: use the full grouped prefix, not the page actually
        # returned. Otherwise the same query flips its confidence hint when
        # only `limit` changes (external audit R12).
        stable_rows = results[:12]
        answer_rows = [
            g for g in stable_rows
            if " — пример" not in str(g.get("name") or "")
        ]
        best = max(
            (float(g.get("score") or 0.0) for g in (answer_rows or stable_rows)),
            default=0.0,
        )
        all_best = max(
            (float(g.get("score") or 0.0) for g in stable_rows), default=0.0
        )
        # The caller sees only `results[:limit]`, while the signal uses a stable
        # 12-row pool. Name BOTH numbers so every figure in the hint can be
        # checked in the payload (external audit R13, fb-4c9a0294716a).
        visible_scores = [
            float(g.get("score") or 0.0)
            for g in payload["results"]
            if " — пример" not in str(g.get("name") or "")
        ]
        visible_best = max(
            visible_scores
            or [float(g.get("score") or 0.0) for g in payload["results"]],
            default=0.0,
        )

        def _best_phrase() -> str:
            # Audit R170/N-10: 0.896 rounded to '0.90' next to '(порог 0.90 не
            # пройден)' reads as a contradiction — print 3 decimals near 0.90.
            def _fmt(v: float) -> str:
                return f"{v:.3f}" if 0.895 <= v < 0.90 else f"{v:.2f}"

            if abs(visible_best - best) < 0.005:
                return f"лучший score среди обычных карточек {_fmt(best)}"
            return (
                f"лучший score среди обычных карточек в выдаче {_fmt(visible_best)}; "
                f"в пуле кандидатов до усечения по limit {_fmt(best)}"
            )
        # Confidence has two independent sources: query wording (gibberish) and
        # answer quality (a weak top hit). A legitimate prose query with a strong
        # rerank winner must NOT be flagged just because 3 of its 5 words are not
        # literal 1C terms (external audit finding).
        # Two independent wording signals: a low share of literal 1С terms
        # (ordinary Russian prose is legitimate) and words unlike ANY corpus
        # term (real gibberish). Only the second deserves the gibberish label.
        ratio_low = bool(junk_ratio is not None and junk_ratio < 0.5)
        weird_words: list[str] = []
        if junk_ratio is not None and junk_content:
            vocab_now = vocab if vocab is not None else self._vocab_tokens()
            for word in junk_content:
                if self._help_word(word, vocab_now):
                    continue
                if self._word_similarity(word, vocab_now) < 0.55:
                    weird_words.append(word)
        # 'щщщщ qqzz jjxx' never reaches the Cyrillic 5+ content gate, yet
        # rerank happily scores its accidental neighbours at 1.0 — shape junk
        # is named regardless of script and length gate (audit R72 /
        # fb-797d73bcf733). Vocabulary-anchored tokens are never shape junk.
        shape_candidates = _shape_junk_tokens(query or "")
        if shape_candidates:
            vocab_shape = vocab if vocab is not None else self._vocab_tokens()
            shape_junk = [
                tok
                for tok in shape_candidates
                if not _vocab_has_exact(tok, vocab_shape)
                and self._word_similarity(tok, vocab_shape) < 0.55
            ]
        else:
            shape_junk = []
        gibberish = bool(
            weird_words
            and len(weird_words) >= 2
            and len(weird_words) / max(1, len(content)) >= 0.3
        ) or bool(shape_junk)
        # One ordinary word that is simply absent from a 1С vocabulary is not
        # gibberish: name it as a non-term instead (external audit R8).
        non_term = bool(weird_words) and not gibberish
        # «ИдентификаторСеанса» literally answers «узнать идентификатор сеанса»
        # even when a longer sibling name scores higher (audit R12). Promote the
        # on-topic twin and drop the wording/owner heuristics computed for the
        # previous top hit. Real gibberish can never produce such a name.
        exact_rows = [
            row for row in payload["results"][:5]
            if float(row.get("score") or 0) >= 0.8
            and self._name_in_query(str(row.get("name") or ""), query)
            # Audit R200/A: a picture name that literally repeats the query is
            # still a picture, not the requested API member.
            and not (row.get("picture_library") and not pic_ctx)
        ]
        exact_cover = bool(exact_rows) and not gibberish
        if exact_cover:
            chosen = min(
                exact_rows,
                key=lambda row: (
                    -_topic_overlap(row, query),
                    -float(row.get("score") or 0),
                    len(str(row.get("name") or "")),
                ),
            )
            if chosen is not payload["results"][0]:
                payload["results"].remove(chosen)
                payload["results"].insert(0, chosen)
                for index, row in enumerate(payload["results"], 1):
                    row["rank"] = index
                chosen_name = str(chosen.get("name") or "").lower().replace("ё", "е")
                exact_in_query = bool(chosen_name and chosen_name in str(query or "").lower().replace("ё", "е"))
                why = (
                    "с точным именем из запроса"
                    if exact_in_query
                    else "по совпадению ключевых слов запроса (это не точное имя)"
                )
                payload["hint"] = (
                    (payload.get("hint") or "")
                    + f" Карточка «{chosen.get('name')}» {why} поднята на rank1."
                ).strip()
                if not exact_in_query:
                    # Keyword-coverage promotions are machine-readable too
                    # (audit R121/3); schema promises concept_promoted here.
                    payload["concept_promoted"] = {
                        "name": chosen.get("name"),
                        "reason": "query_keyword_coverage",
                        "note": why,
                    }
        top = payload["results"][0] if payload["results"] else {}
        top_rerank = float((top.get("sources") or {}).get("rerank") or 0.0)
        # A declensed verb/noun in the query («отформатировать» → «Формат»)
        # resolving to the rerank winner is direct evidence that the ordinary
        # words are valid 1С prose, not a reason to distrust the answer.
        top_name_l = str(top.get("name") or "").lower().replace("ё", "е")
        stem_name_hit = bool(top_name_l and any(
            top_name_l == st
            or (
                len(top_name_l) > len(st)
                and top_name_l.startswith(st)
                and len(top_name_l) - len(st) <= 2
            )
            for word in re.findall(r"[A-Za-zА-Яа-я0-9_]+", ql)
            for st in self._word_stems(word)
        ))
        strong_name_hit = bool(stem_name_hit and top_rerank >= 0.9)
        # _name_in_query only fires for multi-part CamelCase names; a whole
        # single-word name present in the query ('Массив жжжжж') is an exact
        # hit too — matched case-sensitively so prose like '...скопировать'
        # keeps its weak marker (audit R74 / fb-be84fbd8980a).
        query_raw_tokens = set(re.findall(r"[A-Za-zА-Яа-яЁё0-9_]+", query or ""))
        exact_name_hit = bool(top and (
            str(top.get("name") or "") in query_raw_tokens
            or self._name_in_query(str(top.get("name") or ""), query)
            or strong_name_hit
        ))
        weak_answer = bool(payload["results"] and best < 0.9 and not exact_name_hit)
        weak_prose = weak_answer and len(junk_content) >= 3
        # A cross-encoder-confident winner (rerank >= 0.9, score >= 0.95) is
        # direct evidence that ordinary Russian words are valid 1С prose, not
        # gibberish. Suppress ONLY the wording signal; owner mismatch, test
        # stubs and conceptual intent keep their own flags (audit finding).
        if top and top_rerank >= 0.9 and best >= 0.95:
            # A confident winner disproves only a low share of literal terms;
            # genuinely nonsense tokens stay flagged (external audit finding).
            ratio_low = False
        if strong_name_hit or exact_cover:
            ratio_low = False
            non_term = False
        signals: list[str] = []
        wording = (
            "gibberish" if gibberish
            else "non_term_words" if (non_term or ratio_low)
            else None
        )
        if payload["results"] and (wording or weak_prose):
            payload["low_confidence"] = True
            signals.append(wording or "weak_answer")
            if gibberish:
                # fb-c4ef48b9c09f: junk_tokens was documented but only emitted
                # in zero-result miss branches; name the words here too.
                # fb-f31c4c4431d6: never emit an empty list — 'gibberish'
                # without a nameable token set stays a plain weak marker.
                _jt_w = list(dict.fromkeys(weird_words or shape_candidates))[:5]
                if _jt_w:
                    payload["junk_tokens"] = _jt_w
            if gibberish:
                if exact_name_hit:
                    # The junk words are junk, but the winner really is the
                    # requested name — its score is not an artifact
                    # (audit R74 / fb-be84fbd8980a).
                    lc_hint = (
                        "Низкая уверенность: слова '"
                        + ", ".join(weird_words or shape_junk)
                        + "' не похожи на термины справки 1С, но лучший ответ — "
                        "точное совпадение имени объекта из запроса, он релевантен. "
                        "Уберите мусорные слова или уточните запрос термином 1С."
                    )
                else:
                    lc_hint = (
                        "Низкая уверенность: слова '"
                        + ", ".join(weird_words or shape_junk)
                        + "' не похожи на термины справки 1С. Высокий score здесь отражает "
                        "совпадение общих слов, а не релевантность запросу. Уточните запрос "
                        "термином 1С или начните с object('Тип') и graph(mode='neighbors')."
                    )
            elif non_term:
                _nt_shape = [w for w in (weird_words or shape_junk) if w in set(shape_junk)]
                _nt_plain = [w for w in (weird_words or shape_junk) if w not in set(shape_junk)]
                if _nt_shape:
                    # 'жжж' among ordinary words is still character noise —
                    # saying «это обычные слова, а не мусор» hid it
                    # (audit R75 / fb-7a8670a43fa3).
                    lc_hint = (
                        "Низкая уверенность: токены '"
                        + ", ".join(_nt_shape[:3])
                        + "' — повторы символов, похожие на мусор"
                        + (
                            "; слова '" + ", ".join(_nt_plain[:3])
                            + "' не являются терминами 1С"
                            if _nt_plain else ""
                        )
                        + ". Высокий score отражает семантику распознанных слов; "
                        "переформулируйте запрос терминами 1С."
                    )
                else:
                    lc_hint = (
                        "Низкая уверенность: слова '"
                        + ", ".join(weird_words or shape_junk)
                        + "' не являются терминами справки 1С, но это обычные слова, а не мусор. "
                        "Высокий score отражает семантику запроса; уточните термин 1С или "
                        "начните с object('Тип')."
                    )
            elif ratio_low:
                lc_hint = (
                    "Низкая уверенность: в запросе мало точных терминов справки ('"
                    + ", ".join(junk_content)
                    + "'), это обычная проза, а не мусор. Высокий score отражает "
                    "семантику, а не точное совпадение; уточните термин 1С или "
                    "начните с object('Тип')."
                )
            else:
                lc_hint = (
                    f"Низкая уверенность: {_best_phrase()} (порог 0.90 не пройден) — "
                    "совпадение на уровне похожих слов/семантики, а не точных "
                    "терминов справки."
                )
                if all_best > best + 0.01:
                    lc_hint += (
                        f" Максимум {all_best:.2f} в пуле кандидатов приходится на карточку "
                        "«— пример», она не считается ответом."
                    )
                lc_hint += " Уточните запрос термином 1С или начните с object('Тип')."
            payload["hint"] = ((payload.get("hint") or "") + " " + lc_hint).strip()
        if payload["results"]:
            top0_sources = payload["results"][0].get("sources") or {}
            # Rank1 hit an exact name/alias channel — the answer is not
            # "similar words only" (audit R58 / weak-on-TrimAll observation).
            top0_strong = bool({"exact", "aka"} & set(top0_sources))
            if weak_answer and not top0_strong:
                payload["weak"] = True
                # fb-0ddb7b89865b: weak=true must always ship the pair
                # low_confidence=true + machine signal (documented invariant of
                # response_markers); this branch used to emit weak standalone.
                payload["low_confidence"] = True
                if "weak_answer" not in signals:
                    signals.append("weak_answer")
                payload["weak_note"] = (
                    f"Низкая уверенность: {_best_phrase()} (порог 0.90 не пройден) — "
                    "это совпадения на уровне похожих слов/семантики, а не точных "
                    "терминов справки."
                )
                if all_best > best + 0.01:
                    payload["weak_note"] += (
                        f" Максимум {all_best:.2f} в пуле кандидатов приходится на карточку "
                        "«— пример», она не считается ответом."
                    )
                if degraded:
                    # R111/N-5: with a remote channel timed out the surviving
                    # scale is RRF-only, so a low score is partly an artefact of
                    # the degradation, not only of a weak match. Say which is
                    # which instead of letting the agent re-read the flags.
                    payload["weak_note"] += (
                        " Часть внешних каналов была недоступна (degraded="
                        + ",".join(degraded)
                        + "), поэтому шкала score снижена RRF-нормализацией: "
                        "проверьте rank1 по sources (exact/synonym/rerank), а не "
                        "по одному числу."
                    )
                payload["weak_note"] += (
                    " Уточните запрос термином 1С, или используйте graph(mode='neighbors')"
                    " от близкого типа / object() по точному имени."
                )
        # Data-driven hint for overloaded method names in prose queries: the
        # agent usually needs an owner type, not ten unrelated `Записать` cards.
        owners_by_method: dict[str, set[str]] = {}
        for group in payload["results"]:
            if group.get("kind") != "method" or not group.get("name"):
                continue
            owner = str(group.get("type_name") or group.get("owner") or "").strip()
            if owner:
                owners_by_method.setdefault(group["name"], set()).add(owner)
        overloaded = [
            {"name": method, "owners": sorted(owners)[:8]}
            for method, owners in sorted(owners_by_method.items())
            # Schema contract: exact method-name word occurrences in prose
            # (case-insensitive, but no EN->RU translation; audit R125/1).
            if len(owners) >= 3 and method.lower() in {t.lower() for t in re.findall(r"[A-Za-zА-Яа-яЁё0-9_]+", query)}
        ]
        if overloaded and " " in query:
            payload["overloaded"] = overloaded[:3]
            names = ", ".join(item["name"] for item in overloaded[:3])
            first = overloaded[0]
            # Audit R132/M-1: when the query already named an owner and rank1
            # belongs to it, do not suggest a different owner as the example.
            _rank1 = payload["results"][0]
            _rank1_owner = str(
                _rank1.get("type_name") or _rank1.get("owner") or ""
            ).strip()
            _preferred = _rank1_owner if _rank1_owner in first["owners"] else first["owners"][0]
            sample = f"{_preferred}.{first['name']}"
            sample_cid = ""
            for group in payload["results"]:
                if group.get("name") == first["name"] and str(group.get("type_name") or "") == _preferred:
                    sample_cid = str(group.get("canonical_id") or "")
                    break
            payload["hint"] = (
                f"Методы {names} определены у нескольких типов; уточните владельца в запросе, "
                f"например '{sample}'"
                + (f" (canonical_id='{sample_cid}')" if sample_cid else "")
                + ", или используйте object('Тип.Метод') для конкретного типа."
            )
        # Result-based confidence signal: a confident hit owned by a test/debug
        # stub should be flagged even when the query wording looks legitimate.
        suspicious: list[dict[str, Any]] = []
        top_suspicious = False
        for rank, group in enumerate(payload["results"][:3], start=1):
            owner = str(group.get("type_name") or group.get("owner") or "")
            if _SUSPICIOUS_OWNER_RE.search(owner):
                suspicious.append({"rank": rank, "name": group.get("name"), "owner": owner})
                if rank == 1:
                    top_suspicious = True
        if suspicious:
            payload["suspicious_owner"] = suspicious[:2]
            samples = ", ".join(
                f"№{item['rank']} {item['owner']}.{item['name']}" for item in suspicious[:2]
            )
            if top_suspicious:
                payload["low_confidence"] = True
                signals.append("suspicious_owner")
                note = (
                    f"Владелец верхнего результата — тестовый/отладочный тип ({samples}): "
                    "высокий score не гарантирует, что это нужный прикладной объект. "
                    "Уточните владельца в запросе или вызовите object('Тип.Метод')."
                )
            else:
                # A strong top result must not be smeared by debug-owner hits
                # on lower positions (audit R53 / fb-4aff696d62ad).
                note = (
                    f"Среди нижних позиций есть тестовые/отладочные владельцы ({samples}); "
                    "верхний результат этим не затронут."
                )
            payload["hint"] = (payload.get("hint") or "") + " " + note
            payload["hint"] = payload["hint"].strip()
        # Topic/owner cross-check: a high score on a method whose owner has
        # nothing to do with the requested topic is still a poor answer.
        mismatch: list[str] = []
        context_note = ""
        top_owner = str(top.get("type_name") or top.get("owner") or "").strip()
        if (
            top and top_owner
            and top.get("kind") in ("method", "property", "constructor")
            and junk_content
            and not exact_cover
        ):
            type_names = self._type_names()
            if type_names:
                topics = [
                    word for word in junk_content
                    if len(word) >= 5
                    and word not in _RU_FUNCTION_WORDS
                    and self._help_word(word, type_names)
                ]
                # Compare normalized stems: "табличная часть" must count as
                # covering «табличной», and global functions have no owner to
                # mismatch at all (external audit false-positive finding).
                # R98 / fb-de03a8667244: topics must be judged against the
                # whole rank1 context, not the owner alone — «пользователя»
                # was reported absent while it sits inside the card's own
                # name («ПолучитьОповещенияТекущегоПользователя»).
                _ctx_parts = [top_owner, str(top.get("name") or "")]
                _cid0 = str(top.get("canonical_id") or "")
                if _cid0:
                    try:
                        _r0 = self._execute(
                            "SELECT description FROM card WHERE canonical_id = $c"
                            " AND description != '' ORDER BY version DESC LIMIT 1",
                            {"c": _cid0},
                        ) or []
                        _h0 = _r0[0] if _r0 else []
                        if isinstance(_h0, dict):
                            _h0 = _r0
                        for _rw in _h0:
                            if isinstance(_rw, dict):
                                _ctx_parts.append(str(_rw.get("description") or ""))
                                break
                    except Exception:  # pragma: no cover - diagnostics only
                        pass
                owner_text = re.sub(
                    r"[^a-zа-я0-9]+", "",
                    " ".join(_ctx_parts).lower().replace("ё", "е"),
                )
                absent = [word for word in topics if word[:4] not in owner_text]
                covered = [word for word in topics if word[:4] in owner_text]
                # If the owner already covers a topic («Сеанс» for «идентификатор
                # сеанса»), the result is about the requested subject even when
                # other contextual nouns live outside the owner (audit finding).
                if (
                    not covered and len(topics) >= 2
                    and len(absent) >= 2 and len(absent) / len(topics) >= 0.6
                ):
                    mismatch = absent[:4]
                    payload["context_mismatch"] = mismatch
                    payload["low_confidence"] = True
                    signals.append("context_mismatch")
                    note = (
                        "Владелец верхнего результата не совпадает с темой запроса ("
                        + ", ".join(mismatch)
                        + "): проверьте owner через object('Тип.Метод') или уточните тип в запросе."
                    )
                    context_note = note
                    payload["hint"] = (payload.get("hint") or "") + " " + note
                    payload["hint"] = payload["hint"].strip()
# Audit R89 / fb-82cfbbcc54aa: an English prose query can raise a
        # member with score >= 0.9 whose owner has nothing to do with the
        # translated topic («close current form» -> Закрыть@Поток). The RU
        # topic pass above is silent for Latin-only wording, so judge the
        # owner against translated nouns regardless of score.
        if (
            top
            # R93 / fb-774861ba596f: global functions have no owner but leak
            # the same way — the judge below reads name/description context.
            and (top_owner or top.get("kind") == "global_function")
            and not mismatch
            and top.get("kind") in ("method", "property", "constructor", "global_function")
            and not junk_content
            and not re.search(r"[А-Яа-яЁё]", query or "")
        ):
            absent_en = _en_owner_topic_absent(self, top, query or "")
            if absent_en:
                    mismatch = absent_en[:4]
                    payload["context_mismatch"] = mismatch
                    payload["low_confidence"] = True
                    signals.append("context_mismatch")
                    context_note = (
                        "Владелец верхнего результата не совпадает с переводом темы "
                        "английского запроса (" + ", ".join(mismatch)
                        + "): проверьте object('Тип.Метод') или опишите запрос "
                        "терминами 1С."
                    )
                    payload["hint"] = ((payload.get("hint") or "") + " " + context_note).strip()
        # Conceptual intent: the wording asks for an artifact (chart, printable
        # form with a signature) rather than a platform object. Even a strong
        # hit may be only a related type; say so instead of implying an answer.
        top_name = str(top.get("name") or "").lower().replace("ё", "е")
        concept_hit = bool(
            concept and top and _concept_near_exact(concept.group(1), top.get("name"))
        )
        if concept_hit:
            # The top card IS the requested artifact: signals computed for a
            # previous, lexically closer but topically wrong result no longer
            # apply (external audit R8).
            if context_note:
                payload["hint"] = payload["hint"].replace(context_note, "").strip()
                context_note = ""
            if "context_mismatch" in signals:
                signals.remove("context_mismatch")
            payload.pop("context_mismatch", None)
            payload.pop("weak", None)
            payload.pop("weak_note", None)
            if payload.get("low_confidence") and signals in (["weak_answer"], []):
                payload.pop("low_confidence")
                signals.clear()
                self._strip_stale_low_score_hint(payload)
        if concept and top and not concept_hit and concept.group(1)[:6] not in top_name:
            payload["low_confidence"] = True
            payload["conceptual_intent"] = concept.group(1)
            signals.append("conceptual_intent")
            # Point at real cards named after the artifact instead of leaving
            # the agent with only the closest lexical hit (audit finding).
            detail = self._concept_candidates_detail(concept_card_stem or "", limit=5)
            concept_word = "Формат" if format_intent else concept.group(1).split()[0]
            # Never suggest a merely prefix-sharing family («Прогрессивное…
            # ВебПриложение» for a query about progress of an unloading).
            detail = [
                item for item in detail
                if _near_exact_word(concept_word, item["name"])
            ]
            suggested = [item["name"] for item in detail]
            if suggested:
                payload["suggested_clusters"] = suggested
                payload["suggested_cluster_details"] = detail
            note = (
                f"Запрос описывает готовый результат («{concept.group(1)}»), а справка "
                "описывает объекты платформы. Верхний результат — близкий тип/объект, "
                "не готовое решение: уточните нужный объект или метод через object()."
            )
            if suggested:
                note += " Карточки с таким именем в справке: " + ", ".join(suggested) + "."
            payload["hint"] = (payload.get("hint") or "") + " " + note
            payload["hint"] = payload["hint"].strip()
        # A conceptual query asks for an artifact; when the real card named
        # after that artifact is already among the results, put it at rank1
        # instead of leaving a merely related type there (external audit R8).
        promoted_row: dict[str, Any] | None = None
        if concept and " " in query and payload["results"]:
            stem = concept_card_stem or ""
            matches = [
                row for row in payload["results"]
                if str(row.get("name") or "").lower().replace("ё", "е").startswith(stem)
                and " — пример" not in str(row.get("name") or "")
            ]
            top_name = str(top.get("name") or "").lower().replace("ё", "е")
            if matches and not top_name.startswith(stem):
                chosen = min(matches, key=lambda row: len(str(row.get("name") or "")))
                payload["results"].remove(chosen)
                payload["results"].insert(0, chosen)
                for index, row in enumerate(payload["results"], 1):
                    row["rank"] = index
                promoted_row = chosen
                # The promoted card is the requested artifact: its own caveat
                # is no longer needed (аналог «Закрыть» для «закрыть формы»).
                if _concept_near_exact(concept.group(1), str(chosen.get("name") or "")):
                    if "conceptual_intent" in signals:
                        signals.remove("conceptual_intent")
                    payload.pop("conceptual_intent", None)
                # The promoted card is itself the requested object: a low RRF
                # score from a late lexical channel is not a weak answer.
                payload.pop("weak", None)
                payload.pop("weak_note", None)
                # The promoted card is on-topic: a context mismatch computed
                # for the previous top hit is no longer relevant (audit R8).
                if context_note:
                    payload["hint"] = payload["hint"].replace(context_note, "").strip()
                context_note = ""
                if "context_mismatch" in signals:
                    signals.remove("context_mismatch")
                payload.pop("context_mismatch", None)
                if payload.get("low_confidence") and signals == ["weak_answer"]:
                    payload.pop("low_confidence")
                    signals.clear()
                    self._strip_stale_low_score_hint(payload)
                payload["hint"] = (
                    payload.get("hint", "")
                    + f" Карточка «{chosen.get('name')}» с именем запрошенного объекта поднята на rank1."
                ).strip()
        # Only claim a near-exact promotion when the answer is confident:
        # a «Печать» property under low_confidence must not look like a solved
        # query about a printable form (audit R10).
        if " " in query and payload["results"] and not payload.get("low_confidence"):
            first = promoted_row or payload["results"][0]
            first_name = str(first.get("name") or "")
            # «near_exact» claims a name close to the exact one. On prose
            # that claim is false when rank1 covers at most one content word
            # while the query is a real task description — either through an
            # ubiquitous infinitive («записать текст во внешний файл csv»
            # marked Записать.РазрешенноеВнешнееПриложение near-exact) or
            # because another card covers two+ words the top name ignores
            # (audit R81 / fb-3cd515614ff5). Short queries, typos and
            # artifact promotions keep the marker.
            nec_generic_prose = False
            if promoted_row is None:
                nec_cover_words = [
                    w
                    for w in re.findall(r"[а-яё]{4,}", ql)
                    if w not in _CONCEPT_STOPWORDS
                ]
                if len(nec_cover_words) >= 4:
                    def _nec_cover(name_l: str) -> int:
                        if not name_l:
                            return 0
                        name_stems = [
                            st for st in self._word_stems(name_l) if len(st) >= 5
                        ]
                        return sum(
                            1
                            for word in nec_cover_words
                            if word in name_l
                            or any(st in name_l for st in self._word_stems(word))
                            or any(ns in word for ns in name_stems)
                        )

                    nec_generic_verbs = {
                        "получить", "записать", "найти", "создать", "удалить",
                        "изменить", "закрыть", "открыть", "вывести",
                        "установить", "проверить", "выполнить", "добавить",
                        "сообщить", "показать", "сохранить",
                    }
                    first_cv = _nec_cover(first_name.lower().replace("ё", "е"))
                    matched_generic = any(
                        word in nec_generic_verbs and _near_exact_word(word, first_name)
                        for word in re.findall(r"[A-Za-zА-Яа-яЁё0-9]+", ql)
                    )
                    rival = any(
                        row is not first
                        and _nec_cover(
                            str(row.get("name") or "").lower().replace("ё", "е")
                        )
                        >= 2
                        for row in payload["results"][1:]
                    )
                    nec_generic_prose = (matched_generic or rival) and first_cv <= 1
            if any(
                len(word) >= 5 and _near_exact_word(word, first_name)
                for word in re.findall(r"[A-Za-zА-Яа-яЁё0-9]+", ql)
            ) and not nec_generic_prose:
                _mark_near_exact(first)
                if not promoted_row and "точным именем из запроса" not in str(payload.get("hint") or ""):
                    # Visible explanation for morphological near-exact too (audit R14).
                    existing = str(payload.get("hint") or "").strip()
                    first_cid = str(first.get("canonical_id") or "")
                    note = (
                        f"Карточка «{first_name}» поднята как точное совпадение по словоформе из запроса"
                        + (f" (canonical_id='{first_cid}')" if first_cid else "")
                        + ". Передайте canonical_id в object()/graph(), чтобы уточнить объект."
                    )
                    if note not in existing:
                        payload["hint"] = (existing + " " + note).strip()
                    score_first = float(first.get("score") or 0.0)
                    stem_l = str(concept_stem or "").lower().replace("ё", "е")
                    similar = sum(
                        1 for group in payload["results"]
                        if stem_l and str(group.get("name") or "").lower().replace("ё", "е").startswith(stem_l)
                    )
                    if score_first < 0.6 and similar > 1:
                        caveat = (
                            f"Точное совпадение найдено, но score карточки невысок ({score_first:.2f}) "
                            f"и в выдаче {similar} близких карточек; уточните владельца через "
                            "object('Тип.Член') или передайте canonical_id из near_exact_promoted."
                        )
                        payload["promotion_caveat"] = caveat
                        payload["hint"] = (str(payload["hint"]) + " " + caveat).strip()
        if re.search(r"по\s+(месяцам|датам|периодам|годам|неделям)", ql) and payload["results"]:
            aggregation_note = (
                "Запрос описывает построение/агрегацию данных, сервер ищет объекты справки. "
                "Для группировки по периодам смотрите 'Группировка' и 'Запрос' "
                "через object() или search(..., kind='type')."
            )
            payload["aggregation_note"] = aggregation_note
            payload["hint"] = (str(payload.get("hint") or "") + " " + aggregation_note).strip()
        # Prose coverage tie-break before the signals are frozen into the
        # payload (audit R76 / fb-bb4129332863).
        self._promote_concept_cover(payload, query, signals, ordered_hits=ordered)
        # Audit R132/L-1: a lower-ranked card can be the exact name from the
        # query with a higher score than the promoted rank1 ('ТаблицаЗначений
        # Скопировать' -> rank1 СкопироватьКолонки, rank2 Скопировать). Name it
        # in hint without changing ranking, so the agent can compare owners.
        if (
            " " in (query or "")
            and len(re.findall(r"[A-Za-zА-Яа-яЁё0-9_]+", query or "")) == 2
            and len(payload.get("results") or []) > 1
        ):
            _qtoks_l1 = {
                t.lower().replace("ё", "е")
                for t in re.findall(r"[A-Za-zА-Яа-яЁё0-9_]+", query or "")
            }
            _first_l1 = payload["results"][0]
            _first_score_l1 = float(_first_l1.get("score") or 0.0)
            for _rank_l1, _row_l1 in enumerate(payload["results"][1:], start=2):
                _nm_l1 = str(_row_l1.get("name") or "").lower().replace("ё", "е")
                if (
                    _nm_l1 in _qtoks_l1
                    and _nm_l1 != str(_first_l1.get("name") or "").lower().replace("ё", "е")
                    and float(_row_l1.get("score") or 0.0) > _first_score_l1
                ):
                    _note_l1 = (
                        f"Точное имя из запроса «{_row_l1.get('name')}» находится ниже "
                        f"rank1 (rank {_rank_l1}, score "
                        f"{float(_row_l1.get('score') or 0.0):.3f} против "
                        f"{_first_score_l1:.3f} у «{_first_l1.get('name')}»); "
                        "сверьте владельца/canonical_id перед выбором."
                    )
                    if _note_l1 not in str(payload.get("hint") or ""):
                        payload["hint"] = (
                            str(payload.get("hint") or "") + " " + _note_l1
                        ).strip()
                    break
        # Audit R137/F5: exact query token equals a card name in the window,
        # but rank1 only covers that token by stem/substring. Name the exact
        # card so the agent can choose it deliberately (no rerank/name-source
        # on rank1 for that token means semantic pull, not exact identity).
        if " " in (query or "") and len(payload.get("results") or []) > 1:
            _qtoks_f5 = [
                t.lower().replace("ё", "е")
                for t in re.findall(r"[A-Za-zА-Яа-яЁё0-9_]+", query or "")
                if len(t) >= 4
            ]
            _first_f5 = payload["results"][0]
            _first_name_f5 = str(_first_f5.get("name") or "").lower().replace("ё", "е")
            _first_en_f5 = str(_first_f5.get("english_name") or "").lower().replace("ё", "е")
            for _rank_f5, _row_f5 in enumerate(payload["results"][1:], start=2):
                _nm_f5 = str(_row_f5.get("name") or "").lower().replace("ё", "е")
                _en_f5 = str(_row_f5.get("english_name") or "").lower().replace("ё", "е")
                _matched = [t for t in _qtoks_f5 if t == _nm_f5 or t == _en_f5]
                if not _matched:
                    continue
                # Skip if rank1 already is an exact name match for that token.
                if any(t == _first_name_f5 or t == _first_en_f5 for t in _matched):
                    break
                # Only mark when rank1 has no exact/synonym source for the token.
                _src_f5 = _first_f5.get("sources") or {}
                if "exact" in _src_f5 or "synonym" in _src_f5:
                    break
                if (
                    float(_first_f5.get("score") or 0.0) >= 0.90
                    and not any(t in _first_name_f5 or t in _first_en_f5 for t in _matched)
                    and not (
                        {"exact", "words", "ident", "synonym", "stem", "text", "trigram"}
                        & set(_src_f5)
                    )
                ):
                    # Audit R193/N-2: a high-score winner with NO lexical
                    # channel at all, while the exact query token sits lower
                    # in the window, must not look confident. Answers with a
                    # lexical link to other query words (stem/trigram/words)
                    # stay confident — they are genuine matches, not noise.
                    payload["low_confidence"] = True
                    payload["weak"] = True
                    _sig_f5 = list(payload.get("confidence_signals") or [])
                    if "weak_answer" not in _sig_f5:
                        _sig_f5.append("weak_answer")
                    payload["confidence_signals"] = _sig_f5
                    payload["weak_note"] = (
                        f"Токен запроса «{_row_f5.get('name')}» совпадает с точным "
                        f"именем карточки на rank {_rank_f5}, а rank1 "
                        f"«{_first_f5.get('name')}» взят по смыслу/стему и не "
                        "содержит этого токена; проверьте намерение или вызовите "
                        f"object('{_row_f5.get('name')}')."
                    )
                _note_f5 = (
                    f"Токен запроса «{_row_f5.get('name')}» совпадает с точным именем "
                    f"карточки на rank {_rank_f5}, но rank1 «{_first_f5.get('name')}» "
                    "подобран по смыслу/стему, а не по точному имени этого токена; "
                    "сверьте намерение и при необходимости используйте object()/graph() "
                    f"для «{_row_f5.get('name')}»."
                )
                if _note_f5 not in str(payload.get("hint") or ""):
                    payload["hint"] = (str(payload.get("hint") or "") + " " + _note_f5).strip()
                break
        if payload.get("low_confidence"):
            payload["confidence_signals"] = signals or ["weak_answer"]
        if method_intent and payload["results"] and not payload.get("hint"):
            if not any(g.get("kind") == "method" for g in payload["results"][:3]):
                payload["hint"] = (
                    "Для полного списка методов конкретного типа используйте object('Тип') → "
                    "members.methods; search(..., kind='method') ограничивает выдачу методами."
                )
        # N-4 (audit R119): a near-exact lift of a generic verb with a low score
        # and no rerank backing must stay marked as uncertain, even when a
        # dropped content word is covered by the promoted verb's owner name.
        if payload["results"] and not payload.get("low_confidence"):
            _nr = payload["results"][0]
            _promo = payload.get("near_exact_promoted") or {}
            _pname = str(_promo.get("name") or "").lower().replace("ё", "е")
            _pgeneric = _pname in _EN_VERB_WORDS or _pname in {
                "записать", "получить", "создать", "найти", "установить", "открыть",
                "закрыть", "добавить", "вывести", "изменить", "удалить",
            }
            if (
                _pgeneric
                and float(_nr.get("score") or 0.0) < 0.75
                and (_nr.get("sources") or {}).get("rerank") is None
            ):
                payload["low_confidence"] = True
                payload["weak"] = True
                if "weak_answer" not in signals:
                    signals.append("weak_answer")
                payload["confidence_signals"] = sorted(set(signals or ["weak_answer"]))
                payload["weak_note"] = (
                    f"Карточка «{_nr.get('name')}» поднята по общему глаголу из запроса, "
                    "но её score ниже 0.75 и нет оценки rerank; проверьте альтернативы "
                    "через object()/search() с полной формулировкой."
                )
                payload["hint"] = (str(payload.get("hint") or "") + " " + payload["weak_note"]).strip()
        # Audit R211/M-1 (fb-76b238f30541): the keyword-coverage promotion
        # (concept_promoted reason='query_keyword_coverage') states itself as
        # «это не точное имя», yet its CamelCase name parts made exact_name_hit
        # true through _name_in_query — so the documented weak_answer rule (2)
        # (partial coverage with score < 0.90) silently never fired:
        # 'output сообщение пользователю' -> СообщениеПользователю 0.850,
        # uncovered 'output', no markers. Apply rule (2) on this branch only;
        # complete coverage, a genuine exact/aka rank1 and corrected answers
        # keep their exemptions. Ranking untouched.
        Searcher._keyword_coverage_weak_rule(payload, signals)
        # N-11 (audit R119): mark duplicate (name, kind) rows in the same window.
        _sib_counts: dict[tuple[str, str], int] = {}
        for _row in payload["results"]:
            _key = (str(_row.get("name") or ""), str(_row.get("kind") or ""))
            _sib_counts[_key] = _sib_counts.get(_key, 0) + 1
        _sib_max = max(_sib_counts.values(), default=0)
        if _sib_max > 1:
            for _row in payload["results"]:
                _key = (str(_row.get("name") or ""), str(_row.get("kind") or ""))
                if _sib_counts[_key] > 1:
                    _row["same_name_siblings"] = _sib_counts[_key]
            payload["same_name_note"] = (
                "В выдаче есть несколько карточек с одним именем/видом и разными "
                "canonical_id (same_name_siblings): это отдельные состояния/перегрузки "
                "или коллизии корпуса; уточните через object() с canonical_id или version."
            )
            payload["hint"] = (str(payload.get("hint") or "") + " " + payload["same_name_note"]).strip()
        # Audit R125/6: put specific guidance first, same_name boilerplate last.
        _snn = payload.get("same_name_note")
        _hint = str(payload.get("hint") or "")
        if _snn and _snn in _hint and not _hint.endswith(_snn):
            _specific = " ".join(_hint.replace(_snn, " ").split())
            payload["hint"] = (_specific + " " + _snn).strip() if _specific else _snn
        # Make the feedback channel discoverable exactly where an agent needs it:
        # on weak/uncertain/degraded/empty answers, not on every normal result.
        if (
            not payload["results"]
            or payload.get("weak")
            or payload.get("low_confidence")
            or payload.get("degraded")
        ):
            payload["feedback_hint"] = (
                "Если результат не устраивает или нашли неточность — вызовите "
                "feedback(message='что не так', category='wrong_answer', "
                "query='...', expected='...'); отзыв сохраняется для разработчиков."
            )
        # R61 / fb-54dc8385edab: explain group-level identity_gap once per answer.
        if any(
            isinstance(r, dict) and r.get("identity_gap")
            for r in payload.get("results") or []
        ):
            payload["identity_gap"] = True
            payload["identity_gap_note"] = (
                "identity_gap у результата: карта с тем же именем/типом существует в "
                "других версиях под иным canonical_id — склейка version_of в корпусе "
                "неполная, covered_versions может недооценивать время существования "
                "объекта."
            )
        # A degraded answer is useful now but must not be frozen for an hour:
        # next identical query should retry embedding/rerank (audit R15).
        if payload["results"] and not payload.get("degraded"):
            self._remember_positive(pos_key, payload)
        return payload

    def search(
        self,
        query: str,
        *,
        limit: int = 10,
        version: str | None = None,
        kind: str | None = None,
        force_lexical: bool = False,
        _anchor_probe: bool = False,
    ) -> dict[str, Any]:
        """Public search with a shared per-request external backend budget (R178/N-2)."""
        _embed = getattr(self, "embed", None)
        if hasattr(_embed, "begin_request"):
            _embed.begin_request(REQUEST_BACKEND_BUDGET)
        try:
            return self._search_public(
                query, limit=limit, version=version, kind=kind,
                force_lexical=force_lexical, _anchor_probe=_anchor_probe,
            )
        finally:
            if hasattr(_embed, "end_request"):
                _embed.end_request()

    def _search_public(
        self,
        query: str,
        *,
        limit: int = 10,
        version: str | None = None,
        kind: str | None = None,
        force_lexical: bool = False,
        _anchor_probe: bool = False,
    ) -> dict[str, Any]:
        """Public search: always explain a capped limit, including on miss paths.

        Audit R212/M-1: track nesting depth around the whole pass. Inner probe
        searches (coverage shallow-probe, near-name trials) end in
        _ensure_weak_note too, but they hand their payload to the outer pass,
        whose score-gated weak branches must still judge the honest value;
        only the outermost answer gets the deterministic 1.0.
        """
        depth = getattr(Searcher._answer_depth, "value", 0) + 1
        Searcher._answer_depth.value = depth
        try:
            return self._search_public_inner(
                query, limit=limit, version=version, kind=kind,
                force_lexical=force_lexical, _anchor_probe=_anchor_probe,
            )
        finally:
            Searcher._answer_depth.value = depth - 1

    def _search_public_inner(
        self,
        query: str,
        *,
        limit: int = 10,
        version: str | None = None,
        kind: str | None = None,
        force_lexical: bool = False,
        _anchor_probe: bool = False,
    ) -> dict[str, Any]:
        t_public = time.perf_counter()
        # R110/N3: a corrected answer involves suggestion/existence probes even
        # when its underlying search came from cache. Remember the finished,
        # healthy wrapper result so a repeat raw typo does not pay that again.
        # Audit R129/L-2: correction/miss-with-suggestions wrappers also
        # share the trim/case-fold cache with their register variants.
        corr_key = ((query or "").strip().lower(), limit, version, kind, force_lexical)
        ccache = getattr(self, "_correction_cache", None)
        if ccache is not None and corr_key in ccache:
            return self._cache_hit(ccache[corr_key], t_public, query)
        payload = self._search_impl(
            query, limit=limit, version=version, kind=kind,
            force_lexical=force_lexical, _anchor_probe=_anchor_probe,
        )
        payload = self._cap_semantic_ceiling(payload, query)
        # Audit R200/A: label picture-library names in every answer path
        # (fresh, internal caches), before weak_note is derived from hint.
        payload = self._annotate_picture_library(payload, query)
        payload = self._annotate_format_mask(payload, query)
        # A BSL syntax phrase is not a name. Rerank can still attach a perfect
        # score to whatever wording shares a token; say that explicitly instead
        # of presenting a confident object as the answer (audit R47).
        syntax_words = set(re.findall(
            r"\b(?:для|каждого|из|цикл|если|тогда|иначе|конецесли|пока|конеццикла|попытка|исключение)\b",
            (query or "").lower().replace("ё", "е"),
        ))
        syntax_phrase = len(syntax_words) >= 2 and not self._exact(query)
        # Resolve near misses transparently: query_correction states the exact
        # substitution, so the rewrite is never silent (audit R44/R45). A syntax
        # phrase must not be "corrected" onto an unrelated name (audit R48).
        def _dotted_exact(
            answer: dict[str, Any], owner: str, member: str,
            owner_rows: list[dict[str, Any]] | None = None,
        ) -> bool:
            def norm(value: Any) -> str:
                return str(value or "").lower().replace("ё", "е")

            owner_labels = {norm(owner)}
            for row in owner_rows or []:
                owner_labels.add(norm(row.get("name")))
                owner_labels.add(norm(row.get("english_name")))
            member_l = norm(member)
            return any(
                (norm(r.get("name")) == member_l or norm(r.get("english_name")) == member_l)
                and norm(r.get("type_name") or r.get("owner")) in owner_labels
                for r in (answer.get("results") or [])
            )

        def _cheap_dotted_exact(owner: str, member: str) -> bool:
            """Cheap exact 'Owner.Member' probe (R109/N2): trial candidates used
            to run full _search_impl (embeddings + ~270 SQL reads each, up to 6
            probes per typo), so a compound typo cost seconds. Only existence
            of the exact dotted card needs checking here; the chosen correction
            still gets one full scoring pass below.
            """
            rows = self._find_object(f"{owner}.{member}", version=version)
            ol = owner.lower().replace('ё', 'е')
            ml = member.lower().replace('ё', 'е')
            for row in rows:
                names = {
                    str(row.get("name") or "").lower().replace('ё', 'е'),
                    str(row.get("english_name") or "").lower().replace('ё', 'е'),
                }
                owners = {
                    str(row.get("type_name") or "").lower().replace('ё', 'е'),
                    str(row.get("type_english") or "").lower().replace('ё', 'е'),
                    str(row.get("owner") or "").lower().replace('ё', 'е'),
                }
                if (ml in names and ol in owners) or f"{ol}.{ml}" in names:
                    return True
            return False

        corr_ms = 0.0
        corr_includes_answer = False
        if not payload.get("version_note") and not syntax_phrase:
            t_corr = time.perf_counter()
            corrected: dict[str, Any] | None = None
            matched_trial = False
            candidate = ""
            if "." in (query or ""):
                owner, member = (query or "").rsplit(".", 1)
                owner_rows = self._find_object(owner) if owner else []
                # If the owner resolves (e.g. English alias 'Array' → 'Массив'),
                # the miss may still be a typo in the member (audit R47).
                if (
                    owner and member
                    and not owner_rows
                    and not _dotted_exact(payload, owner, member)
                ):
                    t_corr = time.perf_counter()
                    for owner_hit in (self._suggest(owner) or [])[:4]:
                        if time.perf_counter() - t_corr > 0.6:
                            break
                        trial = f"{owner_hit}.{member}"
                        if _cheap_dotted_exact(owner_hit, member):
                            candidate, matched_trial = trial, True
                            break
                        # Compound miss: the owner is off AND the member is only
                        # a near form (audit R51 / fb-a72b502467bf). Try the
                        # member's nearest names under this owner before moving
                        # on, so the answer carries one explicit correction.
                        if time.perf_counter() - t_corr > 0.6:
                            break
                        for member_hit in (self._suggest(member) or [])[:2]:
                            if time.perf_counter() - t_corr > 0.6:
                                break
                            trial = f"{owner_hit}.{member_hit}"
                            if _cheap_dotted_exact(owner_hit, member_hit):
                                candidate, matched_trial = trial, True
                                break
                        if matched_trial:
                            break
                elif (
                    owner and member and owner_rows
                    and not _dotted_exact(payload, owner, member, owner_rows)
                ):
                    for member_hit in (self._suggest(member) or [])[:3]:
                        trial = f"{owner}.{member_hit}"
                        if _cheap_dotted_exact(owner, member_hit):
                            candidate, matched_trial = trial, True
                            break
            elif not payload.get("results") and payload.get("suggestions"):
                candidate = str(payload["suggestions"][0] or "").strip()
                # R108/F2: promote a suggestion to query_correction only for a
                # real spelling variant of one identifier. Ordinary words
                # ('Рекурсия' -> 'Ресурс') and prose ('квантовые вычисления в 1с'
                # -> 'Вычислить') must stay suggestions, not rewrite the question.
                def _spelling_variant(src: str, dst: str) -> bool:
                    a, b = src.lower().replace('ё', 'е'), dst.lower().replace('ё', 'е')
                    if not a or not b or " " in a or " " in b:
                        return False
                    # Audit R155/N-4: a Latin-layout typo of a 1С name
                    # ('Masyive' -> 'Массив') is a spelling variant of that name,
                    # so search() resolves it in one call like a Russian typo.
                    if self._latin_layout_token(a) and self._latin_typo_candidate(src) == dst:
                        return True
                    # R112/M-2: a merged CamelCase name is only a typo of another
                    # merged name hump by hump. 'ЗаписаитьОбъект' vs 'ЗаписатьТекст'
                    # reaches 0.77 as one flat string (and shares a prefix), but
                    # only its first half is misspelled: rewriting the whole
                    # question onto 'ЗаписатьТекст' answers a question nobody asked.
                    # Audit R129/M-1: an ALL-CAPS token ('ЗАПИСЬТКЕСТАА') has no
                    # CamelCase hump boundaries, so the hump gate misread 13
                    # capital letters as 13 humps and silently disabled the
                    # documented correction branch; judge it case-folded instead.
                    src_humps = (
                        re.findall(r"[A-ZА-ЯЁ][a-zа-яё0-9]*", src)
                        if any(c.islower() for c in src) and any(c.isupper() for c in src)
                        else []
                    )
                    dst_humps = re.findall(r"[A-ZА-ЯЁ][a-zа-яё0-9]*", dst)
                    if len(src_humps) >= 2:
                        if len(dst_humps) != len(src_humps):
                            return False
                        return all(
                            difflib.SequenceMatcher(
                                None,
                                x.lower().replace('ё', 'е'),
                                y.lower().replace('ё', 'е'),
                            ).ratio()
                            >= 0.72
                            for x, y in zip(src_humps, dst_humps, strict=True)
                        )
                    sim = difflib.SequenceMatcher(None, a, b).ratio()
                    return sim >= 0.8 or (
                        sim >= 0.7 and (a in b or b in a or a[:3] == b[:3])
                    )

                if (
                    candidate
                    and candidate.lower() != (query or "").lower()
                    and _spelling_variant(query or "", candidate)
                ):
                    trial_payload = self._search_impl(
                        candidate, limit=limit, version=version, kind=kind,
                        force_lexical=force_lexical, _skip_rerank=True,
                    )
                    if trial_payload.get("results"):
                        corrected = trial_payload
                        # The trial _search_impl ran INSIDE the corr_ms window:
                        # its own took_ms.total is already part of corr_ms.
                        corr_includes_answer = True
                elif candidate and candidate.lower() != (query or "").lower():
                    old_hint = str(payload.get("hint") or "")
                    # Retract the generic one-edit "typo, retry with this name"
                    # advice when the candidate is only a distant lookalike
                    # ('Рекурсия' vs 'Ресурс'), so the hint does not tell the
                    # agent to replace its question with an unrelated term.
                    m_typo = re.match(
                        r"Похоже на опечатку[^:]*:\s*ближайшие имена справки —\s*"
                        r"([^;]+);\s*повторите search\(\) или object\(\) с этим именем\.?\s*",
                        old_hint,
                    )
                    if m_typo:
                        old_hint = (
                            f"Похожие по написанию имена справки — {m_typo.group(1).strip()}."
                            f" {old_hint[m_typo.end():].strip()}"
                        ).strip()
                    # 'Рекурсия' -> 'Ресурс' read as "nearest name" with no measure
                    # of distance; state how much of the spelling really matches
                    # (audit R115/N-11).
                    _near_a = re.sub(r"[^0-9a-zа-яё]", "", str(query or "").lower().replace("ё", "е"))
                    _near_b = re.sub(r"[^0-9a-zа-яё]", "", str(candidate or "").lower().replace("ё", "е"))
                    _near_sim = (
                        difflib.SequenceMatcher(None, _near_a, _near_b).ratio()
                        if _near_a and _near_b else 0.0
                    )
                    _near_pc = int(round(_near_sim * 100))
                    _near_label = (
                        f"ближайшее по написанию имя из suggestions (совпадение написания ~{_near_pc}%)"
                        if _near_sim >= 0.6 else
                        f"имя из suggestions без совпадения по написанию (~{_near_pc}%); "
                        "оно подобрано переводом/семантикой и может не относиться к вашему вопросу"
                    )
                    # R138/B: the neutral semantic-suggestion lead-in already
                    # states there is no exact match and asks to refine; avoid
                    # repeating those two sentences verbatim.
                    if "по смыслу/переводу" in old_hint:
                        payload["hint"] = (
                            old_hint
                            + f" '{candidate}' — " + _near_label
                            + ", а не замена запроса."
                        ).strip()
                    else:
                        payload["hint"] = (
                            old_hint
                            + f" Точного совпадения для '{query}' нет; '{candidate}' — "
                            + _near_label + ", а не замена запроса. "
                            "Проверьте термин 1С или опишите задачу словами."
                        ).strip()
                    # R112/M-2: the rewrite was refused, so the answer is empty.
                    # A merged CamelCase question is nearly always several words:
                    # say so and mark the answer, instead of leaving the agent to
                    # take 'ЗаписатьТекст' as the intended object.
                    humps = _camel_words(query)
                    if len(humps) >= 2:
                        example = _camel_split_example(humps, self._exact)
                        hint_now = str(payload.get("hint") or "")
                        if "разбейте его на слова" not in hint_now:
                            known = [h for h in humps if self._exact(h)]
                            parts_note = (
                                " В справке есть отдельные карточки с этими словами: "
                                + ", ".join(f"object('{h}')" for h in known[:4])
                                + "."
                                if len(known) >= 2 else ""
                            )
                            if example:
                                advice = (
                                    f" Похоже на слитное составное имя: разбейте его на слова "
                                    f"через пробел, например search('{example}')."
                                )
                            else:
                                advice = (
                                    " Похоже на слитное составное имя: разбейте его на "
                                    "слова через пробел, не дробя аббревиатуры; уточните "
                                    "ближайшую карточку через object()."
                                )
                            payload["hint"] = (hint_now + advice + parts_note).strip()
                        payload["low_confidence"] = True
                        sig = list(payload.get("confidence_signals") or [])
                        if "weak_answer" not in sig:
                            sig.append("weak_answer")
                        payload["confidence_signals"] = sorted(set(sig))
            # R111/2: probing ended here; the full pass below is a real search
            # and belongs to its own took_ms, not to the suggest phase.
            corr_ms = (time.perf_counter() - t_corr) * 1000.0
            if matched_trial and candidate:
                # Trial probes only check exact card existence; the chosen
                # correction gets one full pass so its answer keeps real rerank
                # coverage (R107/N1/N2, R109/N2).
                final = self._search_impl(
                    candidate, limit=limit, version=version, kind=kind,
                    force_lexical=force_lexical,
                )
                if final.get("results"):
                    corrected = final
            if corrected is not None:
                correction_note = (
                    f"Точного совпадения для '{query}' нет; показаны результаты "
                    f"для ближайшего имени '{candidate}'. Проверьте, что это нужный объект."
                )
                corrected["query"] = query
                corrected["query_correction"] = {
                    "from": query,
                    "to": candidate,
                    "note": correction_note,
                }
                # Audit R130/F-1: a correction re-runs scoring for the corrected
                # name, so a gibberish token in the CALLER's query would be
                # lost. help://schema promises other confidence signals stay.
                # R144/M-1: a plausible one-edit typo of the corrected name
                # ('Масссив' -> 'Массив') can trip the shape-junk detector on a
                # doubled letter. Claiming "не участвовали в подборе исправления"
                # would contradict query_correction.to == that very name.
                _close_typo, _ = self._graph_close_candidates(query, [str(candidate)])
                _junk_corr = (
                    []
                    if len(_close_typo) == 1
                    or self._latin_typo_candidate(query) == str(candidate)
                    else list(dict.fromkeys(_shape_junk_tokens(query)))[:5]
                )
                if _junk_corr:
                    corrected["junk_tokens"] = _junk_corr
                    corrected["low_confidence"] = True
                    _sig_corr = list(corrected.get("confidence_signals") or [])
                    if "gibberish" not in _sig_corr:
                        _sig_corr.append("gibberish")
                    corrected["confidence_signals"] = sorted(set(_sig_corr))
                    corrected["weak_note"] = (
                        "В запросе есть шумовые "
                        "токены (" + ", ".join(_junk_corr[:3])
                        + "), не участвовавшие в подборе исправления; показаны "
                        "результаты для ближайшего имени '" + str(candidate)
                        + "'. Проверьте, что это нужный объект."
                    )
                    corrected["hint"] = (
                        str(corrected.get("hint") or "")
                        + " Слова '" + ", ".join(_junk_corr[:3])
                        + "' не похожи на термины справки 1С и в подборе "
                        "исправления не участвовали."
                    ).strip()
                self._align_coverage_with_query(corrected, query)
                self._clear_correction_weak(corrected)
                corrected["hint"] = (
                    str(corrected.get("hint") or "") + " " + correction_note
                ).strip()
                # R112/M-3: when the corrected answer itself came from cache it
                # reports ~0 ms, while this call really spent time choosing the
                # correction. Attribute that time to 'suggest' now, so a cache
                # hit never shows multi-second latency as unexplained overhead.
                corr_took = corrected.get("took_ms")
                if isinstance(corr_took, dict) and corr_ms > 0.05:
                    corrected["took_ms"] = _correction_took(
                        corr_took, corr_ms, includes_answer=corr_includes_answer
                    )
                    corr_ms = 0.0
                if corrected.get("served_from_cache"):
                    corrected["cache_scope"] = (
                        "served_from_cache=true относится к ответу на исправленный запрос "
                        f"'{candidate}'; подбор исправления для '{query}' выполнен в этом "
                        "вызове и учтён в took_ms.suggest."
                    )
                # served_from_cache describes the RETURNED payload: when the
                # corrected trial itself came from cache the flag is true and
                # must stay (audit R55 / fb-3491a4eef29a).
                top_name = str((corrected.get("results") or [{}])[0].get("name") or "")
                if corrected.get("results") and top_name.lower() != candidate.lower():
                    # The trial was judged for the corrected name; judge the
                    # user's original wording before serving.
                    wrapper_signals: list[str] = []
                    self._promote_concept_cover(corrected, query, wrapper_signals)
                    if corrected.get("low_confidence") and wrapper_signals:
                        sig = list(corrected.get("confidence_signals") or [])
                        corrected["confidence_signals"] = sig + [
                            x for x in wrapper_signals if x not in sig
                        ]
                    if not re.search(r"[А-Яа-яЁё]", query or ""):
                        top_row = (corrected.get("results") or [{}])[0]
                        if isinstance(top_row, dict):
                            absent_en = _en_owner_topic_absent(self, top_row, query or "")
                            sig = list(corrected.get("confidence_signals") or [])
                            if absent_en and "context_mismatch" not in sig:
                                corrected["context_mismatch"] = absent_en[:4]
                                corrected["low_confidence"] = True
                                corrected["confidence_signals"] = sig + ["context_mismatch"]
                                corrected["hint"] = (
                                    (corrected.get("hint") or "") + " "
                                    + "Владелец верхнего результата не совпадает "
                                    "с переводом темы английского запроса ("
                                    + ", ".join(absent_en[:4])
                                    + "): проверьте object('Тип.Метод') или "
                                    "опишите запрос терминами 1С."
                                ).strip()
                # The wrapper's zero-coverage judge ran on the ORIGINAL wording
                # against the corrected result; suppress only a lone weak_answer
                # there (audit R124/low: 'Массив.Даабвить' -> 'Массив.Добавить').
                self._clear_correction_weak(corrected)
                payload = corrected
        if syntax_phrase:
            caveat = (
                "Запрос похож на фрагмент синтаксиса 1С, а не на имя объекта: "
                "высокий score/rerank может отражать совпадение служебных слов. "
                "Проверьте результат или уточните имя через object()/search() с конкретным типом."
            )
            payload["low_confidence"] = True
            # F-2 (audit R118): low_confidence always carries a machine-readable
            # reason from the closed vocabulary (help://schema invariant (c)).
            payload.setdefault("confidence_signals", ["weak_answer"])
            payload.setdefault("weak", True)
            payload.setdefault("promotion_caveat", caveat)
            payload["hint"] = (str(payload.get("hint") or "") + " " + caveat).strip()
        # One rule for bare names (audit R50 / fb-0ac8aacf8939): if nothing in
        # the answer matched the name exactly or via aka, the ranking came from
        # stem/vector/rerank proximity — mark it, so a declined or typo'd name is
        # never presented like an exact hit.
        bare_name = "." not in query and " " not in query.strip() and len(query.strip()) >= 4
        if (
            bare_name
            and not syntax_phrase
            and payload.get("results")
            # Audit R203/N-3: parameterized-member cards match through the
            # template/syntax channels, never exact (their stored name is the
            # '<Имя' placeholder) — but when the DISPLAYED top name equals the
            # query, «Совпадения по точному имени нет» contradicts the name and
            # the legal score=1.0 («имя = весь запрос»). No caveat then.
            and str(payload["results"][0].get("name") or "").strip().lower().replace("ё", "е")
            != str(query or "").strip().lower().replace("ё", "е")
            and not payload.get("query_correction")
            and not payload.get("version_note")
            and not any(
                "exact" in (r.get("sources") or {}) or "aka" in (r.get("sources") or {})
                for r in payload["results"]
            )
        ):
            promo_note = (
                "Совпадения по точному имени нет: порядок построен близостью слов "
                "(stem/вектор/rerank). Проверьте, что это нужный объект, или "
                "запросите точное имя через object()."
            )
            payload.setdefault("promotion_caveat", promo_note)
        # Dotted paths get the same rule: without an exact owner.member match
        # (or alias) and without query_correction the ranking is semantic
        # proximity only (audit R51 / fb-a72b502467bf). Dots inside date/time
        # format masks are not owner.member separators: 'дд.мм.гггг формат'
        # never used the dotted form, so the 'владелец.член' wording would
        # contradict the query itself (audit R208/M-3) — and its Latin twin
        # 'yyyy-mm-dd формат' carries no caveat at all, so parity says stay
        # silent here. Bare/homonym guards below are untouched.
        _no_mask_query = _strip_format_masks((query or "").lower().replace("ё", "е"))
        if (
            "." in query
            and "." in _no_mask_query
            and not syntax_phrase
            and payload.get("results")
            and not payload.get("query_correction")
            and not payload.get("version_note")
            and not payload.get("promotion_caveat")
            # 'ТаблицаЗначений.Copy' resolves exactly through the English
            # member name — object() and search() must agree (audit R53 /
            # fb-82af66f5ee09). The owner side counts too: 'ValueTable.Добавить'
            # resolves through the English type name (audit R55 / fb-8f21ede4c633).
            and not _dotted_exact(
                payload,
                query.rsplit(".", 1)[0],
                query.rsplit(".", 1)[1],
                self._find_object(query.rsplit(".", 1)[0]),
            )
            and not any(
                "exact" in (r.get("sources") or {}) or "aka" in (r.get("sources") or {})
                for r in payload["results"]
            )
        ):
            payload.setdefault(
                "promotion_caveat",
                "Точного совпадения 'владелец.член' нет: порядок построен близостью "
                "слов (stem/вектор/rerank). Проверьте результат или уточните имя "
                "через object('Тип.Член').",
            )
        # When the representative moved to the newest state of the identity,
        # the queried name must say which states it belongs to — the same
        # vocabulary object() uses (audit R55 / fb-4f8d7595fafc).
        if (
            "." not in query
            and " " not in query.strip()
            and not syntax_phrase
            and not payload.get("query_correction")
            and payload.get("results")
        ):
            qn = (query or "").lower().replace("ё", "е")
            patched = False
            results = list(payload["results"])
            for idx, group_item in enumerate(results):
                shown = str(group_item.get("name") or "").lower().replace("ё", "е")
                if not shown or shown == qn:
                    continue
                exact_vers: list[str] = []
                matched_name = ""
                for state in group_item.get("states") or []:
                    if str(state.get("name") or "").lower().replace("ё", "е") == qn:
                        matched_name = str(state.get("name") or "")
                        for v in state.get("versions") or []:
                            if v and v not in exact_vers:
                                exact_vers.append(v)
                if not exact_vers:
                    continue
                # Copy before annotating: payloads can be shared cached objects.
                group_item = dict(group_item)
                exact_vers.sort(key=_version_key)
                group_item["name_matches_state_versions"] = exact_vers
                aka_norm = {
                    str(a).lower().replace("ё", "е"): str(a)
                    for a in (group_item.get("aka") or [])
                }
                if qn in aka_norm:
                    group_item["alias_used"] = aka_norm[qn]
                elif matched_name:
                    group_item["renamed_from"] = matched_name
                    group_item["renamed_to"] = group_item.get("name")
                results[idx] = group_item
                patched = True
            if patched:
                payload["results"] = results
        try:
            requested = int(limit)
        except (TypeError, ValueError):
            requested = None
        # Meta fields belong to THIS call, not to a cached payload: a cached
        # answer may have been produced with a different requested limit.
        if requested is not None and requested > 50:
            # Even a miss must report the cap: clients should not have to guess
            # whether an empty answer came from a narrowed query or from the limit.
            payload["truncated"] = True
            payload["note"] = (
                f"Запрошенный limit={requested} уменьшен до 50: возвращается не более 50 "
                "объектов. Уточните запрос, kind или version."
            )
        else:
            payload.pop("note", None)
            payload["truncated"] = False
        # Completeness markers stay readable on every path: a zero-group or
        # early-exit answer reports more_results=false, not a missing key
        # (audit R66 / fb-2c0d8313c0d3).
        payload.setdefault("more_results", False)
        # A Type.Member query whose parent is a known type/alias deserves the
        # same teaching as object(): say the type was found and the member was
        # not, instead of the generic "no recognizable terms" (audit R43).
        if (
            "." in query
            and not payload.get("version_note")
            and not payload.get("query_correction")
        ):
            parent, member = query.rsplit(".", 1)
            parent_rows = self._find_object(parent) if parent else []
            # The exact dotted path may exist but sit outside the returned page;
            # only warn when the database itself has no such member (audit R48).
            member_visible = _dotted_exact(payload, parent, member, parent_rows)
            if parent_rows and not member_visible and not self._find_object(query):
                pname = str(parent_rows[0].get("name") or parent)
                payload["parent_found"] = {
                    "query": parent, "name": pname,
                    "canonical_id": parent_rows[0].get("canonical_id"),
                }
                member_names = self._suggest(member)
                if member_names:
                    payload["member_suggestions"] = member_names
                _pkind = str(parent_rows[0].get("kind") or "")
                _parent_phrase = (
                    f"Тип '{pname}' найден"
                    if _pkind == "type"
                    else f"Объект '{pname}' найден как {_pkind}"
                )
                miss_note = (
                    f"{_parent_phrase}, но "
                    + (
                        f"член '{member}' в нём не найден. "
                        if member
                        else "имя члена не указано. "
                    )
                    + "Вызовите object('" + pname + "') → members.methods/properties "
                    "или search() по более короткому фрагменту члена."
                )
                # R109/1: parameterized owners store only literal placeholders
                # ('СправочникСсылка.<Имя справочника>'), never real metadata
                # names ('СправочникСсылка.Номенклатура'). Name the template.
                try:
                    templates = self._template_cards(pname)
                    if templates:
                        tpl_name = templates[0]["name"]
                        # Same shape as object()'s template_card (R113/F4): one
                        # object in both tools, not a string in one and a dict
                        # in the other.
                        payload["template_card"] = {
                            "name": tpl_name,
                            "kind": ", ".join(
                                str(t.get("kind")) for t in templates if t.get("kind")
                            ),
                            "literal_placeholder": True,
                        }
                        miss_note += (
                            f" В справке у '{pname}' описаны только параметризованные "
                            f"формы с литеральным плейсхолдером (например "
                            f"object('{tpl_name}')): реальное имя конфигурации вместо "
                            f"плейсхолдера не подставляется, это обращение к объекту "
                            "конфигурации, а не карточка справки."
                        )
                except Exception as exc:  # pragma: no cover - diagnostics only
                    log.debug("search template hint: %s", exc)
                # R108/F1: when the parent resolved to a PictureLib property,
                # point at the real metadata type card and at the BSL form
                # '<Имя регистра>.Остатки()' instead of a dead-end hint.
                prow = parent_rows[0] if parent_rows else {}
                if str(prow.get("kind") or "") == "property":
                    meta_name = f"ОбъектМетаданных: {pname}"
                    meta_rows = self._find_object(meta_name)
                    if meta_rows:
                        miss_note += (
                            f" В справке '{pname}' без уточнения — свойство "
                            f"'{prow.get('type_name') or 'картинки'}', а не тип; "
                            f"для метаданных вызовите object('{meta_name}')."
                        )
                        if (
                            member.lower().replace('ё', 'е') == 'остатки'
                            and 'накопления' in str(meta_rows[0].get('name') or '').lower()
                        ):
                            mgr = f"{pname}Менеджер.<Имя регистра накопления>"
                            if self._find_object(mgr):
                                miss_note += (
                                    f" В коде 1С остатки конкретного регистра читаются как "
                                    f"{pname}.<Имя регистра накопления>.Остатки(); это обращение "
                                    "к объекту конфигурации, а не отдельная карточка справки — "
                                    f"методы менеджера смотрите через object('{mgr}')."
                                )
                if payload["results"]:
                    miss_note += (
                        " Показанные результаты построены по общей близости слов и "
                        "НЕ являются совпадением с запрошенным членом."
                    )
                    payload["low_confidence"] = True
                    sig = list(payload.get("confidence_signals") or [])
                    if "weak_answer" not in sig:
                        sig.append("weak_answer")
                    payload["confidence_signals"] = sorted(set(sig))
                    payload["hint"] = (
                        str(payload.get("hint") or "") + " " + miss_note
                    ).strip()
                else:
                    payload["hint"] = miss_note
        # Exact name exists but only in another platform version: say so, so the
        # agent does not read the irrelevant version-filtered results as an answer.
        if version and payload["results"] and not payload.get("version_note"):
            exact_rows = self._find_object(query) if query and "." not in query else []
            if exact_rows:
                # Same uncapped coverage as the pre-check: a newest-biased
                # 40-row sample must not call an object absent from the
                # version whose cards are literally on the page
                # (audit R81 / fb-94e65d639bc0 second half).
                name_rows, covered = self._name_version_coverage(query)
                if not name_rows:
                    covered = set()
                    for row in exact_rows:
                        covered.update(row.get("versions") or ([row["version"]] if row.get("version") else []))
                if covered and version not in covered:
                    other = sorted(covered, key=_version_key)
                    vn = {
                        "requested": version,
                        "available_versions": other,
                        "chosen_version": None,
                        "version_in_database": not self.versions or version in self.versions,
                        "note": (
                            f"Точное имя '{query}' есть в базе, но только в версиях "
                            f"{', '.join(other)}; в '{version}' этого объекта нет."
                        ),
                    }
                    payload["version_note"] = vn
                    payload["hint"] = (
                        str(payload.get("hint") or "") + " " + vn["note"]
                        + " Уберите фильтр version или укажите одну из перечисленных версий."
                    ).strip()
        # R104/F5: a bare BSL keyword is not a help object; search() must
        # agree with object()/graph() instead of silently presenting a compound
        # name like 'НовыйПароль' as a confident answer to 'Новый'.
        probe_kw = (query or '').strip().lower().replace('ё', 'е')
        if probe_kw in _BSL_KEYWORDS and payload.get('results'):
            top_name = str((payload['results'][0] or {}).get('name') or '').strip().lower().replace('ё', 'е')
            if top_name != probe_kw:
                kw_note = (
                    f"'{query.strip()}' — ключевое слово/оператор языка 1С, а не имя объекта справки; "
                    "верхние результаты совпали по подстроке/смыслу, не с самим оператором. "
                    "Для конструктора используйте search('Новый <Тип>') или object('<Тип>'), "
                    "для объектов — точное имя/Type.Member."
                )
                payload = dict(payload)
                payload['hint'] = (str(payload.get('hint') or '') + ' ' + kw_note).strip()
        # took_ms is measured inside _search_impl, but this wrapper also spends
        # real time (junk-gate vocabulary build, correction/suggestion trials).
        # Attribute that time instead of reporting 3ms for a 1.1s answer
        # (audit R64 / fb-8353f4eefe37). Cache hits keep their original numbers:
        # outer time there is smaller than the cached total, so nothing changes.
        took = payload.get("took_ms")
        if isinstance(took, dict):
            outer_ms = (time.perf_counter() - t_public) * 1000.0
            inner_ms = float(took.get("total") or 0.0)
            if outer_ms > inner_ms + 0.5:
                payload = dict(payload)
                took = dict(took)
                extra_ms = outer_ms - inner_ms
                # R111/2: 'suggest' is the documented phase for near-name work,
                # so a corrected answer must show it there, not as overhead.
                # R113/F3: on a corrected answer every wrapper millisecond beyond
                # the adopted payload's own total went to the failed raw attempt
                # and the existence probes, so all of it is 'suggest'. Otherwise a
                # corrected answer served from cache shows ~0.5 s as 'overhead'
                # while cache_scope says the correction ran in this call.
                if payload.get("query_correction"):
                    suggest_ms = round(extra_ms, 1)
                else:
                    suggest_ms = round(min(max(corr_ms, 0.0), extra_ms), 1)
                if suggest_ms > 0.05 or "suggest" in took:
                    took["suggest"] = round(
                        float(took.get("suggest") or 0.0) + suggest_ms, 1
                    )
                took["overhead"] = round(
                    float(took.get("overhead") or 0.0) + max(0.0, extra_ms - suggest_ms), 1
                )
                took["total"] = round(outer_ms, 1)
                payload["took_ms"] = took
        if version:
            # fb-d7f2e43ee9d1: response_markers documents requested_version —
            # emit it on every version-filtered answer, not only on the
            # mismatch/absence branches that already carried it.
            payload.setdefault("requested_version", version)
        # Audit R125/3: promotion/correction branches return early before the
        # partial-coverage note in _promote_concept_cover. Enforce one final
        # rule for every branch, without changing ranking or weak gates.
        _rows = payload.get("results") or []
        if (
            _rows
            and not payload.get("low_confidence")
            and not payload.get("partial_coverage_note")
            and payload.get("uncovered_query_words")
            and float((_rows[0] or {}).get("score") or 0.0) >= 0.90
        ):
            payload = dict(payload)
            payload["partial_coverage_note"] = (
                "Верхний результат «" + str(_rows[0].get("name") or "") + "» не покрывает слова запроса ("
                + ", ".join(payload["uncovered_query_words"][:4])
                + "); см. covered_query_words / uncovered_query_words."
            )
        # Audit R168/D-1: short uppercase/digit acronyms ('1С', 'ТЗ', 'СКД',
        # 'ЗУП') are not corpus aliases; when several appear the vector channels
        # return a confident-looking card with no lexical anchor. Name the
        # ignored tokens in uncovered_query_words and mark the answer honestly.
        _abbrevs = self._short_abbrev_tokens(query)
        if _abbrevs and payload.get("results"):
            payload = dict(payload)
            _unc = list(payload.get("uncovered_query_words") or [])
            payload["uncovered_query_words"] = list(
                dict.fromkeys(_unc + [w for w in _abbrevs if w not in _unc])
            )
            _first_src = payload["results"][0].get("sources") or {}
            if (
                not payload.get("low_confidence")
                and not payload.get("query_correction")
                and not any(k in _first_src for k in ("exact", "aka", "synonym"))
            ):
                payload["low_confidence"] = True
                payload["weak"] = True
                _sig_ab = list(payload.get("confidence_signals") or [])
                for _s in ("non_term_words", "weak_answer"):
                    if _s not in _sig_ab:
                        _sig_ab.append(_s)
                payload["confidence_signals"] = sorted(set(_sig_ab))
                _ab_note = (
                    "Короткие аббревиатуры ("
                    + ", ".join("'" + w + "'" for w in _abbrevs[:4])
                    + ") не являются алиасами карточек справки и не участвовали "
                    "в подборе: верхний результат выбран векторным сходством, "
                    "а не по имени. Уточните термин 1С или передайте точное имя в object()."
                )
                payload["weak_note"] = _ab_note
                payload["hint"] = (str(payload.get("hint") or "") + " " + _ab_note).strip()
        # Audit R125/6: boilerplate same_name_note goes last after all branch
        # hints/corrections have been appended.
        _snn = payload.get("same_name_note")
        _hint = str(payload.get("hint") or "")
        if _snn and _snn in _hint and not _hint.endswith(_snn):
            payload = dict(payload)
            _specific = " ".join(_hint.replace(_snn, " ").split())
            payload["hint"] = (_specific + " " + _snn).strip() if _specific else _snn
        # Audit R140/M-1: wrapper-side promotions reorder results after
        # _search_impl, so the machine flag must be recomputed on the final
        # window (and stored in _correction_cache with it).
        self._mark_rank_over_score(payload)
        # Audit R181/D-1: the concept_hit cleanup can pop 'weak' while a later
        # coverage promotion re-arms low_confidence + weak_answer; restore the
        # documented low_confidence ⇔ weak ⇔ confidence_signals pair centrally
        # without touching conceptual_intent-only answers.
        _cs181 = list(payload.get("confidence_signals") or [])
        if payload.get("low_confidence") and "weak_answer" in _cs181 and not payload.get("weak"):
            payload["weak"] = True
        if payload.get("weak") and not payload.get("low_confidence"):
            payload["low_confidence"] = True
        # Audit R180/N-1: when intent/name boost crowns an unscored card before
        # cross-encoder runs, _fill_shown_rerank attaches its real (lower)
        # score post-ranking without moving order. Expose the promotion reason
        # as a machine flag instead of leaving only rank_over_score.
        _rows181 = payload.get("results") or []
        if (
            len(_rows181) >= 2
            and not payload.get("concept_promoted")
            and not payload.get("near_exact_promoted")
            and payload.get("rank_over_score")
        ):
            _promo181 = _rank_boost_promotion(query, _rows181)
            if _promo181:
                payload = dict(payload)
                payload["rank_boost_promoted"] = _promo181
        if (
            payload.get("query_correction")
            and not payload.get("degraded")
            and not payload.get("degraded_note")
        ):
            if ccache is None:
                ccache = {}
                self._correction_cache = ccache
            if len(ccache) >= 256:
                ccache.clear()
            ccache[corr_key] = copy.deepcopy(payload)
        # Audit R196/§5: a full exact type name with punctuation (e.g.
        # 'ОбъектМетаданных: РегистрНакопления') can be absent from search()
        # while object() resolves it exactly. Teach the object() form instead
        # of leaving a generic low-score weak answer.
        if payload.get("weak") and (":" in query or " " in query) and len(query) >= 8:
            try:
                _ex_ids = self._exact(query)
                _ex_rows = self._load_cards(_ex_ids) if _ex_ids else {}
                _ex_exact = [
                    r for r in _ex_rows.values()
                    if str(r.get("name") or "").lower().replace("ё", "е")
                    == query.strip().lower().replace("ё", "е")
                    and str(r.get("kind") or "") in {"type", "global_function"}
                ]
                _ex_canon = {str(r.get("canonical_id") or r.get("id")) for r in _ex_exact}
                _top_names = {
                    str(g.get("name") or "").lower().replace("ё", "е")
                    for g in (payload.get("results") or [])[:5]
                }
                if len(_ex_canon) == 1 and _ex_exact and _ex_exact[0]["name"].lower().replace("ё", "е") not in _top_names:
                    _ex_name = _ex_exact[0]["name"]
                    _ex_hint = (
                        f"Точная карточка «{_ex_name}» существует в справочнике: "
                        f"запросите её напрямую через object('{_ex_name}')."
                    )
                    if _ex_hint not in str(payload.get("hint") or ""):
                        payload = dict(payload)
                        payload["hint"] = (str(payload.get("hint") or "") + " " + _ex_hint).strip()
            except Exception as exc:  # pragma: no cover - advisory hint only
                log.debug("exact object hint failed: %s", exc)
        # R190/N-3 + R191/D1: every weak answer, fresh or from any cache,
        # carries a human-readable weak_note explaining the reason.
        payload = self._ensure_weak_note(payload)
        # Audit R126/P-5: phase values are rounded independently, so a naive
        # 'overhead = total - sum(phases)' can differ from total by 0.1 ms.
        # Recompute overhead as the exact remainder of rounded phases.
        took = payload.get("took_ms")
        if isinstance(took, dict) and all(k in took for k in ("embedding", "collect", "rerank")):
            _ph = {
                k: round(float(took[k]), 1)
                for k in ("embedding", "collect", "rerank", "suggest")
                if k in took
            }
            _tot = round(float(took.get("total") or 0.0), 1)
            _ph["overhead"] = round(max(0.0, round(_tot - sum(_ph.values()), 1)), 1)
            _ph["total"] = round(sum(_ph.values()), 1)
            payload = dict(payload)
            payload["took_ms"] = {**took, **_ph}
        return payload

    def _suggest(self, query: str, limit: int = 5) -> list[str]:
        q = (query or "").strip()
        cache = getattr(self, "_suggest_cache", None)
        ckey = (q, limit)
        if cache is not None:
            if ckey in cache:
                return list(cache[ckey])
        out = self._suggest_uncached(query, limit)
        if cache is not None:
            if len(cache) >= 512:
                cache.clear()
            cache[ckey] = list(out)
        return list(out)

    def _suggest_uncached(self, query: str, limit: int = 5) -> list[str]:
        """Near misses: trigram index first, then lightweight lexical/prefix fallback.
        Avoid full-table fuzzy scans (can be minutes on large DB)."""
        q = (query or "").strip()
        if not q:
            return []
        # For Type.Member misses, suggest by member token first.
        probe = q.rsplit(".", 1)[-1] if "." in q else q
        probes = [probe]
        if "." in q and q not in probes:
            probes.append(q)
        # Try shorter prefixes (typo at end / missing char).
        for n in (1, 2):
            if len(probe) > 4 + n:
                probes.append(probe[:-n])
        names: list[str] = []
        seen: set[str] = set()
        # Too-short probes have no meaningful near misses; trigram/FTS noise is worse
        # than an empty suggestions list. Longer probes must still resemble the input.
        bases = [probe.lower().replace('ё', 'е')]
        if '.' in q:
            bases.append(q.lower().replace('ё', 'е'))
        # Junk prefixes like 'Кваркоплюй'->'Квартал' (0.59) must not become
        # confident near misses; real one-char typos score 0.8+ (audit R43).
        min_similarity = 0.7 if len(probe) >= 5 else 0.8
        # When the query has several tokens, a suggestion must resemble at least
        # one meaningful token of the original query, not just the member tail
        # (audit R14: "Table.FindRows" must not suggest "Windows").
        q_tokens = [tok for tok in re.findall(r"[a-zа-я0-9]+", q.lower().replace("ё", "е")) if len(tok) >= 3]
        latin_query = bool(re.fullmatch(r"[A-Za-z0-9_.]+", q)) and bool(re.search(r"[A-Za-z]", q))
        # EN typos need a stricter threshold: "VlueTable"~"ValueTable" is 0.95,
        # but unrelated "IsEnable" is 0.59 (audit R36).
        if latin_query and len(probe) >= 5:
            min_similarity = max(min_similarity, 0.72)

        def _add_name(name: str | None, english_name: str | None = None):
            if not name or name in seen:
                return False
            n = str(name).strip()
            # skip obvious junk/card-title artifacts from source data
            if not n or _is_junk_name(n):
                return False
            if n in seen:
                return False
            # An exact echo of the query is not a «near miss» and only adds noise
            # (e.g. suggestions=['ТаблицаЗначений'] for a bad version filter).
            nn = n.lower().replace('ё', 'е')
            if any(nn == base for base in bases):
                return False
            ru_sim = max(self._similar(n, base) for base in bases)
            en_sim = max((self._similar(str(english_name).lower().replace('ё','е'), base) for base in bases), default=0.0) if english_name else 0.0
            best_sim = max(ru_sim, en_sim)
            if latin_query:
                # For EN-like queries, require the English name (or very close RU alias) to resemble.
                if best_sim < min_similarity:
                    return False
            else:
                if ru_sim < min_similarity and en_sim < min_similarity:
                    return False
            if q_tokens:
                nl = n.lower().replace("ё", "е")
                enl = str(english_name or "").lower().replace("ё", "е")
                if not any(
                    self._similar(nl, tok) >= 0.45 or (enl and self._similar(enl, tok) >= 0.45)
                    or tok in nl or nl in tok or (enl and (tok in enl or enl in tok))
                    for tok in q_tokens
                ):
                    return False
            seen.add(n)
            names.append(n)
            return len(names) >= limit

        def _add_rows(rows):
            for row in (rows[0] if rows else []):
                name = row.get("name")
                en = row.get("english_name")
                if _add_name(name, en):
                    return True
            return False

        t_probe = time.perf_counter()
        # R107/N2: on the full corpus, rank in-memory vocabulary candidates
        # before paying ~150 ms per trigram SQL probe. Tiny seeded test DBs
        # keep the original SQL path so their exact suggestions don't change.
        vocab_names = getattr(self, "_vocab_names", None) or []
        vocab_prefix = getattr(self, "_vocab_prefix", None) or {}
        if len(vocab_names) > 1000 and not latin_query:
            # When the query is a real name prefix ('Копировать'), FTS/trigrams
            # find dropped-prefix near misses ('Скопировать') that a 2-char
            # prefix bucket cannot see. The in-memory shortcut is for typos
            # with no exact prefix in the vocabulary.
            pl0 = probe.lower().replace("ё", "е")
            prefix_exists = any(
                nm.lower().startswith(pl0)
                for nm in (vocab_prefix.get(pl0[:2], []) or [])
            )
            if not prefix_exists:
                for p in probes:
                    pl = p.lower().replace("ё", "е")
                    bucket = set(vocab_prefix.get(pl[:2], []) or [])
                    if len(bucket) < 15:
                        bucket |= set(vocab_prefix.get(pl[:1], []) or [])
                    # Cheap coarse rank before difflib: on a 10k-name vocabulary
                    # an unbounded ratio() sweep costs ~120 ms per probe (R107/N2).
                    shortlist: list[tuple[int, int, str, str]] = []
                    for nm in bucket:
                        nm_l = nm.lower().replace("ё", "е")
                        if nm_l.startswith(pl):
                            shortlist.append((3, 0, nm, nm_l))
                        elif abs(len(nm_l) - len(pl)) <= 2:
                            common = len(set(nm_l[:4]) & set(pl[:4]))
                            if common >= 2:
                                shortlist.append((common, abs(len(nm_l) - len(pl)), nm, nm_l))
                    shortlist.sort(key=lambda item: (-item[0], item[1], item[2]))
                    scored: list[tuple[float, str]] = []
                    for _, _, nm, _ in shortlist[:180]:
                        score = self._similar(nm, pl)
                        if score >= min_similarity:
                            scored.append((score, nm))
                    scored.sort(key=lambda item: (-item[0], len(item[1]), item[1]))
                    _add_rows([[{"name": n} for _, n in scored[: max(limit * 4, 20)]]])
                if names:
                    return names[:limit]
        for p in probes:
            if not p:
                continue
            if time.perf_counter() - t_probe > 0.25:
                # Bounded near-name work: a 6.5 s sweep for a zero-hit compound
                # was honest but useless — partial suggestions beat the full
                # stall (audit R74 / fb-3728627f5ba5).
                break
            try:
                rows = self._execute(
                    "SELECT name, english_name, search::score(1) AS score FROM card "
                    "WHERE keys_trigram @1@ $q ORDER BY score DESC LIMIT $k",
                    {"q": p, "k": max(limit, 12)},
                )
                if _add_rows(rows):
                    return names[:limit]
            except Exception as exc:
                log.debug("suggestions via trigrams: %s", exc)

        # A one-character typo can miss the whole-token trigram query while an
        # interior trigram still hits the right card (НаитиСтроки -> НайтиСтроки).
        # Bounded to three indexed slices and ranked by similarity, so the
        # alphabetically-first junk names never crowd out the real suggestion.
        if not names and len(probe) >= 5:
            # 5-char typos (Масив, Arrya) also need this path: the prefix
            # fallback below assumes a shared first 4 chars, which a transposed
            # or doubled letter breaks (audit R42).
            candidates: dict[str, tuple[float, str]] = {}
            step = max(1, (len(probe) - 3) // 2)
            # A common 3-char piece ('Пол', 'ных') matches thousands of cards
            # and costs ~3 s per query; near-misses within the 0.7-similarity
            # band have close lengths, so the indexed length window collapses
            # the candidate set (measured 2950 ms -> 240 ms) without dropping
            # real typos (audit R74 / fb-3728627f5ba5).
            lmin = max(3, int(len(probe) * 0.6))
            lmax = len(probe) + 4
            for start in {0, step, len(probe) - 3}:
                piece = probe[start:start + 3].lower().replace('ё', 'е')
                if len(piece) < 3:
                    continue
                if time.perf_counter() - t_probe > 0.25:
                    break
                try:
                    rows = self._execute(
                        "SELECT name, english_name, search::score(1) AS score FROM card "
                        "WHERE keys_trigram @1@ $q "
                        "AND string::len(name) >= $lmin AND string::len(name) <= $lmax "
                        "ORDER BY score DESC LIMIT $k",
                        {"q": piece, "k": 24, "lmin": lmin, "lmax": lmax},
                    )
                except Exception as exc:
                    log.debug("suggestions via interior trigrams: %s", exc)
                    continue
                for row in (rows[0] if rows else []):
                    cand = str(row.get("name") or "").strip()
                    en = str(row.get("english_name") or "").strip()
                    if cand:
                        prev = candidates.get(cand)
                        score = max(self._similar(cand, probe), self._similar(en, probe) if en else 0.0)
                        if prev is None or score > prev[0]:
                            candidates[cand] = (score, en)
            for cand, (_score, en) in sorted(candidates.items(), key=lambda kv: -(kv[1][0] or 0.0)):
                if _add_name(cand, en):
                    return names[:limit]

        # Fallback: indexed name/words channels (no full scan) for root-name typos.
        for p in [probe, q]:
            if not p:
                continue
            if time.perf_counter() - t_probe > 0.6:
                break
            for sql in (
                "SELECT name, english_name, search::score(1) AS score FROM card WHERE name @1@ $q ORDER BY score DESC LIMIT $k",
                "SELECT name, english_name, search::score(1) AS score FROM card WHERE name_words @1@ $q ORDER BY score DESC LIMIT $k",
                "SELECT name, english_name, search::score(1) AS score FROM card WHERE english_name @1@ $q ORDER BY score DESC LIMIT $k",
                "SELECT name, english_name, search::score(1) AS score FROM card WHERE title_text @1@ $q ORDER BY score DESC LIMIT $k",
            ):
                try:
                    rows = self._execute(sql, {"q": p, "k": max(limit, 12)})
                    if _add_rows(rows):
                        return names[:limit]
                except Exception:
                    continue

        # Prefix fallback: bounded range scan by lowercase prefix, then cheap in-memory rank.
        if not names and time.perf_counter() - t_probe <= 0.6:
            ql = probe.lower().replace('ё', 'е')
            prefix = ql[:4] if len(ql) >= 4 else ql
            if prefix:
                cand = []
                seen_c = set()
                # R104/F7: the same names are already in the corpus vocabulary;
                # an in-memory prefix scan avoids a 1 s full-card lowercase range
                # scan on every cold near-miss.
                source_names = (
                    [(str(nm), str(self._prefix_english.get(str(nm).lower()) or ""))
                     for nm in (self._vocab_names or [])]
                    if self._vocab and self._prefix_english is not None
                    else None
                )
                if source_names is not None:
                    for n, en in source_names:
                        k = n.lower()
                        if not n or k in seen_c or not k.startswith(prefix):
                            continue
                        seen_c.add(k)
                        cand.append((n, en))
                else:
                    hi = prefix[:-1] + chr(ord(prefix[-1]) + 1)
                    try:
                        rows = self._execute(
                            "SELECT name, english_name FROM card WHERE string::lowercase(name) >= $lo AND string::lowercase(name) < $hi LIMIT 120",
                            {"lo": prefix, "hi": hi},
                        )
                        for row in (rows[0] if rows else []):
                            n = str(row.get("name") or "")
                            en = str(row.get("english_name") or "")
                            k = n.lower()
                            if not n or k in seen_c:
                                continue
                            seen_c.add(k)
                            cand.append((n, en))
                    except Exception as exc:
                        log.debug("suggestions via prefix: %s", exc)
                if cand:
                    import difflib
                    def _ps(item):
                        n, en = item
                        vals = [str(n).lower().replace('ё', 'е')]
                        if en:
                            vals.append(str(en).lower().replace('ё', 'е'))
                        return max(difflib.SequenceMatcher(None, ql, v).ratio() for v in vals)
                    scored = sorted(((_ps(it), it) for it in cand), key=lambda x: -x[0])
                    for score, (n,en) in scored[:limit]:
                        # A shared prefix alone is not a near miss:
                        # 'Кваркоплюй' shared 'квар' with 'Квартал' (0.59).
                        if score < 0.7:
                            continue
                        _add_name(n, en)

        # Final fallback for very broken root names: score a bounded type-name pool.
        if not names and time.perf_counter() - t_probe <= 3.5:
            try:
                rows = self._execute("SELECT name, english_name, kind FROM card WHERE kind IN ['type','global_function'] LIMIT 1200")
                pool = []
                seen_c = set()
                for row in (rows[0] if rows else []):
                    n = str(row.get('name') or '')
                    en = str(row.get('english_name') or '')
                    k = n.lower()
                    if not n or k in seen_c:
                        continue
                    seen_c.add(k)
                    pool.append((n, en))
                if pool:
                    import difflib
                    ql = probe.lower().replace('ё', 'е')

                    def _score(item):
                        n, en = item
                        vals = [str(n).lower().replace('ё', 'е')]
                        if en:
                            vals.append(str(en).lower().replace('ё', 'е'))
                        return max(difflib.SequenceMatcher(None, ql, v).ratio() for v in vals)

                    scored = sorted(((_score(it), it) for it in pool), key=lambda x: -x[0])
                    for score, (n, en) in scored[: limit * 2]:
                        if score < 0.62:
                            continue
                        if _add_name(n, en):
                            break
            except Exception as exc:
                log.debug("suggestions via type-pool: %s", exc)
        return names[:limit]

    def _exact_member_under(self, owner: str, member: str) -> bool:
        try:
            rows = self._find_object(f"{owner}.{member}")
        except Exception:
            return False
        ml = member.lower().replace("ё", "е")
        return any(
            str(r.get("name") or "").lower().replace("ё", "е") == ml for r in rows
        )

    def _correct_dotted_path(self, owner: str, member: str) -> str | None:
        """Nearest 'Owner.Member' path for a mistyped owner.

        Same recipe as search()'s dotted correction (audit R57 / fb-76fd8e151856):
        suggest owners, accept only an exact member match under one of them,
        and try the nearest member for compound typos.
        """
        if not owner or not member or ":" in owner:
            return None
        try:
            if self._find_object(owner):
                return None  # the owner exists; the miss concerns the member
        except Exception:
            return None
        t_corr = time.perf_counter()
        for owner_hit in (self._suggest(owner) or [])[:4]:
            if time.perf_counter() - t_corr > 0.6:
                break
            try:
                if not self._find_object(owner_hit):
                    continue
            except Exception:
                continue
            if self._exact_member_under(owner_hit, member):
                return f"{owner_hit}.{member}"
            if time.perf_counter() - t_corr > 0.6:
                break
            for member_hit in (self._suggest(member) or [])[:2]:
                if time.perf_counter() - t_corr > 0.6:
                    break
                if self._exact_member_under(owner_hit, member_hit):
                    return f"{owner_hit}.{member_hit}"
        return None

    def object(self, name: str, *, version: str | None = None) -> dict[str, Any]:
        """Everything about one object: identity, signature, members, edges, history."""
        name = (name or "").strip()
        if not name:
            return {
                "ok": False,
                "is_error": True,
                "error": "Пустое имя объекта. Укажите точное имя, Type.Member, card:... ID или canonical_id.",
                "resolved": False,
                "hint": "Например: object('ТаблицаЗначений.НайтиСтроки') или object('card:t028e6a54b9d0729b').",
            }
        cache_key = (name, str(version) if version else None)
        with self._cache_lock:
            cached = self._object_cache.get(cache_key)
            if cached is not None:
                return copy.deepcopy(cached)
        rows = [
            _display_member(row) if str(row.get("name") or "").startswith("<") else row
            for row in self._find_object(name, version=version)
        ]
        if not rows and version and (
            name.startswith("card:")
            or re.fullmatch(r"k[0-9a-f]{16}", name)
            or re.fullmatch(r"[A-Za-z0-9_][A-Za-z0-9_-]{2,}", name)
        ):
            # A valid identifier with a wrong version must get a version_note,
            # not a generic "unknown identifier" hint (audit R46).
            unversioned = self._find_object(name)
            if unversioned:
                rows = unversioned
        if not rows and name.lower() in _EN_OBJECT_ALIASES:
            _alias_target = _EN_OBJECT_ALIASES[name.lower()]
            _alias_rows = self._find_object(_alias_target, version=version)
            if _alias_rows:
                _canonical = str(_alias_rows[0].get("name") or _alias_target)
                _resolved = dict(self.object(_canonical, version=version))
                if _resolved.get("found"):
                    _note = (
                        f"Английское обращение '{name}' не является точным именем карточки; "
                        f"показано '{_canonical}' (английское имя '{_alias_target}')."
                    )
                    _resolved["query_correction"] = {
                        "from": name, "to": _canonical, "note": _note,
                    }
                    _resolved["exact_match"] = False
                    _resolved["suggestions"] = [_canonical]
                    _resolved["hint"] = (
                        str(_resolved.get("hint") or "") + " " + _note
                    ).strip()
                    return _resolved
        if not rows:
            # Symmetric with search()'s dotted correction (audit R57 /
            # fb-76fd8e151856): a mistyped owner reaches the same object, but
            # only with an explicit query_correction marker.
            if "." in name and ":" not in name:
                owner_part, member_part = name.rsplit(".", 1)
                corrected_path = self._correct_dotted_path(owner_part, member_part)
                if corrected_path:
                    fixed = self.object(corrected_path, version=version)
                    if fixed.get("found"):
                        fixed = dict(fixed)
                        correction_note = (
                            f"Точного совпадения для '{name}' нет; показан объект "
                            f"'{corrected_path}'. Проверьте, что это нужный объект."
                        )
                        fixed["query_correction"] = {
                            "from": name,
                            "to": corrected_path,
                            "note": correction_note,
                        }
                        fixed["hint"] = (
                            str(fixed.get("hint") or "") + " " + correction_note
                        ).strip()
                        return fixed
            hint = "Укажите точное имя, Type.Member, английское имя, card:... ID или canonical_id из результатов search()."
            _digits_only = bool(re.fullmatch(r"[0-9]+", name.strip()))
            if len(name) <= 6:
                hint += " Короткие аббревиатуры (например 'ТЗ') не являются алиасами; используйте search() с полным именем."
            suggestions = self._suggest(name)
            if not suggestions:
                # An empty suggestion list must say WHY and what to do next:
                # term present in card texts (use search()) vs absent from the
                # corpus entirely (audit R65 — object('Квадрокоптер') dead end).
                try:
                    any_lex, strong_lex = self._lexical_probe(name)
                except Exception:  # pragma: no cover - probe is best effort
                    any_lex = strong_lex = False
                if strong_lex:
                    hint = (
                        f"Объекта с точным именем '{name}' нет и близкие имена "
                        "не похожи, но термин встречается в карточках "
                        "(описания/тексты). Используйте search() — там есть "
                        "смысловые каналы; для object() возьмите точное имя "
                        "или canonical_id из его выдачи."
                    )
                elif not any_lex:
                    hint += (
                        " Термин не встречается ни в именах, ни в описаниях "
                        "корпуса — проверьте формулировку или поищите в "
                        "search() другими словами."
                    )
            if _digits_only:
                # Appended after the probes above, because those branches
                # rewrite hint wholesale (audit R114 finding 8).
                hint += (
                    " Цифровое имя не является именем объекта справки: опишите "
                    "задачу словами в search() или укажите точное имя 'Тип.Метод'."
                )
            # Some names exist only as a FAMILY of cards sharing a prefix
            # ('ОбъектМетаданных' -> 'ОбъектМетаданных: Форма'). Say so instead
            # of the generic "give an exact name" hint (audit R114 finding 5).
            _fam = name.strip().rstrip(":").lower()
            if _fam:
                _fam_items = [
                    str(sname)
                    for sname in suggestions
                    if str(sname).lower().startswith(_fam + ":")
                    and len(str(sname)) > len(_fam) + 1
                ]
                if len(_fam_items) >= 2:
                    _samples = ", ".join(f"'{x}'" for x in _fam_items[:3])
                    hint += (
                        f" Для '{name}' в справке нет отдельной карточки: такие "
                        f"объекты описаны семейством карточек '{name}: <вид>' "
                        f"(например {_samples}). Обратитесь к конкретной, "
                        f"например object('{_fam_items[0]}')."
                    )
            suggestion_objects: list[dict[str, Any]] = []
            if suggestions:
                # Audit R161/N-6: resolve the first five suggestions in one
                # card batch instead of five cold per-name SQL scans (~150 ms
                # each on the first miss). Only exact-name/key vocabulary hits
                # are served from this local batch; _find_object_cache is NOT
                # touched, so every other caller keeps the full _find_object
                # semantics (aliases, dotted paths, version filters).
                batch_srows: dict[str, list[dict[str, Any]]] = {}
                simple = [
                    s for s in suggestions[:5]
                    if isinstance(s, str) and s and "." not in s and " " not in s
                    and str(s).lower().replace("ё", "е") not in ALIASES
                ]
                if simple:
                    if self._exact_lower is None:
                        self._vocab_tokens()
                    ids_by_name: dict[str, list[str]] = {}
                    all_ids: list[str] = []
                    for sname in simple:
                        ql = sname.lower().replace("ё", "е")
                        ids: list[str] = []
                        for rid in (self._exact_lower or {}).get(ql, []):
                            if rid not in ids:
                                ids.append(rid)
                        for rid in (self._keys_lower or {}).get(ql, []):
                            if rid not in ids:
                                ids.append(rid)
                        if ids:
                            ids_by_name[sname] = ids
                            for rid in ids:
                                if rid not in all_ids:
                                    all_ids.append(rid)
                    if all_ids:
                        loaded = self._load_cards(all_ids)
                        for sname, ids in ids_by_name.items():
                            found_by_id = {
                                str(rid): loaded[rid]
                                for rid in ids
                                if rid in loaded
                            }
                            batch_srows[sname] = sorted(
                                found_by_id.values(),
                                key=lambda r: _version_key(str(r.get("version") or "0")),
                                reverse=True,
                            )[:40]
                for sname in suggestions[:5]:
                    try:
                        srows = batch_srows.get(sname) if sname in batch_srows else self._find_object(sname)
                    except Exception:
                        srows = []
                    if not srows:
                        suggestion_objects.append({"name": sname})
                        continue
                    # One name may resolve to multiple owners (e.g. НайтиСтроки).
                    seen_so: set[str] = set()
                    for sr in srows[:8]:
                        so = {
                            k: sr.get(k)
                            for k in ("name", "kind", "type_name", "canonical_id", "id", "english_name")
                            if sr.get(k) is not None
                        }
                        if sr.get("type_name") is not None:
                            so["owner"] = sr.get("type_name")
                        key = str(so.get("canonical_id") or so.get("id") or so.get("type_name") or so.get("name"))
                        if key in seen_so:
                            continue
                        seen_so.add(key)
                        suggestion_objects.append(so)
                # R35: drop semantically unrelated trigram neighbours to avoid misleading "nearest match".
                def _sim(a: str, b: str) -> float:
                    a = (a or "").lower().replace('ё','е')
                    b = (b or "").lower().replace('ё','е')
                    if not a or not b:
                        return 0.0
                    if a == b:
                        return 1.0
                    if a in b or b in a:
                        # Substring hit is strong only when it covers most of the
                        # longer token or sits on a token boundary. An accidental
                        # infix ("новый" inside "малиновый") is not a near match
                        # (R99 P1 / fb-ada7fe4900aa).
                        short, long_ = (a, b) if len(a) <= len(b) else (b, a)
                        ratio = len(short) / max(len(long_), 1)
                        boundary = long_.startswith(short) or long_.endswith(short)
                        if not boundary:
                            idx = long_.find(short)
                            if idx > 0:
                                before = long_[idx - 1]
                                after = long_[idx + len(short)] if idx + len(short) < len(long_) else ""
                                boundary = not (before.isalnum() or after.isalnum())
                        return 0.88 if (ratio >= 0.6 or boundary) else 0.45
                    return difflib.SequenceMatcher(None, a, b).ratio()
                probe = name.rsplit(".", 1)[-1] if "." in name else name
                _BSL_KEYWORDS = {
                    'новый', 'new', 'если', 'if', 'тогда', 'then', 'иначе', 'else', 'иначеесли', 'elseif',
                    'конецесли', 'endif', 'пока', 'while', 'для', 'for', 'каждого', 'каждой', 'из', 'in', 'по', 'цикл', 'do',
                    'конеццикла', 'enddo', 'процедура', 'procedure', 'функция', 'function', 'конецпроцедуры',
                    'endprocedure', 'конецфункции', 'endfunction', 'попытка', 'try', 'исключение', 'except',
                    'конецпопытки', 'endtry', 'возврат', 'return', 'продолжить', 'continue', 'прервать', 'break',
                    'и', 'или', 'не', 'and', 'or', 'not', 'истина', 'true', 'ложь', 'false', 'неопределено', 'undefined',
                    'null', 'экспорт', 'export', 'знач', 'val', 'перем', 'var', 'выполнить', 'execute',
                }
                probe_norm = (probe or '').lower().replace('ё', 'е').strip()
                keyword_name = probe_norm in _BSL_KEYWORDS and '.' not in name
                def _best(sname: str) -> float:
                    return max(_sim(name, str(sname)), _sim(probe, str(sname)))
                kept_suggestions = [sn for sn in (suggestions or []) if _best(sn) >= 0.58]
                kept_objects = []
                for obj in (suggestion_objects or []):
                    sc = max(_best(str(obj.get("name") or "")), _best(str(obj.get("english_name") or "")))
                    if sc >= 0.58 or str(obj.get("name") or "") in kept_suggestions:
                        kept_objects.append(obj)
                if keyword_name and not any(_best(str(sn)) >= 0.95 for sn in (suggestions or [])):
                    kept_suggestions = []
                    kept_objects = []
                if (suggestions or suggestion_objects) and not kept_suggestions and not kept_objects:
                    suggestions = []
                    suggestion_objects = []
                    # An empty suggestion list must say WHY it is empty and what
                    # to do next: near-name miss vs term present in card texts
                    # (audit R65 — object('Квадрокоптер') was a dead end).
                    try:
                        any_lex, strong_lex = self._lexical_probe(name)
                    except Exception:  # pragma: no cover - probe is best effort
                        any_lex = strong_lex = False
                    if keyword_name:
                        hint = (
                            f"'{probe}' похоже на ключевое слово/оператор языка, а не на объект справки платформы; "
                            "точного объекта с таким именем нет. Для конструктора используйте search('Новый <Тип>') "
                            "или object('<Тип>') и смотрите конструкторы/примеры."
                        )
                    elif strong_lex:
                        hint = (
                            f"Объекта с точным именем '{name}' нет и близкие имена "
                            "не похожи, но термин встречается в карточках "
                            "(описания/тексты). Используйте search() — там есть "
                            "смысловые каналы; для object() возьмите точное имя "
                            "или canonical_id из его выдачи."
                        )
                    else:
                        hint = (
                            "Объект не найден и близкого по имени совпадения нет. "
                            "Укажите точное имя, Type.Member, английское имя, card:... ID или canonical_id из результатов search()."
                        )
                        if not any_lex:
                            hint += (
                                " Термин не встречается ни в именах, ни в описаниях "
                                "корпуса — проверьте формулировку или поищите в "
                                "search() другими словами."
                            )
                    if "." in name:
                        hint += " Для Type.Member используйте точное имя члена (пример: ТаблицаЗначений.Скопировать) и при необходимости проверьте kind=method/property."
                else:
                    suggestions = kept_suggestions or suggestions
                    suggestion_objects = kept_objects or suggestion_objects
                if suggestion_objects:
                    if len(suggestion_objects) == 1:
                        so = suggestion_objects[0]
                        cid = so.get("canonical_id")
                        owner = so.get("type_name")
                        label = f"{owner}.{so.get('name')}" if owner and so.get("name") else so.get("name")
                        if cid:
                            hint = (
                                f"Объект не найден. Ближайшее совпадение: '{label}' (canonical_id='{cid}'). "
                                "Передайте canonical_id или точное имя в object()/graph()."
                            )
                    else:
                        hint = hint + " Смотрите suggestion_objects (имя/владелец/canonical_id) для быстрого уточнения."
            # R123/M-1: a bare parameterized manager ('СправочникМенеджер')
            # has no card of its own in the corpus — point to its template
            # instead of letting the agent settle on an unrelated near name.
            if "." not in (name or "") and str(name or "").endswith("Менеджер"):
                _tpl_miss = f"{name}.<Имя справочника>"
                if self._find_object(_tpl_miss):
                    hint = (
                        str(hint)
                        + f" Для параметризованного владельца используйте "
                        f"object('{_tpl_miss}') или object('{_tpl_miss}.<Метод>') "
                        f"(например object('{_tpl_miss}.НайтиПоНаименованию'))."
                    ).strip()
            # Audit R139/N-1: bare member name of parameterized owners
            # ('НайтиПоНаименованию') has no card under that literal name —
            # give the exact template paths instead of unrelated near names.
            _tpl_members: list[str] = []
            if name and not any(ch in name for ch in (".", " ", "<", ">")):
                _tpl_ids = self._template_member_ids(name)
                _tpl_rows = self._load_cards(_tpl_ids)
                for _rid in _tpl_ids:
                    _row = _tpl_rows.get(_rid)
                    if not isinstance(_row, dict):
                        continue
                    _owner = str(_row.get("type_name") or "").strip()
                    _mname = str(_display_member(_row).get("name") or "")
                    if _owner and "<" in _owner and _mname:
                        _path = f"{_owner}.{_mname}"
                        if _path not in _tpl_members:
                            _tpl_members.append(_path)
                if _tpl_members:
                    suggestions = _tpl_members[:8]
                    hint = (
                        str(hint)
                        + f" Имя '{name}' относится к методам параметризованных владельцев: "
                        "укажите полное шаблонное имя (например "
                        f"object('{_tpl_members[0]}')) или canonical_id из search()."
                    ).strip()
            result: dict[str, Any] = {
                "name": name,
                "found": False,
                "resolved": False,
                "exact_match": False,
                "suggestions": suggestions,
                "hint": hint,
            }
            # Audit R151/D-1: bare-name spelling variant gets the same
            # query_correction as search()/graph() (КАПС included).
            _obj_corr = self._object_bare_typo(
                name,
                suggestions,
                lambda cand: bool(self._find_object(cand, version=version)),
            )
            if _obj_corr is None:
                _obj_corr = self._latin_typo_correction(name, "object()")
            if _obj_corr:
                result["query_correction"] = _obj_corr
                # A confident spelling correction owns the suggestion slot;
                # unrelated trigram near-names would mislead the agent
                # (audit R167/N-5: 'Мasyive' -> ['Пассивный']).
                result["suggestions"] = [_obj_corr["to"]]
                _hint_corr = str(hint)
                # A confident spelling correction must not be followed by an
                # unrelated "nearest match" claim from the trigram fallback
                # (audit R167/D-1: 'Мasyive' -> Массив vs ВидСчета.Пассивный).
                if "Объект не найден. Ближайшее совпадение:" in _hint_corr:
                    _hint_corr = re.sub(
                        r"Объект не найден\. Ближайшее совпадение: .*?\)\. ",
                        "Объект не найден. ",
                        _hint_corr,
                        count=1,
                    )
                result["hint"] = (
                    f"Возможно, вы имели в виду '{_obj_corr['to']}' "
                    "(см. query_correction). " + _hint_corr
                ).strip()
            # search() marks character-noise names; object() had to agree
            # (audit R75 low: object('щщщщ') looked like an ordinary miss).
            _vocab_o = self._vocab_tokens()
            _name_shape = [
                tok
                for tok in _shape_junk_tokens(name or "")
                if not _vocab_has_exact(tok, _vocab_o)
                and self._word_similarity(tok, _vocab_o) < 0.55
            ]
            if _name_shape:
                result["low_confidence"] = True
                result["confidence_signals"] = ["gibberish"]
                result["junk_tokens"] = _name_shape[:5]
                # The keyboard noise IS the reason here; the short-abbreviation
                # advice ('ТЗ') is about real abbreviations and buried it
                # (audit R115/N-7).
                _hint_o = str(result.get("hint") or "")
                _hint_o = _hint_o.replace(
                    " Короткие аббревиатуры (например 'ТЗ') не являются алиасами; "
                    "используйте search() с полным именем.",
                    "",
                )
                _gib_note = (
                    "Часть имени похожа на случайный набор клавиш: "
                    + ", ".join(_name_shape[:3])
                    + ". Повторите object() с точным именем/Тип.Метод или "
                    "search() словами 1С."
                )
                if _gib_note not in _hint_o:
                    _hint_o = (_gib_note + " " + _hint_o).strip()
                result["hint"] = _hint_o
            if suggestion_objects:
                result["suggestion_objects"] = suggestion_objects
            if "." in name:
                parent, member = name.rsplit(".", 1)
                parent_rows = self._find_object(parent, version=version)
                if not parent_rows and member and len(member) >= 3 and ":" not in name:
                    # fb-b0e4094133a9: mirror of parent_found — the member does
                    # exist under other owners; say so instead of the generic
                    # «give an exact name» hint.
                    try:
                        # _execute returns SurrealKV status groups: the row
                        # list lives in the first group.
                        raw_rows = self._execute(
                            "SELECT name, kind, type_name FROM card WHERE name = $m"
                            " AND kind IN ['method','property'] LIMIT 8",
                            {"m": member},
                        ) or []
                        own_rows = raw_rows[0] if raw_rows else []
                        # fb-7bc332349513: «существует у N типов» must count
                        # distinct OWNER types, not member cards across
                        # version-states («Очистить»: 357 cards, 191 owners).
                        raw_cnt = self._execute(
                            "SELECT count() AS total FROM (SELECT type_name"
                            " FROM card WHERE name = $m"
                            " AND kind IN ['method','property']"
                            " GROUP BY type_name) GROUP ALL",
                            {"m": member},
                        ) or []
                        cnt_rows = raw_cnt[0] if raw_cnt else []
                        member_total = int(cnt_rows[0].get("total") or 0) if cnt_rows else 0
                    except Exception:  # pragma: no cover - best effort hint
                        own_rows, member_total = [], 0
                    owners = [
                        {"name": str(orow.get("type_name")), "kind": orow.get("kind")}
                        for orow in own_rows
                        if orow.get("type_name")
                    ]
                    if owners:
                        result["member_found"] = member
                        result["member_owner_types"] = owners
                        sample = ", ".join(f"{o['name']}.{member}" for o in owners[:3])
                        # Audit R138/L-1: when owner segment is a typo, point to the
                        # concrete existing owner+member instead of generic examples.
                        owner_fix = None
                        if parent and member:
                            try:
                                fixed_path = self._correct_dotted_path(parent, member)
                            except Exception:
                                fixed_path = None
                            if fixed_path and "." in fixed_path:
                                owner_fix = fixed_path.rsplit(".", 1)[0]
                            if not owner_fix:
                                # Fallback: fuzzy-match typoed owner against actual owners of this member.
                                try:
                                    import difflib as _difflib
                                    qowner = str(parent).lower().replace('ё','е')
                                    raw_owners = self._execute(
                                        "SELECT type_name FROM card WHERE name = $m AND kind IN ['method','property'] LIMIT 300",
                                        {"m": member},
                                    ) or []
                                    own_names = []
                                    seen_o: set[str] = set()
                                    for orow in (raw_owners[0] if raw_owners else []):
                                        tn = str((orow or {}).get('type_name') or '')
                                        tl = tn.lower().replace('ё','е')
                                        if tn and tl not in seen_o:
                                            seen_o.add(tl)
                                            own_names.append(tn)
                                    scored_o = sorted((( _difflib.SequenceMatcher(None, qowner, tn.lower().replace('ё','е')).ratio(), tn) for tn in own_names), key=lambda x:-x[0])
                                    if scored_o:
                                        top_r, top_n = scored_o[0]
                                        run_r = scored_o[1][0] if len(scored_o) > 1 else 0.0
                                        if top_r >= 0.78 and (top_r - run_r) >= 0.05:
                                            owner_fix = top_n
                                except Exception:
                                    pass
                        if owner_fix and owner_fix.lower() != str(parent).lower():
                            fixed = f"{owner_fix}.{member}"
                            if self._find_object(fixed, version=version):
                                result["query_correction"] = {
                                    "from": name,
                                    "to": fixed,
                                    "note": (
                                        f"Точного типа '{parent}' нет; найден близкий владелец "
                                        f"'{owner_fix}' с членом '{member}'."
                                    ),
                                }
                                result["suggestions"] = [fixed]
                                result["hint"] = (
                                    f"Типа '{parent}' в справке нет, но член '{member}' существует "
                                    f"у типа '{owner_fix}'. Возможно, вы имели в виду '{fixed}' "
                                    "(см. query_correction)."
                                )
                            else:
                                result["hint"] = (
                                    (
                                        f"Типа '{parent}' в справке нет, "
                                        if parent
                                        else "Владелец не указан, "
                                    )
                                    + f"но член '{member}' "
                                    f"существует у {member_total or len(owners)} типов "
                                    f"(примеры: {sample}). Уточните владельца: "
                                    f"object('Тип.{member}')."
                                )
                        else:
                            result["hint"] = (
                                (
                                    f"Типа '{parent}' в справке нет, "
                                    if parent
                                    else "Владелец не указан, "
                                )
                                + f"но член '{member}' "
                                f"существует у {member_total or len(owners)} типов "
                                f"(примеры: {sample}). Уточните владельца: "
                                f"object('Тип.{member}')."
                            )
                if parent_rows:
                    result["parent_found"] = {
                        "name": parent_rows[0].get("name"),
                        "kind": parent_rows[0].get("kind"),
                        "id": str(parent_rows[0].get("id")) if parent_rows[0].get("id") is not None else None,
                    }
                    try:
                        rid = RecordID("card", parent_rows[0]["id"].split(":", 1)[1])
                        mrows = self._execute(
                            "SELECT ->?->card.{name, english_name, kind, syntax, id, type_name, version, versions} AS items FROM ONLY $id",
                            {"id": rid},
                        )
                        items = (mrows[0].get("items") if mrows and mrows[0] else None) or []
                        ql = member.lower()
                        candidates = []
                        seen: set[str] = set()
                        def _name_match(it: dict[str, Any]) -> bool:
                            for cand in (it.get("name"), it.get("english_name")):
                                s = str(cand or "").lower()
                                if s and (ql in s or s in ql):
                                    return True
                            return False
                        for item in items:
                            if not isinstance(item, dict):
                                continue
                            if version and not self._in_version(_plain(item), version):
                                continue
                            if str(item.get("kind") or "") not in {"method", "property", "constructor"}:
                                continue
                            item = _display_member(_plain(item))
                            n = str(item.get("name") or "")
                            nl = n.lower()
                            if _name_match(item):
                                key = f"{item.get('kind')}:{nl}"
                                if key in seen:
                                    continue
                                seen.add(key)
                                candidates.append({"name": n, "english_name": item.get("english_name"), "kind": item.get("kind"), "syntax": item.get("syntax"), "id": str(item.get('id')) if item.get('id') is not None else None, "type_name": item.get('type_name')})
                        if not candidates:
                            import difflib as _difflib
                            names = []
                            seen_n: set[str] = set()
                            for item in items:
                                if not isinstance(item, dict):
                                    continue
                                if version and not self._in_version(_plain(item), version):
                                    continue
                                if str(item.get("kind") or "") not in {"method", "property", "constructor"}:
                                    continue
                                item = _display_member(_plain(item))
                                n = str(item.get("name") or "")
                                k = f"{item.get('kind')}:{n.lower()}"
                                if not n or k in seen_n:
                                    continue
                                seen_n.add(k)
                                names.append(item)
                            # Audit R196/§5 ('Array.Push' -> 'Установить' instead of
                            # 'Добавить'): common English container method names have
                            # well-known 1C equivalents; rank them above pure string
                            # similarity when no member matched by text.
                            _en_member_ru = {
                                'push': ('добавить',), 'append': ('добавить',),
                                'pop': ('удалить',), 'remove': ('удалить',),
                                'delete': ('удалить',), 'clear': ('очистить',),
                                'length': ('количество',), 'size': ('количество',),
                                'count': ('количество',), 'get': ('получить',),
                                'set': ('установить',), 'insert': ('вставить',),
                                'find': ('найти',), 'indexof': ('найти',),
                                'sort': ('сортировать',), 'reverse': ('обратить',),
                            }.get(ql, ())
                            def _sim(it: dict[str, Any]) -> float:
                                vals = [str(it.get('name') or '').lower(), str(it.get('english_name') or '').lower()]
                                base = max((_difflib.SequenceMatcher(None, ql, v).ratio() for v in vals if v), default=0.0)
                                if _en_member_ru and any(v in _en_member_ru for v in vals):
                                    base += 1.0
                                return base
                            scored = [(_sim(it), it) for it in names]
                            scored.sort(key=lambda x: -x[0])
                            for score, item in scored[:5]:
                                if score < 0.2:
                                    continue
                                candidates.append({"name": item.get("name"), "english_name": item.get("english_name"), "kind": item.get("kind"), "syntax": item.get("syntax"), "id": str(item.get('id')) if item.get('id') is not None else None, "type_name": item.get('type_name')})
                        parent_kind = str(parent_rows[0].get("kind") or "")
                        if parent_kind == "type":
                            if candidates:
                                result["member_suggestions"] = candidates[:10]
                                # Avoid misleading global suggestions when we already know the owner.
                                result["suggestions"] = [c.get("name") for c in candidates[:10] if c.get("name")]
                                result.pop("suggestion_objects", None)
                                result["hint"] = (
                                    f"Тип '{parent_rows[0].get('name')}' найден, но "
                                    + (f"член '{member}' не найден. " if member else "имя члена не указано. ")
                                    + "Смотрите member_suggestions (связанные члены; проверьте kind)."
                                )
                                # Audit R135/3: object() must give the same
                                # unambiguous 'Тип.Член' correction as search()/graph()
                                # instead of stopping at bare member_suggestions.
                                if member and not result.get("query_correction") and ":" not in name:
                                    _fixed = self._graph_member_typo(name)
                                    if _fixed and self._find_object(_fixed, version=version):
                                        result["query_correction"] = {
                                            "from": name,
                                            "to": _fixed,
                                            "note": (
                                                f"Точного совпадения для '{name}' нет; "
                                                f"проверьте '{_fixed}' в object()/graph()."
                                            ),
                                        }
                                        result["hint"] += (
                                            f" Возможно, вы имели в виду '{_fixed}' "
                                            "(см. query_correction)."
                                        )
                            else:
                                # Parent type found but no close member match: suppress noisy global suggestions.
                                result.pop("suggestions", None)
                                result.pop("suggestion_objects", None)
                                result["hint"] = (
                                    f"Тип '{parent_rows[0].get('name')}' найден, но "
                                    + (f"член '{member}' не найден. " if member else "имя члена не указано. ")
                                    + "Используйте object('Тип') для списка членов или search('Тип.Член')."
                                )
                        else:
                            # Global near-miss suggestions (e.g. Windows*) are noise
                            # when the parent object is already identified (audit R14).
                            result.pop("suggestions", None)
                            result.pop("suggestion_objects", None)
                            result["hint"] = (
                                f"Объект '{parent_rows[0].get('name')}' найден как {parent_kind}, а не как тип; "
                                + (f"член '{member}' не найден. " if member else "имя члена не указано. ")
                                + "Используйте search() с полным именем 'Тип.Член'."
                            )
                            # R113/F6: a Latin 'Table.CopyColumn' resolves its
                            # owner to a same-named property, and the answer used
                            # to stop at "not a type" although the member exists
                            # under another owner (СкопироватьКолонки @
                            # ТаблицаЗначений). Name the nearest members with
                            # their owners so the next call is one hop away.
                            if not result.get("member_suggestions") and member.isascii():
                                try:
                                    near = (self._suggest(member) or [])[:3]
                                    if near:
                                        nrows = self._execute(
                                            "SELECT name, kind, english_name, type_name "
                                            "FROM card WHERE name IN $ns AND type_name IS NOT NONE "
                                            "LIMIT 12",
                                            {"ns": near},
                                        )
                                        owners: dict[str, dict[str, Any]] = {}
                                        for nrow in (nrows[0] if nrows else []):
                                            nrow = dict(_plain(nrow or {}))
                                            nm = str(nrow.get("name") or "")
                                            if nm and nm not in owners and nrow.get("type_name"):
                                                owners[nm] = nrow
                                        hits = [
                                            {
                                                "name": nm,
                                                "kind": owners[nm].get("kind"),
                                                "english_name": owners[nm].get("english_name"),
                                                "owner": owners[nm].get("type_name"),
                                            }
                                            for nm in near
                                            if nm in owners
                                        ]
                                        # Audit R200/A: a picture-library owner
                                        # is not a usable 'Владелец.Член' path;
                                        # offer it only when nothing else matches.
                                        hits.sort(
                                            key=lambda h: _is_picture_lib_row(owners[h["name"]])
                                        )
                                        if hits:
                                            result["member_suggestions"] = hits[:5]
                                            example = hits[0]
                                            result["hint"] = (
                                                str(result.get("hint") or "")
                                                + " Ближайшие по написанию члены справочника: "
                                                + ", ".join(
                                                    f"'{h['owner']}.{h['name']}'"
                                                    for h in hits[:3]
                                                )
                                                + f" — попробуйте object('{example['owner']}.{example['name']}')."
                                            )
                                except Exception as exc:  # pragma: no cover - diagnostics
                                    log.debug("latin member suggestions: %s", exc)
                            if parent_kind == "property":
                                # Members of a property usually live on its TYPE
                                # (audit R52 / fb-6cd166f62422): offer the exact
                                # path instead of stopping at "not a type".
                                try:
                                    prop_rec = RecordID(
                                        "card", str(parent_rows[0].get("id") or "").split(":", 1)[1]
                                    )
                                    trows = self._execute(
                                        "SELECT out.name AS name FROM property_type WHERE in = $id",
                                        {"id": prop_rec},
                                    )
                                    for trow in (trows[0] if trows else []):
                                        tname = str((trow or {}).get("name") or "")
                                        if not tname:
                                            continue
                                        mrows = self._execute(
                                            "SELECT id FROM card WHERE name = $m AND type_name = $t LIMIT 1",
                                            {"m": member, "t": tname},
                                        )
                                        if mrows and mrows[0]:
                                            result["hint"] = (
                                                str(result.get("hint") or "")
                                                + f" Тип свойства: '{tname}' — попробуйте "
                                                + f"object('{tname}.{member}')."
                                            )
                                            break
                                except Exception as exc:  # pragma: no cover
                                    log.debug("property type hint: %s", exc)
                    except Exception:
                        pass
                    # Audit R200/A (fb-8d2f6de16d53): when the dotted owner is a
                    # picture-library property, the whole 'Владелец.Член' path is
                    # a picture name; name the metadata twin instead of leaving a
                    # dead-end 'search() с полным именем'.
                    if parent_rows and _is_picture_lib_row(parent_rows[0]):
                        # Audit R201/N-4: this answer is a miss, so the requested
                        # card is NOT a picture — its owner is. Labelling a
                        # found=false answer 'picture_library' made agents read
                        # the missing member as a picture; 'picture_owner' says
                        # which half of the path is the picture name.
                        result["picture_owner"] = True
                        pic_owner = str((parent_rows[0] or {}).get("name") or parent)
                        pic_note = (
                            f" Владелец '{pic_owner}' — свойство БиблиотекаКартинок "
                            "(имя стандартной картинки), а не тип: члена API у него "
                            "нет (об этом сообщает picture_owner=true)."
                        )
                        try:
                            pic_meta = f"ОбъектМетаданных: {pic_owner}"
                            if self._find_object(pic_meta):
                                pic_note += (
                                    f" Метаданные того же имени: object('{pic_meta}')."
                                )
                        except Exception as exc:  # pragma: no cover
                            log.debug("picture owner hint: %s", exc)
                        result["hint"] = (str(result.get("hint") or "") + pic_note).strip()

                    # R109/1: 'Шаблон.<РеальноеИмя>' (e.g. СправочникСсылка.Номенклатура)
                    # has no card; the corpus stores only parameterized forms with
                    # a literal placeholder. Point at the exact template card
                    # instead of the dead-end "object('Тип') for members".
                    try:
                        templates = self._template_cards(
                            parent_rows[0].get("name") or parent
                        )
                        if templates:
                            tpl = templates[0]
                            tpl_name = tpl["name"]
                            kinds = [str(t.get("kind")) for t in templates]
                            tpl_kind = ", ".join(kinds)
                            result["template_card"] = {
                                "name": tpl_name,
                                "kind": tpl_kind,
                                "literal_placeholder": True,
                            }
                            sugg_list = list(result.get("member_suggestions") or [])
                            if not any(
                                isinstance(c, dict) and c.get("name") == tpl_name
                                for c in sugg_list
                            ):
                                sugg_list.insert(0, {
                                    "name": tpl_name,
                                    "kind": tpl_kind,
                                    "note": "Параметризованная форма: плейсхолдер остаётся текстом.",
                                })
                            result["member_suggestions"] = sugg_list
                            result["hint"] = (
                                f"'{parent}.{member}' не найдено: в справке у '{parent}' "
                                "описаны только параметризованные формы с литеральным "
                                f"плейсхолдером, например object('{tpl_name}')"
                                + (f" (kind={tpl_kind})" if tpl_kind else "")
                                + ". Подставлять реальное имя конфигурации ('"
                                + member
                                + "') нельзя — это обращение к объекту конфигурации, "
                                "а не карточка справки; для обзора вызовите "
                                f"graph(mode='neighbors', name='{tpl_name}')."
                            )
                    except Exception as exc:  # pragma: no cover - diagnostics only
                        log.debug("object template hint: %s", exc)
            with self._cache_lock:
                if len(self._object_cache) >= 256:
                    self._object_cache.clear()
                pruned = _prune_empty(result)
                self._object_cache[cache_key] = copy.deepcopy(pruned)
            return pruned
        primary = rows[0]
        # Prefer a state that actually contains requested version; report mismatch.
        version_note = None
        effective_version = version
        state_swapped_to_version = False
        if version:
            in_ver = [r for r in rows if self._in_version(r, version)]
            if in_ver:
                primary = in_ver[0]
            else:
                available = []
                for r in rows:
                    available.extend(r.get("versions") or ([r.get("version")] if r.get("version") else []))
                # The identity may have states under other names (renamed);
                # available_versions/first_state must describe the identity,
                # not only rows matched by this exact name (R60 observation).
                for st in self._history(primary.get("canonical_id")):
                    available.extend(st.get("versions") or [])
                object_versions = sorted({v for v in available if v}, key=_version_key)
                version_in_db = not self.versions or version in self.versions
                first_state = min(object_versions, key=_version_key) if object_versions else None
                note = (
                    f"Версия '{version}' есть в базе, но этот объект в ней отсутствует; "
                    f"первое состояние — {first_state}. Показано последнее доступное состояние."
                ) if version_in_db else (
                    "Запрошенная версия отсутствует в базе; показано последнее доступное состояние."
                )
                if version_in_db:
                    alt_state = self._state_in_version(primary.get("canonical_id"), version)
                    if alt_state is not None:
                        alt_name = str(alt_state.get("name") or "")
                        alt_id = str(alt_state.get("id") or "")
                        if alt_name:
                            same_name = alt_name.lower().replace("ё", "е") == str(
                                primary.get("name") or ""
                            ).lower().replace("ё", "е")
                            if same_name:
                                # Same name in both versions: the identity was not
                                # renamed; claiming otherwise is false (audit R51).
                                note = (
                                    f"Версия '{version}' есть в базе; в ней эта личность "
                                    f"носит то же имя '{alt_name}', но это другое состояние "
                                    f"(id '{alt_id}'). Показано последнее доступное состояние."
                                )
                            else:
                                note = (
                                    f"Версия '{version}' есть в базе; в ней этот объект "
                                    f"известен под именем '{alt_name}' (состояние той же "
                                    "личности до/после переименования). Показано последнее "
                                    "доступное состояние под запрошенным именем."
                                )
                else:
                    first_state = None
                    note = "Запрошенная версия отсутствует в базе; показано последнее доступное состояние."
                version_note = {
                    "requested": version,
                    "available_versions": object_versions,
                    "version_in_database": version_in_db,
                    "first_state_version": first_state,
                    "note": note,
                }
                if version_in_db:
                    # A renamed identity still exists in this version under its
                    # older (or newer) name; "the object is absent" is false
                    # while another state of the same canonical covers it
                    # (audit R49).
                    alt_state = self._state_in_version(primary.get("canonical_id"), version)
                    if alt_state is not None:
                        alt_name = str(alt_state.get("name") or "")
                        alt_id = str(alt_state.get("id") or "")
                        version_note["note"] = note
                        if alt_name:
                            version_note["name_in_requested_version"] = alt_name
                            if alt_id and alt_id != str(primary.get("id")):
                                version_note["state_id_in_requested_version"] = alt_id
                # When another state of the same identity covers the requested
                # version, THAT state is the answer (audit R55 / fb-7d78c4059827):
                # the requested version decides the state, not the matched name.
                # Explicit card:/canonical id requests keep the requested state.
                id_like = bool(
                    name.startswith("card:")
                    or re.fullmatch(r"k[0-9a-f]{16}", name)
                    or re.fullmatch(r"[A-Za-z0-9_][A-Za-z0-9_-]{2,}", name)
                )
                if version_in_db and not id_like:
                    swap_state = self._state_in_version(primary.get("canonical_id"), version)
                    if swap_state is not None and str(swap_state.get("id")) != str(primary.get("id")):
                        if "kind" not in swap_state:
                            # _history rows are compact; members/types need the full card.
                            try:
                                full_rows = self._execute(
                                    f"SELECT {CARD_FIELDS} FROM ONLY $id",
                                    {"id": RecordID("card", str(swap_state.get("id")).split(":", 1)[1])},
                                )
                                swap_state = _plain(full_rows[0]) if full_rows and full_rows[0] else None
                            except Exception:  # pragma: no cover - diagnostics only
                                swap_state = None
                        if swap_state:
                            if str(swap_state.get("name") or "").startswith("<"):
                                swap_state = _display_member(swap_state)
                            primary = swap_state
                            state_swapped_to_version = True
                            shown_name = str(primary.get("name") or "")
                            same_name = shown_name.lower().replace("ё", "е") == name.lower().replace("ё", "е")
                            version_note["note"] = (
                                f"Версия '{version}' есть в базе; в ней эта личность "
                                f"носит то же имя '{shown_name}' — показано её состояние "
                                f"этой версии (id '{primary.get('id')}')."
                                if same_name
                                else (
                                    f"Версия '{version}' есть в базе; в ней этот объект "
                                    f"известен под именем '{shown_name}'. Показано состояние "
                                    f"запрошенной версии (id '{primary.get('id')}'); "
                                    f"запрошенное имя '{name}' точно для других её "
                                    "состояний (name_matches_state_versions)."
                                )
                            )
                            version_note["name_in_requested_version"] = shown_name
                            version_note.pop("state_id_in_requested_version", None)
                if state_swapped_to_version:
                    effective_version = version
                    if version_note is not None:
                        version_note["chosen_version"] = version
                else:
                    # The primary state is a fallback; the surrounding context must
                    # describe THAT state, not the version the caller asked for.
                    state_versions = primary.get("versions") or (
                        [primary["version"]] if primary.get("version") else []
                    )
                    effective_version = max(state_versions, key=_version_key) if state_versions else None
                    if version_note is not None:
                        version_note["chosen_version"] = effective_version
        # Without an explicit version, a bare name like «Колонки» has no
        # selected state: use the shared predictive order (same as graph(path))
        # instead of whatever physical row happened to be first.
        if (not version or version_note) and not state_swapped_to_version:
            ranked_primary, _ = _rank_candidates(rows, limit=50)
            if ranked_primary:
                top = ranked_primary[0]
                matches = []
                for row in rows:
                    same_identity = (
                        top.get("canonical_id") and row.get("canonical_id") == top["canonical_id"]
                    )
                    same_owner = (
                        str(row.get("name") or "") == str(top.get("name") or "")
                        and str(row.get("type_name") or "") == str(top.get("type_name") or "")
                    )
                    if same_identity or same_owner:
                        matches.append(row)
                if matches:
                    # Same identity may be returned as multiple version-states;
                    # prefer newest covered version so mixed RU+EN names don't
                    # stick to a sparse old state (audit R31 P1).
                    def _state_key(r):
                        versions = r.get("versions") or ([r.get("version")] if r.get("version") else [])
                        best = max(versions, key=_version_key) if versions else "0"
                        return _version_key(str(best))
                    primary = max(matches, key=_state_key)
                    if version_note is not None:
                        state_versions = primary.get("versions") or (
                            [primary["version"]] if primary.get("version") else []
                        )
                        effective_version = max(state_versions, key=_version_key) if state_versions else None
                        version_note["chosen_version"] = effective_version
        # One honest rule (audit R54 / fb-fc0c3bd6367d): without an explicit
        # version the answer is the NEWEST state of the identity, even when only
        # an older state's exact name matched the query. The payload then names
        # the versions where the queried name is exact, so "exact name" cannot
        # mean different things in different tools.
        name_exact_state_versions: list[str] = []
        history_for_identity: tuple[str, list[dict[str, Any]]] | None = None
        if (
            not version
            and not version_note
            and not name.startswith("card:")
            and not re.fullmatch(r"k[0-9a-f]{16}", name)
        ):
            qn = name.lower().replace("ё", "е")
            try:
                ident = primary.get("canonical_id")
                exact_rows = [
                    r for r in rows
                    if str(r.get("name") or "").lower().replace("ё", "е") == qn
                ]
                if exact_rows and str(primary.get("name") or "").lower().replace("ё", "е") != qn:
                    ranked_exact, _ = _rank_candidates(exact_rows, limit=1)
                    ident = (ranked_exact[0].get("canonical_id") if ranked_exact else None) or ident
                if ident:
                    hist = self._history(ident)
                    history_for_identity = (str(ident), hist)

                    def _state_top_version(item: dict[str, Any]) -> str:
                        vers = item.get("versions") or ([item.get("version")] if item.get("version") else [])
                        return max((str(v) for v in vers if v), default="0")

                    if hist:
                        name_exact_state_versions = sorted(
                            {
                                str(v)
                                for item in hist
                                if str(item.get("name") or "").lower().replace("ё", "е") == qn
                                for v in (item.get("versions") or [item.get("version")])
                                if v
                            },
                            key=_version_key,
                        )
                        newest = max(hist, key=lambda item: _version_key(_state_top_version(item)))
                        latest: dict[str, Any] | None = None
                        if str(newest.get("id")) == str(primary.get("id")):
                            latest = primary
                        else:
                            latest = next(
                                (r for r in rows if str(r.get("id")) == str(newest.get("id"))),
                                None,
                            ) or self._state_in_version(ident, _state_top_version(newest))
                        if latest and "kind" not in latest:
                            # _history entries are compact; primary must be the
                            # full card for members/types/owner lookups.
                            try:
                                full_rows = self._execute(
                                    f"SELECT {CARD_FIELDS} FROM ONLY $id",
                                    {"id": RecordID("card", str(latest.get("id")).split(":", 1)[1])},
                                )
                                latest = _plain(full_rows[0]) if full_rows and full_rows[0] else None
                            except Exception:  # pragma: no cover
                                latest = None
                        if latest:
                            if str(latest.get("name") or "").startswith("<"):
                                latest = _display_member(latest)
                            primary = latest
            except Exception as exc:  # pragma: no cover - diagnostics only
                log.debug("latest-state rule: %s", exc)
        # After a version swap the shown name may differ from the query; name
        # the versions where the queried name is exact (audit R55).
        if (
            state_swapped_to_version
            and not name_exact_state_versions
            and not name.startswith("card:")
            and not re.fullmatch(r"k[0-9a-f]{16}", name)
        ):
            qn = name.lower().replace("ё", "е")
            ident = str(primary.get("canonical_id") or "")
            if ident:
                try:
                    hist = self._history(ident)
                    history_for_identity = (ident, hist)
                    name_exact_state_versions = sorted(
                        {
                            str(v)
                            for item in hist
                            if str(item.get("name") or "").lower().replace("ё", "е") == qn
                            for v in (item.get("versions") or [item.get("version")])
                            if v
                        },
                        key=_version_key,
                    )
                except Exception as exc:  # pragma: no cover - diagnostics only
                    log.debug("swap name-exact versions: %s", exc)
        record = RecordID("card", primary["id"].split(":", 1)[1])
        members = self._members(record, primary, effective_version)
        template_hint = None
        if members and not any(members.values()):
            prefix = f"{primary.get('name') or ''}.<"
            try:
                # R113/F5 + audit R156/D-1 (fb-79be303b8457): the old two
                # starts_with count scans over has_method/has_property cost
                # ~2.9 s cold on every object() whose card has no direct
                # members. Every parameterized edge owner is itself a card
                # with '<' in the name, so the cached card-name set answers
                # the same question in ~18 ms once per process.
                pl = prefix.lower()
                if (
                    any(n.lower().startswith(pl) for n in self._parameterized_card_names())
                    or self._template_cards(str(primary.get("name") or ""))
                ):
                    template_hint = (
                        f"У типа '{primary.get('name')}' члены описаны в параметризованных формах "
                        "(например 'Тип.<Имя …>'). Для обзора связей/членов используйте graph(mode='neighbors', name='Тип.<Имя …>') "
                        "или вызовите object('Тип.Метод') для конкретного члена."
                    )
            except Exception:
                template_hint = None
        examples = self._examples(record, effective_version)
        see_also = self._see_also(record, effective_version)
        types = self._types(record, effective_version)
        owner = self._owner(primary, effective_version)
        if owner is None and primary.get("type_name"):
            # Broken/absent parent link: recover the container by the type name
            # so object() still answers "whose member is this"
            # (audit R62 / fb-2b46ff5114f8).
            try:
                orows = self._execute(
                    "SELECT id, name, kind, type_name, english_name, syntax, min_version, "
                    "versions, aka, canonical_id, description FROM card "
                    "WHERE name = $n AND kind = 'type' LIMIT 8",
                    {"n": str(primary.get("type_name"))},
                )
                cands = [dict(_plain(c0)) for c0 in (orows[0] if orows else [])]
                pick = None
                if effective_version:
                    pick = next(
                        (c for c in cands if self._in_version(c, effective_version)), None
                    )
                if pick is None and cands:
                    pick = max(
                        cands,
                        key=lambda c: _version_key(
                            str(
                                max(
                                    (str(v) for v in (c.get("versions") or [c.get("version")]) if v),
                                    default="0",
                                )
                            )
                        ),
                    )
                if pick is not None:
                    self._mark_owner_truncation(pick)
                    covered = self._owner_coverage(pick.get("canonical_id"))
                    if covered:
                        pick["covered_versions"] = covered
                    owner = pick
            except Exception as exc:  # pragma: no cover - diagnostics only
                log.debug("owner fallback by name: %s", exc)
        versions = self._history(primary.get("canonical_id"))
        if (
            history_for_identity
            and history_for_identity[0] == str(primary.get("canonical_id") or "")
        ):
            versions = history_for_identity[1]
        # Do not return null/empty fields as if they were data: the agent has
        # to distinguish "absent" from "known empty" (audit finding).
        obj = {
            k: v for k, v in dict(primary).items()
            if v is not None and v not in ("", [], {})
        }
        if isinstance(obj.get('params'), list):
            obj['params'] = _dedup_params(obj.get('params') or [])
        state_versions = primary.get("versions") or ([primary.get("version")] if primary.get("version") else [])
        # When caller requested an explicit version that is covered by the selected
        # state, echo it as chosen_version (less surprising than the state's max).
        # Otherwise report the representative version of the selected state.
        if version and version in state_versions:
            chosen_version = version
        else:
            chosen_version = max(state_versions, key=_version_key) if state_versions else None
        # Coverage is a property of the identity, not of one state: the union
        # over every state's versions, the same meaning search() gives
        # (audit R55 / fb-83f7448a2d3c).
        identity_covered: list[str] = []
        for item in versions:
            for v in item.get("versions") or ([item.get("version")] if item.get("version") else []):
                if v and v not in identity_covered:
                    identity_covered.append(v)
        identity_covered.sort(key=_version_key)
        # The raw positional signature is an internal state-identity string, not
        # agent-facing data (audit R43). Changed is computed from it before the
        # field is removed from the public version history.
        state_changed = len({item.get("signature") for item in versions if item.get("signature")}) > 1
        for _item in versions:
            _item.pop("signature", None)
        payload = {
            "found": True,
            "resolved": True,
            "object": obj,
            "owner": owner,
            "members": members,
            "types": types,
            "examples": examples,
            "see_also": see_also,
            "versions": versions,
            # Compact state map: the same object can cover several platform
            # versions in one card, so show which exact versions it covers.
            # State names must be visible inside object() itself — matching a
            # name to a version previously required renamed_*/hint or a second
            # search() call (audit R56 / fb-24e2f3884139).
            "states": [
                {
                    "versions": item.get("versions"),
                    "id": item.get("id"),
                    "name": item.get("name"),
                    **(
                        {"missing_content_fields": _blank}
                        if (_blank := self._empty_state_fields(item))
                        else {}
                    ),
                }
                for item in versions
            ],
            "covered_versions": identity_covered,
            "requested_version": version,
            "chosen_version": chosen_version,
            "state_first_version": min(state_versions, key=_version_key) if state_versions else None,
            "changed": state_changed,
            # Preserve the old "more than one state" meaning under an explicit name.
            "has_multiple_states": len(versions) > 1,
        }
        # R123/M-1: a bare parameterized manager ('СправочникМенеджер') has no
        # methods of its own in the corpus — point to its template owner instead
        # of letting the agent settle on an unrelated nearest name.
        _oname = str(obj.get("name") or "")
        if (
            "." not in _oname
            and _oname.endswith("Менеджер")
            and not (members.get("methods") or [])
        ):
            _tpl = f"{_oname}.<Имя справочника>"
            if self._find_object(_tpl):
                _tpl_note = (
                    f"Это базовое имя параметризованного владельца: собственных методов "
                    f"у него нет. Для методов конкретного объекта используйте "
                    f"object('{_tpl}') или object('{_tpl}.<Метод>') "
                    f"(например object('{_tpl}.НайтиПоНаименованию'))."
                )
                payload["hint"] = (str(payload.get("hint") or "") + " " + _tpl_note).strip()
        # Old corpus states (e.g. 8.3.10.2772) often carry no prose at all.
        # Empty fields are missing source data, not a fact about the object:
        # say so explicitly instead of letting an agent invent a conclusion.
        if version and (payload.get("object") or {}).get("version") == version:
            missing_content = [
                field for field in ("syntax", "description", "returns", "contexts")
                if not (payload.get("object") or {}).get(field)
            ]
            if missing_content:
                gap_note = (
                    f"В состоянии версии '{version}' в исходной справке нет текста полей "
                    f"{', '.join(missing_content)}. Пустота означает отсутствие данных в корпусе, "
                    "а не то, что у объекта нет синтаксиса/описания."
                )
                payload["completeness_note"] = gap_note
                payload["missing_content_fields"] = missing_content
                payload["hint"] = (str(payload.get("hint") or "") + " " + gap_note).strip()
        # The corpus stitched identities through version_of edges, but the
        # 8.3.18->8.3.27 transition carries far fewer edges than cards, so one
        # logical object can exist as two canonical_ids and covered_versions
        # then reads as "new in 8.3.27". Mark it instead of staying silent
        # (audit R61 / fb-54dc8385edab).
        try:
            identity_gap = self._identity_gap(
                primary.get("name"),
                primary.get("kind"),
                primary.get("type_name"),
                primary.get("canonical_id"),
                identity_covered,
            )
        except Exception as exc:  # pragma: no cover - diagnostics only
            log.debug("object identity gap: %s", exc)
            identity_gap = None
        if identity_gap:
            payload["identity_gap"] = identity_gap
            payload["covered_versions_note"] = identity_gap["note"]
            payload["hint"] = (
                str(payload.get("hint") or "") + " " + identity_gap["note"]
            ).strip()
        # A bare name may hide several kinds (type 'Дата' vs global function
        # 'Дата'): the kind priority silently picks one — say what it picked
        # and what it did not (audit R63 / fb-ccdbd7a25dc9).
        if (
            not payload.get("ambiguous")
            and "." not in str(name or "")
            and not str(name or "").startswith("card:")
            and not re.fullmatch(r"k[0-9a-f]{16}", str(name or ""))
        ):
            try:
                # Collisions are scoped to the TERM THE CALLER TYPED: an EN
                # name ('Date') may legitimately carry fewer kinds than the RU
                # name ('Дата') — listing the RU type as a hidden kind of the
                # EN term made `chosen` look like a priority violation
                # (audit R64 / fb-a13e68c957f2).
                term = str(name or "")
                if not term or term.startswith("card:") or re.fullmatch(r"k[0-9a-f]{16}", term):
                    term = str(primary.get("name") or "")
                kind_rows = self._execute(
                    "SELECT kind, canonical_id FROM card"
                    " WHERE (name = $q OR english_name = $q) LIMIT 300",
                    {"q": term},
                )
                kind_counts: dict[str, int] = {}
                kind_idents: dict[str, set[str]] = {}
                for row in kind_rows[0] if kind_rows else []:
                    plain_row = _plain(row)
                    k = str(plain_row.get("kind") or "")
                    if not k:
                        continue
                    kind_counts[k] = kind_counts.get(k, 0) + 1
                    kind_idents.setdefault(k, set()).add(str(plain_row.get("canonical_id") or ""))
                chosen_kind = str(primary.get("kind") or "")
                other = {
                    k: len(v)
                    for k, v in kind_idents.items()
                    if k != chosen_kind and k and len(v) > 0
                }
                if len(kind_idents) > 1 and other:
                    payload["name_collision"] = {
                        "chosen": chosen_kind,
                        "same_name_other_kinds": other,
                        "note": (
                            f"Имя '{term}' носит не один вид объектов: "
                            f"показан '{chosen_kind}' (приоритет: type > глобальная функция > "
                            "конструктор > член > свойство). Под другими видами скрыты "
                            + ", ".join(f"{k} {v}" for k, v in sorted(other.items()))
                            + ". Уточните 'Владелец.Имя' или используйте search(..., kind=...)."
                        ),
                    }
            except Exception as exc:  # pragma: no cover - diagnostics only
                log.debug("object name collision: %s", exc)
        # R108/F1: a bare metadata name like 'РегистрНакопления' resolves to
        # PictureLib.<Name> (property), hiding the actual metadata type card
        # 'ОбъектМетаданных: <Name>' (fb-8d2f6de16d53).
        if (
            not payload.get("ambiguous")
            and str(primary.get("kind") or "") == "property"
            and not payload.get("name_collision")
            and "." not in str(name or "")
            and not str(name or "").startswith("card:")
            and not re.fullmatch(r"k[0-9a-f]{16}", str(name or ""))
        ):
            try:
                # Audit R200/A: the metadata twin is named by the RESOLVED card,
                # so an English query ('AccumulationRegister') gets it too.
                ru_name = str(primary.get("name") or name)
                meta_name = f"ОбъектМетаданных: {ru_name}"
                mrows = self._execute(
                    "SELECT id, name, kind, canonical_id FROM card"
                    " WHERE name = $q AND kind = 'type' LIMIT 1",
                    {"q": meta_name},
                )
                mrow = (mrows[0] or [None])[0] if mrows else None
                if mrow:
                    payload["name_collision"] = {
                        "chosen": "property",
                        "same_name_other_kinds": {"type": 1},
                        "note": (
                            f"Имя '{ru_name}' без уточнения резолвится в свойство "
                            f"'{primary.get('type_name') or ''}.{ru_name}' (тип Картинка), "
                            f"а не в тип метаданных: object('{meta_name}')."
                        ),
                    }
                    guide = (
                        f"Имя '{ru_name}' без уточнения — свойство-картинка "
                        f"'{primary.get('type_name') or ''}.{ru_name}'; для метаданных "
                        f"вызовите object('{meta_name}')."
                    )
                    if "накопления" in str(mrow.get("name") or "").lower():
                        mgr = f"{ru_name}Менеджер.<Имя регистра накопления>"
                        if self._find_object(mgr):
                            guide += (
                                f" В коде 1С остатки конкретного регистра читаются как "
                                f"{name}.<Имя регистра накопления>.Остатки(); это обращение "
                                "к объекту конфигурации, а не отдельная карточка справки — "
                                f"методы менеджера смотрите через object('{mgr}')."
                            )
                    payload["hint"] = (str(payload.get("hint") or "") + " " + guide).strip()
            except Exception as exc:  # pragma: no cover - diagnostics only
                log.debug("object metadata collision: %s", exc)
        # Audit R200/A: label every picture-library answer, including picture
        # names without a metadata twin ('Провести').
        if _is_picture_lib_row(primary):
            payload["picture_library"] = True
            if "картинк" not in str(payload.get("hint") or "").lower():
                pic_name = str(primary.get("name") or name)
                pic_guide = (
                    f"'{primary.get('type_name') or 'БиблиотекаКартинок'}.{pic_name}' — "
                    "имя стандартной картинки (тип Картинка), а не член API; "
                    "карточка помечена picture_library=true."
                )
                pic_meta = f"ОбъектМетаданных: {pic_name}"
                if self._find_object(pic_meta):
                    pic_guide += f" Метаданные того же имени: object('{pic_meta}')."
                payload["hint"] = (str(payload.get("hint") or "") + " " + pic_guide).strip()
        if template_hint and not payload.get("hint"):
            payload["hint"] = template_hint
        # Honest default (audit R52 / fb-11bef102c7ba): no explicit version was
        # requested, but the shown state is older than the newest state of the
        # same identity. Say so — an old name must not read as the current one.
        if not version and not version_note and not payload.get("ambiguous"):
            try:
                hist = self._history(primary.get("canonical_id"))
            except Exception:  # pragma: no cover - diagnostics only
                hist = []
            if hist and chosen_version:
                def _state_version(item: dict[str, Any]) -> str:
                    vers = item.get("versions") or [item.get("version") or "0"]
                    return max((str(v) for v in vers if v), default="0")

                newest = max(hist, key=lambda item: _version_key(_state_version(item)))
                newest_v = _state_version(newest)
                if _version_key(newest_v) > _version_key(str(chosen_version)):
                    newest_name = str(newest.get("name") or "")
                    if newest_name and newest_name != str(primary.get("name") or ""):
                        payload["renamed_to"] = newest_name
                        payload["newest_state"] = {
                            "name": newest_name,
                            "version": newest_v,
                            "id": newest.get("id"),
                        }
                        stale_note = (
                            f"Имя '{primary.get('name')}' актуально только для старых версий; "
                            f"в версии '{newest_v}' эта личность известна как '{newest_name}'. "
                            f"Запросите object('{newest_name}')."
                        )
                    else:
                        stale_note = (
                            f"Показано состояние '{chosen_version}'; новое состояние той же "
                            f"личности — '{newest_v}'."
                        )
                    payload["hint"] = (str(payload.get("hint") or "") + " " + stale_note).strip()
        if version_note and identity_gap and version:
            if version in (identity_gap.get("uncovered_same_name_versions") or []):
                version_note = dict(version_note)
                version_note["note"] = (
                    str(version_note.get("note") or "")
                    + " Но в запрошенной версии есть карта с тем же именем под другим "
                    "canonical_id — склейка version_of в корпусе может быть разорвана "
                    "(identity_gap)."
                )
        if version_note:
            payload["version_note"] = version_note
            # help://schema promises available_versions «в search()/object()»;
            # object() carried it only nested, so a caller reading the documented
            # top-level key found nothing (R112/L-6). Top level = server versions.
            payload["available_versions"] = list(self.versions)
            chosen = version_note.get("chosen_version")
            if chosen:
                matched = [
                    item for item in versions
                    if chosen in (item.get("versions") or [item.get("version")])
                ]
                if matched:
                    payload["state_for_version"] = {
                        "id": matched[0].get("id"),
                        "versions": matched[0].get("versions"),
                    }
        alternatives, alternatives_total = _rank_candidates(rows, primary=primary, limit=50)
        full_rows = self._name_identity_rows(str(name or ""))
        # Audit R87 / fb-f8c2aad3cf19: the uncapped recount sees constructor
        # cards of the very same object (name == owner type) — they are not
        # alternative identities, so count within the primary's kind only.
        _pk = str((primary or {}).get("kind") or "")
        if _pk:
            _kinded = [r for r in full_rows if str(r.get("kind") or "") == _pk]
            if _kinded:
                full_rows = _kinded
        if len(full_rows) > len(rows):
            _, alternatives_total = _rank_candidates(full_rows, primary=primary, limit=1)
        payload["ambiguous"] = alternatives_total > 1
        if payload["ambiguous"]:
            # A preview chosen from several owners is NOT an exact resolution.
            # Agents must not read found/resolved=true as a precise match (R44).
            payload["resolved"] = False
            payload["exact_match"] = False
            payload["chosen_by"] = "ambiguity_default_preview"
            payload["alternatives"] = alternatives
            payload["alternatives_total"] = alternatives_total
            payload["alternatives_order_by"] = (
                "Сначала выбранное состояние, затем общие владельцы, затем шаблоны-владельцы (схлопнутые одноимённые 'Тип.<Имя>', count — сколько)"
                if version and not version_note
                else "Сначала общие владельцы (тот же порядок, что в graph), затем шаблоны-владельцы (схлопнутые одноимённые 'Тип.<Имя>', count — сколько)"
            )
            chosen = f"{primary.get('name')}" + (
                f" ({primary.get('type_name')})" if primary.get("type_name") else ""
            )
            _adv = _disambiguation_advice(alternatives, "alternatives")
            ambiguity_note = (
                f"Имя неоднозначно: {alternatives_total} владельцев. Это НЕ точное совпадение: "
                f"показано preview-состояние «{chosen}» (chosen_by=ambiguity_default_preview); "
                "порядок совпадает с candidates из graph(mode='neighbors'). "
                f"Для точного выбора {_adv}."
            )
            if alternatives_total > len(alternatives):
                ambiguity_note += f" Показано {len(alternatives)} из {alternatives_total} владельцев."
            # Audit R126/F3: a preview chosen among owners is not an exact
            # resolution; expose the standard confidence stop-signal too.
            payload["low_confidence"] = True
            payload["confidence_signals"] = ["ambiguous_preview"]
            payload["hint"] = (str(payload.get("hint") or "") + " " + ambiguity_note).strip()
        alias_key = name.lower().replace("ё", "е")
        if alias_key in ALIASES:
            payload["alias_used"] = alias_key
            payload["alias_of"] = ALIASES[alias_key]
        # A name from the corpus aka field is also an alias, not an exact name:
        # make it visible instead of silently looking like a direct hit (R44).
        aka = primary.get("aka") or []
        if isinstance(aka, str):
            aka = [aka]
        matched_aka = next(
            (
                str(a) for a in aka
                if str(a).lower().replace("ё", "е") == alias_key
                and str(a) != str(primary.get("name") or "")
            ),
            None,
        )
        hist_aka_versions: list[str] = []
        if not matched_aka and str(primary.get("name") or "").lower().replace("ё", "е") != alias_key:
            # The queried name can be an aka of an OLDER state, not of the
            # shown newest one; scanning only primary.aka hid this and left
            # exact_match=true lying (audit R58 / fb-6952ce9a7d19).
            for hist_state in versions:
                if any(
                    str(a).lower().replace("ё", "е") == alias_key
                    for a in (hist_state.get("aka") or [])
                ):
                    matched_aka = name
                    hist_aka_versions = [
                        str(v)
                        for h2 in versions
                        if any(
                            str(a).lower().replace("ё", "е") == alias_key
                            for a in (h2.get("aka") or [])
                        )
                        for v in (h2.get("versions") or [])
                    ]
                    break
        if matched_aka:
            payload["alias_used"] = matched_aka
            payload["alias_of"] = primary.get("name")
            if name_exact_state_versions:
                # The queried name really is the name of older states; claiming
                # "not an exact card name" without that is misleading (audit R54).
                state_tail = (
                    f"показано состояние версии '{version}' — '{primary.get('name')}'."
                    if version
                    else f"выбрано новое состояние '{primary.get('name')}' "
                    f"({payload.get('chosen_version')})."
                )
                alias_note = (
                    f"Имя '{matched_aka}' — точное имя состояний "
                    f"{', '.join(name_exact_state_versions)} этой личности; {state_tail}"
                )
            else:
                alias_note = (
                    f"Совпадение по алиасу '{matched_aka}' объекта '{primary.get('name')}'; "
                    "это не точное имя карточки."
                )
                if hist_aka_versions:
                    alias_note += (
                        " Алиас зафиксирован в состояниях "
                        + ", ".join(sorted(set(hist_aka_versions)))
                        + " этой личности; для него повторите с version или новым именем."
                    )
            payload["hint"] = (str(payload.get("hint") or "") + " " + alias_note).strip()
        # Renamed old name the current card does not list in aka: still a
        # rename, still not the current exact name (audit R54).
        if (
            name_exact_state_versions
            and not payload.get("alias_used")
            and str(primary.get("name") or "").lower().replace("ё", "е") != alias_key
        ):
            payload["alias_used"] = name
            payload["alias_of"] = str(primary.get("name") or "")
            payload["renamed_from"] = name
            payload["renamed_to"] = str(primary.get("name") or "")
            state_tail = (
                f"в запрошенной версии ({payload.get('chosen_version')}) объект называется"
                if version
                else f"в новом состоянии ({payload.get('chosen_version')}) объект называется"
            )
            payload["hint"] = (str(payload.get("hint") or "") + " " + (
                f"Имя '{name}' — точное имя состояний "
                f"{', '.join(name_exact_state_versions)} этой личности; {state_tail} "
                f"'{primary.get('name')}'."
            )).strip()
        if name_exact_state_versions and str(primary.get("name") or "").lower().replace("ё", "е") != alias_key:
            payload["name_matches_state_versions"] = name_exact_state_versions
        # An alias match is deliberately not an exact name match (audit R47).
        payload.setdefault("exact_match", not bool(payload.get("alias_used")))
        with self._cache_lock:
            if len(self._object_cache) >= 256:
                self._object_cache.clear()
            payload = _prune_empty(payload)
            self._object_cache[cache_key] = copy.deepcopy(payload)
        return payload

    def _name_identity_rows(self, name: str) -> list[dict[str, Any]]:
        # R87 / fb-f8c2aad3cf19: _find_object caps at LIMIT 40, so ambiguity
        # totals derived from its rows reported the sample size (39) as the
        # full number of alternatives (~190 for «Очистить»). The count must
        # come from an uncapped fetch of the same identity set.
        ql = (name or "").lower().replace("ё", "е")
        rows = self._execute(
            "SELECT canonical_id, id, name, kind, type_name, versions"
            " FROM card WHERE name = $q OR $ql IN keys",
            {"q": name, "ql": ql},
        ) or []
        # Stub/test _execute shapes return the row list directly; the real one
        # wraps it in a result tuple — unwrap only list-of-dict payloads.
        head = rows[0] if rows else []
        if isinstance(head, dict):
            head = rows
        return [_plain(row) for row in head]

    def _find_object(self, name: str, *, version: str | None = None) -> list[dict[str, Any]]:
        cache = getattr(self, "_find_object_cache", None)
        ckey = (name, version)
        if cache is not None:
            if ckey in cache:
                return list(cache[ckey])
        out = self._find_object_uncached(name, version=version)
        if cache is not None:
            if len(cache) >= 512:
                cache.clear()
            cache[ckey] = list(out)
        return list(out)

    def _find_object_uncached(self, name: str, version: str | None = None) -> list[dict[str, Any]]:
        # Accept record IDs (card:...) and canonical IDs (k...) returned by search/object results.
        if name.startswith("card:"):
            rid = name.split(":", 1)[1]
            if rid:
                rows = self._execute(
                    f"SELECT {CARD_FIELDS} FROM ONLY $id",
                    {"id": RecordID("card", rid)},
                )
                row = rows[0] if rows and rows[0] else None
                if isinstance(row, dict):
                    plain = _plain(row)
                    if not version or self._in_version(plain, version):
                        return [plain]
            return []

        # Accept bare record-id suffix copied from card:... (e.g. t028e6a54b9d0729b).
        if re.fullmatch(r"[A-Za-z0-9_][A-Za-z0-9_-]{2,}", name) and "." not in name and " " not in name:
            try:
                rows = self._execute(
                    f"SELECT {CARD_FIELDS} FROM ONLY $id",
                    {"id": RecordID("card", name)},
                )
                row = rows[0] if rows and rows[0] else None
                if isinstance(row, dict):
                    plain = _plain(row)
                    if not version or self._in_version(plain, version):
                        return [plain]
            except Exception:
                pass
            # fall through to normal name lookup/suggestions

        if re.fullmatch(r"k[0-9a-f]{16}", name):
            rows = self._execute(
                f"SELECT {CARD_FIELDS} FROM card WHERE canonical_id = $cid "
                f"{'AND $version IN versions' if version else ''} "
                f"ORDER BY version DESC LIMIT 40",
                {"cid": name, "version": version},
            )
            found = [_plain(row) for row in (rows[0] if rows else [])]
            if found:
                return found

        # Programmatic aliases (no data rebuild): map known wrong/legacy names to canonical ones.
        alias = ALIASES.get(name.lower().replace('ё', 'е'))
        lookup_name = alias or name

        # Split of the former single OR-with-string::lowercase scan (see _exact).
        # Semantics preserved operand-by-operand: in the old query the version
        # clause bound ONLY to the case-folded branch (SurrealQL AND binds
        # tighter than OR), so exact-name/keys matches always pass and a missing
        # requested version surfaces later as version_note, not as a miss.
        found_by_id: dict[str, dict[str, Any]] = {}
        # R104/F7: a single-field exact-name/keys check is fully described by
        # the corpus vocabulary; skipping the two full-card scans on a name
        # absent from every name/key avoids ~1.5 s on negative object() paths.
        if self._exact_lower is None:
            self._vocab_tokens()
        ql = lookup_name.lower()
        vocab_knows_name = ql in (self._exact_lower or {}) or ql in (self._keys_lower or {})
        for where, params in (
            ("name = $q", {"q": lookup_name}),
            ("$ql IN keys", {"ql": ql}),
        ):
            if self._vocab and not vocab_knows_name:
                break
            rows = self._execute(
                f"SELECT {CARD_FIELDS} FROM card WHERE {where} ORDER BY version DESC LIMIT 40",
                params,
            )
            for row in rows[0] if rows else []:
                plain = _plain(row)
                rid = str(plain.get("id") or "")
                if rid:
                    found_by_id.setdefault(rid, plain)
        lower_ids = [r for r in (self._exact_lower or {}).get(ql, []) if r not in found_by_id]
        if lower_ids:
            for rid, plain in self._load_cards(lower_ids).items():
                if version and version not in (plain.get("versions") or []):
                    continue
                found_by_id.setdefault(rid, plain)
        found = sorted(
            found_by_id.values(),
            key=lambda r: _version_key(str(r.get("version") or "0")),
            reverse=True,
        )[:40]
        if not found and "." in lookup_name:
            parent, member = lookup_name.rsplit(".", 1)
            # Alias can target owner type too (e.g. КолонкиТаблицыЗначений.Добавить).
            parent_alias = ALIASES.get(parent.lower().replace('ё','е'), parent)
            member_l = member.lower()
            # R104/F7: both member queries full-scan card on computed
            # predicates (~1 s each). The corpus vocabulary already lists every
            # exact member name/english_name and every syntax prefix, so a miss
            # outside that vocabulary cannot match either query.
            if self._exact_lower is None:
                self._vocab_tokens()
            member_known = (
                not self._vocab
                or member_l in (self._exact_lower or {})
                or member_l in (self._english_lower or {})
            )
            syntax_known = not self._syntax_starts or member_l in self._syntax_starts

            def _owner_matches(row: dict[str, Any]) -> bool:
                tn = str(row.get("type_name") or "")
                te = str(row.get("type_english") or "")
                return (
                    tn == parent
                    or te == parent
                    or tn == parent_alias
                    or tn.startswith(parent + ".<")
                )

            def _find_member_rows(*, with_version: bool):
                # R105/M1: both former compound-WHERE full-card SQL scans
                # (~1 s each) are replaced by in-memory vocabulary lookups.
                cand_ids: list[str] = []
                if member_known:
                    for mapping in (self._exact_lower, self._english_lower):
                        for rid in (mapping or {}).get(member_l, []):
                            if rid not in cand_ids:
                                cand_ids.append(rid)
                got: list[dict[str, Any]] = []
                for _rid, row in self._load_cards(cand_ids).items():
                    if not _owner_matches(row):
                        continue
                    if with_version and version and not self._in_version(row, version):
                        continue
                    got.append(row)
                if got:
                    return got[:40]
                # Parameterized types store members as '<Имя' cards with the real
                # name in `syntax` (e.g. 'Прочитать()'). Resolve them by that
                # signature from the in-memory syntax index.
                if syntax_known:
                    syn_ids = (self._syntax_first or {}).get(member_l, [])
                    call = member + "("
                    for _rid, row in self._load_cards(syn_ids).items():
                        if not isinstance(row.get("syntax"), str):
                            continue
                        if not str(row["syntax"]).startswith(call):
                            continue
                        if not _owner_matches(row):
                            continue
                        if with_version and version and not self._in_version(row, version):
                            continue
                        got.append(row)
                return got[:40]

            found = _find_member_rows(with_version=bool(version))
            # Unknown requested version: keep member resolution and let object()
            # emit version_note instead of a misleading "member not found" (audit R32).
            if not found and version:
                found = _find_member_rows(with_version=False)
        if found:
            exact = [
                row
                for row in found
                if row["name"] == name or name.lower() in (row.get("keys") or [])
            ]
            pool = exact or found
            # Prefer type/global_function over constructor when bare name matches multiple kinds.
            # This avoids returning a constructor card (0 members) for type names like HTTPСоединение.
            if "." not in name:
                kind_priority = {
                    "type": 0,
                    "global_function": 1,
                    "constructor": 2,
                    "method": 3,
                    "property": 4,
                    "example": 5,
                }
                kinds: set[str] = {str(r.get("kind")) for r in pool if r.get("kind")}
                # The 40-row window can hide the best kind when a name has
                # 60+ same-name cards: «Тип» answered as a function while
                # «Массив» answered as a type. Prefer over the full exact-name
                # set so the order is deterministic (audit R63 / fb-ccdbd7a25dc9).
                try:
                    all_rows = self._execute(
                        "SELECT kind FROM card WHERE name = $q LIMIT 300",
                        {"q": lookup_name},
                    )
                    for row in all_rows[0] if all_rows else []:
                        k = str((row or {}).get("kind") or "")
                        if k:
                            kinds.add(k)
                except Exception as exc:  # pragma: no cover - diagnostics only
                    log.debug("name kinds window: %s", exc)
                if len(kinds) > 1:
                    best = min(kind_priority.get(k, 9) for k in kinds)
                    preferred = [r for r in pool if kind_priority.get(str(r.get("kind")), 9) == best]
                    if not preferred:
                        win_kind = next(
                            (k for k in sorted(kinds) if kind_priority.get(k, 9) == best), None
                        )
                        if win_kind is not None:
                            try:
                                win_rows = self._execute(
                                    f"SELECT {CARD_FIELDS} FROM card WHERE name = $q AND kind = $k "
                                    "ORDER BY version DESC LIMIT 40",
                                    {"q": lookup_name, "k": win_kind},
                                )
                                preferred = [_plain(row) for row in (win_rows[0] if win_rows else [])]
                            except Exception as exc:  # pragma: no cover - diagnostics only
                                log.debug("name kind refill: %s", exc)
                    if preferred:
                        pool = preferred
            if version:
                in_ver = [row for row in pool if self._in_version(row, version)]
                if in_ver:
                    return in_ver
            return pool
        return found

    def _members(self, record: RecordID, card: dict[str, Any], version: str | None = None) -> dict[str, Any]:
        if card["kind"] != "type":
            return {}
        result: dict[str, Any] = {}
        for table, key in (
            ("has_method", "methods"),
            ("has_property", "properties"),
            ("has_ctor", "constructors"),
        ):
            try:
                rows = self._execute(
                    f"SELECT ->{table}->card.{{id, name, syntax, kind, is_readonly, type_name, version, versions}} AS items "
                    f"FROM ONLY $id",
                    {"id": record},
                )
                items = (rows[0].get("items") if rows and rows[0] else None) or []
                seen: set[str] = set()
                uniq = []
                for item in items:
                    if not isinstance(item, dict) or not item.get("name"):
                        continue
                    if version and not self._in_version(_plain(item), version):
                        continue
                    plain = _display_member(_plain(item))
                    plain.pop("type_name", None)
                    # Same hygiene as the card itself: null/empty fields in
                    # dozens of members waste the agent's context (audit finding).
                    plain = {
                        k: v for k, v in plain.items()
                        if v is not None and v not in ("", [], {})
                    }
                    member_name = str(plain.get("name") or "").strip()
                    if not member_name or _is_junk_name(member_name):
                        continue
                    sid = str(plain.get("id") or "")
                    # Template cards for different parameterizations share the
                    # same method name/syntax; collapse them for the agent.
                    k = (
                        f"{plain.get('kind')}:{member_name}:{plain.get('syntax')}"
                        if plain.get("parameterized")
                        else sid or f"{plain.get('kind')}:{member_name}:{plain.get('syntax')}"
                    )
                    # R99 P3: same logical member can surface as different
                    # version-state cards (different ids). Collapse by name+syntax
                    # (+kind) and union versions so object() doesn't show dupes.
                    logical = f"{plain.get('kind')}:{member_name.lower().replace('ё','е')}:{str(plain.get('english_name') or '').lower()}:{plain.get('syntax') or ''}"
                    if k in seen or logical in seen:
                        # union versions into existing entry
                        for prev in uniq:
                            prev_name = str(prev.get('name') or '').strip().lower().replace('ё','е')
                            if (str(prev.get('kind')) == str(plain.get('kind'))
                                    and prev_name == member_name.lower().replace('ё','е')
                                    and str(prev.get('english_name') or '').lower() == str(plain.get('english_name') or '').lower()
                                    and (prev.get('syntax') or '') == (plain.get('syntax') or '')):
                                vv = []
                                for src in (prev.get('versions') or [], plain.get('versions') or []):
                                    for v in src:
                                        if v and v not in vv:
                                            vv.append(v)
                                if vv:
                                    prev['versions'] = sorted(vv, key=_version_key)
                                break
                        continue
                    seen.add(k)
                    seen.add(logical)
                    uniq.append(plain)
                result[key] = uniq
            except Exception as exc:
                log.debug("members %s: %s", table, exc)
                result[key] = []
        return result

    def _types(self, record: RecordID, version: str | None = None) -> dict[str, list[dict[str, Any]]]:
        """Resolved types next to the card: result, parameters, value, element."""
        result: dict[str, list[dict[str, Any]]] = {}
        for table, key in (
            ("returns_type", "returns"),
            ("param_type", "params"),
            ("property_type", "property"),
            ("iter_element", "element"),
        ):
            try:
                rows = self._execute(
                    f"SELECT out.{{id, name, kind, version, versions}} AS target, position, param, optional, "
                    f"declared, nullable FROM {table} WHERE in = $id ORDER BY position",
                    {"id": record},
                )
                items = [
                    _plain(row)
                    for row in (rows[0] if rows else [])
                    if row.get("target")
                    and (not version or self._in_version(_plain(row["target"]), version))
                ]
                # Corpus pages repeat one typing edge per synopsis variant
                # (audit R52 / fb-4336d0bc0ccf): collapse to one entry per
                # target type so object() and neighbors() report the same
                # cardinality and arity is never overstated.
                collapsed: list[dict[str, Any]] = []
                seen_targets: set[str] = set()
                for item in items:
                    tid = str((item.get("target") or {}).get("id") or "")
                    if tid and tid in seen_targets:
                        continue
                    seen_targets.add(tid)
                    collapsed.append(item)
                result[key] = collapsed
            except Exception as exc:
                log.debug("types %s: %s", table, exc)
                result[key] = []
        return result

    def _owner_coverage(self, canonical_id: Any) -> list[str]:
        """Full version coverage of the owner identity (audit R63, low)."""
        covered: list[str] = []
        if not canonical_id:
            return covered
        try:
            hist_rows = self._execute(
                "SELECT versions FROM card WHERE canonical_id = $cid",
                {"cid": str(canonical_id)},
            )
        except Exception as exc:  # pragma: no cover - diagnostics only
            log.debug("owner coverage: %s", exc)
            return covered
        for row in hist_rows[0] if hist_rows else []:
            for v in _plain(row).get("versions") or []:
                if v and str(v) not in covered:
                    covered.append(str(v))
        covered.sort(key=_version_key)
        return covered

    @staticmethod
    def _mark_owner_truncation(owner: dict[str, Any]) -> dict[str, Any]:
        """Mark owner.description truncation on BOTH _owner() and its fallback.

        object('Послать') takes the fallback-by-name branch (the parent link is
        absent in that state), so marking only _owner() left owner.truncated
        promised in help://schema but never emitted (audit R120/F1).
        """
        full_desc = str(owner.get("description") or "")
        owner["description"] = _cut(full_desc, 400)
        if len(" ".join(full_desc.split())) > 400:
            owner["truncated"] = True
            owner["truncation_note"] = (
                "owner.description урезано до 400 символов; полный текст — "
                "SELECT description FROM card WHERE name = '"
                + str(owner.get("name") or "")
                + "'."
            )
        return owner

    def _owner(self, card: dict[str, Any], version: str | None = None) -> dict[str, Any] | None:
        parent_id = card.get("parent_id")
        if not parent_id:
            return None
        try:
            rows = self._execute(
                "SELECT id, name, kind, type_name, english_name, syntax, min_version, "
                "versions, aka, canonical_id, description FROM ONLY $id",
                # parent_id is stored as a bare record id in this corpus;
                # a missing card: prefix must not drop the owner entirely
                # (audit R62 / fb-2b46ff5114f8).
                {"id": RecordID("card", str(parent_id).split(":", 1)[-1])},
            )
        except Exception as exc:
            log.debug("owner: %s", exc)
            return None
        if not rows or not rows[0]:
            return None
        owner = _plain(rows[0])
        if version and not self._in_version(owner, version):
            return None
        self._mark_owner_truncation(owner)
        # owner.versions is the ONE shown state; the owner identity may live
        # longer — show its full coverage so the link is not undersold
        # (audit R63, low: HTTPСоединение.Получить owner @18/27 vs covered 10/18/27).
        covered = self._owner_coverage(owner.get("canonical_id"))
        if covered:
            owner["covered_versions"] = covered
        return owner

    def _examples(self, record: RecordID, version: str | None = None) -> list[dict[str, Any]]:
        try:
            rows = self._execute(
                "SELECT <-example_of<-card.{id, name, code, description, version, versions} AS items FROM ONLY $id",
                {"id": record},
            )
            items = (rows[0].get("items") if rows and rows[0] else None) or []
            # some example cards have empty code but useful description
            out = []
            for item in items:
                if not isinstance(item, dict):
                    continue
                if version and not self._in_version(_plain(item), version):
                    continue
                plain = _plain(item)
                code = str(plain.get('code') or '').strip()
                desc = str(plain.get('description') or '').strip()
                if not code and not desc:
                    continue
                out.append(plain)
            return out
        except Exception as exc:
            log.debug("examples: %s", exc)
            return []

    def _see_also(self, record: RecordID, version: str | None = None) -> list[dict[str, Any]]:
        try:
            rows = self._execute(
                "SELECT ->see_also->card.{id, name, kind, version, versions} AS items FROM ONLY $id",
                {"id": record},
            )
            items = (rows[0].get("items") if rows and rows[0] else None) or []
            return [
                _plain(item)
                for item in items
                if isinstance(item, dict)
                and (not version or self._in_version(_plain(item), version))
            ]
        except Exception as exc:
            log.debug("see_also: %s", exc)
            return []

    @staticmethod
    def _empty_state_fields(row: dict[str, Any]) -> list[str] | None:
        """State without ANY help text = corpus gap, not an object fact.

        Only fully blank states are flagged: kind semantics (a type has no
        syntax) must not be reported as missing data (audit R61 /
        fb-f98f89bde1c2). Same marker in search().states and object().states.
        """
        fields = ("syntax", "description", "returns")
        if any(row.get(f) for f in fields):
            return None
        return list(fields)

    def _identity_gap(
        self,
        name: Any,
        kind: Any,
        type_name: Any,
        canonical_id: Any,
        covered: list[str],
    ) -> dict[str, Any] | None:
        """Same-name cards of the same kind not stitched into this identity.

        Identities were stitched at build time through version_of edges, but
        the 8.3.18->8.3.27 transition carries far fewer edges than cards
        (~1.4k of ~21.5k), so one logical object can exist as two
        canonical_ids and covered_versions then reads as 'the object is new'.
        Report it as a possible stitching gap: the returned facts are about
        existing cards, not an assertion that the identities are one object
        (audit R61 / fb-54dc8385edab).
        """
        name = str(name or "")
        kind = str(kind or "")
        if not name or not kind or not canonical_id or len(self.versions or []) < 2:
            return None
        covered_set = {str(v) for v in covered or []}
        if self.versions and all(str(v) in covered_set for v in self.versions):
            return None
        with self._cache_lock:
            peers = self._identity_gap_cache.get(name)
        if peers is None:
            try:
                # Single-field name predicate uses the name index; adding
                # kind/type_name to WHERE forces a full card scan (~360 ms).
                rows = self._execute(
                    "SELECT canonical_id, version, versions, kind, type_name FROM card"
                    " WHERE name = $n LIMIT 400",
                    {"n": name},
                )
            except Exception as exc:  # pragma: no cover - diagnostics only
                log.debug("identity gap query: %s", exc)
                return None
            peers = []
            for row in rows[0] if rows else []:
                plain = _plain(row)
                other = str(plain.get("canonical_id") or "")
                if not other:
                    continue
                vers = plain.get("versions") or (
                    [plain.get("version")] if plain.get("version") else []
                )
                peers.append((
                    str(plain.get("kind") or ""),
                    plain.get("type_name"),
                    other,
                    [str(v) for v in vers if v],
                ))
            with self._cache_lock:
                if len(self._identity_gap_cache) >= 512:
                    self._identity_gap_cache.clear()
                self._identity_gap_cache[name] = peers
        others: dict[str, list[str]] = {}
        for row_kind, row_type, other, vers in peers:
            if row_kind != kind:
                continue
            if type_name:
                if str(row_type or "") != str(type_name):
                    continue
            elif row_type:
                continue
            if other == str(canonical_id):
                continue
            for v in vers:
                if v and v not in covered_set:
                    bucket = others.setdefault(other, [])
                    if v not in bucket:
                        bucket.append(v)
        if not others:
            return None
        extra = sorted({v for vs in others.values() for v in vs}, key=_version_key)
        return {
            "possible": True,
            "uncovered_same_name_versions": extra,
            "other_canonical_ids": sorted(others)[:5],
            "note": (
                "Цепочка версий (version_of) неполная: карты с тем же именем "
                f"'{name}' есть в "
                f"{'версии' if len(extra) == 1 else 'версиях'} {', '.join(extra)} под другими "
                "canonical_id. covered_versions отражает только склеенную "
                "часть — объект мог существовать дольше; сверьте поиском по имени."
            ),
        }

    def _name_version_coverage(
        self, name: str, kind: str | None = None
    ) -> tuple[int, set[str]]:
        """(rows, union-of-versions) over ALL cards matching _find_object's
        exact-name predicates, uncapped and optionally kind-filtered."""
        ql = name.lower().replace("ё", "е")
        kind_sql = " AND kind = $kind" if kind else ""
        extra: dict[str, Any] = {"kind": kind} if kind else {}
        seen: set[str] = set()
        covered: set[str] = set()
        for where, params in (
            ("name = $q", {"q": name}),
            ("$ql IN keys", {"ql": ql}),
        ):
            try:
                rows = self._execute(
                    f"SELECT id, versions FROM card WHERE {where}{kind_sql}",
                    {**params, **extra},
                ) or []
            except Exception as exc:  # pragma: no cover - degrade to old bias
                log.debug("name version coverage %s: %s", where, exc)
                continue
            for row in rows[0] if rows else []:
                if not isinstance(row, dict):
                    continue
                rid = str(row.get("id") or "")
                if rid:
                    seen.add(rid)
                versions = row.get("versions") or []
                covered.update(str(v) for v in versions)
                # Rows that materialise only the first-state column still
                # contribute it (same fallback _find_object's callers used).
                if not versions and row.get("version"):
                    covered.add(str(row.get("version")))
        return len(seen), covered

    def _state_in_version(self, canonical_id: str | None, version: str) -> dict[str, Any] | None:
        """State of the identity that covers a version, or None (audit R49)."""
        if not canonical_id:
            return None
        for state in self._history(canonical_id):
            if version in (state.get("versions") or []):
                return state
        return None

    def _history(self, canonical_id: str | None) -> list[dict[str, Any]]:
        if not canonical_id:
            return []
        rows = self._execute(
            f"SELECT {CARD_FIELDS} FROM card WHERE canonical_id = $cid ORDER BY version",
            {"cid": canonical_id},
        )
        history = []
        for row in rows[0] if rows else []:
            plain = _plain(row)
            history.append(
                {
                    "versions": plain.get("versions") or [plain.get("version")],
                    "id": plain["id"],
                    "name": plain.get("name"),
                    "aka": plain.get("aka") or [],
                    "syntax": plain.get("syntax"),
                    "min_version": plain.get("min_version"),
                    "params": _dedup_params(plain.get("params") or [], compact=True),
                    "returns": plain.get("returns") or [],
                    "description": _cut(plain.get("description"), 500),
                    # Same state identity as search()/cards.py (§1.3/§1.4).
                    "signature": _content_signature(plain),
                }
            )
        return history

    # -- graph -----------------------------------------------------------
    @staticmethod
    def _short_abbrev_hint(token: str) -> str:
        """R169/N-5: name the typed abbreviation, not a canned 'ТЗ' example."""
        return (
            f"Короткая аббревиатура '{token}' (например 'ТЗ') не является "
            "алиасом: используйте search() с полным именем или object() "
            "с точным именем."
        )

    def _short_abbrev_tokens(self, query: str) -> list[str]:
        """Short uppercase/digit acronyms with no exact card name (audit R168/D-1)."""
        out: list[str] = []
        for w in re.findall(r"[A-Za-zА-Яа-яЁё0-9]+", str(query or "")):
            if len(w) > 3 or self._exact(w):
                continue
            if sum(ch.isupper() for ch in w) >= 2 or any(ch.isdigit() for ch in w):
                low = w.lower().replace("ё", "е")
                if low not in out:
                    out.append(low)
        return out

    @staticmethod
    def _latin_layout_token(s: str) -> bool:
        """Latin identifier or mixed-script homoglyph typo (audit R167/D-1)."""
        v = str(s or "").strip()
        if re.fullmatch(r"[A-Za-z]{4,}", v):
            return True
        return bool(
            re.fullmatch(r"[A-Za-zА-Яа-яЁё]{4,}", v)
            and re.search(r"[A-Za-z]", v)
            and {ch.lower() for ch in v if "\u0400" <= ch <= "\u04ff"} <= set("авекмнорстух")
        )

    def _latin_typo_candidate(self, name: str) -> str | None:
        """Unambiguous Latin-layout typo of a real 1С name (audit R154/N-4).

        Russian typos get query_correction across search()/object()/graph(),
        while 'Masyive' (Latin-typed 'Массив') and 'Arrray' ('Array') fell
        through to a dead-end miss. Only bare ASCII Latin identifiers with a
        single strong close candidate qualify; real English words and noise
        keep their normal response.
        """
        s = str(name or "").strip()
        trans = str.maketrans({
            "a": "а", "b": "б", "c": "ц", "d": "д", "e": "е", "f": "ф",
            "g": "г", "h": "х", "i": "и", "j": "й", "k": "к", "l": "л",
            "m": "м", "n": "н", "o": "о", "p": "п", "q": "к", "r": "р",
            "s": "с", "t": "т", "u": "у", "v": "в", "w": "в", "x": "кс",
            "y": "ы", "z": "з",
        })
        has_cyr = bool(re.search(r"[А-Яа-яЁё]", s))
        has_lat = bool(re.search(r"[A-Za-z]", s))
        t_mixed = ""
        if has_cyr and has_lat:
            # Audit R167/D-1: a Cyrillic homoglyph typed inside a Latin-layout
            # name ('Мasyive' with Cyrillic 'М') must reach the same correction
            # as 'Masyive', not a misleading unrelated 'nearest match'.
            # Latin homoglyphs of Cyrillic ('Cтрока' -> 'строка') become
            # Cyrillic; the remaining Latin letters transliterate ('Masyive').
            homo = {
                "a": "а", "c": "с", "e": "е", "k": "к", "m": "м",
                "o": "о", "p": "р", "t": "т", "x": "х", "y": "у",
                "A": "а", "B": "в", "C": "с", "E": "е", "H": "н", "K": "к",
                "M": "м", "O": "о", "P": "р", "T": "т", "X": "х", "Y": "у",
            }
            t_mixed = "".join(
                ch.lower().replace("ё", "е") if "\u0400" <= ch <= "\u04ff"
                else homo.get(ch, ch.lower().translate(trans))
                for ch in s
            )
        if not has_lat or not re.fullmatch(r"[A-Za-zА-Яа-яЁё]{4,}", s):
            return None
        if has_cyr and not {ch.lower() for ch in s if "\u0400" <= ch <= "\u04ff"} <= set("авекмнорстух"):
            return None
        low = s.lower()
        scored: list[tuple[float, str]] = []
        t0 = low.translate(trans)
        probes = {t0, t0.replace("ы", "и")}
        # Audit R166/N-5: Latin transliteration of Russian names often uses
        # digraphs ('Chislo' -> 'число'), which the plain char map misses.
        # Add one digraph-aware probe under the same unambiguity gate.
        t_digraph = re.sub(
            r"ch|sh|zh|kh|ts|yu|ya|yo",
            lambda m: {
                "ch": "ч", "sh": "ш", "zh": "ж", "kh": "х",
                "ts": "ц", "yu": "ю", "ya": "я", "yo": "е",
            }[m.group(0)],
            low,
        ).translate(trans)
        probes |= {t_digraph, t_digraph.replace("ы", "и")}
        if t_mixed:
            probes |= {t_mixed, t_mixed.replace("ы", "и")}
        prefix = self._vocab_prefix or {}
        if self._vocab_tokens():
            for t in probes:
                bucket = {c.lower(): c for c in prefix.get(t[:1], [])}
                for cand in difflib.get_close_matches(t, list(bucket), n=5, cutoff=0.7):
                    orig = bucket[cand]
                    ratio = difflib.SequenceMatcher(None, t, cand).ratio()
                    if (
                        ratio >= 0.75 and abs(len(t) - len(cand)) <= 2
                        and t[:3] == cand[:3] and orig not in [c for _, c in scored]
                        and self._find_object(orig)
                    ):
                        scored.append((ratio, orig))
        for en, rids in (self._english_lower or {}).items():
            if en[:1] != low[:1] or abs(len(en) - len(low)) > 2:
                continue
            ratio = difflib.SequenceMatcher(None, low, en).ratio()
            if ratio < 0.86:
                continue
            for rid in (rids or [])[:1]:
                row = (self._load_cards([rid]) or {}).get(rid) or {}
                nm = str(row.get("name") or "")
                target = nm if nm and not nm.startswith("<") else en
                if target not in [c for _, c in scored] and self._find_object(target):
                    scored.append((ratio, target))
        if not scored:
            return None
        scored.sort(key=lambda pair: (-pair[0], pair[1]))
        best_ratio, best = scored[0]
        if len(scored) > 1 and scored[1][0] >= best_ratio - 0.02:
            return None
        return best

    def _latin_typo_correction(self, name: str, tool_label: str) -> dict[str, Any] | None:
        cand = self._latin_typo_candidate(name)
        if not cand:
            return None
        return {
            "from": name,
            "to": cand,
            "note": (
                f"Точного совпадения для '{name}' нет; проверьте '{cand}' "
                f"в {tool_label} (см. query_correction)."
            ),
        }

    @staticmethod
    def _graph_close_candidates(
        name: str, suggestions: list[str]
    ) -> tuple[list[str], list[str]]:
        """Split close bare-name suggestions into accepted and near-miss ones.

        Audit R132/L-4: the unambiguity rule is machine-checkable — a candidate
        is accepted only at SequenceMatcher>=0.85 with |delta length|<=2 and
        the same first 3 characters; 0.80<=ratio<0.85 candidates are exposed
        as rejected_close_candidates instead of being silently dropped.
        """
        close: list[str] = []
        near: list[str] = []
        if "." in str(name) or " " in str(name) or not suggestions:
            return close, near
        a = str(name or "").lower().replace("ё", "е")
        if len(a) < 4:
            return close, near
        for cand in suggestions:
            b = str(cand or "").lower().replace("ё", "е")
            if (
                not b or " " in b or "." in b or a == b
                or abs(len(a) - len(b)) > 2 or a[:3] != b[:3]
            ):
                continue
            ratio = difflib.SequenceMatcher(None, a, b).ratio()
            if ratio >= 0.85:
                close.append(str(cand))
            elif ratio >= 0.80:
                near.append(str(cand))
        return close, near

    @classmethod
    def _object_bare_typo(
        cls,
        name: str,
        suggestions: list[str],
        existing: Any,
    ) -> dict[str, Any] | None:
        """Unambiguous bare-name typo in object(), matching search()/graph().

        Audit R151/D-1: help://schema promises the same case-fold correction
        path for 'ЗАПИСЬТКЕСТАА'/'Масссив'/'Чысло' across tools, but object()
        only emitted query_correction for dotted 'Тип.Член' paths. Accept one
        spelling variant (ratio>=0.85 with |delta|<=2, or ratio>=0.8 with a
        shared 3-char prefix / substring), require an existing object, and
        expose 0.80<=ratio<0.85 runners-up as rejected_close_candidates.
        """
        if "." in str(name) or " " in str(name) or len(str(name)) < 4 or not suggestions:
            return None
        a = str(name).lower().replace("ё", "е")
        scored: list[tuple[float, str]] = []
        for cand in suggestions:
            b = str(cand or "").lower().replace("ё", "е")
            if not b or " " in b or "." in b or a == b or abs(len(a) - len(b)) > 2:
                continue
            ratio = difflib.SequenceMatcher(None, a, b).ratio()
            if ratio >= 0.8:
                scored.append((ratio, str(cand)))
        scored.sort(key=lambda pair: pair[0], reverse=True)
        if not scored or scored[0][0] < 0.8:
            return None
        # Close runner-ups (>=0.85) make the correction ambiguous; weaker ones
        # (0.80<=ratio<0.85) are surfaced as rejected_close_candidates.
        if len(scored) > 1 and scored[1][0] >= 0.85:
            return None
        near = [cand for ratio, cand in scored[1:] if ratio < 0.85]
        best = scored[0][1]
        if not existing(best):
            return None
        correction: dict[str, Any] = {
            "from": name,
            "to": best,
            "note": (
                f"Точного совпадения для '{name}' нет; проверьте '{best}' "
                "(см. query_correction)."
            ),
        }
        if near:
            correction["rejected_close_candidates"] = near[:4]
        return correction

    @classmethod
    def _graph_bare_typo_candidate(cls, name: str, suggestions: list[str]) -> str | None:
        """Return the single close bare-name suggestion, or None if ambiguous."""
        close, _ = cls._graph_close_candidates(name, suggestions)
        return close[0] if len(close) == 1 else None

    @classmethod
    def _graph_bare_typo(
        cls, result: dict[str, Any], name: str, suggestions: list[str]
    ) -> dict[str, Any]:
        """Expose an unambiguous bare-name typo in graph() as query_correction.

        Dotted typos already get query_correction; bare ones ('Масссив') only
        listed suggestions and forced an extra round-trip (audit R118/F-6).
        """
        if result.get("query_correction"):
            return result
        cand = cls._graph_bare_typo_candidate(name, suggestions)
        if cand is None:
            return result
        result["query_correction"] = {
            "from": name,
            "to": cand,
            "note": (
                f"Точного совпадения для '{name}' нет; проверьте '{cand}' "
                "в graph()/object()."
            ),
        }
        _, _near = cls._graph_close_candidates(name, suggestions)
        if _near:
            result["query_correction"]["rejected_close_candidates"] = _near[:4]
        result["hint"] = (
            str(result.get("hint") or "")
            + f" Возможно, вы имели в виду '{cand}' (см. query_correction)."
        ).strip()
        return result

    def _graph_member_typo(self, name: str) -> str | None:
        """Nearest unambiguous member under an existing owner type (R133/F-1)."""
        if "." not in str(name) or ":" in str(name):
            return None
        parent, member = str(name).rsplit(".", 1)
        if not parent or not member:
            return None
        pr = self._find_object(parent)
        if not pr or str(pr[0].get("kind") or "") != "type":
            return None
        try:
            rid = RecordID("card", pr[0]["id"].split(":", 1)[1])
            mrows = self._execute(
                "SELECT ->?->card.{name, english_name, kind, syntax, id, type_name} AS items FROM ONLY $id",
                {"id": rid},
            )
            items = (mrows[0].get("items") if mrows and mrows[0] else None) or []
        except Exception:
            return None
        ql = member.lower().replace("ё", "е")
        names: list[tuple[str, str]] = []
        seen: set[str] = set()
        for item in items:
            if not isinstance(item, dict) or str(item.get("kind") or "") not in {"method", "property", "constructor"}:
                continue
            item = _display_member(_plain(item))
            for cand in (item.get("name"), item.get("english_name")):
                orig = str(cand or "")
                s = orig.lower().replace("ё", "е")
                if s and s not in seen:
                    seen.add(s)
                    names.append((s, orig))
        scored = sorted(
            ((difflib.SequenceMatcher(None, ql, s).ratio(), s, orig) for s, orig in names),
            key=lambda x: -x[0],
        )
        top = scored[0][0] if scored else 0.0
        runner = scored[1][0] if len(scored) > 1 else 0.0
        full = f"{pr[0].get('name') or parent}.{scored[0][2]}" if scored else ""
        if top >= 0.75 and runner < 0.70 and full:
            if self._find_object(full):
                return full
        return None

    def _graph_dotted_typo(
        self, result: dict[str, Any], name: str, *, role: str | None = None
    ) -> dict[str, Any]:
        """Expose an unambiguous 'Тип.Член' typo in every graph() mode.

        Audit R133/F-1: help://schema promises the same dotted member
        correction across graph(), but only neighbors() had it; path() and
        similar() left the agent at an ambiguous bare member name instead of
        the full 'Тип.Член' path.
        """
        if result.get("query_correction") or "." not in str(name) or ":" in str(name):
            return result
        parent, member = str(name).rsplit(".", 1)
        if not parent or not member:
            return result
        fixed = self._correct_dotted_path(parent, member) or self._graph_member_typo(name)
        if not fixed or not self._find_object(fixed):
            return result
        corr: dict[str, Any] = {
            "from": name,
            "to": fixed,
            "note": (
                f"Точного совпадения для '{name}' нет; "
                + (f"для конца пути {role} " if role else "")
                + f"проверьте '{fixed}' в graph()/object()."
            ),
        }
        if role:
            corr["role"] = role
        result["query_correction"] = corr
        advice = f"'{fixed}'" + (f" для {role}" if role else "")
        result["hint"] = (
            str(result.get("hint") or "")
            + f" Возможно, вы имели в виду {advice} (см. query_correction)."
        ).strip()
        return result

    def neighbors(self, name: str, *, direction: str = "both", relation: str | None = None, limit: int = 50) -> dict[str, Any]:
        # Memoized (DoD: neighbors cache with freshness control). Freshness is
        # guaranteed structurally: the served database is immutable between builds
        # (build recreates the whole store and one process serves one build), so a
        # cached answer can never go stale during the process lifetime. The cache
        # is bounded and cleared wholesale on overflow.
        cache_key = (str(name or ""), direction, str(relation or ""), int(limit))
        with self._cache_lock:
            cached = self._neighbors_cache.get(cache_key)
        if cached is not None:
            return copy.deepcopy(cached)
        result = self._neighbors_impl(name, direction=direction, relation=relation, limit=limit)
        with self._cache_lock:
            if len(self._neighbors_cache) >= 256:
                self._neighbors_cache.clear()
            self._neighbors_cache[cache_key] = copy.deepcopy(result)
        return result

    def _mark_graph_gibberish(self, result: dict[str, Any], name: str) -> dict[str, Any]:
        """Emit the documented junk_tokens marker on every graph miss branch.

        R116/M-3: neighbors/path had no marker while similar() did, contradicting
        help://schema ("в graph() (miss-ветки) — только список шумовых токенов").
        """
        vocab = self._vocab_tokens()
        shape = [
            tok
            for tok in _shape_junk_tokens(name or "")
            if not _vocab_has_exact(tok, vocab)
            and self._word_similarity(tok, vocab) < 0.55
        ]
        if shape:
            result["junk_tokens"] = shape[:5]
            result["hint"] = (
                str(result.get("hint") or "")
                + " Часть имени похожа на случайный набор клавиш: "
                + ", ".join(shape[:3])
                + "."
            ).strip()
        return result

    def _neighbors_impl(self, name: str, *, direction: str = "both", relation: str | None = None, limit: int = 50) -> dict[str, Any]:
        rows = self._find_object(name)
        if not rows:
            probe = name.rsplit(".", 1)[-1] if "." in name else name
            probe_norm = (probe or '').lower().replace('ё', 'е').strip()
            _BSL_KEYWORDS = {
                'новый', 'new', 'если', 'if', 'тогда', 'then', 'иначе', 'else', 'иначеесли', 'elseif',
                'конецесли', 'endif', 'пока', 'while', 'для', 'for', 'каждого', 'каждой', 'из', 'in', 'по', 'цикл', 'do',
                'конеццикла', 'enddo', 'процедура', 'procedure', 'функция', 'function', 'конецпроцедуры',
                'endprocedure', 'конецфункции', 'endfunction', 'попытка', 'try', 'исключение', 'except',
                'конецпопытки', 'endtry', 'возврат', 'return', 'продолжить', 'continue', 'прервать', 'break',
                'и', 'или', 'не', 'and', 'or', 'not', 'истина', 'true', 'ложь', 'false', 'неопределено', 'undefined',
                'null', 'экспорт', 'export', 'знач', 'val', 'перем', 'var', 'выполнить', 'execute',
            }
            keyword_name = probe_norm in _BSL_KEYWORDS and '.' not in name
            _nb_sugg = [] if keyword_name else self._suggest(name)
            miss = {
                "name": name,
                "found": False,
                "direction": direction,
                **({"relation": relation} if relation else {}),
                **({"suggestions": _nb_sugg} if _nb_sugg else {}),
                "hint": "Укажите точное имя объекта или Type.Member из результатов search(); также принимаются record/canonical ID.",
            }
            # A mistyped 'Тип.Член' must not force a round-trip through search()
            # just to learn the spelling (R116/L-4, unified in R133/F-1).
            if not keyword_name:
                self._graph_dotted_typo(miss, name)
            self._graph_bare_typo(miss, name, _nb_sugg)
            if not miss.get("query_correction"):
                _lt = self._latin_typo_correction(name, "graph()")
                if _lt:
                    miss["query_correction"] = _lt
                    miss["suggestions"] = list(dict.fromkeys(
                        [_lt["to"]] + list(miss.get("suggestions") or [])
                    ))
            # Audit R133/F-4: name the closest candidates when suggestions exist
            # but no specific member/template hint took over.
            if (
                _nb_sugg
                and not keyword_name
                and not miss.get("template_card")
                and "Ближайшие кандидаты" not in str(miss.get("hint") or "")
            ):
                miss["hint"] = (
                    str(miss.get("hint") or "").rstrip()
                    + " Ближайшие кандидаты: "
                    + ", ".join(f"'{c}'" for c in _nb_sugg[:3])
                    + " (см. suggestions)."
                )
            if keyword_name:
                miss["hint"] = (
                    f"'{name}' похоже на ключевое слово/оператор языка, а не на объект справки платформы. "
                    "Для конструктора используйте search('Новый <Тип>') или object('<Тип>'); для объектов — точное имя/Type.Member."
                )
            if not miss.get("suggestions") and not keyword_name:
                miss["hint"] += self._void_hint_suffix(name)
            if "." in name:
                parent, member = name.rsplit(".", 1)
                pr = self._find_object(parent)
                if pr:
                    miss["parent_found"] = {
                        "name": pr[0].get("name"),
                        "kind": pr[0].get("kind"),
                        "id": str(pr[0].get("id")) if pr[0].get("id") is not None else None,
                    }
                    try:
                        rid = RecordID("card", pr[0]["id"].split(":", 1)[1])
                        mrows = self._execute(
                            "SELECT ->?->card.{name, english_name, kind, syntax, id, type_name} AS items FROM ONLY $id",
                            {"id": rid},
                        )
                        items = (mrows[0].get("items") if mrows and mrows[0] else None) or []
                        ql = member.lower()
                        cands = []
                        seen: set[str] = set()
                        def _name_match(it: dict[str, Any]) -> bool:
                            for cand in (it.get("name"), it.get("english_name")):
                                s = str(cand or "").lower()
                                if s and (ql in s or s in ql):
                                    return True
                            return False
                        for item in items:
                            if not isinstance(item, dict):
                                continue
                            if str(item.get("kind") or "") not in {"method", "property", "constructor"}:
                                continue
                            item = _display_member(_plain(item))
                            n = str(item.get("name") or "")
                            nl = n.lower()
                            if _name_match(item):
                                k = f"{item.get('kind')}:{nl}"
                                if k in seen:
                                    continue
                                seen.add(k)
                                cands.append({
                                    "name": n,
                                    "english_name": item.get("english_name"),
                                    "kind": item.get("kind"),
                                    "syntax": item.get("syntax"),
                                    "id": str(item.get("id")) if item.get("id") is not None else None,
                                    "type_name": item.get("type_name"),
                                })
                        if not cands:
                            import difflib as _difflib
                            names = []
                            seen_n: set[str] = set()
                            for item in items:
                                if not isinstance(item, dict):
                                    continue
                                if str(item.get("kind") or "") not in {"method", "property", "constructor"}:
                                    continue
                                item = _display_member(_plain(item))
                                n = str(item.get("name") or "")
                                k = f"{item.get('kind')}:{n.lower()}"
                                if not n or k in seen_n:
                                    continue
                                seen_n.add(k)
                                names.append(item)
                            # Audit R196/§5 ('Array.Push' -> 'Установить' instead of
                            # 'Добавить'): common English container method names have
                            # well-known 1C equivalents; rank them above pure string
                            # similarity when no member matched by text.
                            _en_member_ru = {
                                'push': ('добавить',), 'append': ('добавить',),
                                'pop': ('удалить',), 'remove': ('удалить',),
                                'delete': ('удалить',), 'clear': ('очистить',),
                                'length': ('количество',), 'size': ('количество',),
                                'count': ('количество',), 'get': ('получить',),
                                'set': ('установить',), 'insert': ('вставить',),
                                'find': ('найти',), 'indexof': ('найти',),
                                'sort': ('сортировать',), 'reverse': ('обратить',),
                            }.get(ql, ())
                            def _sim(it: dict[str, Any]) -> float:
                                vals = [str(it.get('name') or '').lower(), str(it.get('english_name') or '').lower()]
                                base = max((_difflib.SequenceMatcher(None, ql, v).ratio() for v in vals if v), default=0.0)
                                if _en_member_ru and any(v in _en_member_ru for v in vals):
                                    base += 1.0
                                return base
                            scored = [(_sim(it), it) for it in names]
                            scored.sort(key=lambda x: -x[0])
                            for score, item in scored[:5]:
                                if score < 0.2:
                                    continue
                                cands.append({
                                    "name": item.get("name"),
                                    "english_name": item.get("english_name"),
                                    "kind": item.get("kind"),
                                    "syntax": item.get("syntax"),
                                    "id": str(item.get("id")) if item.get("id") is not None else None,
                                    "type_name": item.get("type_name"),
                                })
                        if cands:
                            miss["member_suggestions"] = cands[:10]
                            miss["suggestions"] = [c.get('name') for c in cands[:10] if c.get('name')]
                            miss["hint"] = (
                                f"Тип '{pr[0].get('name')}' найден, но "
                                + (f"член '{member}' не найден. " if member else "имя члена не указано. ")
                                + "Смотрите member_suggestions (связанные члены; проверьте kind)."
                            )
                            # Unambiguous member typo gets the same query_correction
                            # as search() (audit R120/F3).
                            _top_sim = scored[0][0] if scored else 0.0
                            _runner = scored[1][0] if len(scored) > 1 else 0.0
                            _top_name = cands[0].get("name") if cands else None
                            _full = f"{pr[0].get('name') or parent}.{_top_name}" if _top_name else ""
                            if _top_sim >= 0.75 and _runner < 0.70 and _full and self._find_object(_full):
                                miss["query_correction"] = {
                                    "from": name,
                                    "to": _full,
                                    "note": (
                                        f"Точного совпадения для '{name}' нет; проверьте '{_full}' "
                                        "в graph()/object()."
                                    ),
                                }
                                miss["hint"] += f" Возможно, вы имели в виду '{_full}' (см. query_correction)."
                    except Exception:
                        pass
                    # Mirror object()'s template hint (audit R115/N-5): a literal
                    # placeholder card exists for this owner, but graph() used to
                    # drop it and return only a generic miss.
                    try:
                        templates = self._template_cards(
                            pr[0].get("name") or parent
                        )
                        if templates:
                            tpl = templates[0]
                            tpl_name = str(tpl.get("name") or "")
                            kinds = [str(x.get("kind")) for x in templates if x.get("kind")]
                            tpl_kind = ", ".join(kinds) if kinds else None
                            miss["template_card"] = {
                                "name": tpl_name,
                                "kind": tpl_kind,
                                "literal_placeholder": True,
                            }
                            miss["hint"] = (
                                f"'{name}' не найдено: в справке у "
                                f"'{pr[0].get('name') or parent}' описаны только "
                                f"параметризованные формы с литеральным плейсхолдером, "
                                f"например graph('{tpl_name}'). Подставлять реальное "
                                f"имя (например 'Номенклатура') вместо плейсхолдера "
                                f"не нужно. Если нужен конкретный экземпляр прикладного "
                                f"объекта, его в платформенной справке нет."
                            )
                    except Exception:
                        pass
            # Audit R132/L-3: mirror object()'s property-vs-type explanation
            # when parent_found names a non-type object (e.g. 'РегистрНакопления'
            # is a property, while 'Остатки' belong to a type in that topic).
            _pf = miss.get("parent_found")
            if (
                _pf
                and str(_pf.get("kind") or "") != "type"
                and not miss.get("template_card")
                and "а не как тип" not in str(miss.get("hint") or "")
            ):
                miss["hint"] = (
                    str(miss.get("hint") or "").rstrip()
                    + f" Объект '{_pf.get('name')}' найден как {_pf.get('kind')}, "
                    "а не как тип; уточните тип-владелец через object()/search() "
                    "с полным именем 'Тип.Член'."
                )
            return self._mark_graph_gibberish(miss, name)
        # Bare ambiguous name (e.g. "Закрыть") must not silently pick a random owner.
        # Mirror object()/graph(path) ambiguity signal.
        identity_gap_auto = False
        if "." not in name and not name.startswith("card:") and not re.fullmatch(r"k[0-9a-f]{16}", name):
            alternatives, alternatives_total = _rank_candidates(rows, limit=50)
            full_rows = self._name_identity_rows(str(name or ""))
            _ks = {str(r.get("kind") or "") for r in rows}
            if _ks:
                _kinded = [r for r in full_rows if str(r.get("kind") or "") in _ks]
                if _kinded:
                    full_rows = _kinded
            if len(full_rows) > len(rows):
                _, alternatives_total = _rank_candidates(full_rows, limit=1)
            # R87 / fb-da9589d53e45: one unique TYPE name existing in several
            # versions under different canonical_ids (a version_of stitching
            # gap) is not an ownership ambiguity — object() resolves it to the
            # newest state; graph() must not demand a canonical_id the agent
            # has no way to know.
            if alternatives_total > 1:
                kinds = {str(it.get("kind") or "") for it in alternatives}
                names_l = {str(it.get("name") or "").lower() for it in alternatives}
                vers_sets = [
                    {str(v) for v in (it.get("versions") or []) if v}
                    for it in alternatives
                ]
                # fb-da9589d53e45 needs disjoint version spans: one name in
                # different versions is the gap; two cards in the SAME version
                # are a real collision and stay ambiguous (R70 test).
                disjoint = all(vers_sets) and not any(
                    a & b
                    for i, a in enumerate(vers_sets)
                    for b in vers_sets[i + 1:]
                )
                if kinds == {"type"} and len(names_l) == 1 and disjoint:
                    identity_gap_auto = True
                    rows = sorted(
                        rows,
                        key=lambda r: _version_key(
                            max((str(v) for v in (r.get("versions") or ["0"]) if v), default="0")
                        ),
                        reverse=True,
                    )
            if alternatives_total > 1 and not identity_gap_auto:
                try:
                    show_limit = max(1, min(int(limit), 50))
                except (TypeError, ValueError):
                    show_limit = 20
                shown = alternatives[:show_limit]
                _adv = _disambiguation_advice(shown)
                hint = (
                    f"Имя неоднозначно: {alternatives_total} владельцев. "
                    f"{_adv[0].upper()}{_adv[1:]}."
                )
                if alternatives_total > len(shown):
                    hint += f" Показано {len(shown)} из {alternatives_total} кандидатов (limit={show_limit})."
                return {
                    "found": False,
                    "ambiguous": True,
                    "name": name,
                    "direction": direction,
                    **({"relation": relation} if relation else {}),
                    "alternatives_total": alternatives_total,
                    "alternatives_order_by": "Сначала общие владельцы (тот же порядок, что в graph), затем шаблоны-владельцы (схлопнутые одноимённые 'Тип.<Имя>', count — сколько)",
                    "candidates": {"items": shown, "total": alternatives_total, "order_by": "сначала общие владельцы (в neighbors нет выбранного состояния)"},
                    "hint": hint,
                }
        record = RecordID("card", rows[0]["id"].split(":", 1)[1])
        edges: list[dict[str, Any]] = []
        seen_edges: set[str] = set()
        obj = _plain(rows[0])
        # Keep neighbors() object echo compact and consistent with object() (audit R37):
        # dedupe params, avoid leaking internal/noisy duplicates.
        if isinstance(obj.get("params"), list):
            obj["params"] = _dedup_params(obj["params"])
        if isinstance(obj.get("name"), str) and obj["name"].startswith("<"):
            obj = _display_member(obj)
        obj = {k: v for k, v in obj.items() if v is not None and v not in ("", [], {})}
        if relation and relation not in EDGE_LABELS:
            # A rejected relation is an error state: found must not stay true
            # (audit R50 / fb-7c65c1925b98). edges() applies the same rule
            # (unified contract, audit R51).
            return {
                "found": False,
                "object": obj,
                "edges": [],
                "direction": direction,
                "relation": relation,
                "error": f"Неизвестная связь '{relation}'",
                "available_relations": RELATION_TABLES,
                "hint": "Укажите relation из available_relations или уберите фильтр relation.",
            }
        tables = [relation] if relation in EDGE_LABELS else NEIGHBOR_TABLES
        for table in tables:
            for arrow, label in (("->", "out"), ("<-", "in")):
                if direction != "both" and direction != label:
                    continue
                try:
                    sql = (
                        f"SELECT {arrow}{table}{arrow}card.{{id, name, kind, version, canonical_id, syntax, type_name}} AS nodes "
                        f"FROM ONLY $id"
                    )
                    result = self._execute(sql, {"id": record})
                    nodes = (result[0].get("nodes") if result and result[0] else None) or []
                    for node in nodes:
                        if isinstance(node, dict) and node.get("name"):
                            plain = _display_member(_plain(node))
                            plain.pop("syntax", None)
                            plain.pop("type_name", None)
                            # Version states of one card share a canonical_id:
                            # collapse them so the agent sees one relation.
                            endpoint = plain.get("canonical_id") or plain.get("id")
                            ek = f"{table}|{label}|{endpoint}"
                            if ek in seen_edges:
                                continue
                            seen_edges.add(ek)
                            edges.append(
                                {
                                    "relation": table,
                                    "label": EDGE_LABELS.get(table, ("", ""))[0 if arrow == "<-" else 1],
                                    "direction": "in" if arrow == "<-" else "out",
                                    "object": plain,
                                }
                            )
                except Exception as exc:
                    log.debug("neighbors %s%s: %s", arrow, table, exc)
        # An empty direction x relation intersection is usually the wrong
        # side, not an edgeless object (audit R53 / fb-0c0a6fa6d6d7): probe
        # the other side of the same relation instead of staying silent.
        empty_hint = ""
        if relation and not edges:
            try:
                if direction == "out":
                    probe = self._execute(
                        f"SELECT <-{relation}<-card AS nodes FROM ONLY $id", {"id": record}
                    )
                    if (probe[0] if probe else None) and (probe[0] or {}).get("nodes"):
                        empty_hint = (
                            f"Для связи '{relation}' этот объект находится на in-стороне — "
                            "попробуйте direction='in'."
                        )
                    else:
                        empty_hint = (
                            f"У объекта нет связей '{relation}' в направлении 'out'; "
                            "проверьте direction='in'/'both' или уберите relation."
                        )
                elif direction == "in":
                    probe = self._execute(
                        f"SELECT ->{relation}->card AS nodes FROM ONLY $id", {"id": record}
                    )
                    if (probe[0] if probe else None) and (probe[0] or {}).get("nodes"):
                        empty_hint = (
                            f"Для связи '{relation}' этот объект находится на out-стороне — "
                            "попробуйте direction='out'."
                        )
                    else:
                        empty_hint = (
                            f"У объекта нет связей '{relation}' в направлении 'in'; "
                            "проверьте direction='out'/'both' или уберите relation."
                        )
                else:
                    empty_hint = (
                        f"У объекта нет связей '{relation}' ни в одном направлении; "
                        "проверьте имя объекта или уберите relation."
                    )
                    if relation == "version_of":
                        # Sparse 8.3.18->8.3.27 stitching makes an absent
                        # version_of chain ambiguous: say what else exists
                        # (audit R61 / fb-54dc8385edab).
                        gap = self._identity_gap(
                            obj.get("name"),
                            obj.get("kind"),
                            obj.get("type_name"),
                            obj.get("canonical_id"),
                            obj.get("versions")
                            or ([obj.get("version")] if obj.get("version") else []),
                        )
                        if gap:
                            empty_hint = (
                                f"Нет рёбер version_of, но карты с тем же именем "
                                f"'{obj.get('name')}' есть в "
                                f"{'версии' if len(gap['uncovered_same_name_versions']) == 1 else 'версиях'} "
                                f"{', '.join(gap['uncovered_same_name_versions'])} под "
                                "другими canonical_id — склейка личностей 8.3.18→8.3.27 "
                                "в корпусе неполная; см. маркер identity_gap в object()."
                            )
            except Exception as exc:  # pragma: no cover - diagnostics only
                log.debug("neighbors empty-side probe: %s", exc)
        result = {
            "found": True,
            "object": obj,
            "edges": edges[:limit],
            "total_edges": len(edges),
            "truncated": len(edges) > limit,
            # The traversal parameter has to be visible in every branch, or the
            # caller cannot tell both from in/out (audit R115/N-4).
            "direction": direction,
            # Audit R129/L-1: echo an applied relation filter, like direction.
            **({"relation": relation} if relation else {}),
        }
        if direction != "both":
            result["direction_note"] = (
                f"direction='{direction}' ограничил выборку рёбер; фактическое "
                "направление каждого ребра — в edges[].direction."
            )
        if empty_hint:
            result["hint"] = empty_hint
        if identity_gap_auto:
            result["identity_gap"] = True
            result["hint"] = (
                str(result.get("hint") or "")
                + " Имя существует в нескольких версиях под разными canonical_id"
                " (identity_gap): взято самое новое состояние; передайте"
                " canonical_id из object(), если нужна другая версия."
            ).strip()
        return result

    def similar(self, name: str, *, limit: int = 10) -> dict[str, Any]:
        rows = self._find_object(name)
        if not rows:
            probe = name.rsplit(".", 1)[-1] if "." in name else name
            probe_norm = (probe or '').lower().replace('ё', 'е').strip()
            _BSL_KEYWORDS = {
                'новый', 'new', 'если', 'if', 'тогда', 'then', 'иначе', 'else', 'иначеесли', 'elseif',
                'конецесли', 'endif', 'пока', 'while', 'для', 'for', 'каждого', 'каждой', 'из', 'in', 'по', 'цикл', 'do',
                'конеццикла', 'enddo', 'процедура', 'procedure', 'функция', 'function', 'конецпроцедуры',
                'endprocedure', 'конецфункции', 'endfunction', 'попытка', 'try', 'исключение', 'except',
                'конецпопытки', 'endtry', 'возврат', 'return', 'продолжить', 'continue', 'прервать', 'break',
                'и', 'или', 'не', 'and', 'or', 'not', 'истина', 'true', 'ложь', 'false', 'неопределено', 'undefined',
                'null', 'экспорт', 'export', 'знач', 'val', 'перем', 'var', 'выполнить', 'execute',
            }
            keyword_name = probe_norm in _BSL_KEYWORDS and '.' not in name
            _sim_sugg = [] if keyword_name else self._suggest(name)
            miss = {
                "name": name,
                "found": False,
                **({"suggestions": _sim_sugg} if _sim_sugg else {}),
                "hint": "Укажите точное имя объекта или Type.Member из результатов search(); также принимаются record/canonical ID.",
            }
            if not keyword_name:
                self._graph_dotted_typo(miss, name)
            self._graph_bare_typo(miss, name, _sim_sugg)
            if not miss.get("query_correction"):
                _lt = self._latin_typo_correction(name, "graph()")
                if _lt:
                    miss["query_correction"] = _lt
                    miss["suggestions"] = list(dict.fromkeys(
                        [_lt["to"]] + list(miss.get("suggestions") or [])
                    ))
            if keyword_name:
                miss["hint"] = (
                    f"'{name}' похоже на ключевое слово/оператор языка, а не на объект справки платформы. "
                    "Для конструктора используйте search('Новый <Тип>') или object('<Тип>'); для объектов — точное имя/Type.Member."
                )
            if not miss.get("suggestions") and not keyword_name:
                miss["hint"] += self._void_hint_suffix(name)
            return self._mark_graph_gibberish(miss, name)
        # Bare ambiguous name must not silently pick a random owner (audit R35):
        # mirror neighbors/object ambiguity contract.
        identity_gap_auto = False
        if "." not in name and not name.startswith("card:") and not re.fullmatch(r"k[0-9a-f]{16}", name):
            alternatives, alternatives_total = _rank_candidates(rows, limit=50)
            full_rows = self._name_identity_rows(str(name or ""))
            _ks = {str(r.get("kind") or "") for r in rows}
            if _ks:
                _kinded = [r for r in full_rows if str(r.get("kind") or "") in _ks]
                if _kinded:
                    full_rows = _kinded
            if len(full_rows) > len(rows):
                _, alternatives_total = _rank_candidates(full_rows, limit=1)
            # fb-da9589d53e45: same unique type name across an identity gap is
            # not ownership ambiguity (see neighbors).
            if alternatives_total > 1:
                kinds = {str(it.get("kind") or "") for it in alternatives}
                names_l = {str(it.get("name") or "").lower() for it in alternatives}
                vers_sets = [
                    {str(v) for v in (it.get("versions") or []) if v}
                    for it in alternatives
                ]
                # fb-da9589d53e45 needs disjoint version spans: one name in
                # different versions is the gap; two cards in the SAME version
                # are a real collision and stay ambiguous (R70 test).
                disjoint = all(vers_sets) and not any(
                    a & b
                    for i, a in enumerate(vers_sets)
                    for b in vers_sets[i + 1:]
                )
                if kinds == {"type"} and len(names_l) == 1 and disjoint:
                    identity_gap_auto = True
                    rows = sorted(
                        rows,
                        key=lambda r: _version_key(
                            max((str(v) for v in (r.get("versions") or ["0"]) if v), default="0")
                        ),
                        reverse=True,
                    )
            if alternatives_total > 1 and not identity_gap_auto:
                try:
                    show_limit = max(1, min(int(limit), 50))
                except (TypeError, ValueError):
                    show_limit = 10
                shown = alternatives[:show_limit]
                _adv = _disambiguation_advice(shown)
                hint = (
                    f"Имя неоднозначно: {alternatives_total} владельцев. "
                    f"{_adv[0].upper()}{_adv[1:]}."
                )
                if alternatives_total > len(shown):
                    hint += f" Показано {len(shown)} из {alternatives_total} кандидатов (limit={show_limit})."
                return {
                    "found": False,
                    "ambiguous": True,
                    "name": name,
                    "alternatives_total": alternatives_total,
                    "alternatives_order_by": "Сначала общие владельцы (тот же порядок, что в graph), затем шаблоны-владельцы (схлопнутые одноимённые 'Тип.<Имя>', count — сколько)",
                    "candidates": {"items": shown, "total": alternatives_total, "order_by": "сначала общие владельцы (в similar нет выбранного состояния)"},
                    "hint": hint,
                }
        card = rows[0]
        full = self._execute(
            "SELECT embedding FROM ONLY $id",
            {"id": RecordID("card", card["id"].split(":", 1)[1])},
        )
        vector = full[0].get("embedding") if full and full[0] else None
        if not vector:
            return {"found": True, "object": card, "similar": []}
        # Fixed candidate window (independent of the caller's limit) so total
        # is stable and does not masquerade as "only N similar cards exist"
        # (audit R120/F2).
        window = 150
        dense_rows = self._dense_rows("embedding", vector, limit=window)
        dense_hits: list[Hit] = []
        seen: set[str] = set()
        self_id = str(card.get("id") or "")
        self_canonical = str(card.get("canonical_id") or "")
        for row in dense_rows:
            rid = str(row.get("id"))
            if rid == self_id or rid in seen:
                continue
            seen.add(rid)
            distance = row.get("distance")
            if distance is None:
                continue
            score = 1.0 / (1.0 + float(distance))
            dense_hits.append(Hit(rid, score=score, sources={"dense_distance": float(distance), "dense_similarity": score}))
            if len(dense_hits) >= window:
                break
        grouped = self._group(dense_hits)
        filtered = []
        pool_total = 0
        self_name = str(card.get("name") or "")
        self_kind = str(card.get("kind") or "")
        excluded_same_name = 0
        # Canonical exclusion misses version_of stitching gaps: one real
        # object can carry several canonical_ids and then repeats inside the
        # neighbor list (audit R68 / fb-7c773f8528e1). A (name, kind) pair
        # gets exactly one slot — the best-ranked group.
        seen_name_kind: set[tuple[Any, Any]] = {(self_name, self_kind)}
        self_name_fold = self_name.lower().replace('ё', 'е')
        for g in grouped:
            if self_canonical and g.get('canonical_id') == self_canonical:
                continue
            nk = (g.get("name"), g.get("kind"))
            if nk in seen_name_kind:
                excluded_same_name += 1
                continue
            # Audit R149/O-6: a same-name card of another kind (e.g. the
            # constructor of the queried type) is the same object in another
            # personality, not a "similar" object; exclude it from the pool too.
            if str(g.get("name") or "").lower().replace('ё', 'е') == self_name_fold:
                excluded_same_name += 1
                continue
            seen_name_kind.add(nk)
            src = g.get("sources") or {}
            if "dense_similarity" in src:
                g["similarity"] = round(float(src["dense_similarity"]), 6)
            pool_total += 1
            filtered.append(g)
        # Count the whole eligible pool before slicing, so the agent sees
        # truncation honestly (audit R119/N-7).
        filtered = filtered[:limit]
        # Ranks from _group() refer to the pool before self-exclusion; without
        # renumbering, an agent sees ranks 2..N and no rank 1 (audit R46).
        for position, item in enumerate(filtered, 1):
            item["rank"] = position
        window_capped = len(dense_hits) >= window
        result = {
            "found": True, "object": card, "similar": filtered,
            "total": pool_total, "truncated": pool_total > len(filtered),
        }
        if window_capped:
            result["window_capped"] = True
        notes = []
        if result["truncated"]:
            notes.append(
                f"Показано {len(filtered)} из {pool_total} карточек в окне похожих "
                f"(limit={limit}); увеличьте limit, чтобы увидеть остальное."
            )
        if window_capped:
            notes.append(
                f"Окно оценено по {window} ближайшим векторам; полный пул похожих может быть больше."
            )
        if notes:
            result["note"] = " ".join(notes)
        if identity_gap_auto:
            result["identity_gap"] = True
            result["hint"] = (
                "Имя существует в нескольких версиях под разными canonical_id"
                " (identity_gap): за основу взято самое новое состояние; передайте"
                " canonical_id из object(), если нужна другая версия."
            )
        if excluded_same_name:
            result["excluded_same_name_states"] = excluded_same_name
            dup_note = (
                f"Исключено {excluded_same_name} "
                f"{_ru_plural(excluded_same_name, 'повтор', 'повтора', 'повторов')} "
                f"пары (name, kind) и самореференсных карточек с тем же именем, "
                "но другим kind (например конструктор запрошенного типа): "
                "обычно это несвязанные личности одного объекта из разрыва "
                "version_of (см. help://schema data_caveats) — один объект "
                "занимает одну строку соседей."
            )
            result["note"] = (str(result.get("note") or "") + " " + dup_note).strip()
        return result

    def path(self, source: str, target: str, *, max_depth: int = 4, direction: str = "both") -> dict[str, Any]:
        start_rows = self._find_object(source)
        end_rows = self._find_object(target)

        def _resolution(query: str, rows: list[dict[str, Any]]) -> dict[str, Any] | None:
            if not rows:
                return None
            name = str(rows[0].get("name") or "")
            return {"query": query, "name": name, "exact": name.lower() == query.lower()}

        resolution = {
            "source": _resolution(source, start_rows),
            "target": _resolution(target, end_rows),
        }
        auto_resolved = [
            role for role in ("source", "target")
            if resolution[role] and not resolution[role]["exact"]
        ]
        # A bare name like "Колонки" resolves to several owners. Choosing one
        # silently and then blaming max_depth misleads the agent (audit finding).
        def _candidates(query: str, rows: list[dict[str, Any]]) -> dict[str, Any]:
            if query.startswith("card:") or query.startswith("k") or "." in query:
                return {}
            items, total = _rank_candidates(rows, limit=50)
            if total <= 1:
                return {}
            return {
                "items": items,
                "total": total,
                "order_by": "сначала общие владельцы (в path нет выбранного состояния)",
            }

        ambiguous = {
            role: _candidates(query, rows)
            for role, query, rows in (("source", source, start_rows), ("target", target, end_rows))
        }
        ambiguous = {role: items for role, items in ambiguous.items() if items}
        auto_selected: dict[str, Any] = {}
        # If one end is ambiguous but the other is resolved, auto-select a candidate
        # that belongs to the resolved end (audit R21): avoids a useless round-trip
        # for the common "type -> its member/property" case.
        if len(ambiguous) == 1 and not [r for r in (("source", start_rows), ("target", end_rows)) if not r[1]]:
            amb_role = next(iter(ambiguous))
            other_role = "target" if amb_role == "source" else "source"
            other_rows = end_rows if other_role == "target" else start_rows
            other = other_rows[0] if other_rows else {}
            other_name = str(other.get("name") or "")
            items = (ambiguous[amb_role].get("items") or [])
            # Match by owner type_name == other resolved object name.
            matches = [it for it in items if str(it.get("type_name") or "") == other_name]
            if len(matches) == 1:
                chosen = matches[0]
                chosen_rows = self._find_object(str(chosen.get("id") or chosen.get("canonical_id") or chosen.get("name") or ""))
                picked = None
                for r in chosen_rows:
                    if str(r.get("id") or "") == str(chosen.get("id") or ""):
                        picked = r
                        break
                if picked is None and chosen_rows:
                    picked = chosen_rows[0]
                if picked is not None:
                    if amb_role == "source":
                        start_rows = [picked]
                    else:
                        end_rows = [picked]
                    auto_selected[amb_role] = {
                        "query": source if amb_role == "source" else target,
                        "selected": {k: picked.get(k) for k in ("id","name","kind","type_name","canonical_id","versions") if picked.get(k) is not None},
                        "reason": f"единственный кандидат, принадлежащий разрешённому концу '{other_name}'",
                    }
                    # The role name itself was ambiguous; auto-selection is contextual, not an exact name match.
                    if resolution.get(amb_role):
                        resolution[amb_role]["exact"] = False
                        resolution[amb_role]["ambiguous"] = True
                        resolution[amb_role]["auto_selected"] = True
                    ambiguous.pop(amb_role, None)
        missing_roles = [role for role, rows in (("source", start_rows), ("target", end_rows)) if not rows]
        if ambiguous or missing_roles:
            ambiguous_roles = sorted(ambiguous)
            # Schema invariant (audit R9/R20): a consumer may always read
            # candidates.source and candidates.target. A role that did not
            # resolve has total=0 (not "one empty candidate").
            for role in ("source", "target"):
                if role not in ambiguous:
                    role_rows = start_rows if role == "source" else end_rows
                    row = role_rows[0] if role_rows else {}
                    if row:
                        item = {
                            k: row.get(k)
                            for k in ("id", "name", "kind", "type_name", "english_name", "canonical_id", "versions")
                            if row.get(k) is not None
                        }
                        ambiguous[role] = {
                            "items": [item],
                            "total": 1,
                            "order_by": "однозначно",
                        }
                    else:
                        ambiguous[role] = {
                            "items": [],
                            "total": 0,
                            "order_by": "не найдено",
                            "not_found": True,
                        }
            # An ambiguous name is NOT an exact resolution to one card. Both
            # signals must agree (audit finding).
            for role in ambiguous_roles:
                if resolution.get(role):
                    resolution[role]["exact"] = False
                    resolution[role]["ambiguous"] = True
            queries = {"source": source, "target": target}
            detail_parts = []
            if missing_roles:
                detail_parts.append(
                    "не найден(ы): " + ", ".join(f"{role} '{queries[role]}'" for role in missing_roles)
                )
            if ambiguous_roles:
                detail_parts.append("; ".join(
                    f"{role} '{queries[role]}' → "
                    + ", ".join(
                        str(item.get("name"))
                        + (f" ({item.get('type_name')})" if item.get("type_name") else "")
                        for item in ambiguous[role]["items"][:5]
                    )
                    + (f" (всего {ambiguous[role]['total']})" if ambiguous[role]["total"] > 5 else "")
                    for role in ambiguous_roles
                ))
            hint = ""
            if missing_roles:
                hint += "Не найден(ы) конец(ы) пути: " + ", ".join(f"{role}='{queries[role]}'" for role in missing_roles) + ". "
            if ambiguous_roles:
                # Use the actual ambiguous name in the template (audit R22).
                example_name = next((str(ambiguous[r].get('items',[{}])[0].get('name') or queries.get(r) or 'Член') for r in ambiguous_roles if ambiguous.get(r)), 'Член')
                hint += (
                    f"Имя неоднозначно: {'; '.join(detail_parts[1:] if missing_roles else detail_parts)}. "
                    f"Уточните владельца ('Тип.{example_name}') или передайте card:/canonical ID из search()/object()."
                )
            else:
                hint += "Укажите точные имена/ID объектов из результатов search(); также принимаются card:/canonical ID."
            # A missing end without near names must explain its emptiness the
            # same way as neighbors()/similar() (audit R66 / fb-fdeb20987aeb).
            miss_suggestions = {
                role: (
                    [] if (start_rows if role == "source" else end_rows)
                    else self._suggest(str(queries[role]))
                )
                for role in ("source", "target")
                if not (start_rows if role == "source" else end_rows)
            }
            for role in missing_roles:
                if not miss_suggestions[role]:
                    _void = self._void_hint_suffix(str(queries[role]))
                    # R93 / fb-de32b73e87e8: both ends missing must not paste
                    # the identical zero-hint twice.
                    if _void not in hint:
                        hint += _void
            result: dict[str, Any] = {
                "found": False,
                "ambiguous": bool(ambiguous_roles),
                "candidates": ambiguous,
                "resolved": resolution,
                "auto_resolved": auto_resolved,
                **(
                    # Audit R139/N-2: suggestions is always a flat array of
                    # names across search/object/graph; roles stay in hint and
                    # missing_roles, never in a role-keyed dict here.
                    {
                        "suggestions": list(dict.fromkeys(
                            s for role in ("source", "target")
                            for s in (miss_suggestions.get(role) or [])
                        ))
                    }
                    if any(miss_suggestions.values()) else {}
                ),
                "hint": hint.strip(),
                # Traversal params are echoed in every path branch (audit R115/N-4).
                "direction": direction,
                "max_depth": max_depth,
            }
            if missing_roles:
                result["missing_roles"] = missing_roles
            # Audit R133/F-1: a mistyped 'Тип.Член' gets the same full-path
            # correction in path() as in neighbors()/similar().
            for _role in missing_roles:
                if "." in str(queries[_role]):
                    self._graph_dotted_typo(result, str(queries[_role]), role=_role)
                    if result.get("query_correction"):
                        break
            # Audit R127/F-1: graph() promises query_correction for an
            # unambiguous bare-name typo ('Масссив' -> 'Массив'); path() must
            # honour it for a missing end too, so the agent does not need a
            # separate neighbors()/object() round-trip to learn the spelling.
            _corr_by_role = {
                role: cand
                for role in missing_roles
                if (cand := self._graph_bare_typo_candidate(
                    str(queries[role]), miss_suggestions.get(role) or []
                ))
            }
            if _corr_by_role:
                _first_role = next(iter(_corr_by_role))
                _first_cand = _corr_by_role[_first_role]
                result["query_correction"] = {
                    "from": queries[_first_role],
                    "to": _first_cand,
                    "role": _first_role,
                    "note": (
                        f"Точного совпадения для '{queries[_first_role]}' нет; "
                        f"для конца пути {_first_role} проверьте '{_first_cand}' "
                        "в graph()/object()."
                    ),
                }
                _, _near_l4 = self._graph_close_candidates(
                    str(queries[_first_role]), miss_suggestions.get(_first_role) or []
                )
                if _near_l4:
                    result["query_correction"]["rejected_close_candidates"] = _near_l4[:4]
                # Audit R170/N-11: when both ends have an unambiguous typo,
                # the second role stays machine-readable too (hint is not enough).
                _extra = [
                    {
                        "from": queries[role],
                        "to": cand,
                        "role": role,
                        "note": (
                            f"Точного совпадения для '{queries[role]}' нет; "
                            f"для конца пути {role} проверьте '{cand}' "
                            "в graph()/object()."
                        ),
                    }
                    for role, cand in _corr_by_role.items()
                    if role != _first_role
                ]
                if _extra:
                    result["other_query_corrections"] = _extra
                _advice = ", ".join(
                    f"'{cand}' для {role}" for role, cand in _corr_by_role.items()
                )
                result["hint"] = (
                    str(result.get("hint") or "")
                    + f" Возможно, вы имели в виду {_advice} (см. query_correction)."
                ).strip()
            else:
                # Audit R154/N-4: Latin-layout typo of an endpoint ('Masyive')
                # gets the same unambiguous correction as a Russian typo.
                _lt_all = [
                    (role, _lt)
                    for role in missing_roles
                    if (_lt := self._latin_typo_correction(str(queries[role]), "graph()/object()"))
                ]
                for role, _lt in _lt_all:
                    _entry = {**_lt, "role": role}
                    if not result.get("query_correction"):
                        result["query_correction"] = _entry
                    else:
                        result.setdefault("other_query_corrections", []).append(_entry)
                    result["hint"] = (
                        str(result.get("hint") or "")
                        + f" Возможно, вы имели в виду '{_lt['to']}' для {role} "
                        "(см. query_correction)."
                    ).strip()
                # Audit R128/N-6: an ambiguous near name is not a
                # query_correction, but the closest candidates still belong
                # in hint instead of forcing a separate neighbors()/object().
                _amb_advice = [
                    f"'{(miss_suggestions.get(role) or [])[0]}' для {role}"
                    for role in missing_roles
                    if miss_suggestions.get(role)
                ]
                if _amb_advice and not result.get("query_correction"):
                    result["hint"] = (
                        str(result.get("hint") or "")
                        + " Ближайшие кандидаты (точного совпадения нет; уточните "
                        "'Тип.Член' или передайте card:/canonical ID): "
                        + ", ".join(_amb_advice)
                        + "."
                    ).strip()
            if direction != "both":
                result["direction_note"] = (
                    f"direction='{direction}' был передан, но путь не строился: "
                    "один или оба конца не найдены/неоднозначны."
                )
            if any(str(role_query).count(".") >= 2 for role_query in (source, target)):
                result["hint"] += (
                    " Пути из трёх сегментов ('Тип.Коллекция.Член') не поддерживаются: "
                    "сначала object('Тип.Коллекция'), затем graph(mode='path', "
                    "source='Коллекция', target=...)."
                )
            self._mark_graph_gibberish(result, f"{source} {target}")
            # Member suggestions for Type.Member misses (same UX as object()).
            for role, rname, rows in (("source", source, start_rows), ("target", target, end_rows)):
                if rows or "." not in rname:
                    continue
                parent, member = rname.rsplit(".", 1)
                pr = self._find_object(parent)
                if not pr:
                    continue
                result.setdefault("parent_found", {})[role] = {
                    "name": pr[0].get("name"),
                    "kind": pr[0].get("kind"),
                    "id": str(pr[0].get("id")) if pr[0].get("id") is not None else None,
                }
                try:
                    rid = RecordID("card", pr[0]["id"].split(":", 1)[1])
                    mrows = self._execute(
                        "SELECT ->?->card.{name, english_name, kind, syntax, id, type_name} AS items FROM ONLY $id",
                        {"id": rid},
                    )
                    items = (mrows[0].get("items") if mrows and mrows[0] else None) or []
                    ql = member.lower()
                    cands = []
                    seen: set[str] = set()
                    for item in items:
                        if not isinstance(item, dict):
                            continue
                        nm = str(item.get("name") or "")
                        en = str(item.get("english_name") or "")
                        key = (nm or en).lower()
                        if not key or key in seen:
                            continue
                        seen.add(key)
                        import difflib as _difflib
                        score = max(
                            _difflib.SequenceMatcher(None, ql, nm.lower()).ratio() if nm else 0.0,
                            _difflib.SequenceMatcher(None, ql, en.lower()).ratio() if en else 0.0,
                        )
                        cands.append((score, item))
                    cands.sort(key=lambda p: (-p[0], p[1].get("name") or ""))
                    good = [(s,it) for s,it in cands if s >= 0.2]
                    if good:
                        result.setdefault("member_suggestions", {})[role] = [
                            {"name": it.get("name"), "english_name": it.get("english_name"), "kind": it.get("kind"), "id": str(it.get("id")) if it.get("id") is not None else None}
                            for _, it in good[:10]
                        ]
                except Exception:
                    pass
            if auto_resolved:
                detail = "; ".join(f"{role}: '{resolution[role]['query']}' → '{resolution[role]['name']}'" for role in auto_resolved)
                result["hint"] += f" Обратите внимание на неявную резолюцию: {detail}."
            if auto_selected:
                result["auto_selected"] = auto_selected
            # Do not expose a concrete card as resolved source/target when that end is ambiguous:
            # it looks like a chosen path endpoint. Candidates already contain the options.
            if start_rows and "source" not in ambiguous_roles:
                result["source"] = {k: start_rows[0].get(k) for k in ('id','name','kind','type_name','canonical_id','versions') if start_rows[0].get(k) is not None}
            elif "source" in ambiguous_roles:
                result["source"] = {"name": source, "ambiguous": True, "candidates_total": ambiguous.get("source", {}).get("total")}
            if end_rows and "target" not in ambiguous_roles:
                result["target"] = {k: end_rows[0].get(k) for k in ('id','name','kind','type_name','canonical_id','versions') if end_rows[0].get(k) is not None}
            elif "target" in ambiguous_roles:
                result["target"] = {"name": target, "ambiguous": True, "candidates_total": ambiguous.get("target", {}).get("total")}
            return result
        if not start_rows or not end_rows:
            missing_roles = [role for role, rows in (("source", start_rows), ("target", end_rows)) if not rows]
            miss: dict[str, Any] = {
                "found": False,
                "resolved": resolution,
                "auto_resolved": auto_resolved,
                "auto_selected": auto_selected,
                # Flat array for generic consumers (audit R139/N-2);
                # missing_roles tells which end produced the candidates.
                "suggestions": list(dict.fromkeys(
                    ([] if start_rows else self._suggest(source))
                    + ([] if end_rows else self._suggest(target))
                )),
                "missing_roles": missing_roles,
                "candidates": {
                    role: (
                        {"items": [], "total": 0, "order_by": "не найдено", "not_found": True}
                        if not rows
                        else {
                            "items": [{
                                k: rows[0].get(k)
                                for k in ("id", "name", "kind", "type_name", "english_name", "canonical_id", "versions")
                                if rows[0].get(k) is not None
                            }],
                            "total": 1,
                            "order_by": "однозначно",
                        }
                    )
                    for role, rows in (("source", start_rows), ("target", end_rows))
                },
                "hint": "Укажите точные имена/ID объектов из результатов search(); также принимаются card:/canonical ID.",
            }
            if missing_roles:
                miss["missing_roles"] = missing_roles
                names = ", ".join(f"{role}='{source if role=='source' else target}'" for role in missing_roles)
                miss["hint"] = f"Конец пути не найден: {names}. " + miss["hint"]
            if any(str(role_query).count(".") >= 2 for role_query in (source, target)):
                miss["hint"] += (
                    " Пути из трёх сегментов ('Тип.Коллекция.Член') не поддерживаются: "
                    "сначала object('Тип.Коллекция'), затем graph(mode='path', "
                    "source='Коллекция', target=...)."
                )
            if start_rows:
                miss["source"] = {k: start_rows[0].get(k) for k in ('id','name','kind','type_name','canonical_id','versions') if start_rows[0].get(k) is not None}
            if end_rows:
                miss["target"] = {k: end_rows[0].get(k) for k in ('id','name','kind','type_name','canonical_id','versions') if end_rows[0].get(k) is not None}
            if auto_resolved:
                detail = "; ".join(f"{role}: '{resolution[role]['query']}' → '{resolution[role]['name']}'" for role in auto_resolved)
                miss["hint"] += f" Обратите внимание на неявную резолюцию: {detail}."
            # Echo traversal params on miss branches too (audit R115/N-4).
            miss["direction"] = direction
            miss["max_depth"] = max_depth
            if direction != "both":
                miss["direction_note"] = (
                    f"direction='{direction}' был передан, но путь не строился: "
                    "один или оба конца не найдены/неоднозначны."
                )
            # Add member suggestions for Type.Member misses (same UX as object()).
            for role, rname, rows in (("source", source, start_rows), ("target", target, end_rows)):
                if rows or "." not in rname:
                    continue
                parent, member = rname.rsplit(".", 1)
                pr = self._find_object(parent)
                if not pr:
                    continue
                miss.setdefault("parent_found", {})[role] = {
                    "name": pr[0].get("name"),
                    "kind": pr[0].get("kind"),
                    "id": str(pr[0].get("id")) if pr[0].get("id") is not None else None,
                }
                try:
                    rid = RecordID("card", pr[0]["id"].split(":", 1)[1])
                    mrows = self._execute(
                        "SELECT ->?->card.{name, english_name, kind, syntax, id, type_name} AS items FROM ONLY $id",
                        {"id": rid},
                    )
                    items = (mrows[0].get("items") if mrows and mrows[0] else None) or []
                    ql = member.lower()
                    cands = []
                    seen: set[str] = set()

                    def _name_match(it: dict[str, Any], _ql: str = ql) -> bool:
                        for cand in (it.get("name"), it.get("english_name")):
                            s = str(cand or "").lower()
                            if s and (_ql in s or s in _ql):
                                return True
                        return False

                    for item in items:
                        if not isinstance(item, dict):
                            continue
                        n = str(item.get("name") or "")
                        nl = n.lower()
                        if _name_match(item):
                            k = f"{item.get('kind')}:{nl}"
                            if k in seen:
                                continue
                            seen.add(k)
                            cands.append({
                                "name": n,
                                "english_name": item.get("english_name"),
                                "kind": item.get("kind"),
                                "syntax": item.get("syntax"),
                                "id": str(item.get("id")) if item.get("id") is not None else None,
                                "type_name": item.get("type_name"),
                            })
                    if not cands:
                        import difflib as _difflib
                        names = []
                        seen_n: set[str] = set()
                        for item in items:
                            if not isinstance(item, dict):
                                continue
                            if str(item.get("kind") or "") not in {"method", "property", "constructor"}:
                                continue
                            item = _display_member(_plain(item))
                            n = str(item.get("name") or "")
                            k = f"{item.get('kind')}:{n.lower()}"
                            if not n or k in seen_n:
                                continue
                            seen_n.add(k)
                            names.append(item)

                        def _sim(it: dict[str, Any], _ql: str = ql) -> float:
                            vals = [str(it.get('name') or '').lower(), str(it.get('english_name') or '').lower()]
                            return max((_difflib.SequenceMatcher(None, _ql, v).ratio() for v in vals if v), default=0.0)

                        scored = [(_sim(it), it) for it in names]
                        scored.sort(key=lambda x: -x[0])
                        for score, item in scored[:5]:
                            if score < 0.2:
                                continue
                            cands.append({
                                "name": item.get("name"),
                                "english_name": item.get("english_name"),
                                "kind": item.get("kind"),
                                "syntax": item.get("syntax"),
                                "id": str(item.get("id")) if item.get("id") is not None else None,
                                "type_name": item.get("type_name"),
                            })
                    if cands:
                        miss.setdefault("member_suggestions", {})[role] = cands[:10]
                        # keep root suggestions but add explicit member suggestions
                        miss.setdefault('member_suggestions_names', {})[role] = [c.get('name') for c in cands[:10] if c.get('name')]
                        miss["hint"] = (
                            f"Тип '{pr[0].get('name')}' найден, но "
                            + (f"член '{member}' не найден. " if member else "имя члена не указано. ")
                            + "Смотрите member_suggestions (связанные члены; проверьте kind)."
                        )
                except Exception:
                    pass
            return miss
        t_start_path = time.perf_counter()
        start, goal = start_rows[0]["id"], end_rows[0]["id"]

        def _compact_node(row):
            row = _display_member(row)
            return {k: row.get(k) for k in ("id","name","kind","type_name","english_name","canonical_id","versions") if row.get(k) is not None}

        if start == goal:
            ret = {
                "found": True, "path": [_compact_node(start_rows[0])], "edges": [], "length": 0,
                "resolved": resolution, "auto_resolved": auto_resolved,
                "direction": direction,
                "max_depth": max_depth,
                "took_ms": round((time.perf_counter() - t_start_path) * 1000, 1),
            }
            ret["note"] = (
                f"Источник и цель совпадают ('{source}'), поэтому путь нулевой длины: "
                "edges пуст, обход не требовался."
            )
            if direction != "both":
                ret["direction_note"] = (
                    f"direction='{direction}' передан, но source и target — один и тот же объект; "
                    "обход не выполнялся. Фактического перехода нет (edges пуст)."
                )
            if auto_selected:
                ret["auto_selected"] = auto_selected
            return ret
        t_path = time.perf_counter()
        # Bidirectional lockstep BFS (audit R104 / H1): plain forward BFS
        # expanded 25k+ cards on a hub→hub max_depth=4 path (~13 s). Meeting
        # in the middle keeps both frontiers small; edge direction/label
        # semantics match the forward traversal exactly.
        invert_dir = {"in": "out", "out": "in", "both": "both"}[direction]

        def _edges_of(node: str, dir_spec: str):
            try:
                adj = self._adjacent_edges(node, direction=dir_spec)
            except TypeError:
                # Compatibility with single-argument test doubles.
                adj = self._adjacent_edges(node)
            for edge_info in adj:
                if len(edge_info) == 3:
                    yield edge_info
                else:
                    yield (edge_info[0], edge_info[1], "->")

        def _expand(frontier, visited, parent, dist, dir_spec):
            # Batched frontier lookup: identical edge semantics, 20 queries per
            # chunk instead of 20 per node (audit R165/N-5).
            try:
                adj_by_node = self._adjacent_edges_many(frontier, direction=dir_spec)
            except TypeError:
                adj_by_node = {node: list(_edges_of(node, dir_spec)) for node in frontier}
            def _triples(items):
                for item in items:
                    if len(item) == 3:
                        yield item
                    else:
                        yield (item[0], item[1], "->")

            adj_by_node = {node: list(_triples(items)) for node, items in adj_by_node.items()}
            fresh = []
            for node in frontier:
                for neighbor, _, _ in adj_by_node.get(node, ()):
                    if neighbor not in visited and neighbor not in parent and neighbor not in fresh:
                        fresh.append(neighbor)
            # Card rows are needed only for nodes on the final path. Loading
            # every fresh frontier card here paid ~1.5 s on hub frontiers
            # (audit R165/N-5), so the batch load is deferred until meet.
            next_frontier = []
            for node in frontier:
                for neighbor, rel, arrow in adj_by_node.get(node, ()):
                    if neighbor in visited or neighbor in parent:
                        continue
                    parent[neighbor] = (node, rel, arrow, None)
                    dist[neighbor] = dist[node] + 1
                    next_frontier.append(neighbor)
            return next_frontier

        f_parent: dict[str, tuple] = {start: (None, None, None, start_rows[0])}
        b_parent: dict[str, tuple] = {goal: (None, None, None, end_rows[0])}
        f_dist = {start: 0}
        b_dist = {goal: 0}
        f_seen: set[str] = {start}
        b_seen: set[str] = {goal}
        f_frontier = [start]
        b_frontier = [goal]
        meet = None
        # R110/N2: max_depth is the TOTAL path length, not per-side depth.
        # Split the budget between the two BFS frontiers so every accepted
        # meeting satisfies f_dist[n] + b_dist[n] <= max_depth (a lockstep
        # 2*max_depth expansion let max_depth=1 return 2-edge paths).
        f_expanded = b_expanded = 0
        for _level in range(1, max_depth + 1):
            f_frontier = _expand(f_frontier, f_seen, f_parent, f_dist, direction)
            f_expanded += 1
            overlap = [n for n in f_frontier if n in b_parent and f_dist[n] + b_dist[n] <= max_depth]
            if overlap:
                meet = min(overlap, key=lambda n: f_dist[n] + b_dist[n])
                break
            f_seen.update(f_frontier)
            b_budget = max_depth - f_expanded
            if b_expanded < b_budget:
                b_frontier = _expand(b_frontier, b_seen, b_parent, b_dist, invert_dir)
                b_expanded += 1
                overlap = [n for n in b_frontier if n in f_parent and f_dist[n] + b_dist[n] <= max_depth]
                if overlap:
                    meet = min(overlap, key=lambda n: f_dist[n] + b_dist[n])
                    break
                b_seen.update(b_frontier)
            if not f_frontier or (b_expanded < b_budget and not b_frontier):
                break
        if meet is not None:
            # Batch-load only the cards that actually form the answer path.
            path_ids: list[str] = []
            cur = meet
            while cur is not None:
                path_ids.append(cur)
                cur = f_parent[cur][0]
            cur = meet
            while cur != goal:
                nxt = b_parent[cur][0]
                path_ids.append(cur)
                cur = nxt
            path_rows = self._load_cards(path_ids)
            f_parent = {
                k: (p, rel, arrow, (path_rows.get(k) if row is None else row))
                for k, (p, rel, arrow, row) in f_parent.items()
            }
            b_parent = {
                k: (p, rel, arrow, (path_rows.get(k) if row is None else row))
                for k, (p, rel, arrow, row) in b_parent.items()
            }
            f_nodes: list[dict[str, Any]] = []
            f_edges: list[dict[str, Any]] = []
            cur = meet
            while cur is not None:
                parent, rel, arrow, row = f_parent[cur]
                if parent is not None:
                    f_edges.append({
                        "from": parent if arrow == "->" else cur,
                        "to": cur if arrow == "->" else parent,
                        "relation": rel,
                        "direction": "out" if arrow == "->" else "in",
                        "label": EDGE_LABELS.get(rel, ("", ""))[0 if arrow == "<-" else 1],
                    })
                f_nodes.append(row)
                cur = parent
            f_nodes.reverse()
            f_edges.reverse()
            b_nodes: list[dict[str, Any]] = []
            b_edges: list[dict[str, Any]] = []
            cur = meet
            while cur != goal:
                nxt, rel, arrow, row = b_parent[cur]
                # arrow is relative to the backward step: '->' means raw cur→nxt
                # (forward step nxt→cur via 'in'), '<-' means raw nxt→cur ('out').
                b_edges.append({
                    "from": nxt,
                    "to": cur,
                    "relation": rel,
                    "direction": "in" if arrow == "->" else "out",
                    "label": EDGE_LABELS.get(rel, ("", ""))[0 if arrow == "->" else 1],
                })
                b_nodes.append(row)
                cur = nxt
            b_nodes.append(end_rows[0])
            nodes = f_nodes + b_nodes[1:]
            # Audit R140/L-1: path edges carry bare record IDs; add end names
            # from the path nodes so an agent can read an edge without a
            # separate object() call for each end.
            _node_names = {
                str(_compact_node(n).get("id")): _compact_node(n).get("name")
                for n in nodes
            }
            for _edge in [*f_edges, *b_edges]:
                _fn = _node_names.get(str(_edge.get("from")))
                _tn = _node_names.get(str(_edge.get("to")))
                if _fn is not None:
                    _edge["from_name"] = _fn
                if _tn is not None:
                    _edge["to_name"] = _tn
            ret = {
                "found": True,
                "path": [_compact_node(n) for n in nodes],
                "edges": [*f_edges, *b_edges],
                "length": len(f_edges) + len(b_edges),
                "resolved": resolution,
                "auto_resolved": auto_resolved,
                # The traversal parameters must be visible on the success
                # path too, or direction looks ignored (audit R67).
                "direction": direction,
                "max_depth": max_depth,
                "took_ms": round((time.perf_counter() - t_path) * 1000, 1),
            }
            if direction != "both":
                ret["direction_note"] = (
                    f"direction='{direction}' применён к каждому шагу "
                    "обхода от source; фактическое направление каждого "
                    "перехода — в edges[].direction."
                )
            if auto_selected:
                ret["auto_selected"] = auto_selected
            return ret
        ret = {
            "found": False, "source": _compact_node(start_rows[0]), "target": _compact_node(end_rows[0]),
            "resolved": resolution, "auto_resolved": auto_resolved,
            "direction": direction, "max_depth": max_depth,
            "took_ms": round((time.perf_counter() - t_path) * 1000, 1),
            "hint": (
                f"Путь от '{source}' к '{target}' не найден при direction='{direction}', max_depth={max_depth}. "
                + (
                    (
                        "Попробуйте direction='both' (учтены и входящие, и исходящие "
                        "связи) или увеличьте max_depth. Направленный обход теряет "
                        "путь, если связь ведёт в обходимую вершину."
                        if max_depth < 8
                        else "Попробуйте direction='both' (учтены и входящие, и "
                        "исходящие связи): max_depth уже максимален (8). "
                        "Направленный обход теряет путь, если связь ведёт в "
                        "обходимую вершину."
                    )
                    if direction != "both"
                    else (
                        f"direction уже 'both' — остается только увеличить max_depth "
                        f"(сейчас {max_depth}, максимум 8)."
                        if max_depth < 8
                        else "direction уже 'both', max_depth=8 — предельный охват: путь "
                        "либо длиннее 8 рёбер, либо связей между вершинами нет."
                    )
                )
            ),
        }
        if direction != "both":
            ret["direction_note"] = (
                f"direction='{direction}' применён к обходу от source; путь не найден. "
                "Фактическое направление каждого перехода было бы в edges[].direction."
            )
        if auto_selected:
            ret["auto_selected"] = auto_selected
        return ret

    def _adjacent(self, record: str) -> list[str]:
        return [n for n, _, _ in self._adjacent_edges(record)]

    def _adjacent_edges_many(
        self, records: list[str], *, direction: str = "both"
    ) -> dict[str, list[tuple[str, str, str]]]:
        """Batched counterpart of _adjacent_edges for one BFS frontier.

        The single-node version issues 2*len(RELATION_TABLES) queries per node;
        on a hub frontier that is thousands of round-trips (audit R165/N-5:
        path(max_depth=8) ~2 s). One query per relation/direction over the
        whole chunk returns identical (neighbor, relation, arrow) triples.
        """
        out: dict[str, list[tuple[str, str, str]]] = {r: [] for r in records}
        if not records:
            return out
        for start in range(0, len(records), 200):
            chunk = records[start : start + 200]
            rids = [RecordID("card", r.split(":", 1)[1]) for r in chunk]
            by_rid = {str(rid): r for rid, r in zip(rids, chunk, strict=True)}
            for table in RELATION_TABLES:
                for arrow in ("->", "<-"):
                    if direction != "both" and direction != ("out" if arrow == "->" else "in"):
                        continue
                    try:
                        result = self._execute(
                            f"SELECT id, {arrow}{table}{arrow}card AS nodes FROM $ids",
                            {"ids": rids},
                        )
                        rows = result[0] if result else []
                    except Exception as exc:
                        log.debug("adjacent batch %s%s: %s", arrow, table, exc)
                        continue
                    for row in rows or []:
                        if not isinstance(row, dict):
                            continue
                        node = by_rid.get(str(row.get("id")))
                        if node is None:
                            continue
                        items = row.get("nodes")
                        if not isinstance(items, list):
                            items = [items]
                        for item in items:
                            if isinstance(item, RecordID):
                                out[node].append((str(item), table, arrow))
        return out

    def _adjacent_edges(self, record: str, *, direction: str = "both") -> list[tuple[str, str, str]]:
        """Return (neighbor, relation, arrow) triples; arrow is '->' or '<-'.

        direction='out' uses only outgoing edges, 'in' only incoming, 'both'
        (path default) considers both so a path is not silently missed just
        because the relation points toward the target (audit R42).
        """
        rid = RecordID("card", record.split(":", 1)[1])
        found: list[tuple[str, str, str]] = []
        for table in RELATION_TABLES:
            for arrow in ("->", "<-"):
                if direction != "both" and direction != ("out" if arrow == "->" else "in"):
                    continue
                try:
                    result = self._execute(
                        f"SELECT {arrow}{table}{arrow}card AS nodes FROM ONLY $id", {"id": rid}
                    )
                    row = result[0] if result and result[0] else {}
                    for item in (row.get("nodes") if isinstance(row, dict) else None) or []:
                        if isinstance(item, RecordID):
                            found.append((str(item), table, arrow))
                except Exception as exc:
                    log.debug("adjacent %s%s: %s", arrow, table, exc)
        return found

    def edges(self, query: str, *, limit: int = 20, relation: str | None = None) -> dict[str, Any]:
        """Search relations as sentences: "what returns a ValueTable"."""
        def _tokens(text: str) -> list[str]:
            stop = {
                'что','как','где','когда','какой','какая','какие','который','которая','которые',
                'для','или','это','его','её','они','она','оно','при','если','чем','чего','куда',
                'the','a','an','of','to','in','for','and','or','is','are','be','how','what','which','that','with'
            }
            out = []
            for tok in re.findall(r"[A-Za-zА-Яа-яЁё0-9_]+", (text or '').lower().replace('ё','е')):
                if len(tok) < 2 or tok in stop:
                    continue
                out.append(tok)
            # unique preserving order
            seen: set[str] = set()
            uniq: list[str] = []
            for t in out:
                if t in seen:
                    continue
                seen.add(t)
                uniq.append(t)
            return uniq

        if relation and relation not in EDGE_LABELS:
            # Unified contract with neighbors(): an unknown relation is an
            # argument error, not a silent full scan (audit R51 / fb-da3b33c6a2c8).
            return {
                "query": query,
                "relation": relation,
                "edges": [],
                "total_edges": 0,
                "found": False,
                "error": f"Неизвестная связь '{relation}'",
                "available_relations": RELATION_TABLES,
                "hint": "Уберите relation для поиска по всем связям или возьмите имя из available_relations.",
            }
        cache_key = (str(query or ""), int(limit), str(relation or ""))
        t_edges = time.perf_counter()
        with self._cache_lock:
            cached = self._edges_cache.get(cache_key)
        if cached is not None:
            out = copy.deepcopy(cached)
            out["served_from_cache"] = True
            out["took_ms"] = round((time.perf_counter() - t_edges) * 1000, 3)
            out.setdefault("cache_note", "Ответ отдан из кеша graph.edges; took_ms отражает время этого вызова (обращение к кешу), а не исходный обход.")
            return out
        tables = [relation] if relation in EDGE_LABELS else RELATION_TABLES
        found: list[dict[str, Any]] = []
        scanned: list[str] = []
        errors: list[str] = []
        probes = []
        q = (query or '').strip()
        if q:
            probes.append(q)
        toks = _tokens(q)
        # Morphological stems for Russian inflections: "таблицу значений" must
        # match endpoint names like "ТаблицаЗначений" and "возвращает" edge texts.
        def _stem(tok: str) -> str:
            t = tok.lower().replace('ё', 'е')
            if t.startswith('таблиц'):
                return 'таблиц'
            if t.startswith('значен'):
                return 'значен'
            if t.startswith('возвращ'):
                return 'возвращ'
            if t.startswith('рекорд') or t.startswith('запис'):
                return t[:5]
            return t
        # "таблицу значений" is stored as the compound card name "ТаблицаЗначений".
        if 'таблиц' in {_stem(t) for t in toks} and 'значен' in {_stem(t) for t in toks}:
            probes.append("ТаблицаЗначений")
        # English prose ('returns ValueTable') almost never matches Russian edge
        # texts, so version_of prose won the top (audit R104 / M5). Translate the
        # relation verb + topic nouns into Russian probes as well.
        if q.isascii() and q:
            _en_rel_verbs = {
                'return': 'возвращает', 'returns': 'возвращает', 'returned': 'возвращает',
                'contain': 'содержит', 'contains': 'содержит', 'use': 'использует',
                'uses': 'использует', 'get': 'получает', 'gets': 'получает',
                'has': 'имеет', 'have': 'имеет', 'create': 'создает', 'creates': 'создает',
                'accept': 'принимает', 'accepts': 'принимает', 'store': 'хранит', 'stores': 'хранит',
            }
            verb = next((ru for en, ru in _en_rel_verbs.items() if re.search(rf"\b{en}\b", q.lower())), '')
            en_topics = [
                w for w in re.findall(r"[A-Za-z]{3,}", q)
                if w.lower() not in _EN_STOPWORDS and w.lower() not in _EN_VERB_WORDS
            ]
            ru_topics: list[str] = []
            for w in en_topics:
                for p in (re.findall(r"[A-Z][a-z]+|[a-z]{3,}", w) or [w]):
                    ru = _EN_TOPIC_TRANSLATIONS.get(p.lower())
                    if ru and ru not in ru_topics:
                        ru_topics.append(ru)
            if verb and ru_topics:
                probes.append(f"{verb} {' '.join(ru_topics)}")
                probes.append(f"{verb} {''.join(part.title() for part in ru_topics)}")
                if len(ru_topics) > 1:
                    probes.append(f"{verb} {' '.join(reversed(ru_topics))}")
                    probes.append(f"{verb} {''.join(part.title() for part in reversed(ru_topics))}")
        # Try focused probes: nouns/names first, then shorter phrase.
        if toks:
            focused = " ".join(toks[:6])
            if focused and focused.lower() != q.lower():
                probes.append(focused)
            # add individual meaningful tokens (longest first) to catch sparse matches
            for t in sorted(toks, key=lambda x: (-len(x), x))[:4]:
                if t not in probes:
                    probes.append(t)
        # de-dup probes
        seenp: set[str] = set()
        probes2: list[str] = []
        for p in probes:
            k = p.lower().strip()
            if not k or k in seenp:
                continue
            seenp.add(k)
            probes2.append(p)
        probes = probes2[:8 if q.isascii() else 6]

        for table in tables:
            scanned.append(table)
            table_hits: list[dict[str, Any]] = []
            for probe in probes:
                try:
                    rows = self._execute(
                        f"SELECT id, in, out, text, search::score(1) AS score FROM {table} "
                        # SurrealDB cannot use the FULLTEXT index when LIMIT is a
                        # bound parameter: LIMIT $k scanned the whole edge table
                        # (24 s per probe here). The integer is normalized by the
                        # tool layer, so an inline literal is both safe and fast.
                        # Fixed scan cap keeps total/truncated stable regardless of requested limit.
                        f"WHERE text @1@ $q ORDER BY score DESC LIMIT {max(int(limit), 200)}",
                        {"q": probe},
                    )
                    for row in rows[0] if rows else []:
                        plain = _plain(row)
                        plain["relation"] = table
                        plain["label"] = EDGE_LABELS.get(table, ("", ""))
                        plain["_probe"] = probe
                        # small boost if probe matched more tokens
                        score = float(plain.get("score") or 0)
                        txt = str(plain.get('text') or '').lower()
                        overlap = sum(1 for t in toks if t in txt) if toks else 0
                        if overlap:
                            score = score * (1.0 + 0.15 * min(overlap, 4))
                        # de-prioritize noisy version_of unless explicitly requested;
                        # English prose hits version_of prose ('изменения: returns')
                        # much more often than Russian edge texts (audit R104 / M5).
                        if table == 'version_of' and relation != 'version_of':
                            score *= 0.05 if (q.isascii() and q) else 0.2
                        # Penalize obvious junk cards in endpoints/text
                        if '<' in txt or '>' in txt:
                            score *= 0.2
                        plain['score'] = score
                        plain['_overlap'] = overlap
                        table_hits.append(plain)
                except Exception as exc:
                    log.debug("edges %s: %s", table, exc)
                    if table not in errors:
                        errors.append(table)
                    break
            # keep best per edge id within table
            best_by_id: dict[str, dict[str, Any]] = {}
            for hit in table_hits:
                hid = str(hit.get('id') or '') or f"{hit.get('relation')}|{hit.get('in')}|{hit.get('out')}|{hit.get('text')}"
                prev = best_by_id.get(hid)
                if prev is None or float(hit.get('score') or 0) > float(prev.get('score') or 0):
                    best_by_id[hid] = hit
            found.extend(best_by_id.values())
        found.sort(key=lambda item: -(item.get("score") or 0))
        # Resolve endpoint IDs early so we can dedupe by canonical endpoints.
        ids = []
        for e in found:
            for side in ('in', 'out'):
                v = e.get(side)
                if isinstance(v, str) and v.startswith('card:') and v not in ids:
                    ids.append(v)
        names: dict[str, dict[str, Any]] = {}
        if ids:
            rows = self._execute("SELECT id, name, kind, type_name, canonical_id, syntax FROM $ids", {"ids": [RecordID('card', i.split(':',1)[1]) for i in ids]})
            for row in rows[0] if rows else []:
                pr = _plain(row)
                names[pr['id']] = {k: pr.get(k) for k in ('id','name','kind','type_name','canonical_id','syntax') if pr.get(k)}

        # Dedupe by relation + canonical endpoints (state duplicates) + normalized text.
        uniq = []
        seen = set()
        for e in found:
            in_id = e.get('in') if isinstance(e.get('in'), str) else ''
            out_id = e.get('out') if isinstance(e.get('out'), str) else ''
            in_c = (names.get(in_id, {}) or {}).get('canonical_id') or in_id
            out_c = (names.get(out_id, {}) or {}).get('canonical_id') or out_id
            k = (e.get('relation'), str(in_c), str(out_c), str(e.get('text') or '')[:120].lower())
            if k in seen:
                continue
            seen.add(k)
            e.pop('_probe', None)
            # target relevance: prefer edges where endpoint names match query tokens
            in_name = str((names.get(in_id, {}) or {}).get('name') or '').lower()
            out_name = str((names.get(out_id, {}) or {}).get('name') or '').lower()
            endpoint_blob = f"{in_name} {out_name}"
            stems = {_stem(t) for t in toks if _stem(t) != 'возвращ'}
            strong = sum(1 for st in stems if st and st in endpoint_blob)
            e['_name_overlap'] = strong
            # Fraction of the named topic stems found in endpoint names. A
            # question like «что возвращает таблицу значений» names the target
            # TYPE ('таблиц'+'значен' in 'ТаблицаЗначений'), not the method
            # 'Значения' whose BM25 on a single token can outrank the compound
            # endpoint; full coverage must win regardless of relation filter
            # (audit R145/M-1).
            coverage = (strong / len(stems)) if stems else 0.0
            # "таблицу значений" -> endpoint "ТаблицаЗначений": both stems in the entity name.
            entity_relation = e.get('relation') in {
                'returns_type', 'param_type', 'property_type', 'iter_element', 'has_property',
            }
            # A question about who returns a type is answered by returns_type
            # edges, not by has_property edges that merely mention the type
            # (audit R45 / fb-58d722962dc8).
            return_intent = bool(re.search(r"возвращ|верн(?:е|ё)т|returns|return", q, re.I))
            same_endpoint = bool(in_c and out_c and str(in_c) == str(out_c)) or (
                bool(in_name) and bool(out_name) and in_name == out_name
            )
            if e.get('relation') == 'returns_type' and same_endpoint:
                # R99 P5 / R100 F3: self-edge "Тип возвращает тип Тип" is tautological noise
                # regardless of query phrasing; keep it visible but never top-ranked.
                e['score'] = float(e.get('score') or 0) * 0.02
                e['_self_edge'] = True
            if return_intent and e.get('relation') == 'returns_type':
                e['score'] = float(e.get('score') or 0) * 4.0 * (1.0 + 8.0 * coverage ** 3)
            elif return_intent:
                e['score'] = float(e.get('score') or 0) * 0.4 * (1.0 + 2.0 * coverage)
            elif entity_relation and 'таблиц' in endpoint_blob and 'значен' in endpoint_blob:
                e['score'] = float(e.get('score') or 0) * 3.0
            elif strong:
                e['score'] = float(e.get('score') or 0) * (1.0 + 0.3 * min(strong, 4))
            uniq.append(e)
        found = uniq
        # Normalize score to 0..1 for agent-friendly thresholding.
        max_score = max((float(e.get('score') or 0) for e in found), default=0.0) or 1.0
        for e in found:
            e['score_raw'] = round(float(e.get('score') or 0), 6)
            e['score'] = round(float(e.get('score') or 0) / max_score, 6)
        found.sort(key=lambda item: (-(item.get('score') or 0), -int(item.get('_name_overlap') or 0), str(item.get('relation') or ''), str(item.get('text') or '')[:60]))
        total_found = len(found)
        shown = found[:limit]
        for e in shown:
            e.pop('_name_overlap', None)
            e.pop('_overlap', None)
            e.pop('_self_edge', None)
            for side in ('in', 'out'):
                v = e.get(side)
                if isinstance(v, str) and v in names:
                    compact = {k: names[v].get(k) for k in ('id','name','kind','type_name','syntax') if names[v].get(k)}
                    compact = _display_member(compact)
                    compact.pop('syntax', None)
                    e[side] = compact
        result: dict[str, Any] = {"query": query, "edges": shown, "relations_scanned": scanned}
        if re.search(r"(?:кто|что|какой)\s+(?:возвращ|верн)", q, re.IGNORECASE) and not relation:
            result.setdefault(
                "hint",
                "Вопрос о возвращаемом значении: уточните relation='returns_type', "
                "чтобы убрать связи свойств, которые просто упоминают тип.",
            )
        if shown and re.search(r"параметр|param", q, re.IGNORECASE):
            prop_hits = sum(1 for e in shown if e.get("relation") == "has_property")
            if prop_hits >= max(2, len(shown) // 2):
                result["hint"] = (
                    "edges ищет по тексту связи, а не по составу параметров. Для параметров "
                    "используйте relation='param_type' или object('Тип') → types.params."
                )
        if q.isascii() and q and not relation:
            result["hint"] = (
                str(result.get("hint") or "")
                + " Тексты связей хранятся преимущественно по-русски: для английского"
                + " запроса уточните relation (например 'returns_type') или сформулируйте"
                + " по-русски ('возвращает ТаблицаЗначений'), иначе в top могут подняться"
                + " описания версий (version_of)."
            ).strip()
        if shown:
            result["note"] = (
                str(result.get("note") or "")
                + " Одноимённые объекты в списке — разные карты/владельцы"
                + " (смотрите in.id/in.type_name); повторы состояний одной личности"
                + " схлопнуты по canonical_id."
            ).strip()
        result["took_ms"] = round((time.perf_counter() - t_edges) * 1000, 1)
        result["total_edges"] = total_found
        result["found"] = bool(shown)
        result["truncated"] = total_found > len(shown)
        if shown:
            # score=1.0 is only the top of THIS answer, not an absolute match
            # quality claim (audit R62 graph scoring note).
            result["score_note"] = (
                "score — относительная нормировка в пределах выдачи (у лучшего = 1.0); "
                "абсолютная сила совпадения — score_raw (BM25)."
            )
            if (total_found or 0) > 3 * len(shown):
                result["note"] = (
                    str(result.get("note") or "")
                    + f" Совпадений много ({total_found}) — обычно это частотный запрос; "
                    "уточните фразу или добавьте relation."
                ).strip()
            # A single word of a multi-word question can score 1.0 by BM25
            # normalization; say which words really contributed (audit R119/N-2).
            if len(toks) >= 2:
                corpus = " ".join(
                    " ".join(
                        str(e.get(k) or "")
                        for k in ("text",)
                    ) + " " + " ".join(
                        str((e.get(side) or {}).get(k) or "")
                        for side in ("in", "out")
                        for k in ("name", "type_name", "syntax")
                    )
                    for e in shown
                ).lower().replace("ё", "е")
                toks = list(dict.fromkeys(toks))
                covered_e = [t for t in toks if t[:4] in corpus]
                missing_e = [t for t in toks if t[:4] not in corpus]
                # Always expose coverage when there are >=2 words, even if
                # partial_match_note is not warranted: the marker must not flip
                # between present/absent across repeated calls (audit R145/M-1).
                result["covered_query_words"] = covered_e
                result["uncovered_query_words"] = missing_e
                if missing_e and len(covered_e) <= max(1, len(toks) // 2):
                    result["partial_match_note"] = (
                        "Рёбра найдены лишь по части слов запроса ("
                        + ", ".join(covered_e or ["нет точных слов"])
                        + "); не покрыты: "
                        + ", ".join(missing_e[:4])
                        + ". score=1.0 здесь — нормировка выдачи, а не точное совпадение "
                        "фразы; уточните query или relation, либо используйте object()/search()."
                    )
        junk_tokens = _shape_junk_tokens(query or "")
        if junk_tokens:
            vocab_e = self._vocab_tokens()
            junk_tokens = [
                tok
                for tok in junk_tokens
                if not _vocab_has_exact(tok, vocab_e)
                and self._word_similarity(tok, vocab_e) < 0.55
            ]
            if junk_tokens:
                result["warning"] = (
                    "Часть слов запроса не похожа на термины справки ("
                    + ", ".join(junk_tokens[:3])
                    + "): совпадения построены по остальным словам — "
                    "проверьте их или переформулируйте запрос."
                )
                result["warning_code"] = "junk_terms_in_query"
                # Audit R175/N-obs-6: edges built from the remaining words of a
                # junk-containing query must not look confident (score=1.0 is
                # only BM25 normalisation within this answer).
                result["low_confidence"] = True
                result["weak"] = True
                result["confidence_signals"] = ["gibberish"]
                result["weak_note"] = (
                    "Часть слов запроса не похожа на термины справки "
                    "(warning_code=junk_terms_in_query), а найденные рёбра "
                    "построены по остальным словам; score=1.0 — нормировка "
                    "выдачи, а не точное совпадение фразы. Уточните запрос "
                    "термином 1С или relation."
                )
        if not shown:
            # Marker values are Russian across the service; the machine token
            # moves to warning_code (audit R71 / fb-ebd663982a28).
            result["warning"] = "Рёбра не найдены"
            result["warning_code"] = "empty_edges_result"
            if junk_tokens:
                # A junk-only query must not masquerade as a graph gap
                # (audit R74 / fb-ba51813c9583).
                result["warning"] += (
                    "; слова '" + ", ".join(junk_tokens[:3])
                    + "' не похожи на термины справки — вероятная причина в запросе"
                )
                result["junk_tokens"] = junk_tokens[:5]
                # R182/D-1: no edges were actually built; keep low_confidence but
                # do not claim "найденные рёбра построены..." or reference a
                # warning_code that was just overwritten.
                result["weak_note"] = (
                    "Слова запроса не похожи на термины справки ("
                    + ", ".join(junk_tokens[:3])
                    + "), совпадений по тексту связей нет. Уточните запрос "
                    "термином 1С или relation."
                )
            result["hint"] = (
                "Совпадений по тексту связей нет. Попробуйте короче фразу на русском/английском (например 'возвращает ТаблицаЗначений'), "
                "уберите relation filter или используйте graph(mode='neighbors', name='...') для конкретного объекта."
            )
            if relation == "see_also":
                result["hint"] += (
                    " relation='see_also' ищет по полю text со синтетическими фразами "
                    "вида 'статья X ссылается на Y' (исходная фраза — в raw), а не по "
                    "названию 'см. также' и не по имени объекта. Для ссылок конкретного "
                    "объекта используйте graph(mode='neighbors', name='<Объект>', "
                    "relation='see_also') или search('<Объект>') → object()."
                )
            else:
                result["hint"] += (
                    " Поиск идёт по полю text каждой связи (не по именам конечных карточек)."
                )
        if errors:
            result["errors"] = errors
        with self._cache_lock:
            if len(self._edges_cache) >= 128:
                self._edges_cache.clear()
            self._edges_cache[cache_key] = copy.deepcopy(result)
        return result

    def sql(self, query: str, params: dict[str, Any] | None = None) -> Any:
        # Error envelopes must echo the query as the caller sent it; the
        # auto-rewritten form is shown separately and only when it ran
        # (audit R70, SQL criterion note).
        query_original = query if isinstance(query, str) else str(query)
        try:
            query = ensure_read_only(query)
        except ValueError as exc:
            return {
                "ok": False,
                "is_error": True,
                "error": str(exc),
                "query": query,
                "hint": "Разрешён один read-only запрос (SELECT/INFO/SHOW/RETURN). Для изменений данных используйте сборку/администрирование, а не MCP sql.",
            }
        # Reject http(s):// URLs outside quoted literals/comments before execution (R142/L-1).
        # SurrealQL parser turns "http://..." into "http:" after '//' comment stripping and
        # returns a confusing syntax error instead of a policy message. http::/surreal:: are
        # already rejected by ensure_read_only() above; keep that path for existing contracts.
        _src = query_original if isinstance(query_original, str) else query
        _src_nostr = re.sub(r"'(?:''|[^'])*'", "''", _src)
        _src_nostr = re.sub(r'"[^"]*"', '""', _src_nostr)
        _has_url = False
        if re.search(r"https?://", _src_nostr, re.IGNORECASE):
            _blanked, _ = _blank_sql_comments(_src_nostr)
            _comment_mask = [ch == " " for ch in _blanked]
            for m in re.finditer(r"https?://", _src_nostr, re.IGNORECASE):
                if not _comment_mask[m.start()]:
                    _has_url = True
                    break
        if _has_url:
            return {
                "ok": False,
                "is_error": True,
                "error": "Недопустимый источник/схема в SQL: внешние URL/схемы (http://, https://) запрещены.",
                "error_ru": "Недопустимый источник/схема в SQL. sql() принимает только read-only запросы к таблицам (SELECT/INFO/SHOW/RETURN); URL/схемы http://, https:// запрещены.",
                "query": query_original,
                "hint": "Уберите URL/схему и сформулируйте read-only запрос к таблицам card/relation_meta/manifest/synonym или relation-таблицам графа.",
            }
        # Documented convenience query: SurrealQL has no DISTINCT ... FROM,
        # and manifest stores versions as an array. Answer it programmatically
        # from the loaded manifest instead of returning a confusing parse error.
        distinct_versions = re.fullmatch(
            r"\s*SELECT\s+DISTINCT\s+version\s+FROM\s+manifest\s*(?:LIMIT\s+(\d+))?\s*;?\s*",
            query,
            re.IGNORECASE,
        )
        if distinct_versions:
            available = list(getattr(self, "versions", []) or [])
            requested = int(distinct_versions.group(1)) if distinct_versions.group(1) else None
            truncated = requested is not None and len(available) > requested
            rows = [{"version": v} for v in (available[:requested] if requested is not None else available)]
            return {
                "ok": True,
                "query": query,
                "rows": rows,
                "count": len(rows),
                "truncated": truncated,
                "note": (
                    "SurrealQL не поддерживает SELECT DISTINCT ... FROM manifest; "
                    "запрос обработан программно по manifest.versions[].version."
                ),
            }
        # SurrealQL does not support SELECT DISTINCT ... FROM <table>. For the
        # common safe shape (simple field list, optional WHERE/LIMIT), rewrite
        # programmatically to GROUP BY over the same fields instead of returning
        # an error envelope with rows=[] that an agent may read as "no data"
        # (audit R188/N-1). Unsupported shapes still get an actionable rewrite.
        distinct_any = re.match(
            r"\s*SELECT\s+DISTINCT\s*(?:\(([^()]+)\)|(.+?))\s+FROM\s+([A-Za-z_][A-Za-z0-9_]*)\b(.*)$",
            query,
            re.IGNORECASE | re.DOTALL,
        )
        if distinct_any:
            fields = (distinct_any.group(1) or distinct_any.group(2) or "").strip()
            table = distinct_any.group(3).strip()
            tail = distinct_any.group(4).strip().rstrip(';').strip()
            tail_lim = re.search(r"(?:^|\s+)LIMIT\s+(\d+)\s*$", tail, re.IGNORECASE)
            tail_body = (tail[: tail_lim.start()] if tail_lim else tail).strip()
            limit_part = f" LIMIT {tail_lim.group(1)}" if tail_lim else ""
            ord_m = re.search(r"(?:^|\s+)ORDER\s+BY\s+(.+)$", tail_body, re.IGNORECASE)
            order_part = f" ORDER BY {ord_m.group(1).strip()}" if ord_m else ""
            where_part = (tail_body[: ord_m.start()] if ord_m else tail_body).strip()
            simple_fields = re.fullmatch(
                r"[A-Za-z_А-Яа-яЁё][A-Za-z0-9_А-Яа-яЁё]*(?:\s*,\s*[A-Za-z_А-Яа-яЁё][A-Za-z0-9_А-Яа-яЁё]*)*",
                fields,
                re.IGNORECASE,
            )
            plain_tail = (
                ";" not in tail
                and not re.search(r"\b(GROUP|FETCH|SPLIT|WITH|START|RETURN)\b", where_part, re.IGNORECASE)
                and (not where_part or bool(re.match(r"WHERE\s+\S", where_part, re.IGNORECASE)))
            )
            # suggested_query must itself be executable (R189/D1): never emit
            # GROUP BY * (parse error), and ORDER BY comes AFTER GROUP BY.
            # A redundant GROUP BY already present in the query is stripped
            # from the suggestion (R190/N-7: DISTINCT ... GROUP BY ...).
            suggestion = None
            redundant_group = re.fullmatch(
                r"GROUP\s+BY\s+" + re.escape(fields) + r"\b", where_part, re.IGNORECASE
            )
            if plain_tail or (redundant_group and not order_part and fields != "*"):
                _wp = "" if redundant_group else where_part
                if simple_fields:
                    suggestion = " ".join(p for p in [
                        f"SELECT {fields} FROM {table}", _wp,
                        f"GROUP BY {fields}", order_part.strip(), limit_part.strip(),
                    ] if p)
                elif fields == "*":
                    suggestion = " ".join(p for p in [
                        f"SELECT * FROM {table}", _wp, order_part.strip(), limit_part.strip(),
                    ] if p)
            distinct_shim = None
            if simple_fields and plain_tail:
                norm_fields = ", ".join(f.strip() for f in fields.split(","))
                rewritten = " ".join(p for p in [
                    f"SELECT {norm_fields} FROM {table}", where_part,
                    f"GROUP BY {norm_fields}", order_part.strip(), limit_part.strip(),
                ] if p)
                distinct_shim = (
                    rewritten,
                    "SurrealQL не поддерживает SELECT DISTINCT ... FROM; запрос "
                    "обработан программно через GROUP BY по тем же полям "
                    "(query_executed показывает исполненную форму).",
                )
            if distinct_shim:
                query, distinct_note = distinct_shim
            else:
                hint = (
                    "SurrealQL не поддерживает DISTINCT ... FROM. Перечислите поля "
                    "и используйте GROUP BY по тем же полям (ORDER BY после GROUP BY); "
                    "для уникальных карточек можно сгруппировать по id. "
                    "Для manifest.version есть программный shim: SELECT DISTINCT version FROM manifest."
                )
                if suggestion:
                    hint = f"Совместимый вариант: {suggestion}. " + hint
                return {
                    "ok": False,
                    "is_error": True,
                    "error": "SurrealQL не поддерживает SELECT DISTINCT ... FROM. Используйте GROUP BY.",
                    "error_ru": (
                        "SurrealQL не поддерживает DISTINCT ... FROM. "
                        + (f"Используйте GROUP BY, например: {suggestion}." if suggestion
                           else "Перечислите поля и используйте GROUP BY по тем же полям.")
                    ),
                    "query": query_original,
                    "hint": hint,
                    **({"suggested_query": suggestion} if suggestion else {}),
                }
        # SHOW TABLES is a common SQL habit but SurrealDB only supports SHOW CHANGES.
        show_tables = re.fullmatch(r"\s*SHOW\s+TABLES(?:\s+FOR\s+DB)?\s*;?\s*", query, re.IGNORECASE)
        if show_tables:
            try:
                rows = self._execute("INFO FOR DB")
                tables = []
                if rows and isinstance(rows[0], dict):
                    tables = sorted((rows[0].get("tables") or {}).keys())
                elif rows and rows:
                    # some drivers return [result]
                    first = rows[0]
                    if isinstance(first, dict) and "tables" in first:
                        tables = sorted((first.get("tables") or {}).keys())
                return {
                    "ok": True,
                    "query": query,
                    "rows": [{"table": t} for t in tables],
                    "count": len(tables),
                    "truncated": False,
                    "note": "SurrealQL не поддерживает SHOW TABLES; список таблиц получен через INFO FOR DB (shim).",
                }
            except Exception:
                return {
                    "ok": False,
                    "is_error": True,
                    "error": "SurrealQL не поддерживает SHOW TABLES (поддерживается SHOW CHANGES).",
                    "hint": "Используйте INFO FOR DB для списка таблиц или SELECT ... FROM card/relation_meta/manifest/synonym/has_method/....",
                }
        # Common agent trap: count() without GROUP ALL returns 1 per row.
        rewrite_note = distinct_note if distinct_any and distinct_shim else None
        limit_capped = False
        cap_note = ""
        # fb-ebab5abf8d8f: run the shape shims on a comment-blanked copy, so
        # an appended GROUP ALL can never fall inside a line comment and a
        # leading comment cannot blind the detectors. The echo shows exactly
        # what executed (query_executed + note).
        query, comments_blanked = _blank_sql_comments(query)
        if comments_blanked:
            rewrite_note = (
                "Комментарии SQL заменены пробелами перед авто-доработкой "
                "формы запроса; исполнена версия запроса без комментариев "
                "(query_executed сохраняет исходные позиции пробелами)."
            )
        ql = query.lower()
        # fb-d4de86589f40: "RETURN (SELECT count() FROM card)" sits outside the
        # SELECT-shim (statement starts with RETURN) and answered 200 rows of
        # count=1 silently; the same safe shape fix goes inside the parens
        # (verified live: one row with the true total).
        if (
            re.search(r"\bcount\s*\(", ql)
            and "group all" not in ql
            and "group by" not in ql
            and not re.search(r"\blimit\b|\bsplit\b|\bfetch\b|\bfrom\s*\(", ql)
            and re.search(r"\bfrom\s+[a-zа-я_]", ql)
            and re.match(r"^\s*return\s*\(\s*select\b", ql)
            and query.rstrip().rstrip(";").endswith(")")
        ):
            rparen = query.rstrip().rstrip(";").rfind(")")
            query = query[:rparen] + " GROUP ALL" + query[rparen:]
            rewrite_note = ((rewrite_note + " ") if rewrite_note else "") + (
                "Авто-добавлен GROUP ALL внутри RETURN(SELECT ...): без него "
                "count() возвращает по строке на каждую запись."
            )
            ql = query.lower()
        # Always normalize the SQL habit count(*) -> SurrealQL count(), even when
        # GROUP ALL is already present (audit R41 regression).
        if re.search(r"\bcount\s*\(\s*\*\s*\)", query, re.IGNORECASE):
            query, n = re.subn(r"\bcount\s*\(\s*\*\s*\)", "count()", query, flags=re.IGNORECASE)
            if n:
                rewrite_note = "count(*) нормализован в count() для SurrealQL."
                ql = query.lower()
        # fb-d4de86589f40: the GROUP ALL shim must stay off nested FROM —
        # appending GROUP ALL to "SELECT count() FROM (SELECT DISTINCT ...)"
        # turned an engine parse error into a silently empty result set.
        if (
            re.search(r"\bcount\s*\(", ql)
            and "group all" not in ql
            and "group by" not in ql
            and not re.search(r"\bfrom\s*\(", ql)
            and re.search(r"\bfrom\s+[a-zа-я_]", ql)
            and ql.lstrip().startswith("select")
        ):
            # auto-rewrite safe aggregate shape: SELECT count() ... GROUP ALL
            if re.search(r"\blimit\b", ql) and not re.search(r"\bsplit\b|\bfetch\b", ql):
                # Aggregate WITH LIMIT used to skip the rewrite: 'SELECT count()
                # FROM card LIMIT 5000' returned 200 rows of count=1 — exactly
                # the per-row counter the note elsewhere warns about
                # (audit R75 / fb-e04040491444). GROUP ALL goes before LIMIT.
                query2 = re.sub(
                    r"\bLIMIT\b", "GROUP ALL LIMIT", query, count=1, flags=re.IGNORECASE
                )
                if query2 != query:
                    result_rewrite = ((rewrite_note + " ") if rewrite_note else "") + (
                        "Авто-добавлен GROUP ALL перед LIMIT: без него агрегат "
                        "count() возвращает по строке на каждую запись."
                    )
                    if re.search(r"\bfrom\s+card\b", ql) and not re.search(r"\bgroup\s+by\b", ql) and not re.search(r"\bcanonical_id\b", ql):
                        result_rewrite += " Строки card — состояния по версиям; для уникальных объектов считайте canonical_id (GROUP BY canonical_id)."
                    query = query2
                    rewrite_note = result_rewrite
            elif not re.search(r"\blimit\b|\bsplit\b|\bfetch\b", ql):
                query2 = query.rstrip().rstrip(';')
                # SurrealQL aggregate is count() (no '*'); normalize common SQL habit.
                query2_norm = re.sub(r"\bcount\s*\(\s*\*\s*\)", "count()", query2, flags=re.IGNORECASE)
                note_parts = []
                if query2_norm != query2:
                    note_parts.append("count(*) нормализован в count() для SurrealQL")
                    query2 = query2_norm
                query2 = query2 + " GROUP ALL"
                note_parts.append("Авто-добавлен GROUP ALL для корректного агрегатного count(); исходный запрос без GROUP ALL возвращает count на каждую строку")
                # R99 P2: rows in card are version-states, not unique objects.
                if re.search(r"\bfrom\s+card\b", ql) and not re.search(r"\bgroup\s+by\b", ql) and not re.search(r"\bcanonical_id\b", ql):
                    note_parts.append("строки card — состояния по версиям; для уникальных объектов считайте canonical_id (GROUP BY canonical_id)")
                rewrite_note = ((rewrite_note + " ") if rewrite_note else "") + "; ".join(note_parts) + "."
                query = query2
        # fb-8b8aa6a9e3c1: 'SELECT count() FROM card GROUP BY kind' is the most
        # natural SQL aggregate, but SurrealQL rejects it («Missing group idiom»)
        # unless the grouping fields are in the projection. Same auto-shim
        # policy as GROUP ALL above: fix the shape, echo query_executed + note.
        m_gb = re.match(
            r"\s*SELECT\s+(count\s*\(\s*\)(?:\s+AS\s+[A-Za-z_]\w*)?)"
            r"\s+FROM\s+([A-Za-z_][\w:]*)"
            r"(?:\s+WHERE\s+.+?)?"
            r"\s+GROUP\s+BY\s+([A-Za-z_`][\w`]*(?:\s*,\s*[A-Za-z_`][\w`]*)*)"
            r"\s*(?:(?:HAVING|ORDER|LIMIT|FETCH|SPLIT)\b.*)?\Z",
            query.rstrip(";"),
            re.IGNORECASE,
        )
        if m_gb:
            grp_fields = [p.strip() for p in m_gb.group(3).split(",") if p.strip()]
            if grp_fields and all(re.fullmatch(r"[A-Za-z_][\w`]*", f) for f in grp_fields):
                query = re.sub(
                    r"(\bSELECT\s+)(count\s*\(\s*\)(?:\s+AS\s+[A-Za-z_]\w*)?)(\s+FROM)",
                    lambda m: m.group(1) + ", ".join(grp_fields) + ", " + m.group(2) + m.group(3),
                    query,
                    count=1,
                    flags=re.IGNORECASE,
                )
                rewrite_note = ((rewrite_note + " ") if rewrite_note else "") + (
                    f"Авто-добавлены поля группировки в SELECT ({', '.join(grp_fields)}): "
                    "без них SurrealQL отклоняет агрегат с GROUP BY "
                    "(Missing group idiom)."
                )
        # Guard against accidental multi-megabyte answers: cap a single top-level
        # LIMIT before execution and report the rewrite. Nested values are capped later.
        limit_match = re.search(r"\bLIMIT\s+(\d+)\b", query, re.IGNORECASE)
        if (
            query.lstrip().lower().startswith("select")
            and limit_match
            and int(limit_match.group(1)) > 200
            and len(re.findall(r"\bLIMIT\b", query, re.IGNORECASE)) == 1
        ):
            requested = limit_match.group(1)
            query = query[: limit_match.start(1)] + "200" + query[limit_match.end(1) :]
            cap_note = f"LIMIT {requested} уменьшен до 200: MCP sql возвращает не более 200 строк. Уточните WHERE или используйте агрегат."
            limit_capped = True
        # Audit R150/D-1 (fb-d47e646d4b0d): enforce the documented 200-row
        # cap BEFORE execution. A bare 'SELECT * FROM card' materialized all
        # 44k wide rows (~100 MB) and timed out at 30 s, although the
        # post-execution cap would have kept only 200. Rewrite only simple
        # top-level SELECT / RETURN (SELECT ...) shapes without LIMIT or
        # trailing clauses; echo the original in 'query', the executed form in
        # 'query_executed', and explain the cut in cap_note/warning.
        pre_limit_injected = False
        # Audit R155/N-10: a parsed LIKE error is honest, but error_ru should
        # also name the working comparison forms instead of a generic template.
        if re.search(r"\bI?LIKE\b", query, re.IGNORECASE) and re.search(
            r"\bFROM\s+[A-Za-zА-Яа-я_]", query, re.IGNORECASE
        ):
            _like_sugg = re.sub(
                r"\bI?LIKE\b", "CONTAINS", query, flags=re.IGNORECASE
            )
            # Audit R157/D-1 (fb-3d48276d1ba2) + R159/N-6: '%' is a LIKE
            # wildcard, not a literal character for CONTAINS. A copy-paste
            # example must strip '%' and use the anchored function that
            # matches the pattern ('префикс%' -> starts_with,
            # '%суффикс' -> ends_with, '%подстрока%' -> CONTAINS).
            _m_like = re.search(
                r"(\bWHERE\s+)([A-Za-z_][A-Za-z0-9_.]*)\s+I?LIKE\s+'((?:''|[^'])*)'",
                query,
                flags=re.IGNORECASE,
            )
            if _m_like:
                _pat, _lit, _lhs = _m_like.group(3), _m_like.group(3).replace("%", ""), _m_like.group(2)
                if _pat.startswith("%") and not _pat.endswith("%") and _lit:
                    _repl = f"string::ends_with({_lhs}, '{_lit}')"
                elif _pat.endswith("%") and not _pat.startswith("%") and _lit:
                    _repl = f"string::starts_with({_lhs}, '{_lit}')"
                else:
                    _repl = f"{_lhs} CONTAINS '{_lit}'"
                _like_sugg = query[: _m_like.start(2)] + _repl + query[_m_like.end(3) + 1 :]
            else:
                _like_sugg = re.sub(
                    r"'((?:''|[^'])*)'",
                    lambda m: "'" + m.group(1).replace("%", "") + "'",
                    _like_sugg,
                )
            _like_err = (
                "Синтаксическая ошибка SurrealQL: LIKE/ILIKE не поддерживаются. "
                "Используйте CONTAINS 'подстрока' (символы '%' из LIKE-шаблона "
                "не нужны), string::starts_with(...) для шаблона 'префикс%' или "
                f"string::ends_with(...) для '%суффикс', например: {_like_sugg}. "
                "Сообщение движка — в error_raw."
            )
        else:
            _like_err = None
        # Audit R153/N-5: never inject LIMIT into an unterminated block
        # comment — the engine's honest 'expected multi-line comment to end'
        # error must point at the user's comment, not at '... /* ... LIMIT 200'.
        _unterminated_comment = "/*" in query and query.rfind("/*") > query.rfind("*/")
        if (
            not _unterminated_comment
            and not re.search(
                r"\bLIMIT\b|\b(FETCH|SPLIT|START|WITH|LET|UNWIND|UNION)\b|\bFROM\s*\("
                r"|\b(?:count|sum|avg|min|max|array::group|math::\w+)\s*\(",
                query,
                re.IGNORECASE,
            )
            and re.search(r"\bFROM\b", query, re.IGNORECASE)
        ):
            if query.lstrip().lower().startswith("select"):
                query = query.rstrip().rstrip(";").rstrip() + " LIMIT 200"
                pre_limit_injected = True
            elif (
                re.match(r"^\s*RETURN\s*\(\s*SELECT\b", query, re.IGNORECASE)
                and query.rstrip().rstrip(";").rstrip().endswith(")")
            ):
                _base = query.rstrip().rstrip(";").rstrip()
                query = _base[:-1].rstrip() + " LIMIT 200)"
                pre_limit_injected = True
            if pre_limit_injected:
                cap_note = (
                    "Добавлен LIMIT 200 до выполнения запроса: MCP sql возвращает "
                    "не более 200 строк. Уточните WHERE или используйте агрегат."
                )
        try:
            raw = self._execute(query, params)
        except Exception as exc:
            msg = str(exc)
            msg_l = msg.lower()
            hint = (
                "Проверьте синтаксис SurrealQL и имена таблиц/полей (card, relation_meta, manifest, synonym, has_method, returns_type, ...). "
                "Для кириллических имён полей и псевдонимов используйте backticks (`Имя`) или ASCII-псевдоним (AS total). IN — оператор принадлежности: expr IN ['a','b'] работает; в скобках движок принимает только одно значение (expr IN ('a')), список в скобках — parse error; для перечислений берите INSIDE [...] или IN [...]. Если ошибка не в IN, проверьте имена таблиц/полей и функции."
            )
            if 'parse' in msg_l or 'syntax' in msg_l:
                hint = "Синтаксическая ошибка SurrealQL. " + hint
            _agg_no_group = bool(
                re.search(r"\b(?:array::group|count|sum|avg|min|max|math::sum|math::mean|math::max|math::min)\s*\(", query, re.IGNORECASE)
                and not re.search(r"\bGROUP\s+ALL\b", query, re.IGNORECASE)
                and not re.search(r"\bGROUP\s+BY\b", query, re.IGNORECASE)
            )
            if _agg_no_group:
                hint = (
                    "Агрегатная функция без GROUP ALL: добавьте GROUP ALL (например ... FROM card GROUP ALL LIMIT 1). "
                    "Шим автоматически дополняет только простой count(); для array::group/sum/min/max/avg укажите GROUP ALL явно. "
                ) + hint
            if re.search(
                r"\b(?:I?LIKE|STARTS)\b|=~|(?<![!=<>])~\s*['\"`]", query, re.IGNORECASE
            ):
                # Audit R194/N-1: name STARTS and =~ too, and give a working
                # prefix alternative (string::starts_with) besides CONTAINS.
                hint += (
                    " SurrealQL не поддерживает LIKE/ILIKE, STARTS, =~ и ~ для шаблонов: "
                    "используйте CONTAINS 'подстрока' (например, name CONTAINS 'Гисто') "
                    "или string::starts_with(name, 'Массив')."
                )
            if re.search(
                r"invalid function|function .*not found|unknown function", msg, re.IGNORECASE
            ):
                hint += (
                    " SurrealQL-функции вызываются с пространством имён: array::len(aka), "
                    "count(), string::lower(); sizeof(), LEN(), ISNUMERIC() отсутствуют."
                )
            if re.search(r"\bDISTINCT\b", query, re.IGNORECASE) and ("parse" in msg.lower() or "syntax" in msg.lower()):
                hint += " DISTINCT в SurrealQL не поддерживается; используйте GROUP BY (например, SELECT <поле> FROM <таблица> GROUP BY <поле> LIMIT N). Для manifest доступен программный shim: SELECT DISTINCT version FROM manifest."
            # The agent-facing error must lead in Russian; the engine answers
            # in English, so its verbatim text moves to error_raw and is also
            # quoted at the end of error (audit R59 / fb-7a27 observation).
            syntax = "parse" in msg.lower() or "syntax" in msg.lower()
            head = (
                "Синтаксическая ошибка SurrealQL."
                if syntax
                else "Ошибка выполнения SurrealQL."
            )
            resp = {
                "ok": False,
                "is_error": True,
                "error": f"{head} Сообщение движка: {msg}",
                "error_raw": msg,
                "query": query_original,
                "hint": hint,
            }
            if _agg_no_group:
                _base = query.rstrip().rstrip(";").rstrip()
                # Audit R155/L-1: SurrealQL has no RETURN ... AS ... FROM ...;
                # a suggested_query must be executable, so rewrite the RETURN
                # prefix to SELECT before appending GROUP ALL/LIMIT 1.
                if re.match(r"^\s*RETURN\s+(?!\()", _base, re.IGNORECASE):
                    _base = re.sub(
                        r"^\s*RETURN\s+", "SELECT ", _base, count=1, flags=re.IGNORECASE
                    )
                resp["suggested_query"] = (
                    re.sub(r"\bLIMIT\s+(\d+)\s*$", r"GROUP ALL LIMIT \1", _base, flags=re.IGNORECASE)
                    if re.search(r"\bLIMIT\s+\d+\s*$", _base, re.IGNORECASE)
                    else _base + " GROUP ALL LIMIT 1"
                )
            if query != query_original:
                resp["query_executed"] = query
                # Audit R160/N-9: the engine's message quotes the rewritten
                # statement, which can puzzle an agent comparing it with the
                # submitted query. State the mapping explicitly; error_raw
                # stays the verbatim engine text.
                resp["note"] = (
                    "Запрос переписан шимом; сообщение движка в error/error_raw "
                    "цитирует исполненную форму из query_executed, а исходный "
                    "текст сохранён в query."
                )
            if (
                syntax
                and "expected from" in msg.lower()
                and not re.search(r"\bFROM\b", query, re.IGNORECASE)
            ):
                # fb-2e9d78513841: SurrealQL has no FROM-less SELECT.
                resp["error_ru"] = (
                    "Синтаксическая ошибка SurrealQL. В SurrealQL обязателен "
                    "FROM — для скалярного выражения используйте, например, "
                    "SELECT 1 AS one FROM manifest LIMIT 1; сообщение движка "
                    "— в error_raw."
                )
            elif _like_err and ("parse" in msg_l or "syntax" in msg_l):
                resp["error_ru"] = _like_err
            elif "group idiom" in msg.lower() or (
                syntax
                and "idiom" in msg.lower()
                and re.search(r"\bGROUP\s+BY\b", query, re.IGNORECASE)
            ):
                # fb-8b8aa6a9e3c1 for the shapes the auto-shim above does not
                # cover: name the executable fix, do not dump a parse error.
                resp["error_ru"] = (
                    "Синтаксическая ошибка SurrealQL: поля GROUP BY должны "
                    "присутствовать в SELECT — добавьте их в проекцию, например "
                    "SELECT kind, count() FROM card GROUP BY kind; сообщение "
                    "движка — в error_raw."
                )
            elif "wrong type" in msg.lower() and "NONE" in msg:
                # Type errors on absent fields need the NULL-ish idiom, not a
                # generic "check syntax" line (audit R70, SQL note).
                resp["error_ru"] = (
                    "Ошибка выполнения SurrealQL: функция получила NONE — поле "
                    "отсутствует у части записей. Задайте значение по умолчанию "
                    "(например, string::len(поле ?? '')) или отфильтруйте "
                    "WHERE поле IS NOT NONE; сообщение движка — в error_raw."
                )
            elif syntax and re.search(
                r"\bSTARTS\s+WITH\b|\bENDS\s+WITH\b", query, re.IGNORECASE
            ):
                # R73: 'x STARTS WITH y' had only the generic hint.
                resp["error_ru"] = (
                    "Синтаксическая ошибка SurrealQL. Операторов STARTS "
                    "WITH / ENDS WITH нет — используйте "
                    "string::starts_with(поле, 'префикс') и "
                    "string::ends_with(поле, 'суффикс'); "
                    "сообщение движка — в error_raw."
                )
            elif syntax and re.search(r"\bIN\s*\([^)]*,", query, re.IGNORECASE):
                # R74 / fb-35ff3f382a52: the parenthesized form takes ONE value;
                # the executable enumeration idiom is IN [...].
                resp["error_ru"] = (
                    "Синтаксическая ошибка SurrealQL. В скобочной форме IN "
                    "движок принимает ровно одно значение; для перечисления "
                    "используйте поле INSIDE ['a','b'] или поле IN ['a','b']; "
                    "сообщение движка — в error_raw."
                )
            elif syntax and re.search(r"\bI?LIKE\b", query, re.IGNORECASE):
                # fb-5c57ddacd379: raw parse error without a way out.
                resp["error_ru"] = (
                    "Синтаксическая ошибка SurrealQL. Операторы LIKE/ILIKE не поддерживаются — "
                    "используйте string::starts_with(поле, 'HTTP'), "
                    "string::contains(поле, 'подстрока') или CONTAINS для проверки вхождения; "
                    "сообщение движка — в error_raw."
                )
            elif syntax and re.search(r"\bORDER\s+BY\s+(?:count|sum|avg|min|max)\s*\(", query, re.IGNORECASE):
                resp["error_ru"] = (
                    "Синтаксическая ошибка SurrealQL. Агрегат в ORDER BY не "
                    "поддерживается напрямую — задайте псевдоним и сортируйте "
                    "по нему: SELECT kind, count() AS c FROM card GROUP BY kind "
                    "ORDER BY c DESC; сообщение движка — в error_raw."
                )
            elif syntax and re.search(r"\bSHOW\b", query, re.IGNORECASE):
                resp["error_ru"] = (
                    "Синтаксическая ошибка SurrealQL. Для списка таблиц и полей "
                    "используйте INFO FOR DB (или SHOW TABLES без дополнительных "
                    "условий); сообщение движка — в error_raw."
                )
            elif syntax and re.search(r"\bcount\s*\(\s*DISTINCT\b", query, re.IGNORECASE):
                resp["error_ru"] = (
                    "Синтаксическая ошибка SurrealQL. count(DISTINCT x) не "
                    "поддерживается — считайте уникальные через подзапрос: "
                    "SELECT count() AS total FROM (SELECT x FROM card GROUP BY x) "
                    "GROUP ALL; сообщение движка — в error_raw."
                )
            elif syntax and re.search(r"\bDISTINCT\b", query, re.IGNORECASE):
                resp["error_ru"] = (
                    "Синтаксическая ошибка SurrealQL. SELECT DISTINCT ... FROM не "
                    "поддерживается (кроме программного шима SELECT DISTINCT version "
                    "FROM manifest) — используйте SELECT поле FROM card GROUP BY поле; "
                    "сообщение движка — в error_raw."
                )
            elif syntax and re.search(r"\bAS\s+['\"`]?[А-Яа-яЁё]", query, re.IGNORECASE):
                resp["error_ru"] = (
                    "Синтаксическая ошибка SurrealQL. Возможная причина: кириллический псевдоним после AS "
                    "или кириллическое имя поля без backticks. Используйте ASCII-псевдоним (AS total) "
                    "или обратные кавычки для кириллического имени; сообщение движка — в error_raw."
                )
            elif syntax and re.match(r"^\s*RETURN\b(?!\s*\()", query, re.IGNORECASE) and re.search(r"\bFROM\b", query, re.IGNORECASE):
                # Audit R175/N-obs-5: RETURN ... FROM ... is not valid SurrealQL;
                # give the executable form instead of a generic syntax hint.
                resp["error_ru"] = (
                    "Синтаксическая ошибка SurrealQL. RETURN не принимает FROM "
                    "напрямую — используйте RETURN (SELECT ... FROM ...) или "
                    "обычный SELECT ... FROM ...; сообщение движка — в error_raw."
                )
            elif "does not exist" in msg.lower() or "unknown table" in msg.lower():
                head = "Таблица, поле или record ID не найдены."
                resp["error"] = f"{head} Сообщение движка: {msg}"
                resp["error_ru"] = (
                    "Таблица, поле или record ID не найдены. Проверьте имена таблиц (card, manifest, synonym, "
                    "relation_meta, has_method, returns_type и другие связи) и синтаксис SurrealQL. "
                    "Сообщение движка — в error_raw."
                )
            else:
                resp["error_ru"] = (
                    f"{head} Проверьте синтаксис, имена таблиц/полей и типы значений. "
                    "Сообщение движка — в error_raw."
                )
            return resp

        out = _plain(raw)
        # Inside-cell caps (strings/lists/dicts/vectors) are invisible to the
        # row-level `truncated` flag; count them so the envelope can say that
        # some values are NOT complete (audit R68 / fb-b032b8f6b479).
        value_caps: dict[str, int] = {}
        def _bump(key: str) -> None:
            value_caps[key] = value_caps.get(key, 0) + 1
        def _trim(v, depth=0):
            if depth > 6:
                return v
            if isinstance(v, list):
                if len(v) > 32 and all(isinstance(x, (int, float)) for x in v[:8]):
                    _bump("vectors")
                    return {"omitted": "numeric_vector", "size": len(v)}
                if len(v) > 200:
                    _bump("lists")
                return [_trim(x, depth+1) for x in v[:200]] + ([{"truncated_items": len(v)-200}] if len(v) > 200 else [])
            if isinstance(v, dict):
                outd = {}
                for k, vv in list(v.items())[:120]:
                    if k in ('embedding', 'title_embedding') and isinstance(vv, list):
                        # Named vector cells are value_caps too — the warning
                        # text already lists {omitted: ...} as a category
                        # (audit R69 / fb-ecf757f5967c).
                        _bump("vectors")
                        outd[k] = {"omitted": "embedding", "size": len(vv)}
                    elif k in ('sparse_indices', 'sparse_values') and isinstance(vv, list):
                        _bump("vectors")
                        outd[k] = {"omitted": "sparse_vector", "size": len(vv)}
                    else:
                        outd[k] = _trim(vv, depth+1)
                if len(v) > 120:
                    _bump("dict_keys")
                    outd['...'] = f"{len(v)-120} more keys"
                return outd
            if isinstance(v, str) and len(v) > 4000:
                _bump("strings")
                return v[:4000] + f"...(+{len(v)-4000} chars)"
            return v

        # Audit R126/F1: never count the outer rows array (or the single
        # result-set wrapper) in value_caps -- its cap is reported via
        # 'truncated'. Only actual cell values go through _trim()/_bump().
        if isinstance(out, list) and len(out) == 1 and isinstance(out[0], list):
            trimmed = [[_trim(r) for r in out[0]]]
        elif isinstance(out, list):
            trimmed = [_trim(r) for r in out]
        else:
            trimmed = _trim(out)
        # Normalize to stable agent-friendly shape.
        rows = trimmed if isinstance(trimmed, list) else [trimmed]
        # Surreal execute may return list-of-result-sets; unwrap single SELECT result set.
        if len(rows) == 1 and isinstance(rows[0], list):
            rows = rows[0]
        # Top-level row cap (in addition to nested collections) with an explicit flag.
        top_capped = max(0, len(rows) - 200)
        rows = rows[:200]
        if pre_limit_injected and (top_capped or len(rows) >= 200):
            limit_capped = True
        # detect truncation marker
        truncated = bool(top_capped or limit_capped)
        clean_rows = []
        for r in rows:
            if isinstance(r, dict) and 'truncated_items' in r and len(r) == 1:
                truncated = True
                continue
            clean_rows.append(r)
        result = {
            "ok": True,
            # 'query' keeps the exact text the caller sent; any rewrite that
            # was executed is shown separately (audit R74 / fb-f9ae7c078368).
            "query": query_original,
            "rows": clean_rows,
            "count": len(clean_rows),
            "truncated": truncated,
        }
        # Audit R139/N-1: raw SQL returns the stored placeholder name '<Имя'
        # for member cards of parameterized owners, while search()/object()
        # display the real member name recovered from syntax. Reconcile the
        # two views explicitly instead of letting them look contradictory.
        if any(
            isinstance(r, dict) and r.get("name") == "<Имя" for r in clean_rows
        ):
            for r in clean_rows:
                if isinstance(r, dict) and r.get("name") == "<Имя":
                    disp = _display_member(r)
                    if disp.get("parameterized") and disp.get("name") != "<Имя":
                        r["display_name"] = disp["name"]
                        r["parameterized"] = True
            result["note"] = (
                str(result.get("note") or "")
                + " Карточки членов параметризованных владельцев хранят в name "
                "литерал '<Имя'; search()/object() показывают имя члена из syntax "
                "и помечают parameterized=true (здесь поле display_name, если "
                "syntax выбран). Для перехода к карточке вызовите object() с "
                "полным шаблонным именем 'Владелец.<Имя …>.Метод' или canonical_id."
            ).strip()
        if query != query_original:
            result["query_executed"] = query
        # R100/P2: count(card) even with explicit GROUP ALL counts version-state rows.
        ql_note = query.lower()
        if (
            re.search(r"\bcount\s*\(", ql_note)
            and re.search(r"\bfrom\s+card\b", ql_note)
            and "group by" not in ql_note
            and not re.search(r"\bcanonical_id\b", ql_note)
            and not re.search(r"\bfrom\s*\(", ql_note)
        ):
            caveat = "Строки card — состояния по версиям; для уникальных объектов считайте canonical_id (GROUP BY canonical_id)."
            if not rewrite_note:
                rewrite_note = caveat
            elif caveat.lower() not in rewrite_note.lower():
                rewrite_note = rewrite_note + " " + caveat
        # R101/F1: agents that only call tools (not resources) still see the
        # version-state caveat on manifest stats queries; the authoritative
        # unique_objects/cards_note live in the help://stats resource.
        if re.search(r"\bfrom\s+manifest\b", query, re.IGNORECASE):
            caveat = (
                "cards/relations считают строки-состояния по версиям (один canonical_id может иметь несколько состояний); "
                "уникальные объекты (unique_objects), cards_note и разбор счётчиков — в ресурсе help://stats."
            )
            if not rewrite_note:
                rewrite_note = caveat
            elif caveat.lower() not in rewrite_note.lower():
                rewrite_note = rewrite_note + " " + caveat
        if rewrite_note:
            result["note"] = rewrite_note
        if truncated:
            # Truncation is explained in ONE field — `warning` — no matter
            # which cap fired, so an agent reading only `warning` never
            # misses the cut (audit R67 / fb-e7c2ea649fe4); `note` stays for
            # query rewrites.
            detail = (
                cap_note
                if limit_capped
                else "Возвращены первые 200 строк; совпадений больше — уточните WHERE "
                + (
                    "(агрегат/count() в запросе уже есть — совет только про WHERE)."
                    if re.search(r"\bcount\s*\(", query, re.IGNORECASE)
                    else "или используйте агрегат/count()."
                )
                if top_capped
                else "Возвращено не более 200 элементов вложенных данных; уточните SELECT или добавьте LIMIT/агрегат."
            )
            result["warning"] = (
                (result.get("warning", "") + " ") if result.get("warning") else ""
            ) + detail
        # fb-d4de86589f40: the two silent-wrong-number shapes warn explicitly
        # even when the engine did not error: per-row count==1 floods and an
        # empty aggregate result (aggregates normally answer exactly one row).
        if re.search(r"\bcount\s*\(", query, re.IGNORECASE):
            per_row_count = len(clean_rows) > 1 and all(
                isinstance(r, dict)
                and len(r) == 1
                and str(next(iter(r))) in {"count", "n", "total"}
                and next(iter(r.values())) == 1
                for r in clean_rows
            )
            if per_row_count or not clean_rows:
                extra = (
                    "ВНИМАНИЕ: count() отработал построчно (все значения =1) — "
                    "агрегирование требует GROUP ALL; плоская форма: SELECT "
                    "count() FROM таблица GROUP ALL, для RETURN — RETURN "
                    "(SELECT count() FROM таблица GROUP ALL)."
                    if per_row_count
                    else "ВНИМАНИЕ: count() вернул пустой результат вместо одной "
                    "строки — движок не агрегировал этот запрос; для подзапросов "
                    "проверенная форма: SELECT count() FROM (SELECT x FROM t "
                    "GROUP BY x) GROUP ALL (DISTINCT внутри подзапроса не "
                    "работает)."
                )
                result["warning"] = (
                    (result.get("warning", "") + " ") if result.get("warning") else ""
                ) + extra
        if value_caps:
            parts = ", ".join(f"{k}: {n}" for k, n in sorted(value_caps.items()))
            result["value_caps"] = dict(sorted(value_caps.items()))
            advice = []
            if "strings" in value_caps:
                advice.append(
                    "строки: string::slice(поле, 4000, 4000) и далее по смещению"
                )
            if "lists" in value_caps:
                advice.append(
                    "списки: array::slice(поле, 200, 400) и далее по смещению"
                )
            if "dict_keys" in value_caps:
                advice.append("словари: выбирайте нужные ключи отдельными полями")
            if "vectors" in value_caps:
                # A long numeric list is indistinguishable from a vector by
                # shape alone; say both, so the advice is never inapplicable
                # (audit R71 / fb-05fc840d93e1).
                advice.append(
                    "векторы: заменяются маркером {omitted:...} и целиком не "
                    "возвращаются; если это обычный числовой список, фрагменты "
                    "берутся array::slice(поле, 0, 200)"
                )
            result["warning"] = (
                (result.get("warning", "") + " ") if result.get("warning") else ""
            ) + (
                "Часть значений усечена ради размера ответа — "
                f"{parts} (маркеры в данных: '…(+N chars)', 'truncated_items', "
                "'N more keys', {omitted: numeric_vector/embedding/sparse_vector}). "
                "Эти значения НЕ полные; для остатка: " + "; ".join(advice) + "."
            )
        if not clean_rows:
            result["hint"] = "Запрос выполнен, но строк нет. Проверьте фильтры/имена полей или уберите WHERE/LIMIT."
            # Audit R196/§5: '%' inside '=' is a literal character, not a
            # wildcard; an empty result is otherwise silently misleading.
            if re.search(r"=\s*['\"`][^'\"`]*%", query):
                result["hint"] += (
                    " В SurrealQL '%' внутри '=' — обычный символ, а не шаблон: "
                    "для поиска по подстроке используйте CONTAINS 'подстрока' "
                    "или string::starts_with(name, 'Массив')."
                )
        # `SELECT version FROM manifest` answers null on existing rows: the
        # scalar field does not exist there, versions live in the versions[]
        # array (audit R66 / fb-765b43c061df). Say so instead of a silent null.
        if (
            clean_rows
            and re.search(r"\bFROM\s+manifest\b", query, re.IGNORECASE)
            and all(
                isinstance(r_, dict) and "version" in r_ and r_["version"] is None
                for r_ in clean_rows
            )
        ):
            result["warning"] = (
                (result.get("warning", "") + " ") if result.get("warning") else ""
            ) + (
                "Скалярного поля version у manifest нет — запрос вернул null на "
                "существующих строках. Доступные версии лежат в массиве versions[]: "
                "SELECT versions FROM manifest (или шим SELECT DISTINCT version "
                "FROM manifest)."
            )
        return result


__all__ = ["Searcher", "Hit", "WEIGHTS", "RRF_K"]
