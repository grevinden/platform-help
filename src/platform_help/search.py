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
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from surrealdb import RecordID

from .embed import EmbeddingService
from .sidecar import Sidecar
from .store import EDGE_TABLES, connect, execute, read_manifest, stats

log = logging.getLogger(__name__)

RRF_K = 60
CARD_FIELDS = (
    "id, canonical_id, version, kind, name, aka, english_name, type_name, type_english, "
    "syntax, description, min_version, contexts, is_readonly, params, returns, "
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
}

RELATION_TABLES = sorted(EDGE_TABLES)

# Known alias/compatibility names (programmatic, no data rebuild).
# Key: lowercase query name (or Type.Member alias owner) -> canonical target name.
ALIASES: dict[str, str] = {
    "колонкитаблицызначений": "КоллекцияКолонокТаблицыЗначений",
    "columnsofvaluetable": "КоллекцияКолонокТаблицыЗначений",
    "колонкатаблицызначений": "КолонкаТаблицыЗначений",
    "valuetablecolumn": "КолонкаТаблицыЗначений",
}

_JUNK_NAME_RE = re.compile(r"[<>;]")


def _is_junk_name(name: str | None) -> bool:
    n = str(name or "").strip()
    if not n:
        return False
    return bool(_JUNK_NAME_RE.search(n)) or n.startswith("<") or n.endswith(">")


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


_METHOD_INTENT_RE = re.compile(
    r"(?<![A-Za-zА-Яа-яЁё0-9_])(метод(?:ы|а|у|ом|е)?|methods?)(?![A-Za-zА-Яа-яЁё0-9_])",
    re.IGNORECASE,
)


def _method_intent(query: str) -> bool:
    """Explicit request for methods, not merely a prose mention of a method name."""
    return bool(_METHOD_INTENT_RE.search((query or "").lower().replace("ё", "е")))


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


def _version_key(version: str) -> tuple[int, ...]:
    try:
        return tuple(int(part) for part in version.split("."))
    except (AttributeError, ValueError):
        return (9999,)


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
_SIDE_EFFECT_PREFIXES = ("http::", "surreal::")
_STRINGS = (
    re.compile(r"'(?:[^'\\]|\\.)*'", re.S),
    re.compile(r'"(?:[^"\\]|\\.)*"', re.S),
    re.compile(r"`(?:[^`\\]|\\.)*`", re.S),
)
_COMMENTS = (
    re.compile(r"--[^\n]*"),
    re.compile(r"//[^\n]*"),
    re.compile(r"/\*.*?\*/", re.S),
)


def _strip_literals(query: str) -> str:
    text = query
    for pattern in _STRINGS + _COMMENTS:
        text = pattern.sub(" ", text)
    return text.lower()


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
    first = script.split(None, 1)[0].rstrip("(") if script else ""
    if first not in _READ_ONLY_STARTS:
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


class Searcher:
    """Owns the database handle, the sidecar and the embedding client."""

    # Corpus term prefixes for the junk gate; None = not built yet. Instances
    # built via object.__new__ in tests get this default transparently.
    _vocab: list[str] | None = None
    _vocab_names: list[str] | None = None
    _vocab_prefix: dict[str, list[str]] | None = None
    _exact_lower: dict[str, list[str]] | None = None

    def __init__(
        self,
        db_path: str | Path,
        sidecar_path: str | Path,
        *,
        embed_url: str | None = None,
        rerank: bool = True,
        limit_pool: int = 400,
        rerank_pool: int = 200,
    ) -> None:
        self.db_path = Path(db_path)
        self.db = connect(self.db_path)
        self.sidecar = Sidecar(sidecar_path)
        self.embed = EmbeddingService(embed_url) if embed_url else None
        self.rerank_enabled = rerank
        self.limit_pool = limit_pool
        self.rerank_pool = rerank_pool
        self.manifest = read_manifest(self.db) or {}
        self.versions: list[str] = [
            item["version"] for item in self.manifest.get("versions") or []
        ]
        # Concurrency model (docs/PLAN.md, «Модель параллелизма»):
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

    # -- lifecycle -------------------------------------------------------
    def close(self) -> None:
        with self._db_lock:
            self.db.close()
        if self.embed is not None:
            self.embed.close()

    def stats(self) -> dict[str, Any]:
        with self._db_lock:
            raw = stats(self.db)
        return _plain(raw)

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
        try:
            hybrid = self.embed.encode_hybrid([text], batch_size=1)[0]
            vectors: dict[str, Any] = {
                "dense": hybrid.dense,
                "sparse": (hybrid.sparse_indices, hybrid.sparse_values),
            }
            try:
                colbert = self.embed.encode_colbert([text], batch_size=1, max_length=128)[0]
                vectors["colbert"] = colbert.tokens
            except Exception as exc:  # ColBERT is an enhancement, not a dependency
                log.warning("colbert query encoding failed: %s", exc)
            return vectors
        except Exception as exc:
            log.warning("query embedding failed: %s", exc)
            return {}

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
        rows = self._execute(
            f"SELECT id, search::score(1) AS score FROM card "
            f"WHERE {field} @1@ $q ORDER BY score DESC LIMIT $k",
            {"q": query, "k": limit},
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
            for table in RELATION_TABLES:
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

    # -- fusion ----------------------------------------------------------
    def _collect(self, query: str, *, version: str | None) -> tuple[dict[str, Hit], dict[str, Any]]:
        channels: dict[str, list[str]] = {}
        vectors = self._query_vectors(query)

        channels["exact"] = self._exact(query)
        channels["synonym"] = self._synonym_ids(query)
        channels["ident"] = self._fts("keys", "card_keys_fts", query)
        channels["words"] = self._fts("name_words", "card_words_fts", query)
        channels["text"] = self._fts("search_text", "card_text", query)
        channels["syntax"] = self._fts("syntax", "card_syntax_fts", query)
        try:
            channels["trigram"] = self._fts("keys_trigram", "card_trigram_fts", query, limit=40)
        except Exception as exc:
            log.debug("trigram channel: %s", exc)
            channels["trigram"] = []
        channels["code"] = self._fts("code", "card_code", query, limit=30)
        if vectors.get("dense"):
            channels["dense"] = self._dense("embedding", vectors["dense"])
            channels["title"] = self._dense("title_embedding", vectors["dense"])
            channels["edges"] = self._edge_channels(query, vectors.get("dense"))
        if vectors.get("sparse"):
            channels["sparse"] = self._sparse(*vectors["sparse"])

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

    def _graph_boost(self, hits: dict[str, Hit]) -> None:
        seeds = sorted(hits.values(), key=lambda hit: -hit.score)[:5]
        if not seeds:
            return
        lookup: dict[str, Hit] = {}
        for seed in seeds:
            try:
                rows = self._execute(
                    "SELECT ->?->? AS out FROM ONLY $id",
                    {"id": RecordID("card", seed.id.split(":", 1)[1])},
                )
                for row in rows[0] if rows else []:
                    if isinstance(row, dict):
                        for item in row.get("out") or []:
                            if isinstance(item, dict) and item.get("id"):
                                lookup[str(item["id"])] = seed
                    elif isinstance(row, RecordID):
                        lookup[str(row)] = seed
            except Exception as exc:
                log.debug("graph boost: %s", exc)
        peak = max((hit.score for hit in hits.values()), default=1.0) or 1.0
        for record, seed in lookup.items():
            hit = hits.setdefault(record, Hit(record))
            hit.score += 0.12 * (seed.score / peak)
            hit.sources = hit.sources or {}
            hit.sources["graph"] = round(0.12 * seed.score / peak, 6)

    def _rerank(self, query: str, hits: dict[str, Hit]) -> None:
        if not (self.rerank_enabled and self.embed):
            return
        pool = sorted(hits.values(), key=lambda hit: -hit.score)[: self.rerank_pool]
        if not pool:
            return
        rows = self._load_cards([hit.id for hit in pool])
        candidates: list[tuple[str, str]] = []
        for hit in pool:
            row = rows.get(hit.id)
            if row is None:
                continue
            text = " ".join(
                filter(
                    None,
                    [
                        row.get("name"),
                        row.get("type_name"),
                        row.get("syntax"),
                        _cut(row.get("description"), 600),
                    ],
                )
            )
            candidates.append((hit.id, text))
        try:
            scores = self.embed.rerank(query, candidates)
        except Exception as exc:
            log.warning("rerank failed: %s", exc)
            return
        if not scores:
            return
        peak_rrf = max((hit.score for hit in pool), default=1.0) or 1.0
        peak_rerank = max(scores.values()) or 1.0
        for hit in pool:
            score = scores.get(hit.id)
            if score is None:
                continue
            hit.sources = hit.sources or {}
            hit.sources["rerank"] = round(score / peak_rerank, 4)
            hit.score = 0.45 * (hit.score / peak_rrf) + 0.55 * (score / peak_rerank)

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

    def _group(self, hits: list[Hit]) -> list[dict[str, Any]]:
        rows = self._load_cards([hit.id for hit in hits])
        groups: dict[str, dict[str, Any]] = {}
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
                    "score": round(hit.score, 6),
                    "sources": {name: round(value, 6) for name, value in (hit.sources or {}).items()},
                    "versions": [],
                    "states": [],
                }
                groups[key] = group
                order.append(key)
            group["versions"].extend(
                version
                for version in (row.get("versions") or [row.get("version")])
                if version and version not in group["versions"]
            )
            state = {
                    "versions": row.get("versions") or [row.get("version")],
                    "id": row["id"],
                    "name": row["name"],
                    "aka": row.get("aka") or [],
                    "syntax": row.get("syntax"),
                    "min_version": row.get("min_version"),
                    "contexts": row.get("contexts") or [],
                    "returns": row.get("returns") or [],
                    "params": _dedup_params(row.get("params") or []),
                    "description": _cut(row.get("description"), 400),
                }
            if any(existing.get("id") == state["id"] for existing in group["states"]):
                continue
            group["states"].append(state)
            # Keep top-level id representative (latest/newest state seen) for agent convenience.
            group["id"] = row.get("id") or group.get("id")
            group["score"] = max(group["score"], round(hit.score, 6))
            # Fill owner/type_name if missing (e.g. first seen state had no type_name).
            if not group.get("type_name") and row.get("type_name"):
                group["type_name"] = row.get("type_name")
                group["type"] = row.get("type_name")
                group["owner"] = row.get("type_name")
        for group in groups.values():
            group["versions"].sort()
            group["states"].sort(key=lambda item: _version_key(item["versions"][0]))
            # Deterministic ordering within equal scores (plateau): kind/name/type.
            group["name"] = str(group.get("name") or "")
            if len(group["states"]) > 1:
                group["changed"] = (
                    len({item["name"] for item in group["states"]}) > 1
                    or len({item["syntax"] for item in group["states"]}) > 1
                    or len({item["description"] for item in group["states"]}) > 1
                )
        return [groups[key] for key in order]

    # -- public API ------------------------------------------------------
    def _vocab_tokens(self) -> list[str]:
        # Corpus-derived vocabulary (names, type_names, aka), built once per
        # process, only when the junk gate needs it. One regular SELECT:
        # rows arrive as [[{...}, ...]].
        if self._vocab is None:
            self._exact_lower = {}
            toks: set[str] = set()
            names: list[str] = []
            try:
                rows = self._execute("SELECT id, name, type_name, aka FROM card")
            except Exception as exc:  # pragma: no cover - gate degrades to pass-through
                log.debug("vocab build failed: %s", exc)
                self._exact_lower = {}
                return []
            for row in (rows[0] if rows and rows[0] else []):
                if not isinstance(row, dict):
                    continue
                for field in ("name", "type_name"):
                    value = row.get(field)
                    if value:
                        toks.update(_vocab_tokenize(str(value)))
                aka = row.get("aka")
                if isinstance(aka, (list, tuple)):
                    for item in aka:
                        toks.update(_vocab_tokenize(str(item)))
                nm = row.get("name")
                if nm and not _is_junk_name(str(nm)):
                    names.append(str(nm))
                    self._exact_lower.setdefault(str(nm).lower(), []).append(str(row.get("id")))
            self._vocab = sorted(toks)
            self._vocab_names = sorted(set(names))
            prefix: dict[str, list[str]] = {}
            for nm in self._vocab_names:
                prefix.setdefault(nm.lower()[:1], []).append(nm)
            self._vocab_prefix = prefix
        return self._vocab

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

    def _weak_candidate_score(self, query: str) -> float:
        """Similarity of a trigram-only identifier to its nearest known name."""
        import difflib
        ql = query.lower().replace("ё", "е")
        return max((difflib.SequenceMatcher(None, ql, n.lower().replace("ё", "е")).ratio() for n in self._suggest(query)), default=0.0)

    def _miss_key(self, name: str, kind: str | None = None, version: str | None = None) -> str:
        return f"{kind or '*'}|{version or '*'}|{(name or '').strip().lower()}"

    def _remember_miss(self, key: str, payload: dict[str, Any]) -> dict[str, Any]:
        # Keep a bounded cache of negative lookups to avoid repeated expensive fallback work.
        with self._cache_lock:
            if len(self._miss_cache) > 512:
                self._miss_cache.clear()
            # Store a copy: callers (the public search wrapper) annotate their own
            # answer with request-specific meta fields, which must not leak into
            # later cache hits with a different limit.
            self._miss_cache[key] = dict(payload)
        return payload

    def _remember_positive(self, key: str, payload: dict[str, Any]) -> dict[str, Any]:
        # Fresh searches are expensive (embeddings + cross-encoder). Exact repeats are cheap.
        with self._cache_lock:
            if len(self._positive_cache) > 256:
                self._positive_cache.clear()
            self._positive_cache[key] = dict(payload)
        return payload

    @staticmethod
    def _similar(a: str, b: str) -> float:
        import difflib
        return difflib.SequenceMatcher(None, a.lower().replace('ё', 'е'), b.lower().replace('ё', 'е')).ratio()

    def _search_impl(
        self,
        query: str,
        *,
        limit: int = 10,
        version: str | None = None,
        kind: str | None = None,
    ) -> dict[str, Any]:
        query = " ".join((query or "").split())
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
            return self._remember_miss(self._miss_key(query, kind=kind, version=version), {
                "query": query,
                "results": [],
                "suggestions": [],
                "versions": available,
                "available_versions": available,
                "hint": (
                    f"Версия '{version}' не найдена. Доступные версии: {', '.join(available)}. "
                    "Уберите фильтр version или укажите одну из перечисленных."
                ),
            })
        miss_key = self._miss_key(query, kind=kind, version=version)
        pos_key = f"{miss_key}|{limit}"
        with self._cache_lock:
            cached_ok = self._positive_cache.get(pos_key)
            if cached_ok is not None:
                return dict(cached_ok)
            cached_miss = self._miss_cache.get(miss_key)
            if cached_miss is not None:
                return dict(cached_miss)
        # Cheap, data-driven misses. No fixed whitelist of «known words»: valid 1С names
        # are checked against the database itself (exact/FTS/trigram), and only an
        # identifier-shaped query with zero lexical candidates is rejected early.
        ql = query.lower().replace('ё', 'е')
        qtokens = re.findall(r"[A-Za-zА-Яа-я0-9_]+", ql)
        bare_identifier = len(qtokens) == 1 and " " not in query
        if bare_identifier and len(qtokens[0]) <= 3 and not self._exact(query):
            return self._remember_miss(miss_key, {
                "query": query, "results": [], "suggestions": [], "versions": self.versions,
                "hint": "Короткие аббревиатуры (например 'ТЗ') не являются алиасами: используйте search() с полным именем или object() с точным именем.",
            })
        if bare_identifier:
            any_lex, strong_lex = self._lexical_probe(query)
            if not any_lex or (not strong_lex and self._weak_candidate_score(query) < 0.5):
                return self._remember_miss(miss_key, {
                    "query": query, "results": [], "suggestions": self._suggest(query), "versions": self.versions,
                    "hint": "Имя не найдено в справке. Проверьте написание или используйте search() с более коротким фрагментом/ключевыми словами 1С.",
                })
        cross_terms = _cross_lang_terms(query)
        # Non-Russian queries need a lexical anchor (exact/FTS/trigram) or a known
        # EN→RU bridge. Otherwise dense-only similarity returns confident junk.
        if not re.search(r"[А-Яа-яЁё]", query) and not cross_terms:
            any_lex, _ = self._lexical_probe(query)
            if not any_lex:
                return self._remember_miss(miss_key, {
                    "query": query, "results": [], "suggestions": [], "versions": self.versions,
                    "hint": "Запрос не содержит узнаваемых терминов справки 1С. Используйте search() с точным именем объекта/метода или ключевыми словами 1С (например 'ТаблицаЗначений НайтиСтроки').",
                })
        # English prose with no 1С terms and no cross-language bridge is almost always
        # junk; Russian prose is never gated here (it may legitimately need dense search).
        if len(qtokens) >= 3 and not re.search(r"[А-Яа-яЁё]", query) and not cross_terms:
            return self._remember_miss(miss_key, {
                "query": query, "results": [], "suggestions": [], "versions": self.versions,
                "hint": "Запрос не содержит узнаваемых терминов справки 1С. Используйте search() с точным именем объекта/метода или ключевыми словами 1С (например 'ТаблицаЗначений НайтиСтроки').",
            })
        # Russian prose is not gated by language alone (valid queries can lack
        # any single known term), but when NO content word of the query resembles
        # any card name/alias AND full-text stays silent, dense/colbert reliably
        # return unrelated cards with confident scores (~0.9 «Вставить» for a
        # query about aquariums). Treat as confident miss: no embeddings, no rerank.
        if re.search(r"[А-Яа-яЁё]", query):
            content = [t for t in qtokens if len(t) >= 5 and re.search(r"[А-Яа-яЁё]", t)]
            if len(content) >= 3:
                vocab = self._vocab_tokens()
                if vocab and not any(self._help_word(w, vocab) for w in content):
                    # Only a NAMES-level anchor rescues the query: prose FTS on
                    # card_text matches filler like «сколько» and previously let
                    # «сколько звёзд на небе зимой» return «Число» at score 0.84.
                    if not (
                        self._exact(query)
                        or self._synonym_ids(query)
                        or self._fts("name_words", "card_words_fts", query, limit=10)
                    ):
                        return self._remember_miss(miss_key, {
                            "query": query,
                            "results": [],
                            "suggestions": self._vocab_suggest(content),
                            "versions": self.versions,
                            "hint": (
                                "Ни одно содержательное слово запроса не похоже на термины справки 1С, "
                                "полнотекстовый поиск тоже молчит: это осознанный промах, векторные "
                                "кандидаты не выдаются. Уточните запрос терминами 1С (например "
                                "'ТаблицаЗначений НайтиСтроки') или начните с object('Тип') и "
                                "graph(mode='neighbors')."
                            ),
                        })
        with self._cache_lock:
            cached = self._miss_cache.get(miss_key)
            if cached is not None:
                return dict(cached)
        hits, vectors = self._collect(query, version=version)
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
            return self._remember_miss(miss_key, {
                "query": query,
                "results": [],
                "suggestions": self._suggest(query),
                "hint": "Совпадений не найдено. Уточните имя/Type.Member или используйте search() с более коротким/точным запросом.",
                "versions": self.versions,
            })
        if version:
            rows = self._load_cards(list(hits))
            for record, row in rows.items():
                if not self._in_version(row, version):
                    hits.pop(record, None)
            if not hits:
                # The name resolved; only the version filter failed. Spelling
                # suggestions would be misleading here.
                available = list(self.versions)
                hint = "В указанной версии совпадений нет. Попробуйте без фильтра version."
                if available:
                    hint += f" Доступные версии: {', '.join(available)}."
                return self._remember_miss(miss_key, {
                    "query": query, "results": [], "suggestions": [],
                    "versions": available, "available_versions": available, "hint": hint,
                })

        # Fast negative path: if only weak dense/vector channels matched and there is no
        # lexical/exact/synonym evidence, avoid expensive rerank and return a clear miss.
        lexical_channels = {"exact","synonym","ident","words","text","syntax","trigram","code","cross_lang"}
        has_lexical = any(
            lexical_channels.intersection((hit.sources or {}).keys())
            for hit in hits.values()
        )
        if not has_lexical:
            top = max((hit.score for hit in hits.values()), default=0.0)
            if top < 0.03:
                return self._remember_miss(miss_key, {
                    "query": query,
                    "results": [],
                    "suggestions": [],
                    "hint": "Сходство слишком слабое (возможен мусорный/нерелевантный запрос). Используйте search() с точным именем или ключевыми словами 1С (например 'ТаблицаЗначений НайтиСтроки').",
                    "versions": self.versions,
                })

        if vectors.get("colbert"):
            self._apply_colbert(vectors["colbert"], hits)
        self._graph_boost(hits)
        self._rerank(query, hits)
        ordered = sorted(hits.values(), key=lambda hit: -hit.score)
        ql = query.lower().replace('ё','е')
        bare = "." not in query and " " not in query.strip()
        method_intent = _method_intent(query)
        if method_intent:
            # Method cards often score low on the first pass; they must be
            # visible to the intent-aware sort instead of being cut at 80.
            rows_for_order = self._load_cards([hit.id for hit in ordered])
        else:
            rows_for_order = self._load_cards([hit.id for hit in ordered[:80]])
        def _rank_boost(hit: Hit) -> tuple:
            row = rows_for_order.get(hit.id) or {}
            name = str(row.get('name') or '')
            nl = name.lower().replace('ё','е')
            kindv = str(row.get('kind') or '')
            exact = nl == ql
            junk = _is_junk_name(name)
            kind_pri = {'type':0,'global_function':1,'method':2,'property':2,'constructor':3,'example':4}.get(kindv,5)
            # For bare-name exact queries prefer type/global_function; for any junk push down.
            if bare:
                return (0 if (exact and not junk) else 1, 1 if junk else 0, kind_pri if exact else 9, -hit.score, name.lower(), str(row.get('type_name') or '').lower())
            # For prose, the cross-encoder is the strongest relevance signal:
            # never let a generic kind priority (type > method) bury a top rerank hit.
            rerank = -float((hit.sources or {}).get("rerank") or 0.0)
            if method_intent:
                # Explicit «методы X»: methods must outrank properties even when the
                # cross-encoder preferred a property description.
                kind_group = 0 if kindv == 'method' else 2 if kindv == 'property' else 1
                return (1 if junk else 0, 1 if exact else 0, kind_group, rerank, -hit.score, kind_pri, name.lower(), str(row.get('type_name') or '').lower())
            return (1 if junk else 0, 1 if exact else 0, rerank, -hit.score, kind_pri, name.lower(), str(row.get('type_name') or '').lower())
        ordered = sorted(ordered, key=_rank_boost)
        if kind:
            rows = self._load_cards([hit.id for hit in ordered])
            ordered = [hit for hit in ordered if (rows.get(hit.id) or {}).get("kind") == kind]
            if not ordered:
                return self._remember_miss(miss_key, {"query": query, "results": [], "suggestions": self._suggest(query), "versions": self.versions, "hint": f"Совпадений с kind='{kind}' не найдено. Попробуйте без фильтра kind."})
        results = self._group(ordered[: max(limit * 3, 12)])
        # Programmatic hygiene: junk data cards (<...>, ;artifacts) never appear in top results.
        results = [r for r in results if not _is_junk_name(r.get("name"))]
        payload = {
            "query": query,
            "results": results[:limit],
            "versions": self.versions,
            "truncated": truncated_limit,
        }
        # Calibration: scores are relative to the strongest hit of THIS query
        # (rerank normalization), so a top below 0.9 means every candidate is a
        # weak match — even if some vector channel rates it "high". Say so
        # explicitly; the keys appear ONLY on weak answers, normal payloads stay
        # byte-compatible with earlier releases.
        if payload["results"]:
            best = max(float(g.get("score") or 0.0) for g in payload["results"])
            if best < 0.9:
                payload["weak"] = True
                payload["weak_note"] = (
                    f"Низкая уверенность: лучший score {best:.2f} ниже 0.90 — это совпадения"
                    " на уровне похожих слов/семантики, а не точных терминов справки."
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
            if len(owners) >= 3
        ]
        if overloaded and " " in query:
            payload["overloaded"] = overloaded[:3]
            names = ", ".join(item["name"] for item in overloaded[:3])
            first = overloaded[0]
            sample = f"{first['owners'][0]}.{first['name']}"
            payload["hint"] = (
                f"Методы {names} определены у нескольких типов; уточните владельца в запросе, "
                f"например '{sample}', или используйте object('Тип.Метод') для конкретного типа."
            )
        if method_intent and payload["results"] and not payload.get("hint"):
            if not any(g.get("kind") == "method" for g in payload["results"][:3]):
                payload["hint"] = (
                    "Для полного списка методов конкретного типа используйте object('Тип') → "
                    "members.methods; search(..., kind='method') ограничивает выдачу методами."
                )
        if payload["results"]:
            self._remember_positive(pos_key, payload)
        return payload

    def search(
        self,
        query: str,
        *,
        limit: int = 10,
        version: str | None = None,
        kind: str | None = None,
    ) -> dict[str, Any]:
        """Public search: always explain a capped limit, including on miss paths."""
        payload = self._search_impl(query, limit=limit, version=version, kind=kind)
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
        return payload

    def _suggest(self, query: str, limit: int = 5) -> list[str]:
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
        min_similarity = 0.5 if len(probe) >= 6 else 0.65

        def _add_name(name: str | None):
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
            if max(self._similar(n, base) for base in bases) < min_similarity:
                return False
            seen.add(n)
            names.append(n)
            return len(names) >= limit

        def _add_rows(rows):
            for row in (rows[0] if rows else []):
                if _add_name(row.get("name")):
                    return True
            return False

        for p in probes:
            if not p:
                continue
            try:
                rows = self._execute(
                    "SELECT name, search::score(1) AS score FROM card "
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
        if not names and len(probe) >= 6:
            candidates: dict[str, None] = {}
            step = max(1, (len(probe) - 3) // 2)
            for start in {0, step, len(probe) - 3}:
                piece = probe[start:start + 3].lower().replace('ё', 'е')
                if len(piece) < 3:
                    continue
                try:
                    rows = self._execute(
                        "SELECT name, search::score(1) AS score FROM card "
                        "WHERE keys_trigram @1@ $q ORDER BY score DESC LIMIT $k",
                        {"q": piece, "k": 24},
                    )
                except Exception as exc:
                    log.debug("suggestions via interior trigrams: %s", exc)
                    continue
                for row in (rows[0] if rows else []):
                    cand = str(row.get("name") or "").strip()
                    if cand:
                        candidates.setdefault(cand, None)
            for cand in sorted(candidates, key=lambda n: -self._similar(n, probe)):
                if _add_name(cand):
                    return names[:limit]

        # Fallback: indexed name/words channels (no full scan) for root-name typos.
        for p in [probe, q]:
            if not p:
                continue
            for sql in (
                "SELECT name, search::score(1) AS score FROM card WHERE name @1@ $q ORDER BY score DESC LIMIT $k",
                "SELECT name, search::score(1) AS score FROM card WHERE name_words @1@ $q ORDER BY score DESC LIMIT $k",
                "SELECT name, search::score(1) AS score FROM card WHERE title_text @1@ $q ORDER BY score DESC LIMIT $k",
            ):
                try:
                    rows = self._execute(sql, {"q": p, "k": max(limit, 12)})
                    if _add_rows(rows):
                        return names[:limit]
                except Exception:
                    continue

        # Prefix fallback: bounded range scan by lowercase prefix, then cheap in-memory rank.
        if not names:
            ql = probe.lower().replace('ё', 'е')
            prefix = ql[:4] if len(ql) >= 4 else ql
            if prefix:
                hi = prefix[:-1] + chr(ord(prefix[-1]) + 1)
                try:
                    rows = self._execute(
                        "SELECT name FROM card WHERE string::lowercase(name) >= $lo AND string::lowercase(name) < $hi LIMIT 120",
                        {"lo": prefix, "hi": hi},
                    )
                    cand = []
                    seen_c = set()
                    for row in (rows[0] if rows else []):
                        n = str(row.get("name") or "")
                        k = n.lower()
                        if not n or k in seen_c:
                            continue
                        seen_c.add(k)
                        cand.append(n)
                    if cand:
                        import difflib
                        scored = sorted(((difflib.SequenceMatcher(None, ql, n.lower().replace('ё','е')).ratio(), n) for n in cand), key=lambda x: -x[0])
                        for score, n in scored[:limit]:
                            if score < 0.45:
                                continue
                            _add_name(n)
                except Exception as exc:
                    log.debug("suggestions via prefix: %s", exc)

        # Final fallback for very broken root names: score a bounded type-name pool.
        if not names:
            try:
                rows = self._execute("SELECT name, kind FROM card WHERE kind IN ['type','global_function'] LIMIT 1200")
                pool = []
                seen_c = set()
                for row in (rows[0] if rows else []):
                    n = str(row.get('name') or '')
                    k = n.lower()
                    if not n or k in seen_c:
                        continue
                    seen_c.add(k)
                    pool.append(n)
                if pool:
                    import difflib
                    ql = probe.lower().replace('ё','е')
                    scored = sorted(((difflib.SequenceMatcher(None, ql, n.lower().replace('ё','е')).ratio(), n) for n in pool), key=lambda x:-x[0])
                    for score, n in scored[:limit*2]:
                        if score < 0.45:
                            continue
                        if _add_name(n):
                            break
            except Exception as exc:
                log.debug("suggestions via type-pool: %s", exc)
        return names[:limit]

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
        if not rows:
            hint = "Укажите точное имя, Type.Member, английское имя, card:... ID или canonical_id из результатов search()."
            if len(name) <= 6:
                hint += " Короткие аббревиатуры (например 'ТЗ') не являются алиасами; используйте search() с полным именем."
            result: dict[str, Any] = {
                "name": name,
                "found": False,
                "resolved": False,
                "suggestions": self._suggest(name),
                "hint": hint,
            }
            if "." in name:
                parent, member = name.rsplit(".", 1)
                parent_rows = self._find_object(parent, version=version)
                if parent_rows:
                    result["parent_found"] = {
                        "name": parent_rows[0].get("name"),
                        "kind": parent_rows[0].get("kind"),
                        "id": str(parent_rows[0].get("id")) if parent_rows[0].get("id") is not None else None,
                    }
                    try:
                        rid = RecordID("card", parent_rows[0]["id"].split(":", 1)[1])
                        mrows = self._execute(
                            "SELECT ->?->card.{name, kind, syntax, id, type_name} AS items FROM ONLY $id",
                            {"id": rid},
                        )
                        items = (mrows[0].get("items") if mrows and mrows[0] else None) or []
                        ql = member.lower()
                        candidates = []
                        seen: set[str] = set()
                        for item in items:
                            if not isinstance(item, dict):
                                continue
                            if str(item.get("kind") or "") not in {"method", "property", "constructor"}:
                                continue
                            item = _display_member(_plain(item))
                            n = str(item.get("name") or "")
                            nl = n.lower()
                            if ql in nl or nl in ql:
                                key = f"{item.get('kind')}:{nl}"
                                if key in seen:
                                    continue
                                seen.add(key)
                                candidates.append({"name": n, "kind": item.get("kind"), "syntax": item.get("syntax"), "id": str(item.get('id')) if item.get('id') is not None else None, "type_name": item.get('type_name')})
                        if not candidates:
                            import difflib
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
                            scored = [(difflib.SequenceMatcher(None, ql, str(it.get('name') or '').lower()).ratio(), it) for it in names]
                            scored.sort(key=lambda x: -x[0])
                            for score, item in scored[:5]:
                                if score < 0.2:
                                    continue
                                candidates.append({"name": item.get("name"), "kind": item.get("kind"), "syntax": item.get("syntax"), "id": str(item.get('id')) if item.get('id') is not None else None, "type_name": item.get('type_name')})
                        parent_kind = str(parent_rows[0].get("kind") or "")
                        if candidates and parent_kind == "type":
                            result["member_suggestions"] = candidates[:10]
                            # Avoid misleading global suggestions when we already know the owner.
                            result["suggestions"] = [c.get("name") for c in candidates[:10] if c.get("name")]
                            result["hint"] = f"Тип '{parent_rows[0].get('name')}' найден, но член '{member}' не найден. Смотрите member_suggestions (связанные члены; проверьте kind)."
                        elif parent_kind != "type":
                            result["hint"] = (
                                f"Объект '{parent_rows[0].get('name')}' найден как {parent_kind}, а не как тип; "
                                f"член '{member}' не найден. Используйте search() с полным именем 'Тип.Член'."
                            )
                    except Exception:
                        pass
            with self._cache_lock:
                if len(self._object_cache) >= 256:
                    self._object_cache.clear()
                self._object_cache[cache_key] = copy.deepcopy(result)
            return result
        primary = rows[0]
        # Prefer a state that actually contains requested version; report mismatch.
        version_note = None
        if version:
            in_ver = [r for r in rows if self._in_version(r, version)]
            if in_ver:
                primary = in_ver[0]
            else:
                available = []
                for r in rows:
                    available.extend(r.get("versions") or ([r.get("version")] if r.get("version") else []))
                version_note = {
                    "requested": version,
                    "available_versions": sorted(set(available), key=_version_key),
                    "note": "Запрошенная версия отсутствует среди возвращённых состояний; показано ближайшее доступное состояние.",
                }
        record = RecordID("card", primary["id"].split(":", 1)[1])
        members = self._members(record, primary)
        template_hint = None
        if members and not any(members.values()):
            prefix = f"{primary.get('name') or ''}.<"
            try:
                counts = []
                for table in ("has_method", "has_property"):
                    cr = self._execute(
                        f"SELECT count() AS n FROM {table} "
                        "WHERE in.name IS NOT NONE AND string::starts_with(in.name, $p) GROUP ALL",
                        {"p": prefix},
                    )
                    counts.append(int((cr[0][0].get("n") if cr and cr[0] else 0) or 0))
                if sum(counts):
                    template_hint = (
                        f"У типа '{primary.get('name')}' члены описаны в параметризованных формах "
                        "(например 'Тип.<Имя …>'). Для обзора связей/членов используйте graph(mode='neighbors', name='Тип.<Имя …>') "
                        "или вызовите object('Тип.Метод') для конкретного члена."
                    )
            except Exception:
                template_hint = None
        examples = self._examples(record)
        see_also = self._see_also(record)
        types = self._types(record)
        owner = self._owner(primary)
        versions = self._history(primary.get("canonical_id"))
        obj = dict(primary)
        if isinstance(obj.get('params'), list):
            obj['params'] = _dedup_params(obj.get('params') or [])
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
            "changed": len(versions) > 1,
        }
        if template_hint and not payload.get("hint"):
            payload["hint"] = template_hint
        if version_note:
            payload["version_note"] = version_note
        distinct: dict[str, dict[str, Any]] = {}
        for row in rows:
            key = str(row.get("canonical_id") or row.get("id"))
            distinct.setdefault(key, {
                "id": row.get("id"),
                "name": row.get("name"),
                "kind": row.get("kind"),
                "type_name": row.get("type_name"),
            })
        payload["ambiguous"] = len(distinct) > 1
        if payload["ambiguous"]:
            payload["alternatives"] = list(distinct.values())[:20]
        alias_key = name.lower().replace("ё", "е")
        if alias_key in ALIASES:
            payload["alias_used"] = alias_key
            payload["alias_of"] = ALIASES[alias_key]
        with self._cache_lock:
            if len(self._object_cache) >= 256:
                self._object_cache.clear()
            self._object_cache[cache_key] = copy.deepcopy(payload)
        return payload

    def _find_object(self, name: str, *, version: str | None = None) -> list[dict[str, Any]]:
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
        for where, params in (
            ("name = $q", {"q": lookup_name}),
            ("$ql IN keys", {"ql": lookup_name.lower()}),
        ):
            rows = self._execute(
                f"SELECT {CARD_FIELDS} FROM card WHERE {where} ORDER BY version DESC LIMIT 40",
                params,
            )
            for row in rows[0] if rows else []:
                plain = _plain(row)
                rid = str(plain.get("id") or "")
                if rid:
                    found_by_id.setdefault(rid, plain)
        if self._exact_lower is None:
            self._vocab_tokens()
        lower_ids = [r for r in (self._exact_lower or {}).get(lookup_name.lower(), []) if r not in found_by_id]
        if lower_ids:
            for rid, plain in self._load_cards(lower_ids).items():
                if version and version not in (plain.get("versions") or []):
                    continue
                found_by_id.setdefault(rid, plain)
        found = sorted(found_by_id.values(), key=lambda r: str(r.get("version") or ""), reverse=True)[:40]
        if not found and "." in lookup_name:
            parent, member = lookup_name.rsplit(".", 1)
            # Alias can target owner type too (e.g. КолонкиТаблицыЗначений.Добавить).
            parent_alias = ALIASES.get(parent.lower().replace('ё','е'), parent)
            rows = self._execute(
                f"SELECT {CARD_FIELDS} FROM card WHERE name = $member "
                f"AND (type_name = $parent OR type_english = $parent OR type_name = $parent_alias) "
                f"{'AND $version IN versions' if version else ''} LIMIT 40",
                {"member": member, "parent": parent, "parent_alias": parent_alias, "version": version},
            )
            found = [_plain(row) for row in (rows[0] if rows else [])]
            if not found:
                # Parameterized types store members as '<Имя' cards with the real
                # name in `syntax` (e.g. 'Прочитать()'). Resolve them by that
                # signature instead of returning a misleading miss.
                rows = self._execute(
                    f"SELECT {CARD_FIELDS} FROM card WHERE syntax IS NOT NONE "
                    f"AND string::starts_with(syntax, $call) "
                    f"AND type_name IS NOT NONE "
                    f"AND (type_name = $parent OR type_name = $parent_alias OR string::starts_with(type_name, $tprefix)) "
                    f"{'AND $version IN versions' if version else ''} LIMIT 40",
                    {
                        "call": member + "(", "parent": parent, "parent_alias": parent_alias,
                        "tprefix": parent + ".<", "version": version,
                    },
                )
                found = [_plain(row) for row in (rows[0] if rows else [])]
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
                kinds = {str(r.get("kind")) for r in pool}
                if len(kinds) > 1:
                    best = min(kind_priority.get(str(k), 9) for k in kinds)
                    preferred = [r for r in pool if kind_priority.get(str(r.get("kind")), 9) == best]
                    if preferred:
                        pool = preferred
            if version:
                in_ver = [row for row in pool if self._in_version(row, version)]
                if in_ver:
                    return in_ver
            return pool
        return found

    def _members(self, record: RecordID, card: dict[str, Any]) -> dict[str, Any]:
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
                    f"SELECT ->{table}->card.{{id, name, syntax, kind, is_readonly, type_name}} AS items "
                    f"FROM ONLY $id",
                    {"id": record},
                )
                items = (rows[0].get("items") if rows and rows[0] else None) or []
                seen: set[str] = set()
                uniq = []
                for item in items:
                    if not isinstance(item, dict) or not item.get("name"):
                        continue
                    plain = _display_member(_plain(item))
                    plain.pop("type_name", None)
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
                    if k in seen:
                        continue
                    seen.add(k)
                    uniq.append(plain)
                result[key] = uniq
            except Exception as exc:
                log.debug("members %s: %s", table, exc)
                result[key] = []
        return result

    def _types(self, record: RecordID) -> dict[str, list[dict[str, Any]]]:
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
                    f"SELECT out.{{id, name, kind}} AS target, position, param, optional, "
                    f"declared, nullable FROM {table} WHERE in = $id ORDER BY position",
                    {"id": record},
                )
                result[key] = [
                    _plain(row) for row in (rows[0] if rows else []) if row.get("target")
                ]
            except Exception as exc:
                log.debug("types %s: %s", table, exc)
                result[key] = []
        return result

    def _owner(self, card: dict[str, Any]) -> dict[str, Any] | None:
        parent_id = card.get("parent_id")
        if not parent_id:
            return None
        try:
            rows = self._execute(
                "SELECT id, name, kind, type_name, english_name, syntax, min_version, "
                "versions, aka, description FROM ONLY $id",
                {"id": RecordID("card", str(parent_id).split(":", 1)[1])},
            )
        except Exception as exc:
            log.debug("owner: %s", exc)
            return None
        if not rows or not rows[0]:
            return None
        owner = _plain(rows[0])
        owner["description"] = _cut(owner.get("description"), 400)
        return owner

    def _examples(self, record: RecordID) -> list[dict[str, Any]]:
        try:
            rows = self._execute(
                "SELECT <-example_of<-card.{id, name, code, description} AS items FROM ONLY $id",
                {"id": record},
            )
            items = (rows[0].get("items") if rows and rows[0] else None) or []
            # some example cards have empty code but useful description
            out = []
            for item in items:
                if not isinstance(item, dict):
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

    def _see_also(self, record: RecordID) -> list[dict[str, Any]]:
        try:
            rows = self._execute(
                "SELECT ->see_also->card.{id, name, kind, version} AS items FROM ONLY $id",
                {"id": record},
            )
            items = (rows[0].get("items") if rows and rows[0] else None) or []
            return [_plain(item) for item in items if isinstance(item, dict)]
        except Exception as exc:
            log.debug("see_also: %s", exc)
            return []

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
                }
            )
        return history

    # -- graph -----------------------------------------------------------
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

    def _neighbors_impl(self, name: str, *, direction: str = "both", relation: str | None = None, limit: int = 50) -> dict[str, Any]:
        rows = self._find_object(name)
        if not rows:
            miss = {
                "name": name,
                "found": False,
                "suggestions": self._suggest(name),
                "hint": "Укажите точное имя объекта или Type.Member из результатов search(); также принимаются record/canonical ID.",
            }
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
                            "SELECT ->?->card.{name, kind, syntax, id} AS items FROM ONLY $id",
                            {"id": rid},
                        )
                        items = (mrows[0].get("items") if mrows and mrows[0] else None) or []
                        ql = member.lower()
                        cands = []
                        seen: set[str] = set()
                        for item in items:
                            if not isinstance(item, dict):
                                continue
                            if str(item.get("kind") or "") not in {"method", "property", "constructor"}:
                                continue
                            item = _display_member(_plain(item))
                            n = str(item.get("name") or "")
                            nl = n.lower()
                            if ql in nl or nl in ql:
                                k = f"{item.get('kind')}:{nl}"
                                if k in seen:
                                    continue
                                seen.add(k)
                                cands.append(
                                    {
                                        "name": n,
                                        "kind": item.get("kind"),
                                        "syntax": item.get("syntax"),
                                        "id": str(item.get("id")) if item.get("id") is not None else None,
                                    }
                                )
                        if not cands:
                            import difflib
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
                            scored = [(difflib.SequenceMatcher(None, ql, str(it.get('name') or '').lower()).ratio(), it) for it in names]
                            scored.sort(key=lambda x: -x[0])
                            for score, item in scored[:5]:
                                if score < 0.2:
                                    continue
                                cands.append({
                                    "name": item.get("name"),
                                    "kind": item.get("kind"),
                                    "syntax": item.get("syntax"),
                                    "id": str(item.get("id")) if item.get("id") is not None else None,
                                })
                        if cands:
                            miss["member_suggestions"] = cands[:10]
                            miss["suggestions"] = [c.get('name') for c in cands[:10] if c.get('name')]
                            miss["hint"] = (
                                f"Тип '{pr[0].get('name')}' найден, но член '{member}' не найден. "
                                "Смотрите member_suggestions (связанные члены; проверьте kind)."
                            )
                    except Exception:
                        pass
            return miss
        record = RecordID("card", rows[0]["id"].split(":", 1)[1])
        edges: list[dict[str, Any]] = []
        seen_edges: set[str] = set()
        if relation and relation not in EDGE_LABELS:
            return {
                "found": True,
                "object": rows[0],
                "edges": [],
                "error": f"Неизвестная связь '{relation}'",
                "available_relations": RELATION_TABLES,
                "hint": "Укажите relation из available_relations или уберите фильтр relation.",
            }
        tables = [relation] if relation in EDGE_LABELS else RELATION_TABLES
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
        return {"found": True, "object": rows[0], "edges": edges[:limit], "total_edges": len(edges), "truncated": len(edges) > limit}

    def similar(self, name: str, *, limit: int = 10) -> dict[str, Any]:
        rows = self._find_object(name)
        if not rows:
            return {
                "name": name,
                "found": False,
                "suggestions": self._suggest(name),
                "hint": "Укажите точное имя объекта или Type.Member из результатов search(); также принимаются record/canonical ID.",
            }
        card = rows[0]
        full = self._execute(
            "SELECT embedding FROM ONLY $id",
            {"id": RecordID("card", card["id"].split(":", 1)[1])},
        )
        vector = full[0].get("embedding") if full and full[0] else None
        if not vector:
            return {"found": True, "object": card, "similar": []}
        dense_rows = self._dense_rows("embedding", vector, limit=limit + 24)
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
            if len(dense_hits) >= limit * 3:
                break
        grouped = self._group(dense_hits)
        filtered = []
        for g in grouped:
            if self_canonical and g.get('canonical_id') == self_canonical:
                continue
            src = g.get("sources") or {}
            if "dense_similarity" in src:
                g["similarity"] = round(float(src["dense_similarity"]), 6)
            filtered.append(g)
            if len(filtered) >= limit:
                break
        return {"found": True, "object": card, "similar": filtered}

    def path(self, source: str, target: str, *, max_depth: int = 4) -> dict[str, Any]:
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
        if not start_rows or not end_rows:
            miss: dict[str, Any] = {
                "found": False,
                "resolved": resolution,
                "auto_resolved": auto_resolved,
                "suggestions": {
                    "source": [] if start_rows else self._suggest(source),
                    "target": [] if end_rows else self._suggest(target),
                },
                "hint": "Укажите точные имена/ID объектов из результатов search(); также принимаются card:/canonical ID.",
            }
            if start_rows:
                miss["source"] = {k: start_rows[0].get(k) for k in ('id','name','kind','type_name','canonical_id','versions') if start_rows[0].get(k) is not None}
            if end_rows:
                miss["target"] = {k: end_rows[0].get(k) for k in ('id','name','kind','type_name','canonical_id','versions') if end_rows[0].get(k) is not None}
            if auto_resolved:
                detail = "; ".join(f"{role}: '{resolution[role]['query']}' → '{resolution[role]['name']}'" for role in auto_resolved)
                miss["hint"] += f" Обратите внимание на неявную резолюцию: {detail}."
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
                        "SELECT ->?->card.{name, kind, syntax, id} AS items FROM ONLY $id",
                        {"id": rid},
                    )
                    items = (mrows[0].get("items") if mrows and mrows[0] else None) or []
                    ql = member.lower()
                    cands = []
                    seen: set[str] = set()
                    for item in items:
                        if not isinstance(item, dict):
                            continue
                        n = str(item.get("name") or "")
                        nl = n.lower()
                        if ql in nl or nl in ql:
                            k = f"{item.get('kind')}:{nl}"
                            if k in seen:
                                continue
                            seen.add(k)
                            cands.append(
                                {
                                    "name": n,
                                    "kind": item.get("kind"),
                                    "syntax": item.get("syntax"),
                                    "id": str(item.get("id")) if item.get("id") is not None else None,
                                }
                            )
                    if not cands:
                        import difflib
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
                        scored = [(difflib.SequenceMatcher(None, ql, str(it.get('name') or '').lower()).ratio(), it) for it in names]
                        scored.sort(key=lambda x: -x[0])
                        for score, item in scored[:5]:
                            if score < 0.2:
                                continue
                            cands.append({
                                "name": item.get("name"),
                                "kind": item.get("kind"),
                                "syntax": item.get("syntax"),
                                "id": str(item.get("id")) if item.get("id") is not None else None,
                            })
                    if cands:
                        miss.setdefault("member_suggestions", {})[role] = cands[:10]
                        # keep root suggestions but add explicit member suggestions
                        miss.setdefault('member_suggestions_names', {})[role] = [c.get('name') for c in cands[:10] if c.get('name')]
                        miss["hint"] = (
                            f"Тип '{pr[0].get('name')}' найден, но член '{member}' не найден. "
                            "Смотрите member_suggestions (связанные члены; проверьте kind)."
                        )
                except Exception:
                    pass
            return miss
        start, goal = start_rows[0]["id"], end_rows[0]["id"]

        def _compact_node(row):
            row = _display_member(row)
            return {k: row.get(k) for k in ("id","name","kind","type_name","english_name","canonical_id","versions") if row.get(k) is not None}

        if start == goal:
            return {
                "found": True, "path": [_compact_node(start_rows[0])], "edges": [], "length": 0,
                "resolved": resolution, "auto_resolved": auto_resolved,
            }
        frontier = [(start, [start_rows[0]], [])]  # (node, trail, edge_trail)
        seen = {start}
        for _ in range(max_depth):
            next_frontier = []
            for node, trail, etrail in frontier:
                for neighbor, rel in self._adjacent_edges(node):
                    if neighbor in seen:
                        continue
                    rows = self._load_cards([neighbor])
                    row = rows.get(neighbor)
                    if row is None:
                        continue
                    seen.add(neighbor)
                    edge = {"from": node, "to": neighbor, "relation": rel, "label": EDGE_LABELS.get(rel, ("", ""))[1]}
                    if neighbor == goal:
                        nodes = trail + [row]
                        return {
                            "found": True,
                            "path": [_compact_node(n) for n in nodes],
                            "edges": [*(etrail), edge],
                            "length": len(trail),
                            "resolved": resolution,
                            "auto_resolved": auto_resolved,
                        }
                    next_frontier.append((neighbor, trail + [row], [*etrail, edge]))
            frontier = next_frontier
            if not frontier:
                break
        return {
            "found": False, "source": _compact_node(start_rows[0]), "target": _compact_node(end_rows[0]),
            "resolved": resolution, "auto_resolved": auto_resolved,
            "hint": "Путь не найден в пределах max_depth.",
        }

    def _adjacent(self, record: str) -> list[str]:
        return [n for n, _ in self._adjacent_edges(record)]

    def _adjacent_edges(self, record: str) -> list[tuple[str, str]]:
        rid = RecordID("card", record.split(":", 1)[1])
        found: list[tuple[str, str]] = []
        for table in RELATION_TABLES:
            try:
                result = self._execute(
                    f"SELECT ->{table}->card AS out FROM ONLY $id", {"id": rid}
                )
                row = result[0] if result and result[0] else {}
                for item in (row.get("out") if isinstance(row, dict) else None) or []:
                    if isinstance(item, RecordID):
                        found.append((str(item), table))
            except Exception as exc:
                log.debug("adjacent %s: %s", table, exc)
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

        cache_key = (str(query or ""), int(limit), str(relation or ""))
        with self._cache_lock:
            cached = self._edges_cache.get(cache_key)
        if cached is not None:
            return copy.deepcopy(cached)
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
        probes = probes2[:6]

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
                        f"WHERE text @1@ $q ORDER BY score DESC LIMIT {max(int(limit), 20)}",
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
                        # de-prioritize noisy version_of unless explicitly requested
                        if table == 'version_of' and relation != 'version_of':
                            score *= 0.2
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
            strong = 0
            for t in toks:
                st = _stem(t)
                if st == 'возвращ':
                    continue  # present in almost every returns_type text; not discriminative
                if (st and st in endpoint_blob) or (t and t in endpoint_blob):
                    strong += 1
            e['_name_overlap'] = strong
            # "таблицу значений" -> endpoint "ТаблицаЗначений": both stems in the entity name.
            entity_relation = e.get('relation') in {
                'returns_type', 'param_type', 'property_type', 'iter_element', 'has_property',
            }
            if entity_relation and 'таблиц' in endpoint_blob and 'значен' in endpoint_blob:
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
        found = found[:limit]
        for e in found:
            e.pop('_name_overlap', None)
            e.pop('_overlap', None)
            for side in ('in', 'out'):
                v = e.get(side)
                if isinstance(v, str) and v in names:
                    compact = {k: names[v].get(k) for k in ('id','name','kind','type_name','syntax') if names[v].get(k)}
                    compact = _display_member(compact)
                    compact.pop('syntax', None)
                    e[side] = compact
        result: dict[str, Any] = {"query": query, "edges": found, "relations_scanned": scanned}
        if relation and relation not in EDGE_LABELS:
            result["warning"] = f"Неизвестная связь '{relation}', просмотрены все связи"
            result["available_relations"] = RELATION_TABLES
        if found and re.search(r"параметр|param", q, re.IGNORECASE):
            prop_hits = sum(1 for e in found if e.get("relation") == "has_property")
            if prop_hits >= max(2, len(found) // 2):
                result["hint"] = (
                    "edges ищет по тексту связи, а не по составу параметров. Для параметров "
                    "используйте relation='param_type' или object('Тип') → types.params."
                )
        if not found:
            result["hint"] = (
                "Совпадений по тексту связей нет. Попробуйте короче фразу на русском/английском (например 'возвращает ТаблицаЗначений'), "
                "уберите relation filter или используйте graph(mode='neighbors', name='...') для конкретного объекта."
            )
        if errors:
            result["errors"] = errors
        with self._cache_lock:
            if len(self._edges_cache) >= 128:
                self._edges_cache.clear()
            self._edges_cache[cache_key] = copy.deepcopy(result)
        return result

    def sql(self, query: str, params: dict[str, Any] | None = None) -> Any:
        try:
            query = ensure_read_only(query)
        except ValueError as exc:
            return {
                "ok": False,
                "is_error": True,
                "error": str(exc),
                "hint": "Разрешён один read-only запрос (SELECT/INFO/SHOW/RETURN). Для изменений данных используйте сборку/администрирование, а не MCP sql.",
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
        # Common agent trap: count() without GROUP ALL returns 1 per row.
        ql = query.lower()
        rewrite_note = None
        limit_capped = False
        if re.search(r"\bcount\s*\(", ql) and "group all" not in ql and "group by" not in ql and ql.lstrip().startswith("select"):
            # auto-rewrite safe aggregate shape: SELECT count() ... GROUP ALL
            if not re.search(r"\blimit\b|\bsplit\b|\bfetch\b", ql):
                query2 = query.rstrip().rstrip(';') + " GROUP ALL"
                rewrite_note = "Авто-добавлен GROUP ALL для корректного агрегатного count(); исходный запрос без GROUP ALL возвращает count на каждую строку."
                query = query2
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
            rewrite_note = (rewrite_note + " " if rewrite_note else "") + cap_note
            limit_capped = True
        try:
            raw = self._execute(query, params)
        except Exception as exc:
            msg = str(exc)
            hint = (
                "Проверьте синтаксис SurrealQL и имена таблиц/полей (card, relation_meta, manifest, synonym, has_method, returns_type, ...). "
                "Для кириллических имён полей и псевдонимов используйте backticks (`Имя`) или ASCII-псевдоним (AS total)."
            )
            if 'parse' in msg.lower() or 'syntax' in msg.lower():
                hint = "Синтаксическая ошибка SurrealQL. " + hint
            resp = {"ok": False, "is_error": True, "error": msg, "query": query, "hint": hint}
            if 'parse' in msg.lower() and re.search(r"\bAS\s+['\"`]?[А-Яа-яЁё]", query, re.IGNORECASE):
                resp["error_ru"] = (
                    "Синтаксическая ошибка SurrealQL. Возможная причина: кириллический псевдоним после AS "
                    "или кириллическое имя поля без backticks. Используйте ASCII-псевдоним (AS total) "
                    "или обратные кавычки для кириллического имени; исходное сообщение сохранено в error."
                )
            elif "does not exist" in msg.lower() or "unknown table" in msg.lower():
                resp["error_ru"] = (
                    "Таблица, поле или record ID не найдены. Проверьте имена таблиц (card, manifest, synonym, "
                    "relation_meta, has_method, returns_type и другие связи) и синтаксис SurrealQL. "
                    "Исходное сообщение движка сохранено в error."
                )
            elif not re.search(r"[А-Яа-яЁё]", msg):
                lead = (
                    "Синтаксическая ошибка SurrealQL."
                    if "parse" in msg.lower() or "syntax" in msg.lower()
                    else "Ошибка выполнения SurrealQL."
                )
                resp["error_ru"] = (
                    f"{lead} Проверьте синтаксис, имена таблиц/полей и типы значений. "
                    "Исходное сообщение движка сохранено в error."
                )
            return resp

        out = _plain(raw)
        def _trim(v, depth=0):
            if depth > 6:
                return v
            if isinstance(v, list):
                if len(v) > 32 and all(isinstance(x, (int, float)) for x in v[:8]):
                    return {"omitted": "numeric_vector", "size": len(v)}
                return [_trim(x, depth+1) for x in v[:200]] + ([{"truncated_items": len(v)-200}] if len(v) > 200 else [])
            if isinstance(v, dict):
                outd = {}
                for k, vv in list(v.items())[:120]:
                    if k in ('embedding', 'title_embedding') and isinstance(vv, list):
                        outd[k] = {"omitted": "embedding", "size": len(vv)}
                    elif k in ('sparse_indices', 'sparse_values') and isinstance(vv, list):
                        outd[k] = {"omitted": "sparse_vector", "size": len(vv)}
                    else:
                        outd[k] = _trim(vv, depth+1)
                if len(v) > 120:
                    outd['...'] = f"{len(v)-120} more keys"
                return outd
            if isinstance(v, str) and len(v) > 4000:
                return v[:4000] + f"...(+{len(v)-4000} chars)"
            return v

        trimmed = _trim(out)
        # Normalize to stable agent-friendly shape.
        rows = trimmed if isinstance(trimmed, list) else [trimmed]
        # Surreal execute may return list-of-result-sets; unwrap single SELECT result set.
        if len(rows) == 1 and isinstance(rows[0], list):
            rows = rows[0]
        # Top-level row cap (in addition to nested collections) with an explicit flag.
        top_capped = max(0, len(rows) - 200)
        rows = rows[:200]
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
            "query": query,
            "rows": clean_rows,
            "count": len(clean_rows),
            "truncated": truncated,
        }
        if rewrite_note:
            result["note"] = rewrite_note
        if truncated and not limit_capped:
            detail = (
                f"Возвращено не более 200 строк (пропущено {top_capped}); уточните WHERE или используйте агрегат."
                if top_capped
                else "LIMIT уменьшен до 200; уточните WHERE или используйте агрегат."
                if limit_capped
                else "Возвращено не более 200 элементов вложенных данных; уточните SELECT или добавьте LIMIT/агрегат."
            )
            result["note"] = (result.get("note", "") + " " if result.get("note") else "") + detail
        if not clean_rows:
            result["hint"] = "Запрос выполнен, но строк нет. Проверьте фильтры/имена полей или уберите WHERE/LIMIT."
        return result


__all__ = ["Searcher", "Hit", "WEIGHTS", "RRF_K"]
