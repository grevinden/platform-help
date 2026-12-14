"""Hybrid search over the platform-help graph.

Every query goes through several independent channels (exact names, three
lexical indexes, two dense spaces, learned sparse weights, ColBERT late
interaction and the edge graph), fused with weighted reciprocal rank fusion and
finished by a cross-encoder rerank.  Results are grouped by ``canonical_id`` so
one answer shows the object in every indexed platform version at once.
"""

from __future__ import annotations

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
        raise ValueError("empty query")
    body = text[:-1].rstrip() if text.endswith(";") else text
    if ";" in body:
        raise ValueError("only one read-only statement is allowed")
    script = _strip_literals(body).strip()
    first = script.split(None, 1)[0].rstrip("(") if script else ""
    if first not in _READ_ONLY_STARTS:
        raise ValueError("only SELECT/INFO/SHOW/RETURN queries are allowed")
    words = set(re.findall(r"[a-z_][a-z0-9_]*", script))
    forbidden = sorted(words & _MUTATIONS)
    if forbidden:
        raise ValueError(f"read-only query only, found: {', '.join(forbidden)}")
    for prefix in _SIDE_EFFECT_PREFIXES:
        if prefix in script:
            raise ValueError(f"read-only query only, {prefix} is disabled")
    return text


@dataclass
class Hit:
    id: str
    score: float = 0.0
    sources: dict[str, float] | None = None


class Searcher:
    """Owns the database handle, the sidecar and the embedding client."""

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
        self._lock = threading.RLock()
        self._card_keys = [key for key in self.sidecar.keys if not key.startswith("r")]
        self.synonyms = self._load_synonyms()

    # -- lifecycle -------------------------------------------------------
    def close(self) -> None:
        with self._lock:
            self.db.close()
            if self.embed is not None:
                self.embed.close()

    def stats(self) -> dict[str, Any]:
        with self._lock:
            return _plain(stats(self.db))

    def _load_synonyms(self) -> dict[str, list[str]]:
        """Russian <-> English pairs from the corpus, for query expansion."""
        try:
            rows = execute(self.db, "SELECT term, expansion FROM synonym")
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
        rows = execute(
            self.db,
            "SELECT id FROM card WHERE name = $q OR $ql IN keys "
            "OR string::lowercase(name) = $ql OR english_name = $q LIMIT 40",
            {"q": query, "ql": query.lower()},
        )
        return [str(row["id"]) for row in (rows[0] if rows else [])]

    def _synonym_ids(self, query: str) -> list[str]:
        """Exact hits under the other language of the same name."""
        key = " ".join(query.lower().replace("ё", "е").split())
        expansions = self.synonyms.get(key) or []
        found: list[str] = []
        for expansion in expansions[:4]:
            found.extend(self._exact(expansion))
        return list(dict.fromkeys(found))

    def _fts(self, field: str, index: str, query: str, limit: int = 60) -> list[str]:
        rows = execute(
            self.db,
            f"SELECT id, search::score(1) AS score FROM card "
            f"WHERE {field} @1@ $q ORDER BY score DESC LIMIT $k",
            {"q": query, "k": limit},
        )
        return [str(row["id"]) for row in (rows[0] if rows else [])]

    def _dense(self, field: str, vector: list[float], limit: int = 80) -> list[str]:
        rows = execute(
            self.db,
            f"SELECT id FROM card WHERE {field} <|{int(limit)},200|> $v",
            {"v": vector},
        )
        return [str(row["id"]) for row in (rows[0] if rows else [])]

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
                    rows = execute(
                        self.db,
                        f"SELECT in FROM {table} WHERE embedding <|12,200|> $v",
                        {"v": vector},
                    )
                    found.extend(str(row["in"]) for row in (rows[0] if rows else []))
                except Exception as exc:
                    log.debug("edge vector channel %s: %s", table, exc)
        for table in RELATION_TABLES:
            try:
                rows = execute(
                    self.db,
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
                rows = execute(
                    self.db,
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
        rows = execute(
            self.db,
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
                    "kind": row["kind"],
                    "name": row["name"],
                    "type": row.get("type_name"),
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
            group["states"].append(
                {
                    "versions": row.get("versions") or [row.get("version")],
                    "id": row["id"],
                    "name": row["name"],
                    "aka": row.get("aka") or [],
                    "syntax": row.get("syntax"),
                    "min_version": row.get("min_version"),
                    "contexts": row.get("contexts") or [],
                    "returns": row.get("returns") or [],
                    "params": [
                        {
                            "name": param.get("name"),
                            "type": param.get("type"),
                            "optional": param.get("optional"),
                        }
                        for param in (row.get("params") or [])
                    ],
                    "description": _cut(row.get("description"), 400),
                }
            )
            group["score"] = max(group["score"], round(hit.score, 6))
        for group in groups.values():
            group["versions"].sort()
            group["states"].sort(key=lambda item: _version_key(item["versions"][0]))
            if len(group["states"]) > 1:
                group["changed"] = (
                    len({item["name"] for item in group["states"]}) > 1
                    or len({item["syntax"] for item in group["states"]}) > 1
                    or len({item["description"] for item in group["states"]}) > 1
                )
        return [groups[key] for key in order]

    # -- public API ------------------------------------------------------
    def search(
        self,
        query: str,
        *,
        limit: int = 10,
        version: str | None = None,
        kind: str | None = None,
    ) -> dict[str, Any]:
        query = " ".join((query or "").split())
        if not query:
            return {"query": query, "results": [], "versions": self.versions}
        with self._lock:
            hits, vectors = self._collect(query, version=version)
            if not hits:
                return {
                    "query": query,
                    "results": [],
                    "suggestions": self._suggest(query),
                    "versions": self.versions,
                }
            if version:
                rows = self._load_cards(list(hits))
                for record, row in rows.items():
                    if not self._in_version(row, version):
                        hits.pop(record, None)
                if not hits:
                    return {"query": query, "results": [], "versions": self.versions}
            if vectors.get("colbert"):
                self._apply_colbert(vectors["colbert"], hits)
            self._graph_boost(hits)
            self._rerank(query, hits)
            ordered = sorted(hits.values(), key=lambda hit: -hit.score)
            if kind:
                rows = self._load_cards([hit.id for hit in ordered])
                ordered = [
                    hit
                    for hit in ordered
                    if (rows.get(hit.id) or {}).get("kind") == kind
                ]
            results = self._group(ordered[: max(limit * 3, 12)])
            return {
                "query": query,
                "results": results[:limit],
                "versions": self.versions,
            }

    def _suggest(self, query: str, limit: int = 5) -> list[str]:
        """Near misses: trigrams first, fuzzy names only when the index misses."""
        try:
            rows = execute(
                self.db,
                "SELECT name, search::score(1) AS score FROM card "
                "WHERE keys_trigram @1@ $q ORDER BY score DESC LIMIT $k",
                {"q": query, "k": limit},
            )
            names = [row["name"] for row in (rows[0] if rows else []) if row.get("name")]
        except Exception as exc:
            log.debug("suggestions via trigrams: %s", exc)
            names = []
        if names:
            return names
        try:
            rows = execute(
                self.db,
                "SELECT name, string::similarity::fuzzy(name, $q) AS score FROM card "
                "ORDER BY score DESC LIMIT $k",
                {"q": query, "k": limit},
            )
        except Exception as exc:
            log.debug("suggestions: %s", exc)
            return []
        return [row["name"] for row in (rows[0] if rows else []) if row.get("score")]

    def object(self, name: str, *, version: str | None = None) -> dict[str, Any]:
        """Everything about one object: identity, signature, members, edges, history."""
        name = (name or "").strip()
        if not name:
            return {"error": "empty name"}
        with self._lock:
            rows = self._find_object(name, version=version)
            if not rows:
                return {"name": name, "found": False, "suggestions": self._suggest(name)}
            primary = rows[0]
            record = RecordID("card", primary["id"].split(":", 1)[1])
            members = self._members(record, primary)
            examples = self._examples(record)
            see_also = self._see_also(record)
            types = self._types(record)
            owner = self._owner(primary)
            versions = self._history(primary.get("canonical_id"))
            return {
                "found": True,
                "object": primary,
                "owner": owner,
                "members": members,
                "types": types,
                "examples": examples,
                "see_also": see_also,
                "versions": versions,
                "changed": len(versions) > 1,
            }

    def _find_object(self, name: str, *, version: str | None = None) -> list[dict[str, Any]]:
        rows = execute(
            self.db,
            f"SELECT {CARD_FIELDS} FROM card WHERE name = $q OR $ql IN keys "
            f"OR string::lowercase(name) = $ql "
            f"{'AND $version IN versions' if version else ''} "
            f"ORDER BY version DESC LIMIT 40",
            {"q": name, "ql": name.lower(), "version": version},
        )
        found = [_plain(row) for row in (rows[0] if rows else [])]
        if not found and "." in name:
            parent, member = name.rsplit(".", 1)
            rows = execute(
                self.db,
                f"SELECT {CARD_FIELDS} FROM card WHERE name = $member "
                f"AND (type_name = $parent OR type_english = $parent) "
                f"{'AND $version IN versions' if version else ''} LIMIT 40",
                {"member": member, "parent": parent, "version": version},
            )
            found = [_plain(row) for row in (rows[0] if rows else [])]
        if found and not version:
            exact = [
                row
                for row in found
                if row["name"] == name or name.lower() in (row.get("keys") or [])
            ]
            found = exact or found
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
                rows = execute(
                    self.db,
                    f"SELECT ->{table}->card.{{id, name, syntax, kind, is_readonly}} AS items "
                    f"FROM ONLY $id",
                    {"id": record},
                )
                items = (rows[0].get("items") if rows and rows[0] else None) or []
                result[key] = [
                    _plain(item) for item in items if isinstance(item, dict) and item.get("name")
                ]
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
                rows = execute(
                    self.db,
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
            rows = execute(
                self.db,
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
            rows = execute(
                self.db,
                "SELECT <-example_of<-card.{id, name, code, description} AS items FROM ONLY $id",
                {"id": record},
            )
            items = (rows[0].get("items") if rows and rows[0] else None) or []
            return [_plain(item) for item in items if isinstance(item, dict)]
        except Exception as exc:
            log.debug("examples: %s", exc)
            return []

    def _see_also(self, record: RecordID) -> list[dict[str, Any]]:
        try:
            rows = execute(
                self.db,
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
        rows = execute(
            self.db,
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
                    "params": [
                        {"name": p.get("name"), "type": p.get("type")}
                        for p in (plain.get("params") or [])
                    ],
                    "returns": plain.get("returns") or [],
                    "description": _cut(plain.get("description"), 500),
                }
            )
        return history

    # -- graph -----------------------------------------------------------
    def neighbors(self, name: str, *, direction: str = "both", limit: int = 50) -> dict[str, Any]:
        with self._lock:
            rows = self._find_object(name)
            if not rows:
                return {"name": name, "found": False, "suggestions": self._suggest(name)}
            record = RecordID("card", rows[0]["id"].split(":", 1)[1])
            edges: list[dict[str, Any]] = []
            for table in RELATION_TABLES:
                for arrow, label in (("->", "out"), ("<-", "in")):
                    if direction != "both" and direction != label:
                        continue
                    try:
                        sql = (
                            f"SELECT {arrow}{table}{arrow}card.{{id, name, kind, version}} AS nodes "
                            f"FROM ONLY $id"
                        )
                        result = execute(self.db, sql, {"id": record})
                        nodes = (result[0].get("nodes") if result and result[0] else None) or []
                        for node in nodes:
                            if isinstance(node, dict) and node.get("name"):
                                plain = _plain(node)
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
            return {"found": True, "object": rows[0], "edges": edges[:limit]}

    def similar(self, name: str, *, limit: int = 10) -> dict[str, Any]:
        with self._lock:
            rows = self._find_object(name)
            if not rows:
                return {"name": name, "found": False, "suggestions": self._suggest(name)}
            card = rows[0]
            full = execute(
                self.db, "SELECT embedding FROM ONLY $id",
                {"id": RecordID("card", card["id"].split(":", 1)[1])},
            )
            vector = full[0].get("embedding") if full and full[0] else None
            if not vector:
                return {"found": True, "object": card, "similar": []}
            hits = self._dense("embedding", vector, limit=limit + 1)
            hits = [hit for hit in hits if hit != card["id"]][:limit]
            return {"found": True, "object": card, "similar": self._group([Hit(h) for h in hits])}

    def path(self, source: str, target: str, *, max_depth: int = 4) -> dict[str, Any]:
        with self._lock:
            start_rows = self._find_object(source)
            end_rows = self._find_object(target)
            if not start_rows or not end_rows:
                return {
                    "found": False,
                    "source": start_rows[0] if start_rows else None,
                    "target": end_rows[0] if end_rows else None,
                }
            start, goal = start_rows[0]["id"], end_rows[0]["id"]
            if start == goal:
                return {"found": True, "path": [start_rows[0]], "length": 0}
            frontier = [(start, [start_rows[0]])]
            seen = {start}
            for _ in range(max_depth):
                next_frontier = []
                for node, trail in frontier:
                    for neighbor in self._adjacent(node):
                        if neighbor in seen:
                            continue
                        rows = self._load_cards([neighbor])
                        row = rows.get(neighbor)
                        if row is None:
                            continue
                        seen.add(neighbor)
                        if neighbor == goal:
                            return {
                                "found": True,
                                "path": trail + [row],
                                "length": len(trail),
                            }
                        next_frontier.append((neighbor, trail + [row]))
                frontier = next_frontier
                if not frontier:
                    break
            return {"found": False, "source": start_rows[0], "target": end_rows[0]}

    def _adjacent(self, record: str) -> list[str]:
        rid = RecordID("card", record.split(":", 1)[1])
        found: list[str] = []
        for table in RELATION_TABLES:
            try:
                result = execute(
                    self.db, f"SELECT ->{table}->card AS out FROM ONLY $id", {"id": rid}
                )
                row = result[0] if result and result[0] else {}
                for item in (row.get("out") if isinstance(row, dict) else None) or []:
                    if isinstance(item, RecordID):
                        found.append(str(item))
            except Exception as exc:
                log.debug("adjacent %s: %s", table, exc)
        return found

    def edges(self, query: str, *, limit: int = 20, relation: str | None = None) -> dict[str, Any]:
        """Search relations as sentences: "what returns a ValueTable"."""
        with self._lock:
            tables = [relation] if relation in EDGE_LABELS else RELATION_TABLES
            found: list[dict[str, Any]] = []
            for table in tables:
                try:
                    rows = execute(
                        self.db,
                        f"SELECT id, in, out, text, search::score(1) AS score FROM {table} "
                        f"WHERE text @1@ $q ORDER BY score DESC LIMIT $k",
                        {"q": query, "k": limit},
                    )
                    for row in rows[0] if rows else []:
                        plain = _plain(row)
                        plain["relation"] = table
                        plain["label"] = EDGE_LABELS.get(table, ("", ""))
                        found.append(plain)
                except Exception as exc:
                    log.debug("edges %s: %s", table, exc)
            found.sort(key=lambda item: -(item.get("score") or 0))
            return {"query": query, "edges": found[:limit]}

    def sql(self, query: str, params: dict[str, Any] | None = None) -> Any:
        query = ensure_read_only(query)
        with self._lock:
            return _plain(execute(self.db, query, params))


__all__ = ["Searcher", "Hit", "WEIGHTS", "RRF_K"]
