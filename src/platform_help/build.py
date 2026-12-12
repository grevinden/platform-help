"""Build the served database from a root directory of platform help archives.

Input layout::

    /hbk/8.3.27.2490/shcntx_ru.hbk
    /hbk/8.3.27.2490/shlang_ru.hbk
    /hbk/8.3.24.1000/shcntx_ru.hbk
    /hbk/8.3.24.1000/shlang_ru.hbk

Every version is extracted with the ``html-parser`` binary (the extractor of
bsl-analyzer, MIT), turned into graph cards and edges, embedded (dense + sparse +
ColBERT) and loaded into one database.  ``bsl-analyzer platform-help package`` is
deliberately not used: it refuses archives older than the newest help corpus
because curated overlays name members that old releases lack, while the raw
extractor accepts every archive and produces the same JSON byte for byte (checked
against the published 8.3.27.2490 package).

Cross-version ``version_of`` edges connect the same object in adjacent versions.
The build is always full: wipe, then embed and load.

Extraction can be skipped when the parsed corpora are already present::

    corpora/8.3.27.2490/platform_data.json
    corpora/8.3.27.2490/manifest.json

``build(..., reuse_corpora=True)`` verifies each corpus against the sha256 in
its manifest and does not need the ``.hbk`` archives at all.
"""

from __future__ import annotations

import gzip
import hashlib
import json
import logging
import re
import shutil
import subprocess
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from surrealdb import RecordID

from . import __version__
from .cards import (
    EDGE_META,
    Graph,
    build_graph,
    build_synonyms,
    card_cache_signature,
    edge_cache_signature,
    endpoint_signatures,
    fill_edge_texts,
    link_cross_version_refs,
    load_corpus,
    merge_versions,
    record_id,
    summarize,
)
from .embcache import (
    CachedVector,
    CacheMiss,
    EmbeddingCache,
    content_key,
    file_digest,
    from_service,
    text_key,
)
from .embed import EmbeddingService
from .sidecar import SidecarWriter
from .store import (
    chunks,
    connect,
    define_indexes,
    define_schema,
    execute,
    prepare_card,
    prepare_edge,
    utc_now,
    write_manifest,
    write_relation_meta,
)

log = logging.getLogger(__name__)

DEFAULT_EMBED_URL = "http://192.168.1.99:60174"
DEFAULT_MODEL = "bge-m3"
DIMENSIONS = 1024
CARD_TEXT_LIMIT = 6000
EDGE_TEXT_LIMIT = 1000
REQUIRED_FILES = ("shcntx_ru.hbk", "shlang_ru.hbk")
DEFAULT_EXTRACTOR = "html-parser"
EXTRACTOR_VERSION = "html-parser/0.1.0+hbk1"


def discover_versions(root: str | Path) -> list[tuple[str, Path]]:
    """Return ``[(version, hbk_dir)]`` for every version directory under root."""
    root = Path(root)
    if not root.is_dir():
        raise FileNotFoundError(f"hbk root not found: {root}")
    if all((root / name).exists() for name in REQUIRED_FILES):
        return [(root.name, root)]
    versions: list[tuple[str, Path]] = []
    for child in sorted(root.iterdir()):
        if child.is_dir() and all((child / name).exists() for name in REQUIRED_FILES):
            versions.append((child.name, child))
    if not versions:
        raise FileNotFoundError(
            f"no platform archives under {root}; expected <version>/{REQUIRED_FILES[0]}"
        )
    return versions


def discover_corpora(root: str | Path) -> list[tuple[str, Path, Path]]:
    """Return ``[(version, corpus, manifest)]`` for already extracted corpora.

    A corpus may be stored as ``platform_data.json`` or, for the repository,
    as ``platform_data.json.gz`` (49 MB of JSON become 3.8 MB).
    """
    root = Path(root)
    if not root.is_dir():
        raise FileNotFoundError(f"corpus root not found: {root}")
    found: list[tuple[str, Path, Path]] = []
    for child in sorted(root.iterdir()):
        if not child.is_dir():
            continue
        manifest = child / "manifest.json"
        corpus = next(
            (
                child / name
                for name in ("platform_data.json", "platform_data.json.gz")
                if (child / name).exists()
            ),
            None,
        )
        if manifest.exists() and corpus is not None:
            found.append((child.name, corpus, manifest))
    if not found:
        raise FileNotFoundError(
            f"no extracted corpora under {root}; expected <version>/platform_data.json"
            ".gz and <version>/manifest.json"
        )
    return found


def load_corpus_file(path: str | Path) -> tuple[dict[str, Any], bytes]:
    """Load a plain or gzipped corpus; return it with the uncompressed bytes.

    The manifest's sha256 is always the hash of the uncompressed JSON, so the
    same manifest identifies both the plain and the gzipped copy.
    """
    path = Path(path)
    raw = path.read_bytes()
    if path.suffix == ".gz":
        raw = gzip.decompress(raw)
    return json.loads(raw), raw


def extract_version(
    hbk_dir: Path,
    version: str,
    corpus_root: Path,
    *,
    extractor: str = DEFAULT_EXTRACTOR,
) -> tuple[Path, Path]:
    """Extract one version's corpus with ``html-parser`` and write its manifest.

    The extractor is the html-parser binary of bsl-analyzer (MIT).  Unlike
    ``bsl-analyzer platform-help package`` it does not apply curated overlays, so
    it accepts archives of every release; on 8.3.27.2490 its output is byte for
    byte the package corpus (same sha256).
    """
    output = corpus_root / version
    corpus = output / "platform_data.json"
    manifest_path = output / "manifest.json"
    shutil.rmtree(output, ignore_errors=True)
    output.mkdir(parents=True, exist_ok=True)
    command = [extractor, "hbk", str(hbk_dir), str(corpus)]
    log.info("extracting %s: %s", version, " ".join(command))
    result = subprocess.run(command, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(
            f"html-parser failed for {version}: {result.stderr.strip() or result.stdout.strip()}"
        )
    digest = hashlib.sha256(corpus.read_bytes()).hexdigest()
    manifest = {
        "schema_version": 1,
        "corpus_id": f"platform-help-{version}",
        "platform_version": version,
        "extractor_version": EXTRACTOR_VERSION,
        "corpus_file": "platform_data.json",
        "sha256": digest,
    }
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return corpus, manifest_path


def read_manifest(path: str | Path) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


@dataclass(slots=True)
class _Slot:
    """One embedding input plus the cache keys that identify it."""

    text: str
    keys: tuple[str, ...]


def _version_sort_key(version: str) -> tuple[int, ...]:
    return tuple(int(part) for part in re.findall(r"[0-9]+", version))


def _card_slots(card: dict[str, Any]) -> tuple[_Slot, _Slot]:
    """Cache slots for the card body (ColBERT) and its title (hybrid)."""
    identity = card.get("canonical_id") or card["id"]
    signature = card_cache_signature(card)
    text = card["search_text"][:CARD_TEXT_LIMIT]
    title = card["title_text"]
    return (
        _Slot(
            text,
            (
                content_key("card", identity, signature),
                text_key("card", text, max_length=512),
            ),
        ),
        _Slot(
            title,
            (
                content_key("title", identity, signature),
                text_key("title", title),
            ),
        ),
    )


def _edge_slot(
    edge: dict[str, Any], endpoints: dict[str, tuple[str, str]]
) -> _Slot:
    text = (edge.get("text") or "")[:EDGE_TEXT_LIMIT]
    signature = edge_cache_signature(edge, endpoints)
    return _Slot(
        text,
        (
            content_key("edge", edge["kind"], signature),
            text_key("edge", text, max_length=256),
        ),
    )


def _vectors(
    pool: ThreadPoolExecutor,
    service: EmbeddingService,
    cache: EmbeddingCache | None,
    slots: Sequence[_Slot],
    *,
    colbert: bool,
    max_length: int = 512,
    offline: bool = False,
) -> list[CachedVector]:
    """Return vectors for the slots, embedding only cache misses."""
    out: list[CachedVector | None] = [None] * len(slots)
    missing: list[int] = []
    for index, slot in enumerate(slots):
        found = cache.lookup(slot.keys) if cache is not None else None
        if found is None:
            missing.append(index)
            if cache is not None:
                cache.misses += 1
        else:
            out[index] = found
    if not missing:
        return [vector for vector in out if vector is not None]
    if offline:
        raise CacheMiss(
            "offline mode: " + str(len(missing)) + " of " + str(len(slots))
            + " embeddings are not precomputed"
        )
    fresh = _encode(
        pool,
        service,
        [slots[index].text for index in missing],
        colbert=colbert,
        max_length=max_length,
    )
    for index, vector in zip(missing, fresh, strict=True):
        cached = from_service(vector)
        out[index] = cached
        if cache is not None and cache.writable:
            cache.put(slots[index].keys, cached)
    return [vector for vector in out if vector is not None]


def _encode(
    pool: ThreadPoolExecutor,
    service: EmbeddingService,
    texts: Sequence[str],
    *,
    colbert: bool,
    max_length: int = 512,
    sub_batch: int = 16,
) -> list[Any]:
    """Embed a batch with a few concurrent requests (the service scales ~1.5x)."""

    def call(part: Sequence[str]) -> list[Any]:
        if colbert:
            return service.encode_colbert(list(part), batch_size=len(part), max_length=max_length)
        return service.encode_hybrid(list(part), batch_size=len(part))

    parts = [texts[i : i + sub_batch] for i in range(0, len(texts), sub_batch)]
    out: list[Any] = []
    for result in pool.map(call, parts):
        out.extend(result)
    return out


def _write_cards(
    db: Any,
    service: EmbeddingService,
    pool: ThreadPoolExecutor,
    graph: Graph,
    sidecar: SidecarWriter,
    *,
    batch: int,
    cache: EmbeddingCache | None = None,
    offline: bool = False,
) -> None:
    total = len(graph.cards)
    done = 0
    for chunk in chunks(graph.cards, batch):
        slots = [_card_slots(card) for card in chunk]
        vectors = _vectors(
            pool,
            service,
            cache,
            [slot[0] for slot in slots],
            colbert=True,
            max_length=512,
            offline=offline,
        )
        titles = _vectors(
            pool,
            service,
            cache,
            [slot[1] for slot in slots],
            colbert=False,
            offline=offline,
        )
        rows = []
        for card, vector, title in zip(chunk, vectors, titles, strict=True):
            plain = vector.as_lists()
            sidecar.add(
                card["id"], vector.tokens, vector.sparse_indices, vector.sparse_values
            )
            row = prepare_card(card)
            row["embedding"] = plain["dense"]
            row["title_embedding"] = title.as_lists()["dense"]
            row["sparse_indices"] = plain.get("sparse_indices")
            row["sparse_values"] = plain.get("sparse_values")
            rows.append(row)
        execute(db, "INSERT INTO card $rows", {"rows": rows})
        done += len(chunk)
        log.info("%s cards %s/%s", graph.cards[0]["version"], done, total)


def _relate_batch(kind: str, rows: Any) -> tuple[str, dict[str, Any]]:
    """One query with many ``RELATE`` statements (relations need RELATE, not INSERT)."""
    statements: list[str] = []
    params: dict[str, Any] = {}
    for index, row in enumerate(rows):
        params[f"i{index}"] = row["in"]
        params[f"o{index}"] = row["out"]
        sets = []
        for name, value in row.items():
            if name in {"in", "out"} or value is None:
                continue
            params[f"a{index}_{name}"] = value
            sets.append(f"{name} = $a{index}_{name}")
        tail = f" SET {', '.join(sets)}" if sets else ""
        statements.append(f"RELATE $i{index}->{kind}->$o{index}{tail};")
    return "\n".join(statements), params


def _edge_key(edge: dict[str, Any]) -> str:
    return record_id(
        "r",
        edge["kind"],
        edge["in"],
        edge["out"],
        str(edge.get("param") or ""),
        str(edge.get("position") if edge.get("position") is not None else ""),
        str(edge.get("raw") or ""),
        str(edge.get("to_version") or ""),
    )


def _write_edges(
    db: Any,
    service: EmbeddingService,
    pool: ThreadPoolExecutor,
    graph: Graph,
    sidecar: SidecarWriter,
    endpoints: dict[str, tuple[str, str]],
    *,
    batch: int,
    cache: EmbeddingCache | None = None,
    offline: bool = False,
) -> int:
    grouped: dict[str, list[tuple[dict[str, Any], dict[str, Any]]]] = {}
    for edge in graph.edges:
        key = _edge_key(edge)
        edge["key"] = key
        _, row = prepare_edge(dict(edge))
        row["key"] = key
        grouped.setdefault(edge["kind"], []).append((edge, row))

    total = len(graph.edges)
    done = 0
    for kind, pairs in grouped.items():
        for chunk in chunks(pairs, batch):
            slots = [_edge_slot(edge, endpoints) for edge, _ in chunk]
            vectors = _vectors(
                pool,
                service,
                cache,
                slots,
                colbert=True,
                max_length=256,
                offline=offline,
            )
            for (_edge, row), vector in zip(chunk, vectors, strict=True):
                sidecar.add(
                    row["key"], vector.tokens, vector.sparse_indices, vector.sparse_values
                )
                row["embedding"] = vector.as_lists()["dense"]
            sql, params = _relate_batch(kind, [row for _, row in chunk])
            execute(db, sql, params)
            done += len(chunk)
            log.info("edges %s/%s (%s)", done, total, kind)
    return total


def _counts_by_version(graphs: list[Graph], versions: list[str]) -> dict[str, dict[str, int]]:
    """Per platform version: how many cards/edges answer a query of that version.

    A card or edge stored once may cover several versions (``versions`` lists
    them), so the numbers are counted by coverage, not by the graph that happens
    to hold the record.
    """
    out: dict[str, dict[str, int]] = {}
    for version in versions:
        kinds: dict[str, int] = {}
        for graph in graphs:
            for card in graph.cards:
                if version in card["versions"]:
                    kinds[card["kind"]] = kinds.get(card["kind"], 0) + 1
        kinds["cards"] = sum(kinds.values())
        kinds["edges"] = sum(
            1
            for graph in graphs
            for edge in graph.edges
            if version in (edge.get("versions") or [])
        )
        out[version] = kinds
    return out


def verify_volume(root: Path, cache_path: Path) -> None:
    """Check a packed data volume against its own manifest, when present."""
    manifest_path = root / "manifest.json"
    if not manifest_path.exists():
        return
    meta = json.loads(manifest_path.read_text(encoding="utf-8"))
    expected = meta.get("embedding_cache_sha256")
    if expected and file_digest(cache_path) != expected:
        raise ValueError(f"{root}: embeddings.db does not match the volume manifest")


def build(
    hbk_root: str | Path | None,
    db_path: str | Path,
    *,
    corpus_root: str | Path | None = None,
    sidecar_path: str | Path | None = None,
    embed_url: str = DEFAULT_EMBED_URL,
    batch_cards: int = 64,
    batch_edges: int = 128,
    workers: int = 4,
    extractor: str = DEFAULT_EXTRACTOR,
    reuse_corpora: bool = False,
    data_roots: Sequence[str | Path] = (),
    cache_paths: Sequence[str | Path] = (),
    cache_out: str | Path | None = None,
    offline: bool = False,
    limit: int | None = None,
) -> dict[str, Any]:
    """Full rebuild of ``db_path``; returns the written manifest.

    Sources, exactly one kind:

    * ``hbk_root`` — extract the archives;
    * ``reuse_corpora=True`` — take ``corpus_root/<version>/`` as is;
    * ``data_roots`` — one data volume per platform version, each holding
      ``corpora/<version>/`` and ``embeddings.db`` (a precomputed vector cache).

    With a cache, only missing vectors are embedded; ``offline=True`` turns a
    miss into an error instead of a service call.
    """
    if reuse_corpora and hbk_root is not None:
        raise ValueError("pass either hbk_root or reuse_corpora=True, not both")
    if data_roots and (hbk_root is not None or reuse_corpora):
        raise ValueError("data_roots cannot be combined with hbk_root or reuse_corpora")
    if not data_roots and not reuse_corpora and hbk_root is None:
        raise ValueError("one of hbk_root, reuse_corpora or data_roots is required")
    if offline and not cache_paths and not data_roots and cache_out is None:
        raise ValueError("offline=True needs a precomputed embedding cache")
    db_path = Path(db_path)
    corpus_root = Path(corpus_root) if corpus_root else db_path.parent / "corpora"
    sidecar_path = Path(sidecar_path) if sidecar_path else db_path.parent / "sidecar"

    sources: list[tuple[str, dict[str, Any], dict[str, Any]]] = []

    def load_reused(root: Path) -> None:
        for version, corpus_path, manifest_path in discover_corpora(root):
            meta = read_manifest(manifest_path)
            if meta.get("platform_version") != version:
                raise ValueError(
                    f"{manifest_path}: platform_version "
                    f"{meta.get('platform_version')!r} does not match {version!r}"
                )
            corpus, raw = load_corpus_file(corpus_path)
            digest = hashlib.sha256(raw).hexdigest()
            if meta.get("sha256") and digest != meta["sha256"]:
                raise ValueError(f"{corpus_path}: sha256 does not match its manifest")
            sources.append((version, corpus, meta))

    if data_roots:
        for root in data_roots:
            path = Path(root)
            cache_path = path / "embeddings.db"
            if not cache_path.exists():
                raise FileNotFoundError(f"data volume has no embeddings.db: {path}")
            verify_volume(path, cache_path)
            load_reused(path / "corpora")
        seen: set[str] = set()
        for version, _, _ in sources:
            if version in seen:
                raise ValueError(f"duplicate platform version across data volumes: {version}")
            seen.add(version)
    elif reuse_corpora:
        load_reused(corpus_root)
    else:
        assert hbk_root is not None
        for version, hbk_dir in discover_versions(hbk_root):
            corpus_path, manifest_path = extract_version(
                hbk_dir, version, corpus_root, extractor=extractor
            )
            sources.append((version, load_corpus(corpus_path), read_manifest(manifest_path)))

    sources.sort(key=lambda item: _version_sort_key(item[0]))
    log.info("versions: %s", ", ".join(version for version, _, _ in sources))

    graphs: list[Graph] = []
    corpus_meta: list[dict[str, Any]] = []
    for version, corpus, meta in sources:
        corpus_meta.append(meta)
        graph = build_graph(
            corpus,
            corpus_id=meta["corpus_id"],
            platform_version=version,
        )
        if limit:
            graph.cards = graph.cards[:limit]
            kept = {card["id"] for card in graph.cards}
            graph.edges = [edge for edge in graph.edges if edge["in"] in kept and edge["out"] in kept]
        graphs.append(graph)
        log.info("graph %s: %s", version, summarize(graph))

    cross = merge_versions(graphs)
    cross_refs = link_cross_version_refs(graphs)
    log.info("versions: %s, cross-references: %s", cross, cross_refs)
    fill_edge_texts(graphs)
    counts_by_version = _counts_by_version(graphs, [version for version, _, _ in sources])

    cache_sources = [Path(path) for path in cache_paths]
    cache_sources.extend(Path(root) / "embeddings.db" for root in data_roots)
    cache = (
        EmbeddingCache(cache_sources, out=cache_out)
        if (cache_sources or cache_out is not None)
        else None
    )
    by_id = {card["id"]: card for graph in graphs for card in graph.cards}
    endpoints = endpoint_signatures(by_id)

    shutil.rmtree(db_path, ignore_errors=True)
    shutil.rmtree(sidecar_path, ignore_errors=True)
    db_path.mkdir(parents=True, exist_ok=True)

    db = connect(db_path)
    sidecar = SidecarWriter(sidecar_path)
    synonyms: dict[str, dict[str, Any]] = {}
    total_cards = 0
    total_edges = 0
    try:
        define_schema(db)
        with EmbeddingService(embed_url) as service, ThreadPoolExecutor(workers) as pool:
            # every card of every version first: cross-version edges need both ends
            for graph in graphs:
                if not graph.cards:
                    continue
                _write_cards(
                    db,
                    service,
                    pool,
                    graph,
                    sidecar,
                    batch=batch_cards,
                    cache=cache,
                    offline=offline,
                )
                total_cards += len(graph.cards)
                for row in build_synonyms(graph):
                    existing = synonyms.get(row["term"])
                    if existing is None:
                        synonyms[row["term"]] = row
                    else:
                        for expansion in row["expansion"]:
                            if expansion not in existing["expansion"]:
                                existing["expansion"].append(expansion)
            for graph in graphs:
                if not graph.edges:
                    continue
                _write_edges(
                    db,
                    service,
                    pool,
                    graph,
                    sidecar,
                    endpoints,
                    batch=batch_edges,
                    cache=cache,
                    offline=offline,
                )
                total_edges += len(graph.edges)

        rows = [
            {
                "id": RecordID("synonym", row["id"]),
                "term": row["term"],
                "expansion": row["expansion"],
                "kind": row["kind"],
            }
            for row in synonyms.values()
        ]
        for chunk in chunks(rows, 2000):
            execute(db, "INSERT INTO synonym $rows", {"rows": list(chunk)})

        log.info("building indexes")
        define_indexes(db)

        cards_now = execute(db, "SELECT count() AS n FROM card GROUP ALL") or [[{"n": 0}]]
        manifest = {
            "corpus_id": "+".join(meta["corpus_id"] for meta in corpus_meta),
            "platform_version": ",".join(meta["platform_version"] for meta in corpus_meta),
            "versions": [
                {
                    "version": meta["platform_version"],
                    "corpus_id": meta["corpus_id"],
                    "sha256": meta["sha256"],
                }
                for meta in corpus_meta
            ],
            "corpus_sha256": corpus_meta[0]["sha256"],
            "extractor_version": corpus_meta[0]["extractor_version"],
            "cards": cards_now[0][0]["n"],
            "edges": total_edges,
            "model": DEFAULT_MODEL,
            "dimensions": DIMENSIONS,
            "built_at": utc_now(),
            "tool_version": __version__,
            "relations": list(EDGE_META),
            "synonyms": len(synonyms),
            "counts": counts_by_version,
            "cache": (
                {
                    "hits": cache.hits,
                    "misses": cache.misses,
                    "stored": cache.stored,
                }
                if cache is not None
                else None
            ),
        }
        write_manifest(db, manifest)
        write_relation_meta(db)
        if cache is not None:
            log.info(
                "embedding cache: %s hits, %s misses, %s stored",
                cache.hits,
                cache.misses,
                cache.stored,
            )
        return manifest
    finally:
        sidecar.close(manifest={"cards": total_cards, "edges": total_edges})
        db.close()
        if cache is not None:
            cache.close()


__all__ = [
    "build",
    "discover_versions",
    "extract_version",
    "read_manifest",
    "DEFAULT_EMBED_URL",
    "DEFAULT_EXTRACTOR",
    "DIMENSIONS",
]
