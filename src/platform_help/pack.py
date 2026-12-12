"""Split a built database into per-version data volumes.

One volume per platform version contains everything expensive about that
version and nothing else:

    <out>/<version>/corpora/<version>/platform_data.json.gz
    <out>/<version>/corpora/<version>/manifest.json
    <out>/<version>/embeddings.db          # precomputed vectors (SQLite)
    <out>/<version>/manifest.json          # dataset manifest

The queryable database is not copied: the normal build assembles it from the
volumes, and every vector comes from the cache, so no embedding is recomputed.
Volume sizes are dominated by the ColBERT matrices; building the volume is a
read-and-write copy of data that already exists in ``db`` and ``sidecar``.

Rows are streamed in pages and each version is queried separately, so packing
a full database does not need to hold it in memory.
"""

from __future__ import annotations

import gzip
import hashlib
import json
import re
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np
from surrealdb import RecordID

from .build import CARD_TEXT_LIMIT, EDGE_TEXT_LIMIT
from .cards import SIGNATURE_FIELDS, card_cache_signature, edge_cache_signature
from .embcache import (
    DIM,
    MODEL,
    CachedVector,
    CacheWriter,
    content_key,
    dumps,
    file_digest,
    text_key,
)
from .sidecar import Sidecar
from .store import EDGE_TABLES, connect, execute, read_manifest

CARD_PAGE = 200
EDGE_PAGE = 400


def _plain(value: Any) -> Any:
    if isinstance(value, RecordID):
        return str(value)
    if isinstance(value, dict):
        return {key: _plain(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_plain(item) for item in value]
    return value


def _raw_id(value: str) -> str:
    return value.split(":", 1)[1] if value.startswith("card:") else value


def _iter_rows(
    db: Any,
    sql: str,
    params: dict[str, Any] | None = None,
    *,
    page: int,
) -> Iterator[dict[str, Any]]:
    """Stream a query in pages; the caller never sees the whole table at once."""
    start = 0
    while True:
        batch = execute(
            db,
            sql + " LIMIT $limit START $start",
            {**(params or {}), "limit": page, "start": start},
        ) or [[]]
        rows = batch[0]
        if not rows:
            return
        yield from rows
        if len(rows) < page:
            return
        start += page


def _signatures(db: Any) -> dict[str, tuple[str, str]]:
    """Endpoint map for edge keys: record id -> (canonical id, content digest)."""
    fields = ", ".join(("id", "canonical_id", *SIGNATURE_FIELDS))
    out: dict[str, tuple[str, str]] = {}
    for row in _iter_rows(db, f"SELECT {fields} FROM card ORDER BY id", page=1000):
        card = _plain(row)
        record = _raw_id(card["id"])
        out[record] = (
            card.get("canonical_id") or record,
            card_cache_signature(card),
        )
    return out


def _card_vectors(card: dict[str, Any], sidecar: Sidecar) -> tuple[bytes, bytes]:
    record = sidecar.locate(card["id"])
    if record is None:
        raise KeyError(f"card {card['id']} is missing from the sidecar")
    indices, values = sidecar.sparse(record)
    body = CachedVector(
        dense=np.asarray(card["embedding"], dtype=np.float32),
        sparse_indices=indices,
        sparse_values=values,
        tokens=sidecar.raw(record),
    )
    title = CachedVector(dense=np.asarray(card["title_embedding"], dtype=np.float32))
    return dumps(body), dumps(title)


def _edge_vector(edge: dict[str, Any], sidecar: Sidecar) -> bytes:
    record = sidecar.locate(edge["key"])
    if record is None:
        raise KeyError(f"edge {edge['key']} is missing from the sidecar")
    indices, values = sidecar.sparse(record)
    return dumps(
        CachedVector(
            dense=np.asarray(edge["embedding"], dtype=np.float32),
            sparse_indices=indices,
            sparse_values=values,
            tokens=sidecar.raw(record),
        )
    )


def _corpus(source_root: Path, version: str, target: Path) -> dict[str, Any]:
    directory = source_root / version
    manifest_path = directory / "manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError(f"corpus manifest not found: {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    gz = directory / "platform_data.json.gz"
    plain = directory / "platform_data.json"
    target.mkdir(parents=True, exist_ok=True)
    if gz.exists():
        data = gz.read_bytes()
        raw = gzip.decompress(data)
        (target / "platform_data.json.gz").write_bytes(data)
    elif plain.exists():
        raw = plain.read_bytes()
        (target / "platform_data.json.gz").write_bytes(
            gzip.compress(raw, compresslevel=9, mtime=0)
        )
        manifest["corpus_file"] = "platform_data.json.gz"
    else:
        raise FileNotFoundError(f"corpus not found in {directory}")
    digest = hashlib.sha256(raw).hexdigest()
    if manifest.get("sha256") and digest != manifest["sha256"]:
        raise ValueError(f"{directory}: corpus sha256 does not match its manifest")
    (target / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return manifest


def _version_key(version: str) -> tuple[int, ...]:
    return tuple(int(part) for part in re.findall(r"[0-9]+", version))


def pack(
    db_path: str | Path,
    sidecar_path: str | Path,
    corpora_root: str | Path,
    out_root: str | Path,
    *,
    versions: list[str] | None = None,
) -> dict[str, Any]:
    """Write one data volume per platform version; returns a summary."""
    db = connect(db_path)
    sidecar = Sidecar(sidecar_path)
    manifest = read_manifest(db) or {}
    try:
        wanted = versions or [
            item["version"] for item in manifest.get("versions") or []
        ]
        wanted = sorted(set(wanted), key=_version_key)
        if not wanted:
            raise ValueError("no platform versions to pack")

        corpus_root = Path(corpora_root)
        out = Path(out_root)
        signatures = _signatures(db)
        writers = {
            version: CacheWriter(out / version / "embeddings.db") for version in wanted
        }
        per_version: dict[str, dict[str, int]] = {
            version: {"cards": 0, "edges": 0, "keys": 0} for version in wanted
        }

        for version in wanted:
            writer = writers[version]
            counts = per_version[version]
            for row in _iter_rows(
                db,
                "SELECT * FROM card WHERE $version IN versions ORDER BY id",
                {"version": version},
                page=CARD_PAGE,
            ):
                card = _plain(row)
                card["id"] = _raw_id(card["id"])
                body, title = _card_vectors(card, sidecar)
                identity = card.get("canonical_id") or card["id"]
                digest = signatures[card["id"]][1]
                writer.put_blob(
                    [
                        content_key("card", identity, digest),
                        text_key(
                            "card",
                            card["search_text"][:CARD_TEXT_LIMIT],
                            max_length=512,
                        ),
                    ],
                    body,
                )
                writer.put_blob(
                    [
                        content_key("title", identity, digest),
                        text_key("title", card["title_text"]),
                    ],
                    title,
                )
                counts["cards"] += 1

            for table in sorted(EDGE_TABLES):
                for row in _iter_rows(
                    db,
                    f"SELECT * FROM {table} WHERE $version IN versions ORDER BY id",
                    {"version": version},
                    page=EDGE_PAGE,
                ):
                    edge = _plain(row)
                    edge["kind"] = table
                    edge["in"] = _raw_id(edge["in"])
                    edge["out"] = _raw_id(edge["out"])
                    writer.put_blob(
                        [
                            content_key(
                                "edge",
                                table,
                                edge_cache_signature(edge, signatures),
                            ),
                            text_key(
                                "edge",
                                (edge.get("text") or "")[:EDGE_TEXT_LIMIT],
                                max_length=256,
                            ),
                        ],
                        _edge_vector(edge, sidecar),
                    )
                    counts["edges"] += 1

        summary: dict[str, Any] = {"model": MODEL, "dimensions": DIM, "versions": []}
        for version in wanted:
            writer = writers[version]
            writer.close()
            per_version[version]["keys"] = writer.keys
            corpus_manifest = _corpus(
                corpus_root, version, out / version / "corpora" / version
            )
            cache_path = out / version / "embeddings.db"
            dataset = {
                "schema_version": 1,
                "kind": "platform-help-data",
                "version": version,
                "model": MODEL,
                "dimensions": DIM,
                "corpus_id": corpus_manifest["corpus_id"],
                "corpus_sha256": corpus_manifest["sha256"],
                "embedding_cache": "embeddings.db",
                "embedding_cache_sha256": file_digest(cache_path),
                "counts": per_version[version],
            }
            (out / version / "manifest.json").write_text(
                json.dumps(dataset, ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8",
            )
            summary["versions"].append(
                {
                    **dataset,
                    "bytes": sum(
                        path.stat().st_size
                        for path in (out / version).rglob("*")
                        if path.is_file()
                    ),
                }
            )
        return summary
    finally:
        sidecar.close()
        db.close()


__all__ = ["pack"]
