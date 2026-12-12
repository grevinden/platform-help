"""Content-addressed embedding cache: precomputed vectors as portable SQLite files.

The embedding service is the expensive part of a build (about 80 minutes for
three platform versions); graph assembly and database writes are cheap.  This
module stores every computed vector under two content keys:

* the exact embedding input text, so a rebuild of the same corpus is a pure
  copy (byte-for-byte identical texts hit);
* the version-independent object signature (canonical_id plus content, or the
  normalised edge signature), so a new platform version or a subset of versions
  reuses vectors even when the surrounding text changes slightly (aliases,
  member lists).  Only genuinely new or edited content is embedded again.

One cache is one SQLite file.  A data volume per platform version holds its
corpus plus its cache; merging volumes is a lookup across their cache files,
not a recomputation.  Blobs are de-duplicated inside a file, so the text key
and the content key of one vector point at a single blob.
"""

from __future__ import annotations

import hashlib
import io
import sqlite3
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

MODEL = "bge-m3"
DIM = 1024

_SEP = chr(31)

_SCHEMA = """
PRAGMA journal_mode = OFF;
PRAGMA synchronous = OFF;
PRAGMA temp_store = MEMORY;
CREATE TABLE IF NOT EXISTS blob (
    digest BLOB PRIMARY KEY,
    data BLOB NOT NULL
) WITHOUT ROWID;
CREATE TABLE IF NOT EXISTS key (
    key TEXT PRIMARY KEY,
    digest BLOB NOT NULL
) WITHOUT ROWID;
"""


class CacheMiss(RuntimeError):
    """Raised in offline mode when a vector is not precomputed."""


@dataclass(slots=True)
class CachedVector:
    dense: np.ndarray
    sparse_indices: np.ndarray | None = None
    sparse_values: np.ndarray | None = None
    tokens: np.ndarray | None = None

    def as_lists(self) -> dict[str, list]:
        """Plain Python values for the SurrealDB driver."""
        out: dict[str, list] = {"dense": self.dense.tolist()}
        if self.sparse_indices is not None:
            out["sparse_indices"] = self.sparse_indices.tolist()
        if self.sparse_values is not None:
            out["sparse_values"] = self.sparse_values.tolist()
        if self.tokens is not None:
            out["tokens"] = self.tokens.tolist()
        return out


def text_key(mode: str, text: str, *, max_length: int = 0, model: str = MODEL) -> str:
    """Key for one exact embedding input."""
    raw = _SEP.join((model, mode, str(max_length), text))
    return hashlib.sha256(raw.encode("utf-8", "surrogatepass")).hexdigest()


def content_key(mode: str, identity: str, signature: str, *, model: str = MODEL) -> str:
    """Key for the object behind the text, independent of the version set."""
    raw = _SEP.join((model, mode, "content", identity, signature))
    return hashlib.sha256(raw.encode("utf-8", "surrogatepass")).hexdigest()


def dumps(vector: CachedVector) -> bytes:
    payload: dict[str, np.ndarray] = {
        "dense": np.ascontiguousarray(vector.dense, dtype=np.float32)
    }
    if vector.sparse_indices is not None:
        payload["sparse_indices"] = np.ascontiguousarray(
            vector.sparse_indices, dtype=np.int32
        )
        payload["sparse_values"] = np.ascontiguousarray(
            vector.sparse_values, dtype=np.float32
        )
    if vector.tokens is not None:
        payload["tokens"] = np.ascontiguousarray(vector.tokens, dtype=np.float16)
    buffer = io.BytesIO()
    np.savez(buffer, **payload)
    return buffer.getvalue()


def loads(data: bytes) -> CachedVector:
    with np.load(io.BytesIO(data)) as archive:
        dense = np.array(archive["dense"], dtype=np.float32)
        indices = (
            np.array(archive["sparse_indices"], dtype=np.int32)
            if "sparse_indices" in archive
            else None
        )
        values = (
            np.array(archive["sparse_values"], dtype=np.float32)
            if "sparse_values" in archive
            else None
        )
        tokens = (
            np.array(archive["tokens"], dtype=np.float16)
            if "tokens" in archive
            else None
        )
    return CachedVector(
        dense=dense, sparse_indices=indices, sparse_values=values, tokens=tokens
    )


def from_service(vector: object) -> CachedVector:
    """Convert an EmbeddingService result (lists) to array form."""
    tokens = getattr(vector, "tokens", None)
    indices = getattr(vector, "sparse_indices", None)
    values = getattr(vector, "sparse_values", None)
    return CachedVector(
        dense=np.asarray(vector.dense, dtype=np.float32),
        sparse_indices=np.asarray(indices, dtype=np.int32)
        if indices is not None
        else None,
        sparse_values=np.asarray(values, dtype=np.float32)
        if values is not None
        else None,
        tokens=np.asarray(tokens, dtype=np.float16) if tokens is not None else None,
    )


class EmbeddingCache:
    """Read-only lookup across cache files plus an optional writable file."""

    def __init__(
        self,
        sources: Sequence[str | Path] = (),
        *,
        out: str | Path | None = None,
    ) -> None:
        self._sources: list[tuple[sqlite3.Connection, set[str]]] = []
        self._keys: set[str] = set()
        for source in sources:
            path = Path(source)
            if not path.exists():
                raise FileNotFoundError(f"embedding cache not found: {path}")
            connection = sqlite3.connect(f"file:{path.resolve()}?mode=ro", uri=True)
            keys = {row[0] for row in connection.execute("SELECT key FROM key")}
            self._sources.append((connection, keys))
            self._keys |= keys
        self.out: sqlite3.Connection | None = None
        self.path = Path(out) if out else None
        if out is not None:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.out = sqlite3.connect(str(self.path))
            self.out.executescript(_SCHEMA)
        self.hits = 0
        self.misses = 0
        self.stored = 0

    # -- lookup ----------------------------------------------------------
    def get(self, key: str) -> CachedVector | None:
        if key not in self._keys:
            return None
        for connection, keys in self._sources:
            if key in keys:
                row = connection.execute(
                    "SELECT b.data FROM key AS k JOIN blob AS b ON b.digest = k.digest "
                    "WHERE k.key = ?",
                    (key,),
                ).fetchone()
                if row is not None:
                    self.hits += 1
                    return loads(row[0])
        if self.out is not None:
            row = self.out.execute(
                "SELECT b.data FROM key AS k JOIN blob AS b ON b.digest = k.digest "
                "WHERE k.key = ?",
                (key,),
            ).fetchone()
            if row is not None:
                self.hits += 1
                return loads(row[0])
        return None

    def lookup(self, keys: Iterable[str]) -> CachedVector | None:
        for key in keys:
            vector = self.get(key)
            if vector is not None:
                return vector
        return None

    # -- write -----------------------------------------------------------
    @property
    def writable(self) -> bool:
        return self.out is not None

    def put(self, keys: Sequence[str], vector: CachedVector) -> None:
        if self.out is None:
            return
        data = dumps(vector)
        digest = hashlib.sha256(data).digest()
        self.out.execute(
            "INSERT OR IGNORE INTO blob (digest, data) VALUES (?, ?)", (digest, data)
        )
        for key in keys:
            self.out.execute(
                "INSERT OR IGNORE INTO key (key, digest) VALUES (?, ?)", (key, digest)
            )
            self._keys.add(key)
        self.stored += 1
        if self.stored % 128 == 0:
            self.out.commit()

    def commit(self) -> None:
        if self.out is not None:
            self.out.commit()

    def close(self) -> None:
        if self.out is not None:
            self.out.commit()
            self.out.close()
            self.out = None
        for connection, _ in self._sources:
            connection.close()
        self._sources = []


class CacheWriter:
    """Append-only writer for one portable cache file (used by pack)."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if self.path.exists():
            self.path.unlink()
        self.connection = sqlite3.connect(str(self.path))
        self.connection.executescript(_SCHEMA)
        self.records = 0
        self.keys = 0

    def put(self, keys: Sequence[str], vector: CachedVector) -> None:
        self.put_blob(keys, dumps(vector))

    def put_blob(self, keys: Sequence[str], data: bytes) -> None:
        digest = hashlib.sha256(data).digest()
        self.connection.execute(
            "INSERT OR IGNORE INTO blob (digest, data) VALUES (?, ?)", (digest, data)
        )
        for key in keys:
            cursor = self.connection.execute(
                "INSERT OR IGNORE INTO key (key, digest) VALUES (?, ?)", (key, digest)
            )
            self.keys += cursor.rowcount
        self.records += 1

    def close(self) -> None:
        self.connection.commit()
        self.connection.close()


def file_digest(path: str | Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()
