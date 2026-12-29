"""Binary sidecar for representations SurrealDB cannot index natively.

* ColBERT multi-vectors (one FP16 matrix per record) — late interaction is
  computed in NumPy, so the data lives in a memory-mapped file instead of SQL.
* Sparse lexical vectors (bge-m3 learned weights) — a CSR-style layout plus an
  inverted index in memory, which makes a full-corpus sparse score a few
  thousand lookups instead of a scan.

Both are produced by the same build pass that embeds the cards and edges.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any

import numpy as np

log = logging.getLogger(__name__)

DIM = 1024
COLBERT_DTYPE = np.float16
SCHEMA_VERSION = 1


class SidecarWriter:
    """Append-only writer for ``colbert.f16`` + ``vectors.npz`` metadata."""

    def __init__(self, directory: str | Path, *, dim: int = DIM) -> None:
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.dim = dim
        self._colbert_path = self.directory / "colbert.f16"
        self._file = open(self._colbert_path, "wb")
        self.keys: list[str] = []
        self.offsets: list[tuple[int, int]] = []
        self._token_total = 0
        self._sparse_indices: list[np.ndarray] = []
        self._sparse_values: list[np.ndarray] = []
        self._sparse_offsets: list[int] = [0]
        self._seen: set[str] = set()
        self.duplicates_skipped = 0

    def add(self, key: str, colbert: Sequence[Sequence[float]], indices: Sequence[int], values: Sequence[float]) -> None:
        # Keys are content hashes: a repeated key means the same card/edge was
        # embedded twice. Silent overwriting in the reader used to shadow the
        # earlier vector; skip it here and record the count instead (§3.2).
        if key in self._seen:
            self.duplicates_skipped += 1
            return
        self._seen.add(key)
        if len(indices) != len(values):
            raise ValueError(f"sparse indices/values length mismatch for {key}")
        matrix = np.asarray(colbert, dtype=COLBERT_DTYPE)
        if matrix.ndim != 2 or matrix.shape[1] != self.dim:
            raise ValueError(f"bad colbert shape {matrix.shape} for {key}")
        self._file.write(matrix.tobytes(order="C"))
        self.keys.append(key)
        self.offsets.append((self._token_total, matrix.shape[0]))
        self._token_total += matrix.shape[0]
        self._sparse_indices.append(np.asarray(indices, dtype=np.int32))
        self._sparse_values.append(np.asarray(values, dtype=np.float32))
        self._sparse_offsets.append(self._sparse_offsets[-1] + len(indices))

    def close(self, *, manifest: dict[str, Any] | None = None) -> dict[str, Any]:
        self._file.close()
        indices = (
            np.concatenate(self._sparse_indices)
            if self._sparse_indices
            else np.zeros(0, np.int32)
        )
        values = (
            np.concatenate(self._sparse_values)
            if self._sparse_values
            else np.zeros(0, np.float32)
        )
        np.savez(
            self.directory / "sparse.npz",
            indices=indices,
            values=values,
            offsets=np.asarray(self._sparse_offsets, dtype=np.int64),
        )
        meta = {
            "dim": self.dim,
            "dtype": "float16",
            "keys": self.keys,
            "offsets": self.offsets,
            "tokens": self._token_total,
            "records": len(self.keys),
            "schema_version": SCHEMA_VERSION,
            "duplicates_skipped": self.duplicates_skipped,
            **(manifest or {}),
        }
        (self.directory / "colbert.json").write_text(
            json.dumps(meta, ensure_ascii=False), encoding="utf-8"
        )
        log.info(
            "sidecar: %s records, %s tokens, %.1f MB colbert",
            len(self.keys),
            self._token_total,
            self._token_total * self.dim * 2 / 1e6,
        )
        return meta


class Sidecar:
    """Read-side: memory-mapped ColBERT, in-memory inverted sparse index."""

    def __init__(self, directory: str | Path) -> None:
        self.directory = Path(directory)
        meta = json.loads((self.directory / "colbert.json").read_text(encoding="utf-8"))
        self.dim: int = meta["dim"]
        self.keys: list[str] = meta["keys"]
        self.offsets: list[tuple[int, int]] = meta["offsets"]
        self.records: int = meta["records"]
        self.tokens: int = meta["tokens"]
        self.schema_version: int | None = meta.get("schema_version")
        self._validate(meta)
        self.duplicate_keys = 0
        self.index: dict[str, int] = {}
        for position, key in enumerate(self.keys):
            if key in self.index:
                self.duplicate_keys += 1
            self.index[key] = position
            # Cards are written without the table prefix; queries use full ids.
            if not key.startswith(("card:", "r")):
                self.index.setdefault(f"card:{key}", position)
        if self.duplicate_keys:
            log.warning(
                "sidecar: %s duplicate keys (last position wins; rebuild with a newer writer to drop them)",
                self.duplicate_keys,
            )
        self._matrix = (
            np.memmap(
                self.directory / "colbert.f16",
                dtype=COLBERT_DTYPE,
                mode="r",
                shape=(self.tokens, self.dim),
            )
            if self.tokens
            else np.zeros((0, self.dim), dtype=COLBERT_DTYPE)
        )
        sparse = np.load(self.directory / "sparse.npz")
        self._s_indices = sparse["indices"]
        self._s_values = sparse["values"]
        self._s_offsets = sparse["offsets"]
        self._validate_sparse()

        # inverted index: token -> (record ids, weights)
        postings: dict[int, tuple[list[int], list[float]]] = {}
        for record, (start, end) in enumerate(
            zip(self._s_offsets[:-1], self._s_offsets[1:], strict=False)
        ):
            for index, value in zip(
                self._s_indices[start:end], self._s_values[start:end], strict=False
            ):
                entry = postings.setdefault(int(index), ([], []))
                entry[0].append(record)
                entry[1].append(float(value))
        self._postings = {
            token: (np.asarray(ids, dtype=np.int32), np.asarray(weights, dtype=np.float32))
            for token, (ids, weights) in postings.items()
        }

    def _validate(self, meta: dict[str, Any]) -> None:
        """Reject an inconsistent sidecar before it can serve wrong vectors."""
        if len(self.keys) != len(self.offsets) or self.records != len(self.keys):
            raise ValueError(
                f"sidecar counts disagree: records={self.records}, "
                f"keys={len(self.keys)}, offsets={len(self.offsets)}"
            )
        if self.dim <= 0 or self.tokens < 0:
            raise ValueError(f"sidecar bad dim/tokens: {self.dim}/{self.tokens}")
        cursor = 0
        for position, pair in enumerate(self.offsets):
            start, count = pair
            if start != cursor or count < 0:
                raise ValueError(
                    f"sidecar offsets[{position}]={pair} breaks sequence at {cursor}"
                )
            cursor += count
        if cursor != self.tokens:
            raise ValueError(f"sidecar offsets end at {cursor}, manifest tokens={self.tokens}")
        expected = self.tokens * self.dim * 2  # float16
        actual = (self.directory / "colbert.f16").stat().st_size
        if actual != expected:
            raise ValueError(f"colbert.f16 size {actual} != expected {expected}")
        schema = meta.get("schema_version")
        if schema is not None and schema != SCHEMA_VERSION:
            raise ValueError(f"sidecar schema_version={schema}, expected {SCHEMA_VERSION}")

    def _validate_sparse(self) -> None:
        if len(self._s_offsets) != self.records + 1:
            raise ValueError(
                f"sidecar sparse offsets={len(self._s_offsets)}, expected {self.records + 1}"
            )
        if int(self._s_offsets[0]) != 0:
            raise ValueError("sidecar sparse offsets must start at 0")
        if len(self._s_indices) != len(self._s_values):
            raise ValueError(
                f"sidecar sparse indices={len(self._s_indices)} != values={len(self._s_values)}"
            )
        if int(self._s_offsets[-1]) != len(self._s_indices):
            raise ValueError("sidecar sparse offsets tail disagrees with indices")
        previous = 0
        for position, value in enumerate(self._s_offsets):
            current = int(value)
            if current < previous:
                raise ValueError(f"sidecar sparse offsets decrease at {position}")
            previous = current

    # -- sparse ---------------------------------------------------------
    def sparse_scores(self, indices: Sequence[int], values: Sequence[float]) -> dict[int, float]:
        """Full-corpus dot product of the query sparse vector (no scan)."""
        scores: dict[int, float] = {}
        for token, weight in zip(indices, values, strict=False):
            posting = self._postings.get(int(token))
            if posting is None:
                continue
            ids, weights = posting
            for record, value in zip(ids, weights, strict=False):
                scores[int(record)] = scores.get(int(record), 0.0) + float(value) * float(weight)
        return scores

    # -- raw export -----------------------------------------------------
    def close(self) -> None:
        self._matrix = None

    def locate(self, key: str) -> int | None:
        return self.index.get(key)

    def raw(self, record: int) -> np.ndarray:
        """Raw FP16 token matrix, exactly as the writer stored it."""
        start, count = self.offsets[record]
        return np.array(self._matrix[start : start + count], dtype=COLBERT_DTYPE)

    def sparse(self, record: int) -> tuple[np.ndarray, np.ndarray]:
        start = int(self._s_offsets[record])
        end = int(self._s_offsets[record + 1])
        return (
            np.array(self._s_indices[start:end], dtype=np.int32),
            np.array(self._s_values[start:end], dtype=np.float32),
        )

    # -- ColBERT --------------------------------------------------------
    def colbert(self, record: int) -> np.ndarray:
        start, count = self.offsets[record]
        block = np.asarray(self._matrix[start : start + count], dtype=np.float32)
        # L2-normalise document tokens so MaxSim is a cosine per token pair.
        norms = np.linalg.norm(block, axis=1, keepdims=True)
        return block / np.maximum(norms, 1e-8)

    def maxsim(self, query: Sequence[Sequence[float]], records: Iterable[int]) -> dict[int, float]:
        matrix_q = np.asarray(query, dtype=np.float32)
        norms = np.linalg.norm(matrix_q, axis=1, keepdims=True)
        matrix_q = matrix_q / np.maximum(norms, 1e-8)
        scores: dict[int, float] = {}
        for record in records:
            start, count = self.offsets[record]
            if count == 0:
                continue
            block = np.asarray(self._matrix[start : start + count], dtype=np.float32)
            norms = np.linalg.norm(block, axis=1, keepdims=True)
            block = block / np.maximum(norms, 1e-8)
            sim = matrix_q @ block.T          # (q_tokens, d_tokens)
            scores[record] = float(sim.max(axis=1).sum())
        if scores:
            top = max(scores.values())
            if top > 0:
                scores = {key: value / top for key, value in scores.items()}
        return scores
