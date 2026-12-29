"""HTTP client for the embeddings service (bge-m3 + bge-reranker)."""

from __future__ import annotations

import logging
import threading
import time
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import httpx

from . import USER_AGENT

log = logging.getLogger(__name__)


@dataclass
class HybridVector:
    dense: list[float]
    sparse_indices: list[int]
    sparse_values: list[float]


@dataclass
class ColbertVector:
    dense: list[float]
    sparse_indices: list[int]
    sparse_values: list[float]
    tokens: list[list[float]]


class EmbeddingService:
    """Client for ``onesmcp-embeddings`` (dense + sparse + rerank)."""

    def __init__(self, base_url: str, *, timeout: float = 300.0, retries: int = 4) -> None:
        self.base_url = base_url.rstrip("/")
        self.timeout = float(timeout)
        self.retries = retries
        self._client = httpx.Client(
            base_url=self.base_url,
            timeout=timeout,
            headers={"User-Agent": USER_AGENT},
        )
        # R178/N-2: thread-local wall budget shared by the query-time backend
        # calls (hybrid, ColBERT, rerank) of one search. Bulk builds do not
        # call begin_request and keep the permissive default timeout.
        self._deadline = threading.local()

    def begin_request(self, budget: float) -> None:
        """Start a per-search external backend budget (reentrant per thread)."""
        depth = int(getattr(self._deadline, "depth", 0))
        self._deadline.depth = depth + 1
        if depth == 0:
            self._deadline.until = time.monotonic() + budget

    def end_request(self) -> None:
        """Close one nesting level of the per-search budget."""
        depth = max(0, int(getattr(self._deadline, "depth", 0)) - 1)
        self._deadline.depth = depth
        if depth == 0:
            self._deadline.until = None

    def budget_left(self) -> float | None:
        """Remaining seconds of the active request budget, or None."""
        until = getattr(self._deadline, "until", None)
        if until is None:
            return None
        return max(0.0, until - time.monotonic())

    def close(self) -> None:
        self._client.close()

    def __enter__(self) -> EmbeddingService:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def _request(self, method: str, url: str, **kwargs: Any) -> httpx.Response:
        left = self.budget_left()
        if left is not None and left <= 0:
            raise RuntimeError(
                f"embeddings service unavailable (request_budget_exhausted): {method} {url}"
            )
        if left is not None:
            kwargs["timeout"] = min(float(self.timeout), left)
        last: Exception | None = None
        for attempt in range(self.retries):
            try:
                response = self._client.request(method, url, **kwargs)
                if response.status_code >= 500:
                    raise httpx.HTTPStatusError(
                        f"{response.status_code} from {url}", request=response.request, response=response
                    )
                return response
            except (httpx.TransportError, httpx.HTTPStatusError) as exc:
                last = exc
                # Never sleep after the final attempt: retry backoff used to add
                # 1+2+4+8s to a failing interactive search (audit finding).
                if attempt + 1 < self.retries:
                    delay = min(2**attempt, 15)
                    log.warning("%s %s failed (%s), retry in %ss", method, url, exc, delay)
                    time.sleep(delay)
        raise RuntimeError(f"embeddings service unavailable: {method} {url}: {last}")

    def health(self) -> dict[str, Any]:
        response = self._request("GET", "/health")
        return response.json()

    def models(self) -> dict[str, Any]:
        response = self._request("GET", "/v1/models")
        return response.json()

    def encode_hybrid(self, texts: Sequence[str], *, batch_size: int = 32) -> list[HybridVector]:
        if not texts:
            return []
        payload: dict[str, Any] = {
            "texts": list(texts),
            "batch_size": batch_size,
            "bulk": True,
        }
        response = self._request("POST", "/encode_hybrid", json=payload)
        response.raise_for_status()
        data = response.json()
        vectors = data.get("vectors") or []
        if len(vectors) != len(texts):
            raise RuntimeError(f"expected {len(texts)} vectors, got {len(vectors)}")
        out: list[HybridVector] = []
        for item in vectors:
            out.append(
                HybridVector(
                    dense=[float(x) for x in item["dense"]],
                    sparse_indices=[int(x) for x in item.get("sparse_indices") or []],
                    sparse_values=[float(x) for x in item.get("sparse_values") or []],
                )
            )
        return out

    def encode_colbert(
        self,
        texts: Sequence[str],
        *,
        batch_size: int = 16,
        max_length: int = 512,
    ) -> list[ColbertVector]:
        """Dense + sparse + multi-vector ColBERT in one pass (heavy response)."""
        if not texts:
            return []
        payload = {
            "texts": list(texts),
            "batch_size": batch_size,
            "max_length": max_length,
            "bulk": True,
        }
        response = self._request("POST", "/encode_colbert", json=payload)
        response.raise_for_status()
        vectors = response.json().get("vectors") or []
        if len(vectors) != len(texts):
            raise RuntimeError(f"expected {len(texts)} vectors, got {len(vectors)}")
        out: list[ColbertVector] = []
        for item in vectors:
            out.append(
                ColbertVector(
                    dense=[float(x) for x in item["dense"]],
                    sparse_indices=[int(x) for x in item.get("sparse_indices") or []],
                    sparse_values=[float(x) for x in item.get("sparse_values") or []],
                    tokens=[[float(x) for x in row] for row in item.get("colbert") or []],
                )
            )
        return out

    def rerank(self, query: str, candidates: Sequence[tuple[str, str]]) -> dict[str, float] | None:
        """Return ``id -> score`` or ``None`` when reranking is disabled/unavailable."""
        if not candidates:
            return None
        payload = {"query": query, "candidates": [[cid, text] for cid, text in candidates]}
        response = self._request("POST", "/rerank", json=payload)
        if response.status_code == 204:
            return None
        response.raise_for_status()
        data = response.json()
        if not data.get("available", False):
            return None
        scores = data.get("scores")
        if not isinstance(scores, dict):
            return None
        return {str(k): float(v) for k, v in scores.items()}
