"""Measure search quality against a golden set of developer questions.

The golden file is a JSON document ``{"queries": [...]}`` where every entry has
``query``, ``expect`` and optional ``tags``/``kind``.  ``expect`` items are
either a name or ``{"name": ..., "type": ...}`` for ambiguous short names such
as methods.  The runner reports per-query ranks and aggregate MRR / hit-rate /
nDCG, so weight changes are judged by a metric instead of by eyeballing.
"""

from __future__ import annotations

import json
import math
import statistics
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .search import Searcher

# The golden set ships inside the package so that the eval command also works
# from an installed wheel or the container, where the repository is absent.
DEFAULT_GOLDEN = Path(__file__).with_name("golden.json")
# Questions answered by 1C:Naparnik from the platform documentation, asked
# before the searcher saw them: a set no channel or text was tuned against.
DEFAULT_BLIND = Path(__file__).with_name("blind.json")


def _norm(name: str | None) -> str:
    return " ".join((name or "").lower().replace("ё", "е").split())


@dataclass
class Target:
    name: str
    type: str | None = None

    def matches(self, item: dict[str, Any]) -> bool:
        if _norm(item.get("name")) == _norm(self.name) and (
            self.type is None or _norm(item.get("type")) == _norm(self.type)
        ):
            return True
        if self.type is not None:
            return False
        # A grouped answer keeps every state of one object: an old name that was
        # renamed still identifies the same object.
        return any(
            _norm(state.get("name")) == _norm(self.name)
            for state in item.get("states") or []
        )

    def as_dict(self) -> dict[str, Any]:
        return {"name": self.name} | ({"type": self.type} if self.type else {})


@dataclass
class Case:
    query: str
    expect: list[Target]
    tags: list[str] = field(default_factory=list)
    kind: str | None = None
    id: str = ""

    def __post_init__(self) -> None:
        self.id = self.id or self.query


def _target(raw: Any) -> Target:
    if isinstance(raw, str):
        return Target(name=raw)
    if isinstance(raw, dict) and raw.get("name"):
        return Target(name=raw["name"], type=raw.get("type"))
    raise ValueError(f"unexpected expect entry: {raw!r}")


def load_cases(path: str | Path = DEFAULT_GOLDEN) -> list[Case]:
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    cases = []
    for item in raw["queries"]:
        expect = item.get("expect") or []
        if isinstance(expect, (str, dict)):
            expect = [expect]
        if not expect:
            raise ValueError(f"query without expect: {item!r}")
        cases.append(
            Case(
                query=item["query"],
                expect=[_target(entry) for entry in expect],
                tags=list(item.get("tags") or []),
                kind=item.get("kind"),
                id=item.get("id") or item["query"],
            )
        )
    return cases


def _ndcg(ranks: list[int | None], k: int) -> float:
    gains = [1.0 / math.log2(rank + 2) for rank in ranks if rank is not None and rank < k]
    ideal = sum(1.0 / math.log2(i + 2) for i in range(min(len(ranks), k)))
    return sum(gains) / ideal if ideal else 0.0


def _percentile(values: list[float], fraction: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    index = min(len(ordered) - 1, max(0, math.ceil(fraction * len(ordered)) - 1))
    return ordered[index]


def evaluate(
    searcher: Searcher,
    cases: list[Case],
    *,
    limit: int = 10,
    pool: int = 50,
    warmup: int = 2,
) -> dict[str, Any]:
    """Run every case and return per-query rows plus aggregate metrics."""
    for _ in range(max(0, warmup)):
        searcher.search("таблица значений", limit=5)

    rows: list[dict[str, Any]] = []
    for case in cases:
        started = time.perf_counter()
        answer = searcher.search(case.query, limit=pool, kind=case.kind)
        latency = (time.perf_counter() - started) * 1000.0
        results = answer.get("results") or []
        ranks: list[int | None] = [
            next((i for i, item in enumerate(results) if target.matches(item)), None)
            for target in case.expect
        ]
        best = min((rank for rank in ranks if rank is not None), default=None)
        rows.append(
            {
                "id": case.id,
                "query": case.query,
                "tags": case.tags,
                "expect": [target.as_dict() for target in case.expect],
                "rank": best,
                "rr": 1.0 / (best + 1) if best is not None and best < limit else 0.0,
                "hit": best is not None and best < limit,
                "ndcg": _ndcg(ranks, limit),
                "top": [item.get("name") for item in results[:5]],
                "latency_ms": round(latency, 1),
            }
        )

    def summary(sample: list[dict[str, Any]]) -> dict[str, Any]:
        latencies = [row["latency_ms"] for row in sample]
        return {
            "queries": len(sample),
            "mrr@k": round(statistics.fmean(row["rr"] for row in sample), 4),
            "hit@1": round(
                statistics.fmean(1.0 if row["rank"] == 0 else 0.0 for row in sample), 4
            ),
            "hit@5": round(
                statistics.fmean(
                    1.0 if row["rank"] is not None and row["rank"] < 5 else 0.0
                    for row in sample
                ),
                4,
            ),
            "hit@k": round(statistics.fmean(1.0 if row["hit"] else 0.0 for row in sample), 4),
            "ndcg@k": round(statistics.fmean(row["ndcg"] for row in sample), 4),
            "latency_ms": {
                "mean": round(statistics.fmean(latencies), 1) if latencies else 0.0,
                "p50": round(statistics.median(latencies), 1) if latencies else 0.0,
                "p95": round(_percentile(latencies, 0.95), 1),
            },
        }

    tags: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        for tag in row["tags"] or ["untagged"]:
            tags.setdefault(tag, []).append(row)
    return {
        "limit": limit,
        "pool": pool,
        "summary": summary(rows) if rows else {},
        "by_tag": {tag: summary(sample) for tag, sample in sorted(tags.items())},
        "queries": rows,
    }
