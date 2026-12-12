"""Compare two builds of the same corpora, independently of record order.

A rebuild can lay cards out in another order (version discovery, merge order),
which changes sidecar offsets but must not change a single vector.  This script
matches cards by their version-independent identity and compares dense, title,
sparse and ColBERT data exactly, then reports what differs.

    python scripts/compare-builds.py --a data/db --a-sidecar data/sidecar \
        --b data/verify/db --b-sidecar data/verify/sidecar
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import numpy as np  # noqa: E402

from platform_help.cards import card_cache_signature  # noqa: E402
from platform_help.sidecar import Sidecar  # noqa: E402
from platform_help.store import connect, execute  # noqa: E402

PAGE = 200
FIELDS = (
    "id, canonical_id, kind, name, versions, search_text, embedding, title_embedding"
)


def _rows(db, sql: str, params: dict | None = None):
    start = 0
    while True:
        batch = execute(
            db,
            sql + " LIMIT $limit START $start",
            {**(params or {}), "limit": PAGE, "start": start},
        )
        rows = batch[0] if batch and batch[0] else []
        if not rows:
            return
        yield from rows
        if len(rows) < PAGE:
            return
        start += PAGE


def _key(row) -> tuple:
    return (
        row["kind"],
        row["canonical_id"] or str(row["id"]),
        row["name"],
        tuple(sorted(row["versions"] or [])),
        card_cache_signature(row),
    )


def _dense(row) -> np.ndarray:
    return np.asarray(row["embedding"], dtype=np.float32)


def collect_vectors(db) -> tuple[dict, dict]:
    dense: dict[tuple, np.ndarray] = {}
    titles: dict[tuple, np.ndarray] = {}
    for row in _rows(db, f"SELECT {FIELDS} FROM card ORDER BY id"):
        key = _key(row)
        dense[key] = _dense(row)
        titles[key] = np.asarray(row["title_embedding"], dtype=np.float32)
    return dense, titles


def check_vectors(db, dense: dict, titles: dict) -> dict:
    out = {"cards": 0, "dense": 0, "title": 0, "only_in_b": 0}
    seen = set()
    for row in _rows(db, f"SELECT {FIELDS} FROM card ORDER BY id"):
        key = _key(row)
        out["cards"] += 1
        if key not in dense:
            out["only_in_b"] += 1
            if out["only_in_b"] <= 3:
                print(f"  only in B: {key[0]} {key[1]} {key[2]}")
            continue
        seen.add(key)
        if not np.array_equal(dense[key], _dense(row)):
            out["dense"] += 1
            if out["dense"] <= 3:
                print(f"  dense differs: {key[0]} {key[1]} {key[2]}")
        title = np.asarray(row["title_embedding"], dtype=np.float32)
        if not np.array_equal(titles[key], title):
            out["title"] += 1
            if out["title"] <= 3:
                print(f"  title differs: {key[0]} {key[1]} {key[2]}")
    out["only_in_a"] = len(set(dense) - seen)
    return out


def compare_sidecars(a_path: Path, b_path: Path) -> dict:
    a = Sidecar(a_path)
    b = Sidecar(b_path)
    out = {"records": 0, "only_in_a": 0, "only_in_b": 0, "colbert": 0, "sparse": 0}
    try:
        a_keys, b_keys = set(a.index), set(b.index)
        out["only_in_a"] = len(a_keys - b_keys)
        out["only_in_b"] = len(b_keys - a_keys)
        for key in sorted(a_keys & b_keys):
            out["records"] += 1
            if not np.array_equal(a.raw(a.locate(key)), b.raw(b.locate(key))):
                out["colbert"] += 1
                if out["colbert"] <= 3:
                    print(f"  colbert differs: {key}")
            pairs = zip(a.sparse(a.locate(key)), b.sparse(b.locate(key)), strict=True)
            if not all(np.array_equal(x, y) for x, y in pairs):
                out["sparse"] += 1
                if out["sparse"] <= 3:
                    print(f"  sparse differs: {key}")
    finally:
        a.close()
        b.close()
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--a", required=True)
    parser.add_argument("--a-sidecar", required=True)
    parser.add_argument("--b", required=True)
    parser.add_argument("--b-sidecar", required=True)
    args = parser.parse_args()

    db = connect(args.a)
    try:
        dense, titles = collect_vectors(db)
    finally:
        db.close()
    print(f"A: {len(dense)} cards")

    db = connect(args.b)
    try:
        vectors = check_vectors(db, dense, titles)
    finally:
        db.close()
    print(f"B: {vectors}")
    del dense, titles

    sidecars = compare_sidecars(Path(args.a_sidecar), Path(args.b_sidecar))
    print(f"sidecar: {sidecars}")

    bad = [
        name
        for stats in (vectors, sidecars)
        for name, value in stats.items()
        if name not in {"cards", "records"} and value
    ]
    print("RESULT: identical" if not bad else f"RESULT: differs in {bad}")
    return 0 if not bad else 1


if __name__ == "__main__":
    raise SystemExit(main())