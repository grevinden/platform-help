"""Compare two builds of the same corpora, independently of record order.

A rebuild can lay cards out in another order (version discovery, merge order),
which changes sidecar offsets but must not change a single vector.  This script
matches cards by their version-independent identity and compares dense, title,
sparse and ColBERT data, then reports what differs.

One exception is equivalence, not corruption: an embedding cache keyed by text
stores ONE vector per distinct text.  The original build embedded every card
copy per run, so an example carried into several versions got several vectors
differing only by service batch noise; the rebuild serves any one of them.
Such a record is *canonicalized*: its vector is byte-identical to the vector
of a record carrying the same text in the other build.  Canonicalized records
are counted and reported; only unexplained differences change the exit code.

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
from platform_help.store import EDGE_TABLES, connect, execute  # noqa: E402

PAGE = 200
FIELDS = (
    "id, canonical_id, kind, name, versions, search_text, title_text, "
    "embedding, title_embedding"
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


def collect_cards(db) -> tuple[dict, dict, dict, dict]:
    dense: dict[tuple, np.ndarray] = {}
    titles: dict[tuple, np.ndarray] = {}
    dense_by_text: dict[str, set[bytes]] = {}
    title_by_text: dict[str, set[bytes]] = {}
    for row in _rows(db, f"SELECT {FIELDS} FROM card ORDER BY id"):
        key = _key(row)
        vector = _dense(row)
        title = np.asarray(row["title_embedding"], dtype=np.float32)
        dense[key] = vector
        titles[key] = title
        dense_by_text.setdefault(row["search_text"] or "", set()).add(vector.tobytes())
        title_by_text.setdefault(row["title_text"] or "", set()).add(title.tobytes())
    return dense, titles, dense_by_text, title_by_text


def collect_sidecar_texts(db) -> dict[str, str]:
    """Sidecar key -> embedded text: cards by record id, edges by key."""
    texts: dict[str, str] = {}
    for row in _rows(db, "SELECT id, search_text FROM card ORDER BY id"):
        # str(RecordID) is "card:<id>"; the sidecar stores the bare id and
        # aliases it as "card:<id>", so register both spellings of the key.
        key = str(row["id"])
        texts[key] = row["search_text"] or ""
        if key.startswith("card:"):
            texts.setdefault(key[5:], row["search_text"] or "")
    for table in sorted(EDGE_TABLES):
        for row in _rows(db, f"SELECT key, text FROM {table} ORDER BY id"):
            key = str(row["key"])
            texts[key] = row["text"] or ""
            if not key.startswith(("card:", "r")):
                texts.setdefault(f"card:{key}", row["text"] or "")
    return texts


def _twin_index(texts: dict[str, str]) -> dict[str, list[str]]:
    index: dict[str, list[str]] = {}
    for key, text in texts.items():
        index.setdefault(text, []).append(key)
    return index


def check_vectors(db, dense: dict, titles: dict, dense_by_text, title_by_text) -> dict:
    out = {"cards": 0, "dense": 0, "dense_canon": 0, "title": 0, "title_canon": 0, "only_in_b": 0}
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
        vector = _dense(row)
        if not np.array_equal(dense[key], vector):
            group = dense_by_text.get(row["search_text"] or "")
            if len(group or ()) > 1 and vector.tobytes() in group:
                out["dense_canon"] += 1
            else:
                out["dense"] += 1
                if out["dense"] <= 3:
                    print(f"  dense differs: {key[0]} {key[1]} {key[2]}")
        title = np.asarray(row["title_embedding"], dtype=np.float32)
        if not np.array_equal(titles[key], title):
            group = title_by_text.get(row["title_text"] or "")
            if len(group or ()) > 1 and title.tobytes() in group:
                out["title_canon"] += 1
            else:
                out["title"] += 1
                if out["title"] <= 3:
                    print(f"  title differs: {key[0]} {key[1]} {key[2]}")
    out["only_in_a"] = len(set(dense) - seen)
    return out


def compare_sidecars(a_path: Path, b_path: Path, a_texts, b_texts) -> dict:
    a = Sidecar(a_path)
    b = Sidecar(b_path)
    a_twins = _twin_index(a_texts)
    out = {
        "records": 0,
        "only_in_a": 0,
        "only_in_b": 0,
        "colbert": 0,
        "colbert_canon": 0,
        "sparse": 0,
        "sparse_canon": 0,
    }
    try:
        a_keys, b_keys = set(a.index), set(b.index)
        out["only_in_a"] = len(a_keys - b_keys)
        out["only_in_b"] = len(b_keys - a_keys)
        for key in sorted(a_keys & b_keys):
            out["records"] += 1
            pos_a, pos_b = a.locate(key), b.locate(key)
            raw_a, raw_b = a.raw(pos_a), b.raw(pos_b)
            if not np.array_equal(raw_a, raw_b):
                text = b_texts.get(key)
                twins = [t for t in a_twins.get(text or "", ()) if t != key and t in a.index]
                if any(
                    (m := a.raw(a.locate(t))).shape == raw_b.shape and np.array_equal(m, raw_b)
                    for t in twins
                ):
                    out["colbert_canon"] += 1
                else:
                    out["colbert"] += 1
                    if out["colbert"] <= 3:
                        print(f"  colbert differs: {key}")
            sparse_a, sparse_b = a.sparse(pos_a), b.sparse(pos_b)
            if not all(np.array_equal(x, y) for x, y in zip(sparse_a, sparse_b, strict=True)):
                twins = [t for t in a_twins.get(b_texts.get(key) or "", ()) if t != key and t in a.index]
                match = False
                for t in twins:
                    pairs = zip(a.sparse(a.locate(t)), sparse_b, strict=True)
                    if all(np.array_equal(x, y) for x, y in pairs):
                        match = True
                        break
                if match:
                    out["sparse_canon"] += 1
                else:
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
        dense, titles, dense_by_text, title_by_text = collect_cards(db)
        a_texts = collect_sidecar_texts(db)
    finally:
        db.close()
    print(f"A: {len(dense)} cards, {len(a_texts)} sidecar texts")

    db = connect(args.b)
    try:
        vectors = check_vectors(db, dense, titles, dense_by_text, title_by_text)
        b_texts = collect_sidecar_texts(db)
    finally:
        db.close()
    print(f"B: {vectors}")
    del dense, titles, dense_by_text, title_by_text

    sidecars = compare_sidecars(Path(args.a_sidecar), Path(args.b_sidecar), a_texts, b_texts)
    print(f"sidecar: {sidecars}")

    bad = [
        name
        for stats in (vectors, sidecars)
        for name, value in stats.items()
        if not name.endswith("_canon") and name not in {"cards", "records"} and value
    ]
    print("RESULT: identical" if not bad else f"RESULT: differs in {bad}")
    return 0 if not bad else 1


if __name__ == "__main__":
    raise SystemExit(main())