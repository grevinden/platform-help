"""Per-version data volumes: corpus copy and pack helpers."""

from __future__ import annotations

import gzip
import hashlib
import json

import pytest

from platform_help.build import build
from platform_help.cards import card_cache_signature, edge_cache_signature
from platform_help.pack import _corpus, _iter_rows, _plain, _raw_id


def _write_corpus(root, version: str, *, payload: dict | None = None):
    directory = root / version
    directory.mkdir(parents=True)
    payload = payload if payload is not None else {"version": version, "types": []}
    raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    (directory / "platform_data.json").write_bytes(raw)
    manifest = {
        "schema_version": 1,
        "corpus_id": f"platform-help-{version}",
        "platform_version": version,
        "corpus_file": "platform_data.json",
        "sha256": hashlib.sha256(raw).hexdigest(),
    }
    (directory / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    return directory, raw


def test_card_signature_ignores_version_and_record_id() -> None:
    first = {"id": "a1", "version": "8.3.10.2772", "name": "Тип", "description": "d"}
    second = {"id": "b2", "version": "8.3.27.2490", "name": "Тип", "description": "d"}
    changed = {"id": "a1", "version": "8.3.10.2772", "name": "Тип", "description": "e"}
    assert card_cache_signature(first) == card_cache_signature(second)
    assert card_cache_signature(first) != card_cache_signature(changed)


def test_edge_signature_ignores_record_ids_and_version() -> None:
    endpoints = {"a1": ("k1", "d1"), "b1": ("k2", "d2")}
    first = {
        "kind": "see_also",
        "in": "a1",
        "out": "b1",
        "version": "8.3.10.2772",
        "versions": ["8.3.10.2772"],
        "key": "e1",
        "weight": 1.0,
        "text": "старый текст",
    }
    second = dict(first, version="8.3.27.2490", versions=["8.3.27.2490"], key="e2")
    assert edge_cache_signature(first, endpoints) == edge_cache_signature(second, endpoints)


def test_iter_rows_pages_through_the_result() -> None:
    class FakeDb:
        def __init__(self, rows):
            self.rows = rows
            self.calls = []

        def query(self, sql, params):
            self.calls.append((sql, params))
            start, limit = params["start"], params["limit"]
            chunk = self.rows[start : start + limit]
            return _Result([chunk])

    class _Result:
        def __init__(self, value):
            self.value = value

        def execute(self):
            return self.value

    rows = [{"id": index} for index in range(5)]
    db = FakeDb(rows)
    seen = list(_iter_rows(db, "SELECT * FROM card ORDER BY id", page=2))
    assert [row["id"] for row in seen] == [0, 1, 2, 3, 4]
    assert [call[1]["start"] for call in db.calls] == [0, 2, 4]


def test_plain_converts_surreal_values() -> None:
    assert _plain({"a": [1, {"b": "c"}]}) == {"a": [1, {"b": "c"}]}
    assert _plain("card:abc") == "card:abc"
    assert _raw_id("card:abc") == "abc"
    assert _raw_id("abc") == "abc"


def test_corpus_is_rewritten_as_gzip_with_verified_manifest(tmp_path) -> None:
    source = tmp_path / "corpora"
    _write_corpus(source, "8.3.10.2772")
    target = tmp_path / "out" / "8.3.10.2772" / "corpora" / "8.3.10.2772"
    manifest = _corpus(source, "8.3.10.2772", target)
    assert manifest["platform_version"] == "8.3.10.2772"
    assert (target / "platform_data.json.gz").exists()
    raw = gzip.decompress((target / "platform_data.json.gz").read_bytes())
    assert hashlib.sha256(raw).hexdigest() == manifest["sha256"]
    copied = json.loads((target / "manifest.json").read_text(encoding="utf-8"))
    assert copied["corpus_file"] == "platform_data.json.gz"


def test_corpus_rejects_changed_bytes(tmp_path) -> None:
    source = tmp_path / "corpora"
    directory, _ = _write_corpus(source, "8.3.10.2772")
    manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    manifest["sha256"] = "0" * 64
    (directory / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ValueError, match="sha256"):
        _corpus(source, "8.3.10.2772", tmp_path / "out")


def test_build_needs_embeddings_in_every_data_volume(tmp_path) -> None:
    source = tmp_path / "data" / "v1"
    _write_corpus(source / "corpora", "8.3.10.2772")
    with pytest.raises(FileNotFoundError, match="embeddings.db"):
        build(None, tmp_path / "db", data_roots=[source])


def test_build_rejects_volume_whose_cache_does_not_match(tmp_path) -> None:
    volume = tmp_path / "volume"
    _write_corpus(volume / "corpora", "8.3.10.2772")
    (volume / "embeddings.db").write_bytes(b"not a cache")
    (volume / "manifest.json").write_text(
        json.dumps({"embedding_cache_sha256": "0" * 64}), encoding="utf-8"
    )
    with pytest.raises(ValueError, match="volume manifest"):
        build(None, tmp_path / "db", data_roots=[volume])


def test_build_rejects_mixed_data_and_hbk_or_corpora(tmp_path) -> None:
    with pytest.raises(ValueError, match="cannot be combined"):
        build(None, tmp_path / "db", data_roots=[tmp_path], reuse_corpora=True)
    with pytest.raises(ValueError, match="cannot be combined"):
        build(tmp_path / "hbk", tmp_path / "db", data_roots=[tmp_path])


def test_build_rejects_duplicate_versions_across_volumes(tmp_path) -> None:
    first = tmp_path / "one"
    second = tmp_path / "two"
    _write_corpus(first / "corpora", "8.3.10.2772")
    _write_corpus(second / "corpora", "8.3.10.2772")
    (first / "embeddings.db").write_bytes(b"")
    (second / "embeddings.db").write_bytes(b"")
    with pytest.raises(ValueError, match="duplicate platform version"):
        build(None, tmp_path / "db", data_roots=[first, second])


def test_offline_build_requires_a_cache(tmp_path) -> None:
    with pytest.raises(ValueError, match="offline"):
        build(None, tmp_path / "db", reuse_corpora=True, corpus_root=tmp_path, offline=True)
