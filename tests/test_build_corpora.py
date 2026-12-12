"""The repository ships parsed corpora, so a build must work without the .hbk."""

from __future__ import annotations

import gzip
import hashlib
import json

import pytest

from platform_help.build import build, discover_corpora, load_corpus_file


def _write_corpus(
    root,
    version: str,
    *,
    compress: bool,
    payload: dict | None = None,
    sha: str | None = None,
    manifest_version: str | None = None,
):
    directory = root / version
    directory.mkdir(parents=True)
    payload = payload if payload is not None else {"version": version, "types": []}
    raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    name = "platform_data.json.gz" if compress else "platform_data.json"
    (directory / name).write_bytes(gzip.compress(raw) if compress else raw)
    manifest = {
        "schema_version": 1,
        "corpus_id": f"platform-help-{version}",
        "platform_version": manifest_version or version,
        "corpus_file": name,
        "sha256": sha or hashlib.sha256(raw).hexdigest(),
    }
    (directory / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    return directory, raw


def test_discover_corpora_accepts_plain_and_gzip(tmp_path) -> None:
    _write_corpus(tmp_path, "8.3.10.2772", compress=True)
    _write_corpus(tmp_path, "8.3.18.1959", compress=False)
    found = discover_corpora(tmp_path)
    assert [version for version, _, _ in found] == ["8.3.10.2772", "8.3.18.1959"]
    assert found[0][1].name == "platform_data.json.gz"
    assert found[1][1].name == "platform_data.json"


def test_load_corpus_file_returns_uncompressed_bytes(tmp_path) -> None:
    directory, raw = _write_corpus(tmp_path, "8.3.27.2490", compress=True)
    corpus, data = load_corpus_file(directory / "platform_data.json.gz")
    assert corpus["version"] == "8.3.27.2490"
    assert data == raw
    assert data[:1] == b"{"


def test_build_requires_exactly_one_source(tmp_path) -> None:
    with pytest.raises(ValueError, match="either"):
        build(tmp_path / "hbk", tmp_path / "db", reuse_corpora=True)
    with pytest.raises(ValueError, match="required"):
        build(None, tmp_path / "db")


def test_build_rejects_corpus_that_does_not_match_manifest(tmp_path) -> None:
    _write_corpus(tmp_path, "8.3.27.2490", compress=True, sha="0" * 64)
    with pytest.raises(ValueError, match="sha256"):
        build(None, tmp_path / "db", corpus_root=tmp_path, reuse_corpora=True)


def test_build_rejects_version_mismatch(tmp_path) -> None:
    _write_corpus(tmp_path, "8.3.27.2490", compress=True, manifest_version="8.3.18.1959")
    with pytest.raises(ValueError, match="does not match"):
        build(None, tmp_path / "db", corpus_root=tmp_path, reuse_corpora=True)
