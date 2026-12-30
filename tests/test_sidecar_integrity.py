"""Sidecar integrity checks from docs/audit/analyze.md §3.2."""

from __future__ import annotations

import json

import pytest

from platform_help.sidecar import SCHEMA_VERSION, Sidecar, SidecarWriter


def _write(directory):
    sw = SidecarWriter(directory, dim=4)
    sw.add("t_first", [[1, 0, 0, 0], [0, 1, 0, 0]], [1, 2], [0.5, 0.25])
    sw.add("r_second", [[0, 0, 1, 0]], [2], [0.75])
    # Same content key twice: the reader used to overwrite the first position.
    sw.add("r_second", [[0, 0, 1, 0]], [2], [0.75])
    meta = sw.close()
    return meta


def test_writer_skips_duplicate_keys(tmp_path):
    meta = _write(tmp_path)
    assert meta["duplicates_skipped"] == 1
    assert meta["records"] == 2
    assert meta["schema_version"] == SCHEMA_VERSION
    assert meta["offsets"][-1] == (2, 1)  # token cursor for the last record

    sidecar = Sidecar(tmp_path)
    try:
        assert sidecar.duplicate_keys == 0
        assert sidecar.locate("r_second") == 1
        assert sidecar.locate("card:t_first") == 0
    finally:
        sidecar.close()


def test_reader_rejects_broken_counts(tmp_path):
    meta = _write(tmp_path)
    meta["records"] = 99
    (tmp_path / "colbert.json").write_text(json.dumps(meta), encoding="utf-8")
    with pytest.raises(ValueError, match="counts disagree"):
        Sidecar(tmp_path)


def test_reader_rejects_broken_offsets(tmp_path):
    meta = _write(tmp_path)
    meta["offsets"][1] = (9, 1)
    (tmp_path / "colbert.json").write_text(json.dumps(meta), encoding="utf-8")
    with pytest.raises(ValueError, match=r"offsets\[1\]"):
        Sidecar(tmp_path)


def test_reader_rejects_broken_file_size(tmp_path):
    _write(tmp_path)
    with (tmp_path / "colbert.f16").open("ab") as handle:
        handle.write(b"\x00" * 2)
    with pytest.raises(ValueError, match="colbert.f16 size"):
        Sidecar(tmp_path)
