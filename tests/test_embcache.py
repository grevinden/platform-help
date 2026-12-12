"""Portable embedding cache: one SQLite file per platform version."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest

from platform_help.build import _card_slots, _vectors
from platform_help.embcache import (
    CachedVector,
    CacheMiss,
    CacheWriter,
    EmbeddingCache,
    content_key,
    dumps,
    loads,
    text_key,
)


def vector(*, tokens: int = 3, sparse: bool = True) -> CachedVector:
    return CachedVector(
        dense=np.arange(8, dtype=np.float32),
        sparse_indices=np.array([1, 5, 9], dtype=np.int32) if sparse else None,
        sparse_values=np.array([0.5, 0.25, 0.125], dtype=np.float32) if sparse else None,
        tokens=np.arange(tokens * 4, dtype=np.float16).reshape(tokens, 4)
        if tokens
        else None,
    )


def test_dumps_loads_roundtrip() -> None:
    original = vector()
    restored = loads(dumps(original))
    assert restored.dense.dtype == np.float32
    assert np.array_equal(restored.dense, original.dense)
    assert restored.sparse_indices is not None
    assert np.array_equal(restored.sparse_indices, original.sparse_indices)
    assert np.array_equal(restored.sparse_values, original.sparse_values)
    assert restored.tokens is not None
    assert restored.tokens.dtype == np.float16
    assert np.array_equal(restored.tokens, original.tokens)


def test_text_key_depends_on_input_mode_and_length() -> None:
    base = text_key("card", "текст", max_length=512)
    assert base == text_key("card", "текст", max_length=512)
    assert base != text_key("card", "текст", max_length=256)
    assert base != text_key("title", "текст", max_length=512)
    assert base != text_key("card", "другой", max_length=512)


def test_content_key_ignores_platform_version() -> None:
    a = content_key("card", "type:abc", '["Описание"]')
    b = content_key("card", "type:abc", '["Описание"]')
    assert a == b
    assert a != content_key("card", "type:abc", '["Другое"]')
    assert a != content_key("edge", "type:abc", '["Описание"]')


def test_cache_reads_several_files_and_writes_new_vectors(tmp_path) -> None:
    first = tmp_path / "v1.db"
    writer = CacheWriter(first)
    writer.put([text_key("card", "один", max_length=512)], vector())
    writer.close()

    second = tmp_path / "v2.db"
    writer = CacheWriter(second)
    writer.put([text_key("card", "два", max_length=512)], vector(tokens=5))
    writer.close()

    out = tmp_path / "new.db"
    cache = EmbeddingCache([first, second], out=out)
    assert cache.lookup([text_key("card", "один", max_length=512)]).tokens.shape[0] == 3
    assert cache.lookup([text_key("card", "два", max_length=512)]).tokens.shape[0] == 5
    assert cache.lookup([text_key("card", "три", max_length=512)]) is None
    cache.put([text_key("card", "три", max_length=512)], vector(tokens=7))
    cache.commit()
    assert cache.lookup([text_key("card", "три", max_length=512)]).tokens.shape[0] == 7
    cache.close()

    reopened = EmbeddingCache([out])
    assert reopened.lookup([text_key("card", "три", max_length=512)]) is not None
    reopened.close()


def test_cache_rejects_missing_file(tmp_path) -> None:
    with pytest.raises(FileNotFoundError):
        EmbeddingCache([tmp_path / "absent.db"])


def test_vectors_are_served_from_cache_without_service(tmp_path) -> None:
    card = {
        "id": "typeabc",
        "canonical_id": "typeabc",
        "search_text": "Описание типа",
        "title_text": "Тип",
        "name": "Тип",
        "kind": "type",
    }
    body, title = _card_slots(card)
    writer = CacheWriter(tmp_path / "cache.db")
    for slot, tokens in ((body, 3), (title, 2)):
        writer.put(list(slot.keys), vector(tokens=tokens, sparse=False))
    writer.close()

    cache = EmbeddingCache([tmp_path / "cache.db"])
    service = pytest.fail
    pool = ThreadPoolExecutor(1)
    try:
        vectors = _vectors(pool, service, cache, [body, title], colbert=False)
    finally:
        pool.shutdown()
        cache.close()
    assert [item.tokens.shape[0] for item in vectors] == [3, 2]


def test_offline_build_fails_on_cache_miss(tmp_path) -> None:
    card = {
        "id": "typeabc",
        "canonical_id": "typeabc",
        "search_text": "Описание типа",
        "title_text": "Тип",
        "name": "Тип",
        "kind": "type",
    }
    body, _ = _card_slots(card)
    cache = EmbeddingCache([], out=tmp_path / "cache.db")
    pool = ThreadPoolExecutor(1)
    try:
        with pytest.raises(CacheMiss, match="not precomputed"):
            _vectors(pool, pytest.fail, cache, [body], colbert=False, offline=True)
    finally:
        pool.shutdown()
        cache.close()
