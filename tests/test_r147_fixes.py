"""Regression test for the R147/O-2 ranking fix (read-time, no corpus rebuild)."""

from __future__ import annotations

from platform_help.search import _unscored_should_yield


def test_unscored_hit_yields_only_to_confident_rerank_pool() -> None:
    """R147/O-2: >=3 rerank scores block unscored name/owner leaps; cold/partial
    backends (<3 scores) keep the documented lexical precedence.
    """
    assert _unscored_should_yield(None, 1.0, 3) is True
    assert _unscored_should_yield(None, 1.0, 24) is True
    assert _unscored_should_yield(0.2, 1.0, 3) is False
    assert _unscored_should_yield(None, None, 0) is False
    assert _unscored_should_yield(None, 1.0, 2) is False