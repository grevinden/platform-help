""""Regression tests for the R198 latency/degradation fix (R196/D2)."""

from __future__ import annotations

from platform_help import search as smod


def test_request_backend_budget_covers_concurrent_warm_backend():
    assert smod.REQUEST_BACKEND_BUDGET >= 6.0


def test_keepalive_probe_reports_colbert_phase():
    s = object.__new__(smod.Searcher)
    s.rerank_enabled = True
    s.keepalive_state = None

    class WarmEmbed:
        def encode_hybrid(self, texts, *, batch_size=1):
            return [object()]

        def encode_colbert(self, texts, *, batch_size=1, max_length=128):
            return [object()]

        def rerank(self, query, candidates):
            return {candidates[0][0]: 0.5}

    s.embed = WarmEmbed()
    s._keepalive_probe()
    state = s.keepalive_state or {}
    assert state["embedding_ok"] is True
    assert state["colbert_ok"] is True
    assert state["rerank_ok"] is True
    assert state["failures"] == 0
    assert "colbert_ms" in state
