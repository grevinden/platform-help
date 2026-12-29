"""Regression for R178/D-1 (budget attribution) and R179/N-1 (FTS literal pushdown)."""

from __future__ import annotations

from types import SimpleNamespace

from test_r177_fixes import _seed


class _BudgetExhaustedEmbed:
    def encode_hybrid(self, texts, *, batch_size=1):
        return [
            SimpleNamespace(dense=[0.0001] * 1024, sparse_indices=[1], sparse_values=[0.5])
            for _ in texts
        ]

    def encode_colbert(self, texts, **kwargs):
        raise RuntimeError("colbert disabled in test")

    def rerank(self, query, candidates):
        raise RuntimeError("embeddings service unavailable (request_budget_exhausted): POST /rerank")

    def close(self):
        pass


def test_fts_escaped_literal_matches_parameterized_results(tmp_path):
    s = _seed(tmp_path)
    try:
        for query in ("data", "Текущая", "O'Brien", "a\\b", '"кавычки"'):
            for field, limit in (("keys", 60), ("name_words", 60), ("keys_trigram", 40)):
                q_lit = "'" + query.replace("\\", "\\\\").replace("'", "\\'") + "'"
                rows = s._execute(
                    f"SELECT id, search::score(1) AS score FROM card "
                    f"WHERE {field} @1@ {q_lit} ORDER BY score DESC LIMIT {limit}"
                )
                want = [str(r["id"]) for r in (rows[0] if rows else [])]
                got = s._fts(field, "ignored", query, limit=limit)
                assert got == want, (query, field, got, want)
    finally:
        s.close()


def test_budget_exhaustion_is_not_reported_as_backend_timeout(tmp_path):
    s = _seed(tmp_path)
    s.rerank_enabled = True
    s.embed = _BudgetExhaustedEmbed()
    try:
        r = s.search("get current date", limit=5)
        assert r.get("degraded") == ["rerank"], r.get("degraded")
        assert r.get("ranking_unstable_reason") == "rerank_budget_exhausted", r.get("ranking_unstable_reason")
        assert "ожидания ответа бэкенда не было" in (r.get("rerank_note") or ""), r.get("rerank_note")
        assert "таймаут" not in (r.get("rerank_note") or ""), r.get("rerank_note")
        assert "отказ бэкенда" in (r.get("degraded_note") or ""), r.get("degraded_note")
        assert "таймаут" not in (r.get("degraded_note") or ""), r.get("degraded_note")
    finally:
        s.close()
