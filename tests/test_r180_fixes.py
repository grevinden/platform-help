"""Regression for R179/D-1 (INSTRUCTIONS rank_over_score wording)."""

from __future__ import annotations

from platform_help.server import INSTRUCTIONS


def test_instructions_rank_over_score_matches_schema_and_live_semantics():
    assert "расхождение итогового порядка" in INSTRUCTIONS
    assert "НЕ с оценкой cross-encoder" in INSTRUCTIONS
    assert "расхождение порядка с оценкой\ncross-encoder" not in INSTRUCTIONS
