"""Metrics of the golden-set runner, without a database."""

from __future__ import annotations

import json

import pytest

from platform_help.evaluate import Case, Target, _ndcg, evaluate, load_cases


class FakeSearcher:
    def __init__(self, answers: dict[str, list[dict]] | None = None) -> None:
        self.answers = answers or {}
        self.calls: list[dict] = []

    def search(self, query: str, *, limit: int = 10, version=None, kind=None):
        self.calls.append({"query": query, "limit": limit, "kind": kind})
        return {"results": self.answers.get(query, [])}


def results(*names: str, **extra) -> list[dict]:
    return [{"name": name, "kind": "type", **extra} for name in names]


def test_perfect_hit_scores_one() -> None:
    searcher = FakeSearcher({"массив": results("Массив")})
    report = evaluate(
        searcher,
        [Case(query="массив", expect=[Target("Массив")])],
        limit=10,
        pool=50,
        warmup=0,
    )
    summary = report["summary"]
    assert summary["mrr@k"] == 1.0
    assert summary["hit@1"] == 1.0
    assert summary["ndcg@k"] == 1.0


def test_late_hit_gets_reciprocal_rank() -> None:
    searcher = FakeSearcher({"массив": results("A", "B", "C", "Массив")})
    report = evaluate(
        searcher,
        [Case(query="массив", expect=[Target("Массив")])],
        limit=10,
        pool=50,
        warmup=0,
    )
    row = report["queries"][0]
    assert row["rank"] == 3
    assert row["rr"] == pytest.approx(0.25)
    assert row["hit"] is True
    assert row["ndcg"] == pytest.approx(1 / 2.321928, rel=1e-4)


def test_miss_scores_zero_and_keeps_the_top_list() -> None:
    searcher = FakeSearcher({"массив": results("A", "B")})
    report = evaluate(
        searcher,
        [Case(query="массив", expect=[Target("Массив")])],
        limit=10,
        pool=50,
        warmup=0,
    )
    row = report["queries"][0]
    assert row["rank"] is None
    assert row["rr"] == 0.0
    assert row["hit"] is False
    assert row["top"] == ["A", "B"]


def test_type_disambiguates_short_names() -> None:
    searcher = FakeSearcher(
        {"Добавить": results("Добавить", type="Массив") + [{"name": "Добавить", "kind": "method", "type": "ТаблицаЗначений"}]}
    )
    report = evaluate(
        searcher,
        [Case(query="Добавить", expect=[Target("Добавить", type="ТаблицаЗначений")], kind="method")],
        limit=10,
        pool=50,
        warmup=0,
    )
    assert report["queries"][0]["rank"] == 1
    assert searcher.calls[-1]["kind"] == "method"


def test_state_names_count_for_renames() -> None:
    searcher = FakeSearcher(
        {"ПрозрачныйФон": [{"name": "ПрозрачныйФон", "kind": "property", "states": [{"name": "Прозрачный"}]}]}
    )
    report = evaluate(
        searcher,
        [Case(query="ПрозрачныйФон", expect=[Target("Прозрачный")])],
        limit=10,
        pool=50,
        warmup=0,
    )
    assert report["queries"][0]["rank"] == 0


def test_ndcg_rewards_earlier_positions() -> None:
    early = _ndcg([0, None], 10)
    late = _ndcg([None, 5], 10)
    assert early > late > 0


def test_by_tag_groups_queries() -> None:
    searcher = FakeSearcher({"a": results("A"), "b": results("B")})
    report = evaluate(
        searcher,
        [
            Case(query="a", expect=[Target("A")], tags=["one"]),
            Case(query="b", expect=[Target("B")], tags=["one", "two"]),
        ],
        limit=10,
        pool=50,
        warmup=0,
    )
    assert report["by_tag"]["one"]["queries"] == 2
    assert report["by_tag"]["two"]["queries"] == 1


def test_load_cases_accepts_names_and_objects(tmp_path) -> None:
    path = tmp_path / "golden.json"
    path.write_text(
        json.dumps(
            {
                "queries": [
                    {"query": "а", "expect": "Массив", "tags": ["x"]},
                    {"query": "б", "expect": [{"name": "Добавить", "type": "Массив"}], "kind": "method"},
                ]
            }
        ),
        encoding="utf-8",
    )
    cases = load_cases(path)
    assert cases[0].expect == [Target("Массив")]
    assert cases[1].expect == [Target("Добавить", "Массив")]
    assert cases[1].kind == "method"


def test_load_cases_rejects_empty_expectations(tmp_path) -> None:
    path = tmp_path / "golden.json"
    path.write_text(json.dumps({"queries": [{"query": "а", "expect": []}]}), encoding="utf-8")
    with pytest.raises(ValueError):
        load_cases(path)

def test_packaged_golden_set_is_valid() -> None:
    from platform_help.evaluate import DEFAULT_GOLDEN

    cases = load_cases(DEFAULT_GOLDEN)
    assert len(cases) >= 30
    assert len({case.id for case in cases}) == len(cases)
    assert all(case.expect for case in cases)

def test_packaged_blind_set_is_valid() -> None:
    from platform_help.evaluate import DEFAULT_BLIND

    cases = load_cases(DEFAULT_BLIND)
    assert len(cases) >= 15
    assert len({case.id for case in cases}) == len(cases)
    assert all(case.expect for case in cases)
    assert all("blind" in case.tags for case in cases)
