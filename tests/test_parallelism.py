"""Concurrency contract (ux22): no whole-operation locks (DoD «Параллелизм без HOL-blocking»).

Model: _cache_lock guards only the bounded in-memory dicts; _db_lock serializes
round-trips of the single shared SurrealKV connection (a second connection to
the same path cannot be opened). Embedding/rerank HTTP calls and CPU-heavy
fusion run outside both locks, so a slow search must never block
sql()/object()/graph(), and parallel searches must overlap in wall time.
"""

from __future__ import annotations

import threading
import time
from types import SimpleNamespace

from platform_help.search import Searcher


def _mk_stub(sleep_in_collect: float = 0.0) -> Searcher:
    """A Searcher whose network work is a sleep and whose DB reads are stubs."""
    s = object.__new__(Searcher)
    s.versions = ["8.3.27.2490"]
    s._cache_lock = threading.RLock()
    s._db_lock = threading.RLock()
    s._miss_cache = {}
    s._positive_cache = {}
    s._object_cache = {}
    s._edges_cache = {}
    s._neighbors_cache = {}
    card = {
        "id": "r1", "name": "ТаблицаЗначений", "kind": "type", "canonical_id": "k1",
        "version": "8.3.27.2490", "versions": ["8.3.27.2490"],
    }

    def collect(_query: str, **_kw: object) -> tuple[dict, dict]:
        # Stands in for embedding + cross-encoder HTTP calls.
        if sleep_in_collect:
            time.sleep(sleep_in_collect)
        return {"r1": SimpleNamespace(id="r1", score=1.0, sources={"exact": 0.1})}, {}

    s._collect = collect  # type: ignore[method-assign]
    s._load_cards = lambda ids: {"r1": dict(card)}  # type: ignore[method-assign]
    s._apply_colbert = lambda *a, **kw: None  # type: ignore[method-assign]
    s._graph_boost = lambda *a, **kw: None  # type: ignore[method-assign]
    s._rerank = lambda *a, **kw: None  # type: ignore[method-assign]
    return s


def test_two_searches_overlap_wall_is_not_the_sum() -> None:
    # Serialized (HOL) execution would give wall >= 2*sleep; the refactored
    # searcher must finish two searches in roughly one sleep.
    s = _mk_stub(sleep_in_collect=0.30)
    t0 = time.perf_counter()
    threads = [
        threading.Thread(target=lambda: s.search("ТаблицаЗначений НайтиСтроки", limit=3))
        for _ in range(2)
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    wall = time.perf_counter() - t0
    assert 0.30 <= wall < 0.50, f"searches serialized: wall={wall:.3f}"


def test_sql_does_not_wait_for_embedding_work() -> None:
    # While a search is inside its (simulated) network phase, sql must answer
    # immediately: the search holds no lock during network/CPU work.
    s = _mk_stub(sleep_in_collect=0.5)
    s._execute = lambda q, p=None: [[{"n": 1}]]  # type: ignore[assignment]
    t = threading.Thread(target=lambda: s.search("ТаблицаЗначений НайтиСтроки"))
    t.start()
    time.sleep(0.05)  # let the search enter its network phase
    t0 = time.perf_counter()
    out = s.sql("SELECT 1")
    dt = time.perf_counter() - t0
    t.join()
    assert out["ok"] is True
    assert dt < 0.1, f"sql waited for search: {dt:.3f}s"


def test_db_lock_serializes_round_trips() -> None:
    # The shared SurrealKV connection must never serve two queries at once:
    # store.execute(lock=...) is the only serialization, verify it through
    # Searcher._execute with a fake db that detects concurrent execute().
    state = {"active": 0, "overlap": 0}

    class Res:
        def execute(self) -> list:
            state["active"] += 1
            if state["active"] > 1:
                state["overlap"] += 1
            time.sleep(0.02)
            state["active"] -= 1
            return [[]]

    class FakeDb:
        def query(self, _sql: str, _params: object) -> Res:
            return Res()

    s = _mk_stub()
    s.db = FakeDb()  # type: ignore[assignment]
    threads = [threading.Thread(target=lambda: s._execute("SELECT 1")) for _ in range(6)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert state["overlap"] == 0


def test_neighbors_is_memoized_and_bounded() -> None:
    calls: list[str] = []
    s = _mk_stub()

    def fake_find(name: str, *, version: str | None = None) -> list[dict]:
        calls.append(name)
        return [{"id": "card:x1", "name": "ТаблицаЗначений", "kind": "type"}]

    s._find_object = fake_find  # type: ignore[method-assign]
    s._execute = lambda q, p=None: [[]]  # type: ignore[assignment]
    first = s.neighbors("ТаблицаЗначений")
    assert first["found"] is True
    n = len(calls)
    second = s.neighbors("ТаблицаЗначений")
    assert second == first
    assert len(calls) == n, "cache hit must not touch the DB again"
    # Different parameters form a different cache key.
    s.neighbors("ТаблицаЗначений", direction="out")
    assert len(calls) > n
    # The cache is bounded (cleared wholesale on overflow).
    s._neighbors_cache.clear()
    for i in range(300):
        s._neighbors_cache[("n", i, "", 50)] = {}
    s.neighbors("ТаблицаЗначений")
    assert len(s._neighbors_cache) <= 256


def test_stress_mixed_operations_thread_safe() -> None:
    # 8 threads x 25 mixed tool calls against one searcher: no exceptions, no
    # deadlocks (the same shape as the live 200-request mix on the container).
    s = _mk_stub()
    s._find_object = lambda name, **kw: [  # type: ignore[method-assign]
        {"id": "card:x1", "name": "ТаблицаЗначений", "kind": "type"}
    ]

    def _stub_execute(q, p=None):  # noqa: ANN001, ARG001
        # Return a real embedding only for similar()'s vector lookup so it does
        # not exit early at vector=None: coverage must reach _dense_rows/_group.
        if "SELECT embedding FROM ONLY" in q:
            return [{"embedding": [0.1, 0.2, 0.3]}]
        return [[]]

    s._execute = _stub_execute  # type: ignore[assignment]
    errors: list[BaseException] = []

    def worker(i: int) -> None:
        try:
            for j in range(25):
                op = (i + j) % 7
                if op == 0:
                    s.search(f"ТаблицаЗначений {i}", limit=5)
                elif op == 1:
                    s.sql("SELECT name FROM card")
                elif op == 2:
                    s.object("ТаблицаЗначений")
                elif op == 3:
                    s.neighbors("ТаблицаЗначений")
                elif op == 4:
                    s.edges("возвращает", limit=3)
                elif op == 5:
                    s.path("ТаблицаЗначений", "Колонка")
                else:
                    s.similar("ТаблицаЗначений")
        except BaseException as exc:  # noqa: BLE001 - collect, then fail the test
            errors.append(exc)

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=30)
    assert not any(t.is_alive() for t in threads), "deadlock"
    assert errors == []
