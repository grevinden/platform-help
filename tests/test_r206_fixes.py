"""Audit R206: MAJOR-1 (search rows carry the FULL states[]/changed of the
identity, like object()), minor-1 (enumeration criterion wording), minor-2
(relative demotion wording). Behaviour pins + schema canaries.
"""

from __future__ import annotations

from typing import Any

from test_search_api import _add_card, _seed

from platform_help.search import Searcher
from platform_help.server import create_server

V10 = "8.3.10.2772"
V18 = "8.3.18.1959"
V27 = "8.3.27.2490"


def _mk(db_path, rid, cid, name, versions, keys, *, words=None, desc="x"):
    words = words if words is not None else name.lower()
    _add_card(db_path, {
        "id": rid, "kind": "method", "name": name, "type_name": "ИндексыКоллекции",
        "syntax": f"{name}()", "versions": versions, "version": versions[0],
        "canonical_id": cid, "keys": keys, "search_text": words,
        "name_words": words, "title_text": name if words == name.lower() else "qqq",
        "embedding_text": name, "description": desc,
    })


def _searcher(db_path, sidecar):
    return Searcher(db_path, sidecar, embed_url=None, rerank=False)


def test_group_states_complete_for_single_hit_state(tmp_path):
    # Repro A: the query exact-hits only the 8.3.10 state card; the newer
    # renamed state of the same canonical_id must still appear in states[]
    # (union(states)==covered_versions) and flip changed=true, as object()
    # reports for the same canonical_id.
    db_path, sidecar = tmp_path / "db", tmp_path / "sidecar"
    _seed(db_path, sidecar)
    _mk(db_path, "card_a1", "kident0000000a1", "Очистить", [V10],
        ["очистить"], desc="Очищает.")
    # the newer state was renamed away from the query word (no shared name
    # trigrams), so only the 8.3.10 card is reachable as a hit — the live
    # shape where the exact probe capped 'Очистить' without this identity's
    # second state
    _mk(db_path, "card_a2", "kident0000000a1", "СтеретьВсё", [V18, V27],
        ["steretvsyo"], words="qqq wwww", desc="Очищает коллекцию.")
    s = _searcher(db_path, sidecar)
    try:
        r = s.search("Очистить", limit=10)
        row = next(x for x in r["results"] if x["canonical_id"] == "kident0000000a1")
        covered = list(row["covered_versions"])
        assert covered == [V10, V18, V27], covered
        union = sorted({v for st in row["states"] for v in st["versions"]})
        assert union == covered, (union, covered)
        assert [tuple(st["versions"]) for st in row["states"]] == [(V10,), (V18, V27)]
        assert row["changed"] is True
        assert row["states"][1]["name"] == "СтеретьВсё"
        # parity with the exact mechanism object() uses for states/changed
        hist = s._history("kident0000000a1")
        assert [tuple(st["versions"]) for st in hist] == [(V10,), (V18, V27)]
        assert (len(hist) > 1) is row["changed"] is True
    finally:
        s.close()


def test_group_states_fill_gap_between_two_hit_states(tmp_path):
    # Repro B shape: hits see states 8.3.10 and 8.3.27; the hidden 8.3.18
    # state must be appended between them (full timeline, sorted).
    db_path, sidecar = tmp_path / "db", tmp_path / "sidecar"
    _seed(db_path, sidecar)
    _mk(db_path, "card_b1", "kident0000000b2", "ДокументОбъект", [V10],
        ["документообъект"], desc="Старое состояние.")
    _mk(db_path, "card_b2", "kident0000000b2", "ДокументОбъект", [V27],
        ["dokumentobekt2"], words="qqq2 wwww2", desc="Новое состояние.")
    _mk(db_path, "card_b3", "kident0000000b2", "ДокОбъектСкрыт", [V18],
        ["dokobektskryt"], words="qqq3 wwww3", desc="Среднее состояние.")
    s = _searcher(db_path, sidecar)
    try:
        r = s.search("ДокументОбъект", limit=10)
        row = next(x for x in r["results"] if x["canonical_id"] == "kident0000000b2")
        assert [tuple(st["versions"]) for st in row["states"]] == [(V10,), (V18,), (V27,)]
        assert row["changed"] is True
        union = sorted({v for st in row["states"] for v in st["versions"]})
        assert union == list(row["covered_versions"])
    finally:
        s.close()


def test_enrichment_is_one_batched_memoized_query(tmp_path):
    db_path, sidecar = tmp_path / "db", tmp_path / "sidecar"
    _seed(db_path, sidecar)
    _mk(db_path, "card_c1", "kident0000000c3", "Скрытно", [V10], ["скрытно"])
    _mk(db_path, "card_c2", "kident0000000c3", "Молчание", [V18, V27],
        ["molchanie"], words="qqq4 wwww4")
    s = _searcher(db_path, sidecar)
    try:
        calls: list[str] = []
        orig = s._execute

        def spy(query: str, params: Any = None, **kw: Any):
            calls.append(str(query))
            return orig(query, params, **kw)

        s._execute = spy
        s.search("Скрытно", limit=5)
        # enrichment actually produced the full timeline through the spy
        r = s.search("Скрытно", limit=6)
        row = next(x for x in r["results"] if x["canonical_id"] == "kident0000000c3")
        assert [tuple(st["versions"]) for st in row["states"]] == [(V10,), (V18, V27)]
        mine = [q for q in calls if "canonical_id IN $cids ORDER BY canonical_id" in q]
        assert len(mine) == 1, calls  # one batched SELECT, not one per row
        calls.clear()
        s.search("Скрытно", limit=7)  # different cache key, same identities
        assert [q for q in calls if "canonical_id IN $cids ORDER BY canonical_id" in q] == []
        calls.clear()
        s.search("ТаблицаЗначений", limit=5)  # complete groups need no fetch
        assert [q for q in calls if "canonical_id IN $cids ORDER BY canonical_id" in q] == []
    finally:
        s.close()


# ------------------------------------------------- minor-1: criterion behaviour

_PICS = {
    "p1": {"id": "p1", "canonical_id": "k1", "kind": "property",
           "name": "Печать", "type_name": "БиблиотекаКартинок"},
    "p2": {"id": "p2", "canonical_id": "k2", "kind": "property",
           "name": "ПометитьНаУдаление", "type_name": "БиблиотекаКартинок"},
    "p3": {"id": "p3", "canonical_id": "k3", "kind": "property",
           "name": "УдалитьНепосредственно", "type_name": "БиблиотекаКартинок"},
}


def _pic_stub() -> Searcher:
    s = object.__new__(Searcher)
    s.versions = [V27]
    s.manifest = {}
    s._execute = lambda *a, **k: []
    s._load_cards = lambda ids: {rid: _PICS[rid] for rid in ids if rid in _PICS}
    s._exact = lambda q: {
        "печать": ["p1"],
        "пометитьнаудаление": ["p2"],
        "удалитьнепосредственно": ["p3"],
    }.get(str(q).lower(), [])
    return s


def test_token_without_exact_hit_cancels_enumeration():
    # live fact: the corpus has NO card named 'НеПроводить' (read-only sql),
    # so the R203/C enumeration must not apply and demotion stays — behaviour
    # pinned; help://schema states the criterion in the same words (canary).
    s = _pic_stub()
    assert s._pure_picture_enumeration(
        "НеПроводить ПометитьНаУдаление УдалитьНепосредственно Печать"
    ) is False
    # without the card-less token the same names ARE an enumeration
    assert s._pure_picture_enumeration(
        "ПометитьНаУдаление УдалитьНепосредственно Печать"
    ) is True


# ------------------------------------------------- minor-1/2: schema wording


def test_schema_documents_criterion_and_relative_demotion():
    mcp = create_server(_Dummy({"found": True}))  # type: ignore[arg-type]
    text = str(mcp._resource_manager._resources["help://schema"].fn())
    # minor-1: every token must have an exact hit; a token without one cancels
    assert "токен без exact-хита отменяет перечисление" in text
    assert "КАЖДЫЙ токен имеет exact-хит" in text
    # minor-2: the demotion is relative, small limit / narrow pool can show
    # pictures in the visible top
    assert "ОТНОСИТЕЛЬНО обычных" in text
    assert "при малом limit или узком пуле" in text


class _Dummy:
    versions = [V27]

    def __init__(self, payload: dict[str, Any]) -> None:
        self.payload = payload

    def search(self, *a: Any, **k: Any) -> dict[str, Any]:
        return dict(self.payload)

    def object(self, *a: Any, **k: Any) -> dict[str, Any]:
        return dict(self.payload)

    def graph(self, *a: Any, **k: Any) -> dict[str, Any]:
        return dict(self.payload)

    def sql(self, *a: Any, **k: Any) -> dict[str, Any]:
        return dict(self.payload)