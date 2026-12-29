"""Regression tests for the R110 audit fixes (read-time, no rebuild)."""

from __future__ import annotations

from platform_help.search import Hit, Searcher
from platform_help.sidecar import SidecarWriter
from platform_help.store import (
    connect,
    define_indexes,
    define_schema,
    execute,
    prepare_card,
    write_manifest,
    write_relation_meta,
)


def _seed(db_path, sidecar_path, cards, edges=()):
    sw = SidecarWriter(sidecar_path, dim=4)
    sw.close(manifest={"dim": 4})
    db = connect(db_path)
    define_schema(db)
    write_relation_meta(db)
    for c in cards:
        execute(db, "CREATE card CONTENT $row", {"row": prepare_card(c)})
    for rel, src, dst in edges:
        execute(
            db,
            "LET $from = type::record('card', $s); "
            "LET $to = type::record('card', $d); "
            "RELATE $from->" + rel + "->$to SET key = $k, label = 'связь', "
            "role = 'see', weight = 1.0, evidence = 'field', version = '8.3.27.2490', "
            "versions = ['8.3.27.2490'], text = 'связь'",
            {"s": src, "d": dst, "k": f"k-{rel}-{src}-{dst}"},
        )
    define_indexes(db)
    write_manifest(
        db,
        {
            "corpus_id": "test",
            "platform_version": "8.3.27.2490",
            "corpus_sha256": "x",
            "extractor_version": "test",
            "versions": [{"version": "8.3.27.2490"}],
            "built_at": "now",
            "tool_version": "test",
            "model": "none",
            "dimensions": 0,
            "cards": len(cards),
            "edges": len(edges),
            "synonyms": 0,
            "counts": {},
            "relations": [],
        },
    )
    db.close()


def _card(cid, name, kind="type", **kw):
    return {
        "id": cid,
        "kind": kind,
        "name": name,
        "version": "8.3.27.2490",
        "versions": ["8.3.27.2490"],
        "canonical_id": "k" + format(abs(hash(cid)) & 0xFFFFFFFFFFFFFFFF, "016x"),
        "keys": [name.lower()],
        "search_text": name,
        "name_words": name,
        "title_text": name,
        "embedding_text": name,
        **kw,
    }


def _patched(searcher, ids_with_scores):
    """Serve a fixed candidate pool (a seeded test DB has no vectors)."""

    def fake_collect(query, *, version=None, force_lexical=False):
        hits = {
            f"card:{cid}": Hit(f"card:{cid}", score=score, sources={"exact": score})
            for cid, score in ids_with_scores
        }
        return hits, {"_ms": 0.0, "_collect_detail": {}}

    searcher._collect = fake_collect
    searcher._graph_boost = lambda *a, **kw: None


def test_dotted_exact_beats_same_name_member_of_other_owner(tmp_path):
    db_path, sidecar = tmp_path / "db", tmp_path / "sidecar"
    _seed(db_path, sidecar, [
        _card("owner_a", "ТаблицаЗначений"),
        _card("owner_b", "СписокЗначений"),
        _card("m_b", "Скопировать", "method", type_name="СписокЗначений"),
        _card("m_a", "Скопировать", "method", type_name="ТаблицаЗначений"),
    ])
    s = Searcher(db_path, sidecar, embed_url=None, rerank=False)
    try:
        # The rival owner's same-named member leads the pre-rerank pool.
        _patched(s, [("m_b", 1.0), ("m_a", 0.6), ("owner_a", 0.2)])

        # Simulate a noisy cross-encoder that crowned the rival as well.
        def fake_rerank(query, hits, limit=8):
            rows = s._load_cards(list(hits))
            for hid, hit in hits.items():
                row = rows.get(hid) or {}
                rr = 1.0 if row.get("type_name") == "СписокЗначений" else 0.2
                hit.sources = {**(hit.sources or {}), "rerank": rr}
                hit.score += 0.55 * rr
            return "ok"

        s.rerank_enabled = True
        s._rerank = fake_rerank
        r = s.search("ТаблицаЗначений.Скопировать", limit=5)
        first = (r.get("results") or [{}])[0]
        assert first.get("name") == "Скопировать"
        assert first.get("type_name") == "ТаблицаЗначений"
    finally:
        s.close()


def test_path_max_depth_limits_total_length(tmp_path):
    db_path, sidecar = tmp_path / "db", tmp_path / "sidecar"
    _seed(db_path, sidecar, [
        _card("n_a", "Альфа"), _card("n_b", "Бета"), _card("n_c", "Гамма"),
    ], edges=[("see_also", "n_a", "n_b"), ("see_also", "n_b", "n_c")])
    s = Searcher(db_path, sidecar, embed_url=None, rerank=False)
    try:
        r1 = s.path("Альфа", "Гамма", max_depth=1)
        assert r1["found"] is False, r1
        r2 = s.path("Альфа", "Гамма", max_depth=2)
        assert r2["found"] is True, r2
        assert r2["length"] == 2
    finally:
        s.close()


def test_rerank_note_explains_skipped_rerank(tmp_path):
    db_path, sidecar = tmp_path / "db", tmp_path / "sidecar"
    _seed(db_path, sidecar, [
        _card("owner_a", "ТаблицаЗначений"),
        _card("m_a", "Скопировать", "method", type_name="ТаблицаЗначений"),
    ])
    s = Searcher(db_path, sidecar, embed_url=None, rerank=False)
    try:
        _patched(s, [("m_a", 1.0), ("owner_a", 0.4)])
        s._rerank = lambda *a, **kw: "disabled"
        r = s.search("Скопировать", limit=3)
        assert r["rerank_coverage"]["attempted"] is False
        assert "не запускался" in str(r.get("rerank_note"))
    finally:
        s.close()


def test_corrected_search_repeat_is_served_from_cache(tmp_path):
    db_path, sidecar = tmp_path / "db", tmp_path / "sidecar"
    _seed(db_path, sidecar, [
        _card("owner_a", "ТаблицаЗначений"),
        _card(
            "m_a",
            "Скопировать",
            "method",
            type_name="ТаблицаЗначений",
            keys=["скопировать", "таблицазначений.скопировать"],
        ),
    ])
    s = Searcher(db_path, sidecar, embed_url=None, rerank=False)
    try:
        _patched(s, [("m_a", 1.0)])
        calls = []
        orig = s._search_impl

        def counted(query, **kw):
            calls.append(query)
            return orig(query, **kw)

        s._search_impl = counted
        typo = "ТаблциаЗначений.Скопировать"
        first = s.search(typo, limit=5)
        assert (first.get("query_correction") or {}).get("to") == "ТаблицаЗначений.Скопировать"
        n_first = len(calls)
        again = s.search(typo, limit=5)
        assert again.get("served_from_cache") is True
        assert len(calls) == n_first, calls
        assert (again.get("query_correction") or {}).get("to") == "ТаблицаЗначений.Скопировать"
    finally:
        s.close()


def test_template_cards_result_is_cached(tmp_path):
    db_path, sidecar = tmp_path / "db", tmp_path / "sidecar"
    _seed(db_path, sidecar, [
        _card("sp_ref", "СправочникСсылка"),
        _card("sp_tpl", "СправочникСсылка.<Имя справочника>", kind="type"),
    ])
    s = Searcher(db_path, sidecar, embed_url=None, rerank=False)
    try:
        calls = []
        orig = s._execute

        def counted(query, *a, **kw):
            if "CONTAINS" in str(query):
                calls.append(query)
            return orig(query, *a, **kw)

        s._execute = counted
        first = s._template_cards("СправочникСсылка")
        second = s._template_cards("СправочникСсылка")
        assert first == second
        assert len(calls) == 1
    finally:
        s.close()


def test_anchor_probe_prefers_top_rerank_card(tmp_path):
    db_path, sidecar = tmp_path / "db", tmp_path / "sidecar"
    _seed(db_path, sidecar, [
        _card("cur", "Текущая", "property", type_name="ПозицияВПотоке",
              english_name="Current", keys=["current"]),
        _card("cur_date", "ТекущаяДата", "global_function",
              english_name="CurrentDate", keys=["currentdate"]),
    ])
    s = Searcher(db_path, sidecar, embed_url=None, rerank=False)
    try:
        def fake_collect(query, *, version=None, force_lexical=False):
            # Only the bare latin anchor ('current') finds cards, as on the real
            # corpus — the full phrase has no lexical hit and the anchor probe
            # answers for the original prose query.
            if query.strip().lower() != "current":
                return {}, {"_ms": 0.0, "_collect_detail": {}}
            hits = {
                "card:cur": Hit("card:cur", score=1.0, sources={"exact": 1.0}),
                "card:cur_date": Hit("card:cur_date", score=0.9, sources={"words": 0.9}),
            }
            return hits, {"_ms": 0.0, "_collect_detail": {}}

        s._collect = fake_collect
        s._graph_boost = lambda *a, **kw: None
        # Below the 3-score guard, so inside the bare probe the exact name still
        # leads — the anchor wrapper must apply the cross-encoder verdict.
        s._rerank = lambda query, hits, limit=8: (
            [
                setattr(hit, "sources", {**(hit.sources or {}), "rerank": rr})
                or setattr(hit, "score", hit.score + rr)
                for hit, rr in (
                    (hits.get("card:cur"), 0.04),
                    (hits.get("card:cur_date"), 1.0),
                )
                if hit is not None
            ]
            and "ok"
        )
        r = s.search("get current date", limit=5)
        first = (r.get("results") or [{}])[0]
        assert first.get("name") == "ТекущаяДата", first
        assert "cross-encoder" in str(r.get("hint") or "")
    finally:
        s.close()


def test_camelcase_owner_token_prefers_named_owner(tmp_path):
    db_path, sidecar = tmp_path / "db", tmp_path / "sidecar"
    _seed(db_path, sidecar, [
        _card("owner_a", "ТаблицаЗначений"),
        _card("owner_b", "СписокЗначений"),
        _card("m_b", "Скопировать", "method", type_name="СписокЗначений"),
        _card("m_a", "Скопировать", "method", type_name="ТаблицаЗначений"),
    ])
    s = Searcher(db_path, sidecar, embed_url=None, rerank=False)
    try:
        # Spaced 'Владелец Член' names the owner as one CamelCase token; the
        # rival member must not take rank1 on a marginally better rerank score.
        _patched(s, [("m_b", 1.0), ("m_a", 0.95), ("owner_a", 0.5)])

        def fake_rerank(query, hits, limit=8):
            rows = s._load_cards(list(hits))
            for hid, hit in hits.items():
                rr = 1.0 if (rows.get(hid) or {}).get("type_name") == "СписокЗначений" else 0.99
                hit.sources = {**(hit.sources or {}), "rerank": rr}
                hit.score += rr
            return "ok"

        s._rerank = fake_rerank
        r = s.search("ТаблицаЗначений Копировать", limit=5)
        first = (r.get("results") or [{}])[0]
        assert first.get("type_name") == "ТаблицаЗначений", first
        # (low_confidence is not asserted here: this 4-card fixture does not know
        # any 1С vocabulary, so the term-share judge always calls the words
        # unknown — the live corpus behaviour is covered by mcp_gates R82-4.)
    finally:
        s.close()
