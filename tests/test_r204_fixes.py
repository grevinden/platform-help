"""Audit R204/N-1 (fb-e7b926baffe6): search() zero-hits resolve documented English
object aliases (_EN_OBJECT_ALIASES) with the same honesty rules as object().
"""

from __future__ import annotations

from test_search_api import _add_card, _seed

from platform_help.search import Searcher


def _searcher(tmp_path):
    db_path = tmp_path / "db"
    sidecar = tmp_path / "sidecar"
    _seed(db_path, sidecar)
    return Searcher(db_path, sidecar, embed_url=None, rerank=False)


def _seed_picture_register(db_path):
    # picture-only name «РегистрНакопления» (AccumulationRegister) — the
    # contract the alias fix must not disturb.
    _add_card(db_path, {
        "id": "card_pic_acc", "kind": "property", "name": "РегистрНакопления",
        "english_name": "AccumulationRegister", "type_name": "БиблиотекаКартинок",
        "syntax": "РегистрНакопления",
        "versions": ["8.3.27.2490"], "version": "8.3.27.2490",
        "canonical_id": "k0000000000000d01",
        "keys": ["регистранакопления", "accumulationregister"],
        "search_text": "регистр накопления картинка", "name_words": "регистранакопления",
        "title_text": "РегистрНакопления", "embedding_text": "РегистрНакопления",
        "description": "Стандартная картинка регистров накопления.",
    })


def test_zero_hit_english_alias_names_the_real_card(tmp_path):
    s = _searcher(tmp_path)
    try:
        r = s.search("TableOfValues", limit=5)
        assert r["results"] == [], r["results"]
        assert r["suggestions"] == ["ТаблицаЗначений"], r["suggestions"]
        qc = r.get("query_correction") or {}
        assert qc.get("from") == "TableOfValues" and qc.get("to") == "ТаблицаЗначений", qc
        assert "Английское обращение" in qc.get("note", "")
        hint = str(r.get("hint") or "")
        assert "ТаблицаЗначений" in hint and "ВсеЗначения" not in hint, hint
        assert r.get("low_confidence") is True
        assert bool(r.get("weak")) == bool(r.get("low_confidence"))
        assert r.get("confidence_signals") == ["weak_answer"]
    finally:
        s.close()


def test_alias_correction_matches_object_resolution(tmp_path):
    s = _searcher(tmp_path)
    try:
        r = s.search("TableOfValues", limit=5)
        o = s.object("TableOfValues")
        assert o.get("found") and o["object"]["name"] == "ТаблицаЗначений"
        assert r["query_correction"]["to"] == o["object"]["name"]
    finally:
        s.close()


def test_exact_english_spellings_keep_normal_answers(tmp_path):
    s = _searcher(tmp_path)
    try:
        for q in ("ValueTable", "value table"):
            r = s.search(q, limit=5)
            assert r["results"], q
            assert r["results"][0]["name"] == "ТаблицаЗначений", (q, r["results"][0])
            assert "query_correction" not in r, (q, r.get("query_correction"))
    finally:
        s.close()


def test_english_word_outside_the_table_stays_a_honest_miss(tmp_path):
    s = _searcher(tmp_path)
    try:
        # object() does not resolve 'TableOfRowz' either — search must not
        # invent the alias target.
        o = s.object("TableOfRowz")
        assert not o.get("found")
        r = s.search("TableOfRowz", limit=5)
        assert r["results"] == []
        assert "ТаблицаЗначений" not in str(r.get("suggestions") or []), r
        assert (r.get("query_correction") or {}).get("to") != "ТаблицаЗначений"
        # keyboard noise keeps the gibberish verdict untouched
        j = s.search("zxcvbnmqwert", limit=5)
        assert j["results"] == []
        assert "ТаблицаЗначений" not in str(j.get("suggestions") or []), j
        assert "query_correction" not in j or "Английское" not in str(j["query_correction"])
    finally:
        s.close()


def test_picture_only_accumulation_register_contract_untouched(tmp_path):
    db_path = tmp_path / "db"
    sidecar = tmp_path / "sidecar"
    _seed(db_path, sidecar)
    _seed_picture_register(db_path)
    s = Searcher(db_path, sidecar, embed_url=None, rerank=False)
    try:
        r = s.search("AccumulationRegister", limit=5)
        top = r["results"][0]
        assert top["name"] == "РегистрНакопления", top
        assert top.get("picture_library") is True, top
        hint = str(r.get("hint") or "")
        assert "носит только стандартная картинка" in hint, hint
        assert "query_correction" not in r
    finally:
        s.close()
