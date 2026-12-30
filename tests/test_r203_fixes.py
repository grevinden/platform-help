"""Regression tests for the R203 fixes (cold start A, picture-hint cap B, F3 C).

Leader journal /tmp/opencode/leader-probes-r203.md: F3 (multi-name picture
enumeration was silently demoted) and F4/F5 (silent three-name cap, no
keepalive state before the first probe).
"""

from __future__ import annotations

import threading
import time

from test_search_api import _add_card, _seed

from platform_help.search import Searcher
from platform_help.server import create_server

# ---------------------------------------------------------------- stubs

def _stub(rows: dict) -> Searcher:
    s = object.__new__(Searcher)
    s.versions = ["8.3.27.2490"]
    s.manifest = {}
    s._execute = lambda *a, **k: []
    s._load_cards = lambda ids: {rid: rows[rid] for rid in ids if rid in rows}
    return s


def _pic(rid: str, name: str, en: str = "") -> dict:
    return {
        "id": rid,
        "canonical_id": f"k{rid}",
        "kind": "property",
        "name": name,
        "english_name": en,
        "type_name": "БиблиотекаКартинок",
    }


_ROWS = {
    "card:pic_print": _pic("card:pic_print", "Печать", "Print"),
    "card:pic_print2": _pic("card:pic_print2", "ПечатьСразу", "PrintImmediately"),
    "card:pic_post": _pic("card:pic_post", "Провести", "Post"),
    "card:api_post": {
        "id": "card:api_post",
        "canonical_id": "kapi",
        "kind": "method",
        "name": "Провести",
        "type_name": "ДокументОбъект.<Имя документа>",
    },
}

_INDEX = {
    "печать": ["card:pic_print"],
    "печатьсразу": ["card:pic_print2"],
    "провести": ["card:pic_post"],
    "print": ["card:pic_print"],
    "post": ["card:pic_post"],
}


# ---------------------------------------------------------------- A1: probe before the first wait


def test_keepalive_loop_probes_before_first_wait():
    # F5: keepalive_state must exist for the FIRST query after a restart,
    # not only after one full interval has elapsed.
    s = object.__new__(Searcher)
    stop = threading.Event()
    calls: list[int] = []

    def probe():
        calls.append(1)
        stop.set()  # make the following wait() end the loop at once

    s._keepalive_stop = stop
    s._keepalive_probe = probe
    s._keepalive_loop(60.0)
    assert calls == [1]


def test_keepalive_loop_without_stop_does_nothing():
    s = object.__new__(Searcher)
    s._keepalive_probe = lambda: (_ for _ in ()).throw(AssertionError("no probe"))
    s._keepalive_loop(0.01)  # no _keepalive_stop attribute -> returns immediately


# ---------------------------------------------------------------- A2: warmup heats encode_colbert


class _FakeEmbedFull:
    def __init__(self, calls: list):
        self._calls = calls

    def rerank(self, query, candidates):
        self._calls.append(("rerank", query))
        return {"warmup:card": 0.5}

    def encode_hybrid(self, texts, *, batch_size=32):
        self._calls.append(("encode", texts[0]))
        return [object()]

    def encode_colbert(self, texts, *, batch_size=32, max_length=512):
        self._calls.append(("colbert", texts[0]))
        return [object()]


class _FakeEmbedNoColbert:
    def __init__(self, calls: list):
        self._calls = calls

    def rerank(self, query, candidates):
        self._calls.append(("rerank", query))
        return {"warmup:card": 0.5}

    def encode_hybrid(self, texts, *, batch_size=32):
        self._calls.append(("encode", texts[0]))
        return [object()]


def test_warmup_heats_colbert_route():
    calls: list = []
    s = object.__new__(Searcher)
    s.embed = _FakeEmbedFull(calls)
    s.rerank_enabled = True
    started = time.monotonic()
    # the return contract stays embedding/rerank only (canary-compatible)
    assert s.warmup() == {"embedding": True, "rerank": True}
    assert ("colbert", "разогрев") in calls, calls
    assert time.monotonic() - started < 2.0  # all hot -> no retry sleeps


def test_warmup_tolerates_client_without_colbert():
    calls: list = []
    s = object.__new__(Searcher)
    s.embed = _FakeEmbedNoColbert(calls)
    s.rerank_enabled = True
    started = time.monotonic()
    assert s.warmup() == {"embedding": True, "rerank": True}
    assert [c[0] for c in calls] == ["rerank", "encode"]
    # the hasattr guard means no futile three-attempt loop with sleeps
    assert time.monotonic() - started < 2.0


# ---------------------------------------------------------------- A3: cold-backend hint in degraded_note


def _degraded_searcher(tmp_path, monkeypatch, rerank_status):
    """Seeded searcher whose answer degrades on the rerank channel only."""
    db_path = tmp_path / "db"
    sidecar = tmp_path / "sidecar"
    _seed(db_path, sidecar)
    s = Searcher(db_path, sidecar, embed_url=None, rerank=False)

    from platform_help.search import Hit

    def fake_collect(query, *, version=None, force_lexical=False):
        return {"card_m1": Hit("card_m1", score=0.8, sources={"title": 0.8})}, {
            "_ms": 1.0,
            "_collect_detail": {},
        }

    monkeypatch.setattr(s, "_collect", fake_collect)
    monkeypatch.setattr(s, "_load_cards", lambda ids: {
        "card_m1": {
            "id": "card_m1", "name": "Скопировать", "kind": "method",
            "canonical_id": "k1", "type_name": "ТаблицаЗначений",
            "version": "8.3.27.2490", "versions": ["8.3.27.2490"],
        }
    })
    monkeypatch.setattr(s, "_graph_boost", lambda *a, **kw: None)
    monkeypatch.setattr(s, "_rerank", lambda *a, **kw: rerank_status)
    monkeypatch.setattr(s, "_word_similarity", lambda *a, **kw: 0.9)
    monkeypatch.setattr(s, "_vocab_tokens", lambda: ["скопировать"])
    return s


_COLD = "Бэкенд, вероятно, холоден после рестарта/простоя"


def test_cold_hint_when_keepalive_state_is_absent(tmp_path, monkeypatch):
    s = _degraded_searcher(tmp_path, monkeypatch, "error:ReadTimeout")
    try:
        r = s.search("Скопировать мусорный шум", limit=3)
        assert "rerank" in r["degraded"], r["degraded"]
        assert _COLD in r["degraded_note"], r["degraded_note"]
        assert "help://stats" in r["degraded_note"]
        # invariant degraded <=> degraded_note
        assert "degraded_note" in r
    finally:
        s.close()


def test_no_cold_hint_when_keepalive_vouches_for_the_channel(tmp_path, monkeypatch):
    s = _degraded_searcher(tmp_path, monkeypatch, "error:ReadTimeout")
    try:
        s.keepalive_state = {
            "embedding_ok": True, "colbert_ok": True, "rerank_ok": True, "checks": 2,
        }
        r = s.search("Скопировать мусорный шум", limit=3)
        assert "rerank" in r["degraded"], r["degraded"]
        # the probe SAW a healthy rerank: a stall is transient, not cold
        assert _COLD not in r["degraded_note"], r["degraded_note"]
    finally:
        s.close()


def test_cold_hint_only_for_the_failing_channel(tmp_path, monkeypatch):
    s = _degraded_searcher(tmp_path, monkeypatch, "error:ReadTimeout")
    try:
        # embedding probe failed, rerank probe succeeded: a rerank-only
        # degradation may not be blamed on the unrelated embedding coldness
        s.keepalive_state = {"embedding_ok": False, "rerank_ok": True}
        r = s.search("Скопировать мусорный шум", limit=3)
        assert "rerank" in r["degraded"], r["degraded"]
        assert _COLD not in r["degraded_note"], r["degraded_note"]
        # and the mirror case: rerank_ok=false -> hint is appended
        s.keepalive_state = {"embedding_ok": False, "rerank_ok": False}
        s._positive_cache.clear()
        r2 = s.search("Скопировать мусорный шум", limit=3)
        assert _COLD in r2["degraded_note"], r2["degraded_note"]
    finally:
        s.close()


def test_budget_note_never_gains_the_cold_hint(tmp_path, monkeypatch):
    s = _degraded_searcher(tmp_path, monkeypatch, "error:request_budget_exhausted")
    try:
        r = s.search("Скопировать мусорный шум", limit=3)
        assert r.get("degraded"), r
        assert "Бюджет" in r["degraded_note"], r["degraded_note"]
        assert _COLD not in r["degraded_note"], r["degraded_note"]
    finally:
        s.close()


def test_lexical_note_never_gains_the_cold_hint(tmp_path, monkeypatch):
    s = _degraded_searcher(tmp_path, monkeypatch, "ok")
    try:
        r = s.search("Скопировать мусорный шум", limit=3, force_lexical=True)
        assert "requested_lexical_only" in r["degraded"], r["degraded"]
        assert _COLD not in r["degraded_note"], r["degraded_note"]
    finally:
        s.close()


def test_clean_answer_has_neither_degraded_nor_note(tmp_path):
    db_path = tmp_path / "db"
    sidecar = tmp_path / "sidecar"
    _seed(db_path, sidecar)
    s = Searcher(db_path, sidecar, embed_url=None, rerank=False)
    try:
        r = s.search("ТаблицаЗначений", limit=3)
        assert r["results"]
        assert "degraded" not in r and "degraded_note" not in r
    finally:
        s.close()


# ---------------------------------------------------------------- B: hint counter beyond three names


def test_picture_only_hint_counts_the_truncated_extras():
    s = _stub({"card:pic_print": _ROWS["card:pic_print"]})
    s._exact = lambda q: ["card:pic_print"] if q == "Печать" else []
    visible = ["ПечатьСразу", "Провести", "РегистрНакопления", "ПометитьНаУдаление",
               "УдалитьНепосредственно"]
    rows = [{"name": nm, "picture_library": True} for nm in visible]
    out = s._annotate_picture_library({"results": rows, "hint": ""}, "Печать")
    note = str(out["hint"])
    assert "Точное имя «Печать»" in note, note
    assert "(и ещё 2)" in note, note
    # the first three extras are named, the last two are counted only
    assert "ПечатьСразу, Провести, РегистрНакопления (и ещё 2)" in note, note
    assert "УдалитьНепосредственно" not in note, note


def test_generic_picture_hint_counts_the_truncated_names():
    s = _stub({})
    s._exact = lambda q: []
    visible = ["Печать", "ПечатьСразу", "Провести", "РегистрНакопления", "ПометитьНаУдаление"]
    rows = [{"name": nm, "picture_library": True} for nm in visible]
    out = s._annotate_picture_library({"results": rows, "hint": ""}, "Печать Провести")
    note = str(out["hint"])
    assert "Печать, ПечатьСразу, Провести и ещё 2 в выдаче" in note, note
    assert "ПометитьНаУдаление" not in note, note


def test_counter_absent_at_three_or_fewer_names():
    s = _stub({})
    s._exact = lambda q: []
    rows = [{"name": nm, "picture_library": True}
            for nm in ("Печать", "ПечатьСразу", "Провести")]
    note = str(s._annotate_picture_library({"results": rows, "hint": ""}, "мульти junk")["hint"])
    assert "и ещё" not in note, note
    # exactly four names -> "и ещё 1"
    rows.append({"name": "РегистрНакопления", "picture_library": True})
    note4 = str(s._annotate_picture_library({"results": rows, "hint": ""}, "мульти junk")["hint"])
    assert "и ещё 1" in note4, note4


def test_coverage_mention_does_not_suppress_enumeration():
    # REPRO (leader): a weak/coverage hint already naming the library
    # («X@БиблиотекаКартинок») must NOT swallow the promised enumeration.
    s = _stub({})
    s._exact = lambda q: []
    coverage = (
        "Покрыть пропущенное слово могут: 'ПометитьНаУдаление@БиблиотекаКартинок' "
        "покрывает 'пометитьнаудаление'; 'УдалитьНепосредственно@БиблиотекаКартинок' "
        "покрывает 'удалитьнепосредственно'."
    )
    visible = ["ПометитьНаУдаление", "РегистрНакопления", "УдалитьНепосредственно",
               "ПечатьСразу", "ТабличныйДокументУдалитьПримечание"]
    rows = [{"name": nm, "picture_library": True} for nm in visible]
    out = s._annotate_picture_library(
        {"results": rows, "hint": coverage},
        "ПометитьНаУдаление УдалитьНепосредственно РегистрНакопления ПечатьСразу",
    )
    note = str(out["hint"])
    assert note.startswith(coverage), note
    assert "в выдаче — свойства БиблиотекаКартинок" in note, note
    assert "ПометитьНаУдаление, РегистрНакопления, УдалитьНепосредственно и ещё 2" in note, note
    # idempotent: re-annotating the same answer adds no second enumeration
    twice = s._annotate_picture_library(
        out, "ПометитьНаУдаление УдалитьНепосредственно РегистрНакопления ПечатьСразу"
    )
    assert twice["hint"] == note, twice["hint"]
    assert note.count("в выдаче — свойства") == 1, note


def test_strong_claim_still_idempotent_but_not_blocked_by_coverage():
    # the strong «Точное имя…» claim keeps its own idempotency marker: a
    # coverage mention must not block it, and a second pass must not duplicate it.
    s = _stub({"card:pic_print": _ROWS["card:pic_print"]})
    s._exact = lambda q: ["card:pic_print"] if q == "Печать" else []
    coverage = "Покрыть пропущенное слово могут: 'Печать@БиблиотекаКартинок'."
    out = s._annotate_picture_library({"results": [], "hint": coverage}, "Печать")
    note = str(out["hint"])
    assert "Точное имя «Печать»" in note, note
    assert note.count("носит только стандартная картинка") == 1, note
    again = s._annotate_picture_library(out, "Печать")
    assert again["hint"] == note, again["hint"]

# ---------------------------------------------------------------- C1: _pure_picture_enumeration


def _enum_stub(index: dict, rows: dict | None = None) -> Searcher:
    s = _stub(rows or _ROWS)
    s._exact = lambda q: index.get(str(q).lower(), [])
    return s


def test_enumeration_true_for_multi_picture_names():
    s = _enum_stub(_INDEX)
    assert s._pure_picture_enumeration(
        "Печать ПечатьСразу Провести ПометитьНаУдаление"
    ) is False  # ПометитьНаУдаление has no exact hit in this stub
    assert s._pure_picture_enumeration("Печать ПечатьСразу") is True
    assert s._pure_picture_enumeration("print post") is True  # ASCII >= 3 tokens
    # several version-states of the same picture stay pure
    idx2 = dict(_INDEX, печать=["card:pic_print", "card:pic_print2"])
    assert _enum_stub(idx2)._pure_picture_enumeration("Печать ПечатьСразу") is True


def test_enumeration_false_cases():
    assert _enum_stub(_INDEX)._pure_picture_enumeration("Печать") is False  # single name
    # a token with an API exact hit is not a picture enumeration
    mixed = dict(_INDEX, провести=["card:pic_post", "card:api_post"])
    assert _enum_stub(mixed)._pure_picture_enumeration("Печать Провести") is False
    # picture context is decided by the context regex, never by enumeration
    ctx = _enum_stub(_INDEX)
    assert ctx._pure_picture_enumeration("картинка Печать ПечатьСразу") is False
    assert ctx._pure_picture_enumeration("БиблиотекаКартинок Печать") is False
    # junk: no exact hits at all
    assert _enum_stub(_INDEX)._pure_picture_enumeration("щщщщабв абвгдеж") is False
    # stopword-only and single content token
    assert _enum_stub(_INDEX)._pure_picture_enumeration("the and this") is False
    assert _enum_stub(_INDEX)._pure_picture_enumeration("the Печать") is False
    # a token at the _exact() cap could hide an API hit behind it
    capped = dict(_INDEX, печать=[f"card:x{i}" for i in range(40)])
    assert _enum_stub(capped)._pure_picture_enumeration("Печать ПечатьСразу") is False


def test_enumeration_is_memoized_per_query():
    calls: list[str] = []

    s = _enum_stub(_INDEX)

    def counting_exact(q):
        calls.append(str(q))
        return _INDEX.get(str(q).lower(), [])

    s._exact = counting_exact
    assert s._pure_picture_enumeration("Печать ПечатьСразу") is True
    n = len(calls)
    assert s._pure_picture_enumeration("Печать ПечатьСразу") is True
    assert len(calls) == n, "second call must come from the memo"
    # audit R205/MAJOR-1: the memo now carries (pure, token identities, ids)
    assert s._pure_pic_memo["Печать ПечатьСразу"] == (
        True, ("Печать", "ПечатьСразу"), ("card:pic_print", "card:pic_print2")
    )
    assert s._pure_picture_token_names("Печать ПечатьСразу") == ("Печать", "ПечатьСразу")
    assert s._pure_picture_token_names("Печать") == ()


# ---------------------------------------------------------------- C2/C3: wiring in search()


def _seed_picture_mix(db_path):
    _add_card(db_path, {
        "id": "card_pic_print", "kind": "property", "name": "ПечатьСразу",
        "type_name": "БиблиотекаКартинок", "english_name": "PrintImmediately",
        "versions": ["8.3.27.2490"], "version": "8.3.27.2490",
        "canonical_id": "k0000000000000d01",
        "keys": ["печатьсразу", "printimmediately"],
        "search_text": "картинка печать сразу", "name_words": "печатьсразу",
        "title_text": "ПечатьСразу", "embedding_text": "ПечатьСразу",
        "description": "Имя стандартной картинки.",
    })
    _add_card(db_path, {
        "id": "card_pic_post", "kind": "property", "name": "Провести",
        "type_name": "БиблиотекаКартинок", "english_name": "Post",
        "versions": ["8.3.27.2490"], "version": "8.3.27.2490",
        "canonical_id": "k0000000000000d02",
        "keys": ["провести", "post"],
        "search_text": "картинка провести печать сразу",
        "name_words": "провести", "title_text": "Провести",
        "embedding_text": "Провести", "description": "Имя стандартной картинки.",
    })
    _add_card(db_path, {
        "id": "card_api_post", "kind": "method", "name": "Провести",
        "type_name": "ДокументОбъект.<Имя документа>", "syntax": "Провести(<Режим>)",
        "versions": ["8.3.27.2490"], "version": "8.3.27.2490",
        "canonical_id": "k0000000000000d03", "keys": ["провести"],
        "search_text": "проводит документ", "name_words": "провести",
        "title_text": "Провести", "embedding_text": "Провести",
        "description": "Выполняет проведение документа.",
    })


def _pic_rank(result: dict, name: str) -> int:
    for row in result["results"]:
        if row.get("picture_library") and row.get("name") == name:
            return int(row["rank"])
    raise AssertionError(f"picture {name} missing: {[r['name'] for r in result['results']]}")


def test_mixed_names_keep_demotion_via_real_detector(tmp_path):
    # 'провести' also has an API exact hit -> NOT a pure picture enumeration
    db_path = tmp_path / "db"
    sidecar = tmp_path / "sidecar"
    _seed(db_path, sidecar)
    _seed_picture_mix(db_path)
    s = Searcher(db_path, sidecar, embed_url=None, rerank=False)
    try:
        assert s._pure_picture_enumeration("ПечатьСразу Провести") is False
        r = s.search("ПечатьСразу Провести", limit=10)
        api = [row for row in r["results"] if row["name"] == "Провести"
               and not row.get("picture_library")]
        assert api, r["results"]
        assert _pic_rank(r, "Провести") > api[0]["rank"], "mixed names must keep demotion"
    finally:
        s.close()


def _add_picture_only_pair(db_path):
    # two names that exist ONLY as pictures (no API exact hit anywhere)
    _add_card(db_path, {
        "id": "card_pic_mark", "kind": "property", "name": "ПометитьНаУдаление",
        "type_name": "БиблиотекаКартинок", "english_name": "MarkedForDeletion",
        "versions": ["8.3.27.2490"], "version": "8.3.27.2490",
        "canonical_id": "k0000000000000d05",
        "keys": ["пометитьнаудаление", "markedfordeletion"],
        "search_text": "картинка пометить на удаление",
        "name_words": "пометитьнаудаление", "title_text": "ПометитьНаУдаление",
        "embedding_text": "ПометитьНаУдаление", "description": "Имя стандартной картинки.",
    })


def _add_weak_lexical_noise(db_path):
    # non-picture cards collected via the near-prefix trigram channel: they
    # are NOT exact hits of the query tokens, but under the picture demotion
    # (head=2) even these weak matches lead the answer (F3 dynamics).
    for i, key in enumerate(("печатьсразуформы", "пометитьнаудалениеобъекта")):
        _add_card(db_path, {
            "id": f"card_noise{i}", "kind": "method", "name": key.capitalize(),
            "type_name": "ДокументОбъект.<Имя>", "syntax": "X()",
            "versions": ["8.3.27.2490"], "version": "8.3.27.2490",
            "canonical_id": f"k0000000000000e0{i}", "keys": [key],
            "search_text": "метод объекта", "name_words": key,
            "title_text": key.capitalize(), "embedding_text": key.capitalize(),
            "description": "Шумовой метод.",
        })


def test_pure_enumeration_lifts_demotion_and_hints(tmp_path, monkeypatch):
    # F3 corpus slice: the query names ONLY picture cards, so the real
    # detector fires; forcing it off reproduces the old silent demotion where
    # weak lexical noise outranked every named picture. C4: the hint keeps working.
    db_path = tmp_path / "db"
    sidecar = tmp_path / "sidecar"
    _seed(db_path, sidecar)
    _seed_picture_mix(db_path)
    _add_picture_only_pair(db_path)
    _add_weak_lexical_noise(db_path)
    s = Searcher(db_path, sidecar, embed_url=None, rerank=False)
    try:
        query = "ПечатьСразу ПометитьНаУдаление"
        assert s._pure_picture_enumeration(query) is True
        monkeypatch.setattr(s, "_pure_picture_enumeration", lambda q: False)
        s._positive_cache.clear()
        r_off = s.search(query, limit=10)
        monkeypatch.setattr(s, "_pure_picture_enumeration", lambda q: True)
        s._positive_cache.clear()
        r_on = s.search(query, limit=10)
        rank_off = _pic_rank(r_off, "ПометитьНаУдаление")
        rank_on = _pic_rank(r_on, "ПометитьНаУдаление")
        assert rank_on < rank_off, (rank_on, rank_off, [
            (row["name"], bool(row.get("picture_library"))) for row in r_off["results"]])
        # OFF = the old F3 symptom: a weak trigram noise leads, the named
        # pictures sink; ON = the named pictures win their exact score back.
        assert not r_off["results"][0].get("picture_library"), r_off["results"][0]
        assert r_on["results"][0].get("picture_library") is True, r_on["results"][0]
        # the enumeration hint keeps working (pic_ctx is untouched, C4)
        assert "БиблиотекаКартинок" in str(r_on.get("hint") or ""), r_on.get("hint")
    finally:
        s.close()



# ------------------------------------------- аудит R203 дочитка: N1/N2/N3


def test_help_schema_documents_feedback_list_pagination_markers():
    # N1: feedback_list returns offset/has_more (and count/path/order) — the
    # schema promised full coverage of the output markers.
    mcp = create_server(_stub({}))
    text = str(mcp._resource_manager._resources['help://schema'].fn())
    assert "items/count/total_stored/path/order/offset/has_more" in text
    assert 'порядок order=' in text and 'newest_first' in text
    assert "offset — число отзывов, пропущенных от новых к старым" in text
    assert "has_more — остались ли более" in text
    assert "offset + count" in text


def _seed_param_member(db_path):
    # parameterized-owner member: stored under the literal placeholder name,
    # real name is the head of syntax (the N2 card shape).
    _add_card(db_path, {
        "id": "card_pm_write", "kind": "method", "name": "<Имя",
        "type_name": "РегистрБухгалтерииНаборЗаписей.<Имя регистра бухгалтерии>",
        "syntax": "Записать(<Замещать>)",
        "versions": ["8.3.18.1959", "8.3.27.2490"], "version": "8.3.18.1959",
        "canonical_id": "k0000000000000f01", "keys": ["записать набор"],
        "search_text": "записать замещать набор записей регистра",
        "name_words": "записать", "title_text": "Записать",
        "embedding_text": "Записать", "description": "Записывает набор записей.",
    })
    _add_card(db_path, {
        "id": "card_plain_data", "kind": "method", "name": "ЗаписатьДанные",
        "type_name": "ОбъектДанные", "syntax": "ЗаписатьДанные()",
        "versions": ["8.3.27.2490"], "version": "8.3.27.2490",
        "canonical_id": "k0000000000000f02", "keys": ["записатьданные"],
        "search_text": "данные записать объекта", "name_words": "записатьданные",
        "title_text": "ЗаписатьДанные", "embedding_text": "ЗаписатьДанные",
        "description": "Штатный метод без плейсхолдера.",
    })


def test_placeholder_state_names_are_restored(tmp_path):
    # N2: states[].name must carry the syntax-head name like the group does,
    # not the stored '<Имя' placeholder.
    db_path = tmp_path / "db"
    sidecar = tmp_path / "sidecar"
    _seed(db_path, sidecar)
    _seed_param_member(db_path)
    s = Searcher(db_path, sidecar, embed_url=None, rerank=False)
    try:
        r = s.search("Записать", limit=5)
        top = next((row for row in r["results"] if row.get("name") == "Записать"), None)
        assert top is not None, [row["name"] for row in r["results"]]
        assert top.get("parameterized") is True, top
        states = top.get("states") or []
        assert states and all(st["name"] == "Записать" for st in states), states
        assert states[0].get("syntax") == "Записать(<Замещать>)", states[0]
        # ordinary states stay exactly as stored
        r2 = s.search("ЗаписатьДанные", limit=5)
        plain = next((row for row in r2["results"]
                     if row.get("name") == "ЗаписатьДанные"), None)
        assert plain is not None, [row["name"] for row in r2["results"]]
        assert plain["states"][0]["name"] == "ЗаписатьДанные", plain["states"]
        assert "parameterized" not in plain
    finally:
        s.close()


def test_promotion_caveat_silent_when_displayed_name_equals_query(tmp_path):
    # N3: 'Записать' answered by the parameterized member (displayed name IS
    # the query, no exact channel by construction) must not claim that no
    # exact-name match exists; a promoted answer whose name differs keeps it.
    db_path = tmp_path / "db"
    sidecar = tmp_path / "sidecar"
    _seed(db_path, sidecar)
    _seed_param_member(db_path)
    s = Searcher(db_path, sidecar, embed_url=None, rerank=False)
    try:
        r = s.search("Записать", limit=5)
        top = r["results"][0]
        assert top["name"] == "Записать", top
        assert "promotion_caveat" not in r, r.get("promotion_caveat")
        # control: promoted by word/stem, displayed name != query -> caveat
        r2 = s.search("Данные", limit=5)
        assert r2["results"][0]["name"] == "ЗаписатьДанные", r2["results"][0]
        assert "Совпадения по точному имени нет" in str(
            r2.get("promotion_caveat") or r2.get("hint") or ""), r2
    finally:
        s.close()

# ---------------------------------------------------------------- schema canary


def test_help_schema_documents_r203_contracts():
    mcp = create_server(_stub({}))
    text = str(mcp._resource_manager._resources["help://schema"].fn())
    # A4: cold start documented
    assert "холодный старт" in text
    assert "encode_colbert" in text
    assert "повторите запрос через несколько" in text
    # B3: the cap is now named with its counter
    assert "и ещё N" in text
    assert "не более трёх имён" not in text
    # C6: multi-name picture enumeration is spelled out
    assert "перечисление имён картинок" in text
