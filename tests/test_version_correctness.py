"""Version correctness tests from docs/audit/analyze.md §1.2/§1.5."""

from __future__ import annotations

from surrealdb import RecordID

from platform_help.search import Searcher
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

V_OLD = "8.3.10.2772"
V_NEW = "8.3.27.2490"


def _card(card_id, name, version, *, kind="method", type_name=None):
    row = {
        "id": card_id,
        "name": name,
        "kind": kind,
        "version": version,
        "versions": [version],
        "canonical_id": f"k_{card_id}",
        "syntax": f"{name}()",
        "description": name,
        # Required non-optional string fields in store.CARD_FIELDS.
        "search_text": name,
        "embedding_text": name,
        "title_text": name,
        "name_words": name,
    }
    if type_name:
        row["type_name"] = type_name
    return row


def _seed(tmp_path):
    sidecar_path = tmp_path / "sidecar"
    db_path = tmp_path / "db"
    sw = SidecarWriter(sidecar_path, dim=4)
    sw.close(manifest={"dim": 4})
    db = connect(db_path)
    define_schema(db)
    write_relation_meta(db)
    for card_id, name, version, type_name in (
        ("card_type", "ТаблицаЗначений", V_NEW, None),
        ("card_new", "Записать", V_NEW, "ТаблицаЗначений"),
        ("card_old", "Скопировать", V_OLD, "ТаблицаЗначений"),
    ):
        kind = "type" if card_id == "card_type" else "method"
        row = _card(card_id, name, version, kind=kind, type_name=type_name)
        if type_name:
            row["parent_id"] = "card:card_type"
        execute(db, "CREATE card CONTENT $row", {"row": prepare_card(row)})
    for target, version in (("card_new", V_NEW), ("card_old", V_OLD)):
        execute(
            db,
            "RELATE $from->has_method->$to SET key = $key, label = 'метод типа', "
            "role = 'membership', weight = 1.0, evidence = 'field', "
            "version = $version, versions = [$version]",
            {
                "from": RecordID("card", "card_type"),
                "to": RecordID("card", target),
                "key": f"h_{target}",
                "version": version,
            },
        )
    define_indexes(db)
    write_manifest(
        db,
        {
            "corpus_id": "test",
            "platform_version": V_NEW,
            "corpus_sha256": "x",
            "extractor_version": "test",
            "versions": [{"version": V_OLD}, {"version": V_NEW}],
            "built_at": "now",
            "tool_version": "test",
            "model": "none",
            "dimensions": 0,
            "cards": 3,
            "edges": 2,
            "synonyms": 0,
            "counts": {},
            "relations": [],
        },
    )
    db.close()


def _searcher(tmp_path):
    return Searcher(
        str(tmp_path / "db"),
        str(tmp_path / "sidecar"),
        embed_url=None,
        rerank=False,
    )


def test_search_graph_boost_respects_version(tmp_path):
    _seed(tmp_path)
    s = _searcher(tmp_path)
    try:
        results = s.search("ТаблицаЗначений", version=V_NEW, limit=10)["results"]
        names = {state["name"] for group in results for state in group["states"]}
        assert any("graph" in (group.get("sources") or {}) for group in results), "graph boost did not fire"
        assert "Скопировать" not in names, f"wrong-version neighbour leaked: {names}"
        assert "Записать" in names, f"correct-version neighbour missing: {names}"
    finally:
        s.close()


def test_object_version_fallback_uses_effective_state_version(tmp_path):
    """Audit finding: version_note fallback must not empty the surrounding context."""
    _seed(tmp_path)
    s = _searcher(tmp_path)
    try:
        obj = s.object("ТаблицаЗначений", version="8.3.18.1959")
        assert obj["found"] is True
        assert obj["version_note"]["requested"] == "8.3.18.1959"
        assert obj["version_note"]["available_versions"] == [V_NEW]
        assert [item["name"] for item in obj["members"]["methods"]] == ["Записать"]
    finally:
        s.close()


def test_object_members_respect_version(tmp_path):
    _seed(tmp_path)
    s = _searcher(tmp_path)
    try:
        obj = s.object("ТаблицаЗначений", version=V_NEW)
        names = [item["name"] for item in obj["members"]["methods"]]
        assert names == ["Записать"], f"wrong-version member leaked: {names}"
    finally:
        s.close()


def _seed_states(db_path, sidecar_path, *, different_params=True):
    sw = SidecarWriter(sidecar_path, dim=4)
    sw.close(manifest={"dim": 4})
    db = connect(db_path)
    define_schema(db)
    write_relation_meta(db)
    p_old = [{"name": "X", "type": "Строка"}]
    p_new = (
        [{"name": "X", "type": "Строка"}, {"name": "Y", "type": "Число"}]
        if different_params
        else p_old
    )
    for cid, ver, params in (("card_p10", V_OLD, p_old), ("card_p27", V_NEW, p_new)):
        row = _card(cid, "Записать", ver)
        row["canonical_id"] = "k_changed"
        row["params"] = params
        execute(db, "CREATE card CONTENT $row", {"row": prepare_card(row)})
    define_indexes(db)
    write_manifest(
        db,
        {
            "corpus_id": "test",
            "platform_version": V_NEW,
            "corpus_sha256": "x",
            "extractor_version": "test",
            "versions": [{"version": V_OLD}, {"version": V_NEW}],
            "built_at": "now",
            "tool_version": "test",
            "model": "none",
            "dimensions": 0,
            "cards": 2,
            "edges": 0,
            "synonyms": 0,
            "counts": {},
            "relations": [],
        },
    )
    db.close()


def test_changed_uses_full_state_signature(tmp_path):
    """§1.3/§1.4: a parameter-only change must be reported as changed."""
    _seed_states(tmp_path / "db", tmp_path / "sidecar")
    s = _searcher(tmp_path)
    try:
        group = s.search("Записать", limit=5)["results"][0]
        assert group["name"] == "Записать"
        assert group["changed"] is True, group["states"]
        obj = s.object("Записать")
        assert obj["changed"] is True, obj["versions"]
        assert obj["has_multiple_states"] is True
    finally:
        s.close()


def test_identical_states_are_not_changed(tmp_path):
    """Old `len(versions) > 1` semantics survive as has_multiple_states."""
    _seed_states(tmp_path / "db", tmp_path / "sidecar", different_params=False)
    s = _searcher(tmp_path)
    try:
        group = s.search("Записать", limit=5)["results"][0]
        assert group["changed"] is False, group["states"]
        obj = s.object("Записать")
        assert obj["changed"] is False
        assert obj["has_multiple_states"] is True
    finally:
        s.close()