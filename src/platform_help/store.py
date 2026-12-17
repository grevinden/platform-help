"""SurrealDB embedded storage: schema, bulk load, manifest."""

from __future__ import annotations

import json
import logging
import threading
from collections.abc import Iterable, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from surrealdb import RecordID, Surreal

log = logging.getLogger(__name__)

CARD_FIELDS = """
DEFINE FIELD kind ON card TYPE string ASSERT $value INSIDE ['type', 'method', 'property', 'constructor', 'global_function', 'example'];
DEFINE FIELD name ON card TYPE string;
DEFINE FIELD aka ON card TYPE array<string>;
DEFINE FIELD english_name ON card TYPE option<string>;
DEFINE FIELD type_name ON card TYPE option<string>;
DEFINE FIELD type_english ON card TYPE option<string>;
DEFINE FIELD parent_id ON card TYPE option<string>;
DEFINE FIELD syntax ON card TYPE option<string>;
DEFINE FIELD description ON card TYPE option<string>;
DEFINE FIELD notes ON card TYPE option<string>;
DEFINE FIELD params ON card TYPE array<object> FLEXIBLE;
DEFINE FIELD returns ON card TYPE array<string>;
DEFINE FIELD property_types ON card TYPE array<string>;
DEFINE FIELD iter_element_types ON card TYPE array<string>;
DEFINE FIELD variant ON card TYPE option<string>;
DEFINE FIELD is_readonly ON card TYPE option<bool>;
DEFINE FIELD min_version ON card TYPE option<string>;
DEFINE FIELD contexts ON card TYPE array<string>;
DEFINE FIELD see_also ON card TYPE array<string>;
DEFINE FIELD examples ON card TYPE array<object> FLEXIBLE;
DEFINE FIELD code ON card TYPE option<string>;
DEFINE FIELD owner ON card TYPE option<string>;
DEFINE FIELD keys ON card TYPE array<string>;
DEFINE FIELD keys_trigram ON card TYPE option<string>;
DEFINE FIELD search_text ON card TYPE string;
DEFINE FIELD embedding_text ON card TYPE string;
DEFINE FIELD title_text ON card TYPE string;
DEFINE FIELD name_words ON card TYPE string;
DEFINE FIELD embedding ON card TYPE option<array<float>>;
DEFINE FIELD title_embedding ON card TYPE option<array<float>>;
DEFINE FIELD sparse_indices ON card TYPE option<array<int>>;
DEFINE FIELD sparse_values ON card TYPE option<array<float>>;
DEFINE FIELD synthetic ON card TYPE option<bool>;
DEFINE FIELD version ON card TYPE string;
DEFINE FIELD versions ON card TYPE array<string>;
DEFINE FIELD canonical_id ON card TYPE string;
DEFINE FIELD source ON card TYPE option<object> FLEXIBLE;
"""

_COMMON = """
DEFINE FIELD label ON {table} TYPE string;
DEFINE FIELD role ON {table} TYPE string;
DEFINE FIELD weight ON {table} TYPE float;
DEFINE FIELD evidence ON {table} TYPE string;
DEFINE FIELD text ON {table} TYPE option<string>;
DEFINE FIELD embedding ON {table} TYPE option<array<float>>;
DEFINE FIELD version ON {table} TYPE string;
DEFINE FIELD versions ON {table} TYPE array<string>;
DEFINE FIELD key ON {table} TYPE string;
"""

_RELATION_FIELDS: dict[str, str] = {
    "has_method": "DEFINE FIELD section ON {t} TYPE option<string>;\nDEFINE FIELD position ON {t} TYPE option<int>;",
    "has_property": "DEFINE FIELD section ON {t} TYPE option<string>;\nDEFINE FIELD position ON {t} TYPE option<int>;",
    "has_ctor": "DEFINE FIELD section ON {t} TYPE option<string>;\nDEFINE FIELD position ON {t} TYPE option<int>;",
    "param_type": (
        "DEFINE FIELD position ON {t} TYPE option<int>;\n"
        "DEFINE FIELD param ON {t} TYPE option<string>;\n"
        "DEFINE FIELD optional ON {t} TYPE option<bool>;\n"
        "DEFINE FIELD declared ON {t} TYPE option<string>;\n"
        "DEFINE FIELD nullable ON {t} TYPE option<bool>;"
    ),
    "returns_type": "DEFINE FIELD position ON {t} TYPE option<int>;\nDEFINE FIELD declared ON {t} TYPE option<string>;\nDEFINE FIELD nullable ON {t} TYPE option<bool>;",
    "property_type": "DEFINE FIELD position ON {t} TYPE option<int>;\nDEFINE FIELD declared ON {t} TYPE option<string>;\nDEFINE FIELD nullable ON {t} TYPE option<bool>;",
    "iter_element": "DEFINE FIELD position ON {t} TYPE option<int>;",
    "see_also": (
        "DEFINE FIELD raw ON {t} TYPE option<string>;\n"
        "DEFINE FIELD target_kind ON {t} TYPE option<string>;\n"
        "DEFINE FIELD relation ON {t} TYPE option<string>;\n"
        "DEFINE FIELD resolved ON {t} TYPE option<bool>;\n"
        "DEFINE FIELD cross_version ON {t} TYPE option<bool>;\n"
        "DEFINE FIELD target_version ON {t} TYPE option<string>;"
    ),
    "example_of": "DEFINE FIELD position ON {t} TYPE option<int>;\nDEFINE FIELD language ON {t} TYPE option<string>;",
    "version_of": (
        "DEFINE FIELD from_version ON {t} TYPE option<string>;\n"
        "DEFINE FIELD to_version ON {t} TYPE option<string>;\n"
        "DEFINE FIELD changed ON {t} TYPE option<bool>;\n"
        "DEFINE FIELD fields ON {t} TYPE option<array<string>>;\n"
        "DEFINE FIELD similarity ON {t} TYPE option<float>;"
    ),
}


def _relation_tables_sql() -> str:
    parts: list[str] = []
    for table, extra in _RELATION_FIELDS.items():
        parts.append(f"DEFINE TABLE {table} TYPE RELATION IN card OUT card SCHEMAFULL;")
        parts.append(_COMMON.format(table=table))
        parts.append(extra.format(t=table))
    return "\n".join(parts)


SCHEMA = f"""
DEFINE ANALYZER text_ru TOKENIZERS blank, class, punct FILTERS lowercase, snowball(russian);
DEFINE ANALYZER ident TOKENIZERS class, camel, punct FILTERS lowercase;
DEFINE ANALYZER code TOKENIZERS blank, class, camel, punct FILTERS lowercase;
DEFINE ANALYZER trigram TOKENIZERS class FILTERS lowercase, ngram(3,4);

DEFINE TABLE card SCHEMAFULL;
{CARD_FIELDS}

{_relation_tables_sql()}

DEFINE TABLE manifest SCHEMAFULL;
DEFINE FIELD corpus_id ON manifest TYPE string;
DEFINE FIELD platform_version ON manifest TYPE string;
DEFINE FIELD corpus_sha256 ON manifest TYPE string;
DEFINE FIELD extractor_version ON manifest TYPE string;
DEFINE FIELD cards ON manifest TYPE int;
DEFINE FIELD edges ON manifest TYPE int;
DEFINE FIELD model ON manifest TYPE string;
DEFINE FIELD dimensions ON manifest TYPE int;
DEFINE FIELD built_at ON manifest TYPE string;
DEFINE FIELD tool_version ON manifest TYPE string;
DEFINE FIELD counts ON manifest TYPE object FLEXIBLE;
DEFINE FIELD versions ON manifest TYPE array<object> FLEXIBLE;
DEFINE FIELD synonyms ON manifest TYPE int;
DEFINE FIELD cache ON manifest TYPE option<object> FLEXIBLE;
DEFINE FIELD relations ON manifest TYPE array<string>;

DEFINE TABLE synonym SCHEMAFULL;
DEFINE FIELD term ON synonym TYPE string;
DEFINE FIELD expansion ON synonym TYPE array<string>;
DEFINE FIELD kind ON synonym TYPE string;

DEFINE TABLE relation_meta SCHEMAFULL;
DEFINE FIELD label ON relation_meta TYPE string;
DEFINE FIELD role ON relation_meta TYPE string;
DEFINE FIELD weight ON relation_meta TYPE float;
DEFINE FIELD meaning ON relation_meta TYPE string;
DEFINE FIELD direction ON relation_meta TYPE string;
DEFINE INDEX synonym_term ON synonym FIELDS term UNIQUE;
"""

CARD_INDEXES = """
DEFINE INDEX card_keys ON card FIELDS keys;
DEFINE INDEX card_name ON card FIELDS name;
DEFINE INDEX card_english ON card FIELDS english_name;
DEFINE INDEX card_kind ON card FIELDS kind;
DEFINE INDEX card_version ON card FIELDS version;
DEFINE INDEX card_canonical ON card FIELDS canonical_id;
DEFINE INDEX card_text ON card FIELDS search_text FULLTEXT ANALYZER text_ru BM25 HIGHLIGHTS;
DEFINE INDEX card_keys_fts ON card FIELDS keys FULLTEXT ANALYZER ident BM25 HIGHLIGHTS;
DEFINE INDEX card_words_fts ON card FIELDS name_words FULLTEXT ANALYZER text_ru BM25 HIGHLIGHTS;
DEFINE INDEX card_trigram_fts ON card FIELDS keys_trigram FULLTEXT ANALYZER trigram BM25 HIGHLIGHTS;
DEFINE INDEX card_syntax_fts ON card FIELDS syntax FULLTEXT ANALYZER ident BM25 HIGHLIGHTS;
DEFINE INDEX card_code ON card FIELDS code FULLTEXT ANALYZER code BM25 HIGHLIGHTS;
DEFINE INDEX card_vec_hnsw ON card FIELDS embedding HNSW DIMENSION 1024 DIST COSINE TYPE F32 EFC 200 M 16;
DEFINE INDEX card_vec_disk ON card FIELDS embedding DISKANN DIMENSION 1024 DIST COSINE TYPE F32 DEGREE 64;
DEFINE INDEX card_title_hnsw ON card FIELDS title_embedding HNSW DIMENSION 1024 DIST COSINE TYPE F32 EFC 200 M 16;
DEFINE INDEX card_title_disk ON card FIELDS title_embedding DISKANN DIMENSION 1024 DIST COSINE TYPE F32 DEGREE 64;
"""


def relation_indexes() -> str:
    statements: list[str] = []
    for table in _RELATION_FIELDS:
        statements.append(
            f"DEFINE INDEX {table}_text ON {table} FIELDS text FULLTEXT ANALYZER text_ru BM25 HIGHLIGHTS;"
        )
        statements.append(
            f"DEFINE INDEX {table}_vec ON {table} FIELDS embedding HNSW DIMENSION 1024 DIST COSINE TYPE F32 EFC 200 M 16;"
        )
    return "\n".join(statements)

EDGE_TABLES = {
    "has_method",
    "has_property",
    "has_ctor",
    "param_type",
    "returns_type",
    "property_type",
    "iter_element",
    "see_also",
    "example_of",
    "version_of",
}


def connect(path: str | Path) -> Surreal:
    db_path = Path(path).resolve()
    db = Surreal(f"surrealkv://{db_path}")
    db.use("platform_help", "help")
    return db


def execute(db: Surreal, sql: str, params: dict[str, Any] | None = None, *, lock: threading.RLock | None = None) -> list[Any]:
    if lock is None:
        return db.query(sql, params or None).execute()
    with lock:
        return db.query(sql, params or None).execute()


def define_schema(db: Surreal) -> None:
    for statement in SCHEMA.split(";"):
        statement = statement.strip()
        if statement:
            execute(db, statement)


def define_indexes(db: Surreal) -> None:
    for block in (CARD_INDEXES, relation_indexes()):
        for statement in block.split(";"):
            statement = statement.strip()
            if statement:
                execute(db, statement)


_CARD_DEFAULTS: dict[str, Any] = {
    "aka": [],
    "english_name": None,
    "type_name": None,
    "type_english": None,
    "parent_id": None,
    "syntax": None,
    "description": None,
    "notes": None,
    "params": [],
    "returns": [],
    "property_types": [],
    "iter_element_types": [],
    "variant": None,
    "is_readonly": None,
    "min_version": None,
    "contexts": [],
    "see_also": [],
    "examples": [],
    "code": None,
    "owner": None,
    "keys": [],
    "synthetic": False,
    "source": None,
    "versions": [],
}


def prepare_card(card: dict[str, Any]) -> dict[str, Any]:
    row = {**_CARD_DEFAULTS, **card}
    if not row.get("versions"):
        row["versions"] = [row["version"]] if row.get("version") else []
    if not row.get("keys_trigram"):
        row["keys_trigram"] = " ".join(str(key) for key in row.get("keys") or [])
    row["id"] = RecordID("card", card["id"])
    return row


def prepare_edge(edge: dict[str, Any]) -> dict[str, Any]:
    kind = edge.pop("kind")
    assert kind in EDGE_TABLES, kind
    row = {"in": RecordID("card", edge.pop("in")), "out": RecordID("card", edge.pop("out"))}
    row.update({k: v for k, v in edge.items() if v is not None})
    if not row.get("versions"):
        row["versions"] = [row["version"]] if row.get("version") else []
    return kind, row


def chunks(items: Sequence[Any], size: int) -> Iterable[Sequence[Any]]:
    for start in range(0, len(items), size):
        yield items[start : start + size]


def load_graph(
    db: Surreal,
    cards: Sequence[dict[str, Any]],
    edges: Sequence[dict[str, Any]],
    *,
    manifest: dict[str, Any],
    batch_cards: int = 200,
    batch_edges: int = 1000,
) -> None:
    total = len(cards)
    for number, batch in enumerate(chunks(cards, batch_cards), start=1):
        rows = [prepare_card(card) for card in batch]
        execute(db, "INSERT INTO card $rows", {"rows": rows})
        if number % 10 == 0:
            log.info("cards %s/%s", min(number * batch_cards, total), total)

    grouped: dict[str, list[dict[str, Any]]] = {}
    for edge in edges:
        kind, row = prepare_edge(dict(edge))
        grouped.setdefault(kind, []).append(row)
    for kind, rows in grouped.items():
        for batch in chunks(rows, batch_edges):
            execute(db, f"INSERT INTO {kind} $rows", {"rows": list(batch)})
        log.info("edges %s: %s", kind, len(rows))

    write_manifest(db, manifest)
    write_relation_meta(db)


_DIRECTION = {
    "has_method": "in — тип, out — метод",
    "has_property": "in — тип, out — свойство",
    "has_ctor": "in — тип, out — конструктор",
    "param_type": "in — метод/функция, out — тип параметра",
    "returns_type": "in — метод/функция, out — тип результата",
    "property_type": "in — свойство, out — тип значения",
    "iter_element": "in — коллекция, out — тип элемента",
    "see_also": "in — статья, out — упомянутая статья",
    "example_of": "in — пример кода, out — иллюстрируемая статья",
    "version_of": "in — объект в старой версии, out — тот же объект в новой",
}


def write_relation_meta(db: Surreal) -> None:
    """Publish the relation dictionary so the graph explains itself."""
    from .cards import EDGE_META

    execute(db, "DELETE relation_meta;")
    rows = [
        {
            "id": RecordID("relation_meta", name),
            "label": meta["label"],
            "role": meta["role"],
            "weight": meta["weight"],
            "meaning": meta["meaning"],
            "direction": _DIRECTION.get(name, ""),
        }
        for name, meta in EDGE_META.items()
    ]
    execute(db, "INSERT INTO relation_meta $rows", {"rows": rows})


def write_manifest(db: Surreal, manifest: dict[str, Any]) -> None:
    execute(
        db,
        "DELETE manifest:corpus; INSERT INTO manifest $row",
        {"row": [dict(manifest, id=RecordID("manifest", "corpus"))]},
    )


def read_manifest(db: Surreal) -> dict[str, Any] | None:
    result = execute(db, "SELECT * FROM manifest:corpus")
    rows = result[0] if result else []
    return rows[0] if rows else None


def stats(db: Surreal) -> dict[str, Any]:
    counts = execute(db, "SELECT kind, count() AS n FROM card GROUP BY kind") or [[]]
    by_kind = {row["kind"]: row["n"] for row in counts[0]}
    edge_counts: dict[str, int] = {}
    for table in sorted(EDGE_TABLES):
        result = execute(db, f"SELECT count() AS n FROM {table} GROUP ALL")
        rows = result[0] if result else []
        if rows:
            edge_counts[table] = rows[0]["n"]
    manifest = read_manifest(db) or {}
    relations = execute(db, "SELECT * FROM relation_meta ORDER BY label") or [[]]
    return {
        "cards": by_kind,
        "edges": edge_counts,
        "relations": relations[0],
        "manifest": manifest,
    }


def info(db: Surreal) -> dict[str, Any]:
    result = execute(db, "INFO FOR DB")
    return result[0] if result else {}


def dump_manifest(path: str | Path, manifest: dict[str, Any]) -> None:
    Path(path).write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")


def utc_now() -> str:
    return datetime.now(UTC).replace(microsecond=0).isoformat()
