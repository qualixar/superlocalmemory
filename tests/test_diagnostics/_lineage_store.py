# Copyright (c) 2026 Varun Pratap Bhardwaj / Qualixar
# Licensed under AGPL-3.0-or-later - see LICENSE file

"""A small store with two saves, written the way the save path writes lineage."""

from __future__ import annotations

from pathlib import Path

from superlocalmemory.core.derivation_lineage import capture_operation_lineage
from superlocalmemory.storage import schema
from superlocalmemory.storage.database import DatabaseManager
from superlocalmemory.storage.migrations import M018_ingestion_operations, M019_derivation_lineage

RAW_A = "Alpha uses SQLite. Beta relies on PostgreSQL."
RAW_B = "Gamma ships on Friday"
OPERATIONS = (
    ("opA", RAW_A, ("f1", "f2")),
    ("opB", RAW_B, ("f3",)),
)
VERSION = "diag-test-v1"


def open_store(path: Path) -> DatabaseManager:
    db = DatabaseManager(path)
    db.initialize(schema)
    with db.raw_connection() as conn:
        M018_ingestion_operations.apply(conn)
        M019_derivation_lineage.apply(conn)
    return db


def seed(db: DatabaseManager) -> None:
    """Facts, two operations, an entity summary, a scene, three edges, bm25 rows."""
    contents = {"f1": "Alpha uses SQLite", "f2": "Beta uses Postgres", "f3": RAW_B}
    for memory_id, raw in (("m1", RAW_A), ("m2", RAW_B)):
        db.execute("INSERT INTO memories (memory_id,profile_id,content) VALUES (?, 'default', ?)",
                   (memory_id, raw))
    for fact_id, content in contents.items():
        db.execute(
            "INSERT INTO atomic_facts (fact_id,memory_id,profile_id,content,fact_type) "
            "VALUES (?,?,'default',?,'semantic')",
            (fact_id, "m2" if fact_id == "f3" else "m1", content))
        db.execute("INSERT INTO bm25_tokens (fact_id,profile_id,tokens) VALUES (?, 'default', ?)",
                   (fact_id, '["' + content.split()[0].lower() + '"]'))
    for operation_id, raw, facts in OPERATIONS:
        db.execute(
            "INSERT INTO ingestion_operations (operation_id,profile_id,source_type,"
            "idempotency_key,source_hash,raw_content,state,queryable_fact_ids_json,"
            "final_fact_ids_json,derivation_version) VALUES (?, 'default','cli',?,'sha',?,"
            "'complete',?,?,?)",
            (operation_id, "idem-" + operation_id, raw,
             str(list(facts)).replace("'", '"'), str(list(facts)).replace("'", '"'), VERSION))
    db.execute("INSERT INTO canonical_entities (entity_id,profile_id,canonical_name,entity_type) "
               "VALUES ('e1','default','Alpha','person')")
    db.execute("INSERT INTO entity_profiles (profile_entry_id,entity_id,profile_id,"
               "knowledge_summary,fact_ids_json) VALUES ('ep1','e1','default','Alpha','[\"f1\",\"f3\"]')")
    db.execute("INSERT INTO memory_scenes (scene_id,profile_id,theme,fact_ids_json,entity_ids_json) "
               "VALUES ('scene1','default','database','[\"f1\",\"f2\"]','[]')")
    for edge_id, source, target in (("edge1", "f1", "e1"), ("edge2", "f1", "f3"),
                                    ("edge3", "f2", "e1")):
        db.execute("INSERT INTO graph_edges (edge_id,profile_id,source_id,target_id,edge_type,"
                   "weight) VALUES (?, 'default', ?, ?, 'entity', 1.0)", (edge_id, source, target))


def capture_all(db: DatabaseManager) -> None:
    for operation_id, raw, facts in OPERATIONS:
        capture_operation_lineage(
            db, operation_id=operation_id, profile_id="default", raw_content=raw,
            fact_ids=facts, derivation_version=VERSION)


def lineage_rows(db: DatabaseManager) -> set[tuple]:
    """Every stored row, without the insertion clock (it differs between two stores)."""
    return {
        (r["object_type"], r["object_id"], r["operation_id"], r["derivation_version"],
         r["source_status"], r["source_start"], r["source_end"], r["source_text_sha256"],
         r["source_fact_ids_json"], r["unresolved_reason"])
        for r in db.execute("SELECT * FROM derivation_lineage")
    }


def kinds(db: DatabaseManager) -> set[str]:
    return {r["object_type"] for r in db.execute("SELECT DISTINCT object_type FROM derivation_lineage")}
