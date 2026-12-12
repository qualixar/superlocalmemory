# Copyright (c) 2026 Varun Pratap Bhardwaj / Qualixar
# Licensed under AGPL-3.0-or-later - see LICENSE file
"""The consolidation cluster finder reads each fact once instead of joining every entity to every fact.

The old query (kept below as the oracle, verbatim) took 72-109 s on a 55k-fact store: 22,011 entities x 24,143
warm or cold facts is half a billion ``LIKE '%"id"%'`` tests. On that store the new finder returns the same 50
clusters with identical fact lists in 0.14 s.
"""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import pytest

from superlocalmemory.core import fact_consolidator as fc
from superlocalmemory.storage import schema as real_schema
from superlocalmemory.storage.database import DatabaseManager
from superlocalmemory.storage.models import MemoryRecord

_MIN, _MAX = fc._MIN_CLUSTER_SIZE, fc._MAX_CLUSTER_SIZE


def _oracle(conn, profile_id, max_clusters):
    """The query this module used to run, unchanged."""
    c = conn.cursor()
    entities = c.execute("""
        SELECT ce.entity_id, ce.canonical_name, COUNT(af.fact_id) as fact_count
        FROM canonical_entities ce
        JOIN atomic_facts af
          ON af.canonical_entities_json LIKE '%"' || ce.entity_id || '"%'
         AND af.profile_id = ?
        WHERE ce.profile_id = ?
          AND af.lifecycle IN ('warm', 'cold')
          AND af.fact_id NOT IN (
            SELECT fact_id FROM pinned_facts WHERE profile_id = ?
          )
        GROUP BY ce.entity_id
        HAVING COUNT(af.fact_id) >= ?
        ORDER BY COUNT(af.fact_id) DESC
        LIMIT ?
    """, (profile_id, profile_id, profile_id, _MIN, max_clusters)).fetchall()
    clusters = []
    for entity in entities:
        eid = entity["entity_id"]
        facts = c.execute("""
            SELECT af.fact_id FROM atomic_facts af
            WHERE af.canonical_entities_json LIKE ?
              AND af.profile_id = ?
              AND af.lifecycle IN ('warm', 'cold')
              AND af.fact_id NOT IN (
                SELECT fact_id FROM pinned_facts WHERE profile_id = ?
              )
            ORDER BY af.confidence DESC, af.created_at DESC
            LIMIT ?
        """, (f'%"{eid}"%', profile_id, profile_id, _MAX)).fetchall()
        fact_ids = [f["fact_id"] for f in facts]
        if len(fact_ids) >= _MIN:
            clusters.append((eid, entity["canonical_name"], fact_ids))
    return clusters


@pytest.fixture()
def db(tmp_path: Path) -> DatabaseManager:
    mgr = DatabaseManager(tmp_path / "c.db")
    mgr.initialize(real_schema)
    mgr.store_memory(MemoryRecord(memory_id="m", content="parent"))
    mgr.execute("CREATE TABLE IF NOT EXISTS pinned_facts (fact_id TEXT, profile_id TEXT)")
    mgr.execute("INSERT OR IGNORE INTO profiles (profile_id, name) VALUES ('other', 'other')")
    return mgr


def _entity(db, eid, name=None, profile="default"):
    db.execute("INSERT INTO canonical_entities (entity_id, profile_id, canonical_name) VALUES (?, ?, ?)",
               (eid, profile, name or f"name-{eid}"))


def _fact(db, fid, entities, *, lifecycle="warm", confidence=1.0, created="2026-01-01", profile="default",
          raw=None):
    db.execute(
        "INSERT INTO atomic_facts (fact_id, memory_id, profile_id, content, lifecycle, confidence, created_at, "
        "canonical_entities_json) VALUES (?, 'm', ?, ?, ?, ?, ?, ?)",
        (fid, profile, f"content {fid}", lifecycle, confidence, created,
         raw if raw is not None else json.dumps(entities)))


def _both(db, max_clusters=50):
    conn = sqlite3.connect(db.db_path)
    conn.row_factory = sqlite3.Row
    try:
        return fc._find_consolidation_clusters(conn, "default", max_clusters), _oracle(conn, "default", max_clusters)
    finally:
        conn.close()


def test_a_realistic_mix_gives_the_oracle_s_clusters_exactly(db) -> None:
    for e in ("e1", "e2", "e3", "e4", "e5", "ghost-less"):
        _entity(db, e)
    for i in range(14):  # e1: 14 members, more than a cluster holds, with distinct confidence/recency
        _fact(db, f"a{i:02d}", ["e1"], confidence=0.1 * (i % 9) + 0.01 * i, created=f"2026-02-{i + 1:02d}")
    for i in range(6):
        _fact(db, f"b{i}", ["e2", "e3"], lifecycle="cold", confidence=0.5, created=f"2026-03-{i + 1:02d}")
    for i in range(3):
        _fact(db, f"c{i}", ["e3"], confidence=0.9 - i * 0.1, created=f"2026-04-{i + 1:02d}")
    _fact(db, "p1", ["e4"]), _fact(db, "p2", ["e4"]), _fact(db, "p3", ["e4"]), _fact(db, "p4", ["e4"])
    db.execute("INSERT INTO pinned_facts VALUES ('p1', 'default'), ('p2', 'default')")  # leaves e4 with 2: no cluster
    for i in range(4):
        _fact(db, f"act{i}", ["e5"], lifecycle="active")  # active facts never count
    for i in range(5):
        _fact(db, f"o{i}", ["e2"], profile="other")  # another profile's facts never count
    new, old = _both(db)
    assert new == old and {c[0] for c in new} == {"e1", "e2", "e3"}
    assert len(next(c for c in new if c[0] == "e1")[2]) == _MAX


def test_an_entity_missing_from_the_entity_table_and_a_malformed_list_are_ignored(db) -> None:
    _entity(db, "real")
    for i in range(4):
        _fact(db, f"x{i}", ["real", "not-an-entity"])
    for i in range(4):
        _fact(db, f"bad{i}", None, raw="{not json")
    new, old = _both(db)
    assert new == old and [c[0] for c in new] == ["real"]


def test_a_json_object_is_not_an_entity_list_though_the_old_substring_match_counted_it(db) -> None:
    """The one deliberate difference: ``{"real": 1}`` contains the text ``"real"`` but names no entity."""
    _entity(db, "real")
    for i in range(3):
        _fact(db, f"x{i}", ["real"])
    _fact(db, "obj", None, raw='{"real": 1}')
    new, old = _both(db)
    assert [c[2] for c in new] == [["x0", "x1", "x2"]]
    assert "obj" in old[0][2], "the oracle no longer shows the old behaviour this test documents"


def test_the_same_entity_twice_in_one_fact_counts_that_fact_once(db) -> None:
    _entity(db, "dup")
    _fact(db, "d1", ["dup", "dup"])
    _fact(db, "d2", ["dup", "dup"])
    new, old = _both(db)
    assert new == old == []  # two facts, not four


def test_max_clusters_keeps_the_largest_and_ties_are_settled_by_entity_id(db) -> None:
    for e, n in (("big", 7), ("mid", 5), ("tie-a", 4), ("tie-b", 4)):
        _entity(db, e)
        for i in range(n):
            _fact(db, f"{e}-{i}", [e])
    top = fc._find_consolidation_clusters(_conn(db), "default", 3)
    assert [c[0] for c in top] == ["big", "mid", "tie-a"], "the old query left the tie order to chance"
    assert [c[0] for c in fc._find_consolidation_clusters(_conn(db), "default", 10)] == ["big", "mid", "tie-a", "tie-b"]


def _conn(db):
    conn = sqlite3.connect(db.db_path)
    conn.row_factory = sqlite3.Row
    return conn


def test_an_id_with_a_wildcard_or_other_case_no_longer_matches_a_different_entity(db) -> None:
    """LIKE is case-insensitive and treats ``_`` as any character; an exact id match does neither."""
    _entity(db, "ent_1")
    for i in range(3):
        _fact(db, f"w{i}", ["entX1"])  # a different id that LIKE 'ent_1' would have matched
    for i in range(3):
        _fact(db, f"u{i}", ["ENT_1"])  # the same letters in capitals
    new = fc._find_consolidation_clusters(_conn(db), "default", 50)
    assert new == [], "facts naming other entities were counted for ent_1"


def test_no_entities_means_no_clusters_and_no_scan(db) -> None:
    _fact(db, "lonely", ["x"])
    assert fc._find_consolidation_clusters(_conn(db), "default", 50) == []
