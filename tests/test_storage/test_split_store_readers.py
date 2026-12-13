# Copyright (c) 2026 Varun Pratap Bhardwaj / Qualixar
# Licensed under AGPL-3.0-or-later - see LICENSE file
"""Everything that reads or guards a vector still works once the vector has moved to ``fact_vectors``.

The final audit (12 Dec 2026) found readers that looked only at the inline column: the vector projection
check (a failed index write was then marked verified), scene anchors (every theme re-embedded inside a
save), and, found while fixing them, duplicate detection and the reward-gated archive (which snapshotted a
memory without its vector). It also found that another version's column renames re-point the mirror
triggers at the twin column, so clearing the twins erased every vector.
"""

from __future__ import annotations

import json
import sqlite3
import struct
from pathlib import Path
from types import SimpleNamespace

import pytest

from superlocalmemory.core.transactions.concrete_owners import VectorOwner
from superlocalmemory.encoding.scene_builder import SceneBuilder
from superlocalmemory.learning.dedup_hnsw import HnswDeduplicator
from superlocalmemory.learning.reward_archive import run_reward_gated_archive
from superlocalmemory.storage import embedding_canonical_slots as slots
from superlocalmemory.storage import fact_vectors
from superlocalmemory.storage import fact_vectors_move as mv
from superlocalmemory.storage.migrations import M006_action_outcomes_reward as M006
from superlocalmemory.storage.migrations import M011_archive_and_merge as M011
from superlocalmemory.storage.migrations import M086_fact_vectors as M086
from tests.test_diagnostics._lineage_store import open_store, seed

FACTS = ("f1", "f2", "f3")


def _vector(n: int) -> bytes:
    return struct.pack("4f", n, 0.5, 0.25, 0.125)


@pytest.fixture()
def moved(tmp_path: Path):
    """A full-schema store whose three facts keep their vectors only in ``fact_vectors``."""
    db = open_store(tmp_path / "memory.db")
    seed(db)
    with db.raw_connection() as conn:
        M006.repair(conn)
        M011.repair(conn)
        for n, fact_id in enumerate(FACTS, 1):
            conn.execute("UPDATE atomic_facts SET embedding = ?, fisher_mean = ?, fisher_variance = ? "
                         "WHERE fact_id = ?", (_vector(n), _vector(n + 10), _vector(n + 20), fact_id))
        M086.apply(conn)
        mv.ensure_guards(conn)
        assert mv.run(conn)["complete"] == 1
    assert db.execute("SELECT count(*) FROM atomic_facts WHERE embedding IS NOT NULL")[0][0] == 0
    return db


def test_the_vector_check_still_requires_a_moved_vector(moved) -> None:
    context = SimpleNamespace(profile_id="default", fact_ids=FACTS)
    assert VectorOwner(moved)._embedded_fact_ids(context) == set(FACTS)


def test_scene_anchors_are_read_from_the_side_table(moved) -> None:
    got = SceneBuilder(moved)._load_live_scene_embeddings("default", ("scene1",))
    assert got["scene1"] is not None and len(got["scene1"]) == 4


def test_duplicate_detection_sees_moved_vectors(moved) -> None:
    rows = HnswDeduplicator(memory_db_path=moved.db_path)._fetch_live_facts("default")
    assert {r["fact_id"] for r in rows if r["embedding"] is not None} == set(FACTS)


def test_an_archived_memory_keeps_its_vector_in_the_snapshot(moved) -> None:
    assert run_reward_gated_archive(moved.db_path, "default", candidate_fact_ids=["f1"]) == ["f1"]
    payload = json.loads(moved.execute("SELECT payload_json FROM memory_archive WHERE fact_id='f1'")[0][0])
    assert payload["embedding"] == pytest.approx([1, 0.5, 0.25, 0.125])


def _rename_as_the_older_version_does(conn: sqlite3.Connection) -> None:
    """A 4.2.36 model switch: it adds the twins to ``atomic_facts`` and swaps them in by renaming."""
    have = {r[1] for r in conn.execute("PRAGMA table_info(atomic_facts)")}
    for column in ("embedding", "fisher_mean", "fisher_variance"):
        if f"{column}_next" not in have:
            conn.execute(f"ALTER TABLE atomic_facts ADD COLUMN {column}_next BLOB")
        conn.execute(f"UPDATE atomic_facts SET {column}_next = ?", (_vector(99),))
        conn.execute(f"ALTER TABLE atomic_facts RENAME COLUMN {column} TO {column}_swap")
        conn.execute(f"ALTER TABLE atomic_facts RENAME COLUMN {column}_next TO {column}")
        conn.execute(f"ALTER TABLE atomic_facts RENAME COLUMN {column}_swap TO {column}_next")


def test_a_round_trip_through_the_older_version_loses_no_vector(moved) -> None:
    with moved.raw_connection() as conn:
        mv.run(conn, restore=True)  # what `slm db restore-inline-vectors` does before a downgrade
    mv.release(moved.db_path.parent)
    with moved.raw_connection() as conn:
        _rename_as_the_older_version_does(conn)
        sql = conn.execute("SELECT sql FROM sqlite_master WHERE name='trg_fact_vectors_mirror_embedding'")
        assert "embedding_next" in sql.fetchone()[0], "the rename re-pointed the trigger"

        assert mv.repair_mirror_triggers(conn) is True
        assert mv.repair_mirror_triggers(conn) is False  # repaired once, then left alone

        new = fact_vectors.get_many(conn, list(FACTS), ["embedding"])
        assert all(v["embedding"] == _vector(99) for v in new.values()), "the new model's vectors are read"
        slots.clear_next_chunk(conn, 0)  # the older switch's clean-up of the replaced vectors
        after = fact_vectors.get_many(conn, list(FACTS), ["embedding"])
        assert all(v["embedding"] == _vector(99) for v in after.values()), "clearing the twins erases nothing"


def test_the_repair_leaves_a_healthy_store_alone(moved) -> None:
    with moved.raw_connection() as conn:
        assert mv.repair_mirror_triggers(conn) is False


def test_a_store_that_cannot_be_read_refuses_the_downgrade(tmp_path: Path) -> None:
    broken = tmp_path / "memory.db"
    broken.write_bytes(b"this is not a database" * 100)
    assert mv.moved_out(broken) == -1
    assert mv.moved_out(tmp_path / "absent.db") == 0
