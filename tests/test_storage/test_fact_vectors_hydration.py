# Copyright (c) 2026 Varun Pratap Bhardwaj / Qualixar
# Licensed under AGPL-3.0-or-later - see LICENSE file
"""WP-8 phase B: facts read through DatabaseManager are identical whether their vectors sit inline
(4.2.36 layout) or only in ``fact_vectors`` (after the background move has emptied the inline columns)."""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest

from superlocalmemory.storage import schema as real_schema
from superlocalmemory.storage.database import DatabaseManager
from superlocalmemory.storage.migrations import M086_fact_vectors as M086
from superlocalmemory.storage.models import AtomicFact, MemoryRecord


@pytest.fixture()
def store(tmp_path: Path):
    path = tmp_path / "test.db"
    mgr = DatabaseManager(path)
    mgr.initialize(real_schema)
    mgr.store_memory(MemoryRecord(memory_id="m0", content="parent"))
    for i in range(3):
        mgr.store_fact(AtomicFact(
            fact_id=f"f{i}", memory_id="m0", content=f"fact number {i}",
            embedding=[0.5, 0.25, float(i), -1.0],
            fisher_mean=[0.125, 0.5, 0.0, float(i)],
            fisher_variance=[1.0, 2.0, 3.0, 4.0],
        ))
    mgr.store_fact(AtomicFact(fact_id="bare", memory_id="m0", content="no vectors at all"))
    return mgr, path


def _vectors(facts):
    return {f.fact_id: (f.embedding, f.fisher_mean, f.fisher_variance) for f in facts}


def _split(path: Path) -> None:
    """What the background move does: copy to the side table, then empty the inline columns."""
    conn = sqlite3.connect(str(path))
    try:
        M086.apply(conn)
        conn.execute(
            "INSERT OR REPLACE INTO fact_vectors (fact_id, profile_id, embedding, fisher_mean, fisher_variance) "
            "SELECT fact_id, profile_id, embedding, fisher_mean, fisher_variance FROM atomic_facts "
            "WHERE embedding IS NOT NULL OR fisher_mean IS NOT NULL OR fisher_variance IS NOT NULL")
        conn.execute("UPDATE fact_vectors_flags SET sweeping = 1")
        conn.execute("UPDATE atomic_facts SET embedding = NULL, fisher_mean = NULL, fisher_variance = NULL")
        conn.execute("UPDATE fact_vectors_flags SET sweeping = 0")
        conn.commit()
        assert conn.execute("SELECT count(*) FROM atomic_facts WHERE embedding IS NOT NULL").fetchone()[0] == 0
    finally:
        conn.close()


def test_every_hydrating_read_returns_the_same_vectors_after_the_split(store) -> None:
    db, path = store
    before_all = _vectors(db.get_all_facts("default"))
    assert before_all["f1"][0] == [0.5, 0.25, 1.0, -1.0]
    assert before_all["bare"] == (None, None, None)
    _split(path)
    assert _vectors(db.get_all_facts("default")) == before_all
    assert _vectors(db.get_facts_by_memory_id("m0", "default")) == before_all
    assert _vectors(db.get_facts_by_ids(["f0", "f2", "bare"], "default")) == {
        k: before_all[k] for k in ("f0", "f2", "bare")}
    one = db.get_fact("f1", "default")
    assert (one.embedding, one.fisher_mean, one.fisher_variance) == before_all["f1"]


def test_a_store_that_was_never_split_reads_exactly_as_before(store) -> None:
    db, _path = store
    facts = db.get_all_facts("default")
    assert {f.fact_id for f in facts} == {"f0", "f1", "f2", "bare"}
    assert all(f.embedding is not None for f in facts if f.fact_id != "bare")


def test_a_fact_stored_after_the_split_is_read_back_whole(store) -> None:
    db, path = store
    _split(path)
    db.store_fact(AtomicFact(fact_id="late", memory_id="m0", content="written after the move",
                             embedding=[9.0, 8.0, 7.0, 6.0]))
    got = db.get_fact("late", "default")
    assert got.embedding == [9.0, 8.0, 7.0, 6.0]


def test_the_hopfield_projection_and_the_index_builder_see_the_same_vectors_after_the_split(store) -> None:
    from superlocalmemory.retrieval import vector_index_build
    from superlocalmemory.storage import embedding_projection

    db, path = store
    ids = ["f0", "f1", "f2"]
    before_proj = embedding_projection.fetch_fact_embeddings_by_ids(db, ids, "default")
    before_ids, before_matrix = vector_index_build.child_arrays(str(path), "default", 4)
    assert len(before_proj) == 3 and len(before_ids) == 3
    _split(path)
    after_proj = embedding_projection.fetch_fact_embeddings_by_ids(db, ids, "default")
    after_ids, after_matrix = vector_index_build.child_arrays(str(path), "default", 4)
    assert [f for f, _ in after_proj] == [f for f, _ in before_proj]
    assert all(list(a) == list(b) for (_, a), (_, b) in zip(after_proj, before_proj, strict=True))
    assert after_ids == before_ids and after_matrix == before_matrix


def test_the_backfill_does_not_see_a_split_fact_as_missing_its_embedding(store) -> None:
    """If it did, the first backfill after the move would re-embed the whole store."""
    from superlocalmemory.storage import embedding_migrator

    db, path = store
    before = embedding_migrator._count_null_embeddings(db, "default", False)
    assert before == 1  # only "bare"
    _split(path)
    assert embedding_migrator._count_null_embeddings(db, "default", False) == before


def test_a_mutation_snapshot_of_a_split_fact_still_carries_its_vectors(store) -> None:
    from superlocalmemory.core.remember_runtime import _fact_row

    db, path = store
    inline = _fact_row(db, "f1", "default")
    _split(path)
    split = _fact_row(db, "f1", "default")
    for column in ("embedding", "fisher_mean", "fisher_variance"):
        assert inline[column] is not None
        assert split[column] == inline[column]
