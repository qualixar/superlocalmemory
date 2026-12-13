# Copyright (c) 2026 Varun Pratap Bhardwaj / Qualixar
# Licensed under AGPL-3.0-or-later - see LICENSE file
"""WP-8: an erased fact leaves no vector behind, wherever its vectors live.

The vectors moved out of atomic_facts into fact_vectors; erasure deletes the fact, and a database trigger
takes the side row with it. This runs the product's own authorized delete on a store whose vectors have
been moved, and looks for the vector everywhere it could be.
"""

from __future__ import annotations

import pytest

from superlocalmemory.storage import fact_vectors
from superlocalmemory.storage import fact_vectors_move as mv


def _store(engine, text: str):
    from superlocalmemory.core.engine_ingestion import canonical_store, local_trusted_actor_id

    return canonical_store(engine, text, source_type="python-api",
                           trusted_actor_id=local_trusted_actor_id("python-api"),
                           require_complete=True, return_receipt=True)


def _where_is_the_vector(engine, fact_id: str) -> dict[str, int]:
    """How many places still hold a vector for the fact."""
    db = engine._db
    return {
        "inline": int(dict(db.execute(
            "SELECT COUNT(*) AS c FROM atomic_facts WHERE fact_id = ? AND (embedding IS NOT NULL "
            "OR fisher_mean IS NOT NULL OR fisher_variance IS NOT NULL)", (fact_id,))[0])["c"]),
        "side": int(dict(db.execute(
            "SELECT COUNT(*) AS c FROM fact_vectors WHERE fact_id = ?", (fact_id,))[0])["c"]),
        "index_map": int(dict(db.execute(
            "SELECT COUNT(*) AS c FROM embedding_metadata WHERE fact_id = ?", (fact_id,))[0])["c"]),
    }


@pytest.fixture
def moved_fact(engine_with_mock_deps):
    engine = engine_with_mock_deps
    operation = _store(engine, "Priya joined the Berlin platform team on 2025-01-10 as staff engineer")
    fact_id = list(operation.final_fact_ids)[0]
    with engine._db.raw_connection() as conn:
        if not fact_vectors.has_table(conn):
            pytest.skip("this store has no fact_vectors (M086 not applied by the fixture)")
        had_vector = conn.execute(
            "SELECT embedding IS NOT NULL FROM atomic_facts WHERE fact_id = ?", (fact_id,)).fetchone()[0]
        mv.run(conn)
    if not had_vector:
        pytest.skip("the mock embedder stored no vector for this fact; nothing to prove")
    return engine, fact_id


def test_the_vector_is_on_the_side_after_the_move_and_nowhere_after_the_erase(moved_fact) -> None:
    from superlocalmemory.core.engine_ingestion import local_trusted_actor_id
    from superlocalmemory.core.mutations import delete_fact_authorized

    engine, fact_id = moved_fact
    before = _where_is_the_vector(engine, fact_id)
    assert before["inline"] == 0 and before["side"] == 1, before

    result = delete_fact_authorized(engine, fact_id,
                                    trusted_actor_id=local_trusted_actor_id("python-api"),
                                    source_agent_id="python-api")

    assert result["ok"] is True and result["erasure_verified"] is True
    after = _where_is_the_vector(engine, fact_id)
    assert after == {"inline": 0, "side": 0, "index_map": 0}, after
