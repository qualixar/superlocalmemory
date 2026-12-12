# Copyright (c) 2026 Varun Pratap Bhardwaj / Qualixar
# Licensed under AGPL-3.0-or-later - see LICENSE file
"""The graph pruner reaches a fixed point: a second pass over the graph it just pruned changes nothing.

On a real 767k-edge store the old pruner never did. Each pass collapsed ~2,500 "supersedes" chains by inserting a
shortcut A->C that already existed (so the next pass deleted the duplicates), and a mutual pair A<->B was
"collapsed" into the self-loops A->A and B->B (so the next pass deleted those, and the pair's relation with
them). Every maintenance cycle therefore spent about a minute of SQLite CPU per profile for no net change.
"""

from __future__ import annotations

import itertools
import time
from pathlib import Path

import pytest

from superlocalmemory.core.graph_pruner import prune_graph
from superlocalmemory.storage import schema as real_schema
from superlocalmemory.storage.database import DatabaseManager

_ids = itertools.count()


@pytest.fixture()
def db(tmp_path: Path) -> DatabaseManager:
    mgr = DatabaseManager(tmp_path / "g.db")
    mgr.initialize(real_schema)
    mgr.execute("INSERT INTO memories (memory_id, profile_id, content) VALUES ('m', 'default', 'parent')")
    return mgr


def _node(db: DatabaseManager, name: str) -> str:
    db.execute("INSERT OR IGNORE INTO atomic_facts (fact_id, memory_id, profile_id, content) "
               "VALUES (?, 'm', 'default', ?)", (name, name))
    return name


def _edge(db: DatabaseManager, a: str, b: str, kind: str = "supersedes", weight: float = 1.0) -> None:
    _node(db, a)
    _node(db, b)
    db.execute("INSERT INTO graph_edges (edge_id, profile_id, source_id, target_id, edge_type, weight) "
               "VALUES (?, 'default', ?, ?, ?, ?)", (f"e{next(_ids):05d}", a, b, kind, weight))


def _edges(db: DatabaseManager, kind: str = "supersedes") -> dict[tuple[str, str], float]:
    rows = db.execute("SELECT source_id, target_id, weight FROM graph_edges "
                      "WHERE profile_id = 'default' AND edge_type = ?", (kind,))
    return {(r[0], r[1]): r[2] for r in rows}


def _rows(db: DatabaseManager) -> int:
    return int(db.execute("SELECT COUNT(*) FROM graph_edges WHERE profile_id = 'default'")[0][0])


def _quiet(stats: dict) -> bool:
    return all(v == 0 for k, v in stats.items() if k not in ("total_before", "total_after"))


def test_a_chain_collapses_once_and_the_second_pass_changes_nothing(db) -> None:
    _edge(db, "A", "B")
    _edge(db, "B", "C")
    first = prune_graph(db, "default")
    assert _edges(db) == {("A", "B"): 1.0, ("A", "C"): 1.0}
    assert first["supersedes_collapsed"] == 1
    again = prune_graph(db, "default")
    assert _quiet(again) and _edges(db) == {("A", "B"): 1.0, ("A", "C"): 1.0}


def test_a_long_chain_reaches_its_fixed_point_in_one_pass(db) -> None:
    for a, b in zip("ABCDE", "BCDE"):
        _edge(db, a, b)
    prune_graph(db, "default")
    assert set(_edges(db)) == {("A", "B"), ("A", "C"), ("A", "D"), ("A", "E")}
    assert _quiet(prune_graph(db, "default"))


def test_a_hub_with_many_in_and_out_edges_is_collapsed_without_duplicates(db) -> None:
    for a in ("A1", "A2"):
        _edge(db, a, "B")
    for c in ("C1", "C2", "C3"):
        _edge(db, "B", c)
    prune_graph(db, "default")
    got = _edges(db)
    assert ("B", "C1") not in got and ("B", "C2") not in got and ("B", "C3") not in got
    assert {(a, c) for a in ("A1", "A2") for c in ("C1", "C2", "C3")} <= set(got)
    assert _rows(db) == len(got), "a duplicate row was left behind"
    assert _quiet(prune_graph(db, "default"))


def test_a_shortcut_that_already_exists_is_not_inserted_again_and_keeps_the_higher_weight(db) -> None:
    _edge(db, "A", "B", weight=0.9)
    _edge(db, "B", "C", weight=0.4)
    _edge(db, "A", "C", weight=0.3)
    prune_graph(db, "default")
    assert _edges(db) == {("A", "B"): 0.9, ("A", "C"): 0.9}  # the same edge a dedup would have kept
    assert _rows(db) == 2
    assert _quiet(prune_graph(db, "default"))


def test_a_mutual_pair_is_left_alone_and_never_turned_into_self_loops(db) -> None:
    _edge(db, "A", "B")
    _edge(db, "B", "A")
    first = prune_graph(db, "default")
    assert _edges(db) == {("A", "B"): 1.0, ("B", "A"): 1.0}
    assert first["supersedes_collapsed"] == 0 and first["self_loops_removed"] == 0
    assert _quiet(prune_graph(db, "default"))


def test_a_cycle_is_left_alone_and_a_chain_hanging_off_it_still_collapses(db) -> None:
    for a, b in (("A", "B"), ("B", "C"), ("C", "A")):
        _edge(db, a, b)
    _edge(db, "X", "A")
    _edge(db, "A", "Y")  # X -> A -> Y: but A sits on the cycle
    first = prune_graph(db, "default")
    assert {("A", "B"), ("B", "C"), ("C", "A")} <= set(_edges(db))
    assert all(a != b for a, b in _edges(db)), "a self-loop was created"
    assert _quiet(prune_graph(db, "default")), first


def test_an_existing_self_loop_is_removed_and_stays_removed(db) -> None:
    _edge(db, "A", "A")
    _edge(db, "A", "B")
    first = prune_graph(db, "default")
    assert first["self_loops_removed"] == 1 and ("A", "A") not in _edges(db)
    assert _quiet(prune_graph(db, "default"))


def test_duplicates_keep_one_edge_with_the_highest_weight_and_the_count_is_what_was_deleted(db) -> None:
    for w in (0.2, 0.8, 0.5):
        _edge(db, "P", "Q", kind="semantic", weight=w)
    _edge(db, "P", "R", kind="semantic", weight=0.1)
    stats = prune_graph(db, "default")
    assert _edges(db, "semantic") == {("P", "Q"): 0.8, ("P", "R"): 0.1}
    assert stats["duplicates_removed"] == 2
    assert stats["total_before"] - stats["total_after"] == 2


def test_other_edge_types_and_other_profiles_are_untouched(db) -> None:
    db.execute("INSERT OR IGNORE INTO profiles (profile_id, name) VALUES ('other', 'other')")
    _edge(db, "A", "B")
    _edge(db, "B", "C")
    _edge(db, "A", "C", kind="entity", weight=0.5)
    _node(db, "Z")
    db.execute("INSERT INTO graph_edges (edge_id, profile_id, source_id, target_id, edge_type, weight) "
               "VALUES ('o1', 'other', 'A', 'B', 'supersedes', 1.0), ('o2', 'other', 'B', 'C', 'supersedes', 1.0)")
    prune_graph(db, "default")
    assert _edges(db, "entity") == {("A", "C"): 0.5}
    assert int(db.execute("SELECT COUNT(*) FROM graph_edges WHERE profile_id = 'other'")[0][0]) == 2


def test_a_realistic_hub_graph_is_pruned_to_a_fixed_point_quickly(db) -> None:
    """20 hubs, each with 40 predecessors and 40 successors, plus a long chain: the shape that took 40 s to join."""
    with db.transaction():
        for h in range(20):
            for i in range(40):
                _edge(db, f"in{h}_{i}", f"hub{h}")
                _edge(db, f"hub{h}", f"out{h}_{i}")
        for i in range(90):  # a star of 90 stays under the pruner's own 100-edge hub cap
            _edge(db, f"c{i}", f"c{i + 1}")
    started = time.monotonic()
    passes = 0
    while not _quiet(prune_graph(db, "default")):  # a pass writes a bounded number of shortcuts
        passes += 1
        assert passes < 20, "the passes do not converge"
    elapsed = time.monotonic() - started
    assert elapsed < 20 and passes > 1
    got = _edges(db)
    sources, targets = {a for a, _ in got}, {b for _, b in got}
    assert not (sources & targets), "a node still has both an incoming and an outgoing supersedes edge"
    # nothing was lost: every predecessor of a hub still reaches every successor of it, now directly
    assert all((f"in{h}_{i}", f"out{h}_{j}") in got for h in range(20) for i in (0, 39) for j in (0, 39))
    assert all(("c0", f"c{k}") in got for k in range(1, 91))


def test_the_delete_helper_reports_rows_actually_deleted_not_ids_asked_for(db) -> None:
    from superlocalmemory.core.graph_pruner import _batch_delete_by_ids

    _edge(db, "P", "Q", kind="semantic")
    _edge(db, "P", "R", kind="semantic")
    real = [r[0] for r in db.execute("SELECT edge_id FROM graph_edges WHERE profile_id = 'default'")]
    assert len(real) == 2
    asked = [*real, "an-edge-someone-else-already-deleted"]
    assert _batch_delete_by_ids(db, "graph_edges", asked) == 2
    assert _batch_delete_by_ids(db, "graph_edges", asked) == 0
