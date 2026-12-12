# Copyright (c) 2026 Varun Pratap Bhardwaj / Qualixar
# Licensed under AGPL-3.0-or-later - see LICENSE file
"""The findings of the external release audit of 4.2.37 (12-13 Dec 2026), each with a test that fails without
its fix."""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest

from superlocalmemory.core import graph_collapse, lineage_cleanup
from superlocalmemory.core.graph_collapse import plan_collapse
from tests.test_diagnostics._lineage_store import capture_all, open_store, seed


def _another_process_can_write(path: Path) -> bool:
    other = sqlite3.connect(str(path), timeout=0)
    try:
        other.execute("BEGIN IMMEDIATE")
        other.rollback()
        return True
    except sqlite3.OperationalError:
        return False
    finally:
        other.close()


# ---- H4 --------------------------------------------------------------------------------------------------
def _hub(n: int, m: int, name: str = "hub") -> list[tuple[str, str, str, float]]:
    into = [(f"{name}i{i}", f"{name}a{i}", name, 1.0) for i in range(n)]
    return into + [(f"{name}o{j}", name, f"{name}c{j}", 1.0) for j in range(m)]


def test_a_hub_with_many_links_each_way_is_not_multiplied() -> None:
    plan = plan_collapse(_hub(300, 300))
    assert len(plan.insert) == 0 and len(plan.delete_ids) == 0, "90,000 shortcuts for 300 edges removed"


def test_one_pass_writes_a_bounded_number_of_shortcuts_and_says_it_stopped() -> None:
    edges = [e for k in range(30) for e in _hub(14, 14, f"h{k:02d}")]  # 30 nodes of 196 shortcuts: 5,880
    plan = plan_collapse(edges)
    assert 0 < len(plan.insert) <= graph_collapse.MAX_PASS_SHORTCUTS and plan.capped
    # every node that was touched was collapsed completely: nothing half done
    assert len(plan.insert) % 196 == 0 and len(plan.delete_ids) == 14 * len(plan.insert) // 196


# ---- H6 --------------------------------------------------------------------------------------------------
def test_the_collapse_is_planned_while_no_other_process_can_write(tmp_path: Path, monkeypatch) -> None:
    from superlocalmemory.core import graph_pruner

    db = open_store(tmp_path / "memory.db")
    seed(db)
    for edge_id, source, target in (("s1", "f1", "f2"), ("s2", "f2", "f3")):
        db.execute("INSERT INTO graph_edges (edge_id,profile_id,source_id,target_id,edge_type,weight) "
                   "VALUES (?, 'default', ?, ?, 'supersedes', 1.0)", (edge_id, source, target))
    seen: list[bool] = []
    real = graph_collapse.plan_collapse

    def watch(edges, *args, **kwargs):
        seen.append(_another_process_can_write(db.db_path))
        return real(edges, *args, **kwargs)

    monkeypatch.setattr(graph_collapse, "plan_collapse", watch)
    assert graph_pruner._collapse_supersedes_chains_batched(db, "default") == 1
    assert seen == [False], "another process could have erased a fact between the plan and the write"


# ---- H1 --------------------------------------------------------------------------------------------------
def test_lineage_is_judged_while_no_other_process_can_write(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("SLM_DIAGNOSTICS_LEVEL", "full")
    db = open_store(tmp_path / "memory.db")
    seed(db)
    capture_all(db)
    monkeypatch.setenv("SLM_DIAGNOSTICS_LEVEL", "standard")
    seen: list[bool] = []
    real = lineage_cleanup._objects

    def watch(*args, **kwargs):
        seen.append(_another_process_can_write(db.db_path))
        return real(*args, **kwargs)

    monkeypatch.setattr(lineage_cleanup, "_objects", watch)
    assert lineage_cleanup.cleanup(db).deleted > 0
    assert seen and not any(seen)


def test_a_fact_lineage_correction_made_after_the_pass_started_is_the_one_compared(tmp_path: Path,
                                                                                monkeypatch) -> None:
    monkeypatch.setenv("SLM_DIAGNOSTICS_LEVEL", "full")
    db = open_store(tmp_path / "memory.db")
    seed(db)
    capture_all(db)
    monkeypatch.setenv("SLM_DIAGNOSTICS_LEVEL", "standard")
    real = lineage_cleanup._examine
    calls: list[int] = []

    def correct_before_the_first_slice(*args, **kwargs):
        if not calls:
            db.execute("UPDATE derivation_lineage SET unresolved_reason='fixed provenance', "
                       "source_status='unresolved' WHERE object_type='fact' AND object_id='f2'")
        calls.append(1)
        return real(*args, **kwargs)

    monkeypatch.setattr(lineage_cleanup, "_examine", correct_before_the_first_slice)
    lineage_cleanup.cleanup(db)
    # f2's lexical row was written from the OLD fact lineage: derivation can no longer produce it, so it stays
    kept = db.execute("SELECT count(*) FROM derivation_lineage WHERE object_type='index_bm25' AND object_id='f2'")
    assert kept[0][0] == 1


@pytest.mark.parametrize("name", ["immediate", "deferred"])
def test_only_an_immediate_transaction_owns_the_write_lock_from_its_first_line(tmp_path: Path, name) -> None:
    db = open_store(tmp_path / "memory.db")
    with db.transaction(immediate=name == "immediate"):
        db.execute("SELECT 1")
        assert _another_process_can_write(db.db_path) is (name == "deferred")
