# Copyright (c) 2026 Varun Pratap Bhardwaj / Qualixar
# Licensed under AGPL-3.0-or-later - see LICENSE file
"""WP-8: the maintenance cycle moves vectors out of atomic_facts, a bounded few chunks at a time."""

from __future__ import annotations

import json
import sqlite3

import pytest

from superlocalmemory.core.maintenance_scheduler import MaintenanceScheduler
from superlocalmemory.storage import fact_vectors_move as mv
from superlocalmemory.storage.database import DatabaseManager

from ._upgrade_store import current_store


class _Scheduler:
    _ESCALATE_AFTER = MaintenanceScheduler._ESCALATE_AFTER
    _record_step = MaintenanceScheduler._record_step
    failing_steps = MaintenanceScheduler.failing_steps
    _vector_move_pass = MaintenanceScheduler._vector_move_pass
    _VECTOR_MOVE_BUDGET_S = 5.0
    _VECTOR_MOVE_CHUNK = 4
    _running = True

    def __init__(self, db) -> None:
        self._db = db


@pytest.fixture()
def db(tmp_path, monkeypatch):
    monkeypatch.delenv("SLM_FACT_VECTORS_MOVE", raising=False)
    monkeypatch.setenv("SLM_DATA_DIR", str(tmp_path))
    _learning, memory_db = current_store(tmp_path)
    conn = sqlite3.connect(str(memory_db), isolation_level=None)
    for i in range(10):
        conn.execute("INSERT INTO atomic_facts (fact_id, memory_id, profile_id, content, embedding) "
                     "VALUES (?, 'm', 'default', 'c', ?)", (f"f{i:02d}", bytes([i]) * 32))
    conn.close()
    return DatabaseManager(memory_db)


def _inline(path) -> int:
    conn = sqlite3.connect(str(path))
    try:
        return conn.execute("SELECT COUNT(*) FROM atomic_facts WHERE embedding IS NOT NULL").fetchone()[0]
    finally:
        conn.close()


def test_a_cycle_moves_every_vector_and_records_a_working_step(db) -> None:
    sched = _Scheduler(db)
    sched._vector_move_pass()
    assert _inline(db.db_path) == 0 and mv.moved_out(db.db_path) == 10
    assert sched.failing_steps() == {}
    sched._vector_move_pass()  # nothing left: one cheap query, no error
    assert sched.failing_steps() == {}


def test_a_cycle_stands_down_while_the_vectors_are_held_for_a_downgrade(db) -> None:
    mv.hold(db.db_path.parent)
    _Scheduler(db)._vector_move_pass()
    assert _inline(db.db_path) == 10


def test_the_kill_switches_stop_the_move(db, monkeypatch) -> None:
    monkeypatch.setenv("SLM_FACT_VECTORS_MOVE", "0")
    _Scheduler(db)._vector_move_pass()
    assert _inline(db.db_path) == 10
    monkeypatch.delenv("SLM_FACT_VECTORS_MOVE")
    (db.db_path.parent / "config.json").write_text(json.dumps({"storage": {"vector_move": False}}))
    _Scheduler(db)._vector_move_pass()
    assert _inline(db.db_path) == 10


def test_the_budget_bounds_a_cycle_and_the_next_one_continues(db) -> None:
    class Short(_Scheduler):
        _VECTOR_MOVE_BUDGET_S = 0.0

    Short(db)._vector_move_pass()
    assert _inline(db.db_path) == 10  # a zero budget moved nothing, and nothing broke
    _Scheduler(db)._vector_move_pass()
    assert _inline(db.db_path) == 0


def test_the_tick_moves_a_new_save_within_a_minute_and_rearms_itself(monkeypatch) -> None:
    """Without it a save keeps its vectors twice until the next maintenance cycle, hours later."""
    from superlocalmemory.core.maintenance_scheduler import MaintenanceScheduler

    scheduler = MaintenanceScheduler.__new__(MaintenanceScheduler)
    calls: list = []
    scheduler._running = True
    monkeypatch.setattr(scheduler, "_vector_move_pass", lambda budget=None: calls.append(("moved", budget)))
    monkeypatch.setattr(scheduler, "_schedule_vector_tick", lambda: calls.append(("armed",)))
    monkeypatch.setattr(scheduler, "_incremental_vacuum_pass", lambda: calls.append(("returned",)))
    scheduler._vector_tick()
    # Free pages go back every minute too: at one batch per six-hourly cycle a shrunk store took months.
    assert calls == [("moved", MaintenanceScheduler._VECTOR_TICK_BUDGET_S), ("returned",), ("armed",)]
    assert MaintenanceScheduler._VECTOR_TICK_S <= 60

    scheduler._running = False
    calls.clear()
    scheduler._vector_tick()
    assert calls == []


def test_the_scheduler_arms_the_tick_on_start_and_cancels_it_on_stop() -> None:
    import inspect

    from superlocalmemory.core.maintenance_scheduler import MaintenanceScheduler

    assert "self._schedule_vector_tick()" in inspect.getsource(MaintenanceScheduler.start)
    assert "_vector_timer.cancel()" in inspect.getsource(MaintenanceScheduler.stop)


def test_with_nothing_to_move_the_tick_never_takes_the_writer_lock(db, monkeypatch) -> None:
    """The one-minute tick held it just to find there was nothing to do (seen: 1 s on a real store)."""
    _Scheduler(db)._vector_move_pass()
    taken: list = []
    real = db.raw_connection
    monkeypatch.setattr(db, "raw_connection", lambda: (taken.append(1), real())[1])

    sched = _Scheduler(db)
    sched._vector_move_pass()

    assert taken == [] and sched.failing_steps() == {}
