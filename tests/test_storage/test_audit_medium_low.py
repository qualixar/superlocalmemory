# Copyright (c) 2026 Varun Pratap Bhardwaj / Qualixar
# Licensed under AGPL-3.0-or-later - see LICENSE file
"""The medium and low findings of the 12 Dec 2026 audit, one test each."""

from __future__ import annotations

import sqlite3
import sys
import time
from pathlib import Path

import pytest

from superlocalmemory.core import lineage_cleanup
from superlocalmemory.storage import compaction
from superlocalmemory.storage import fact_vectors_move as mv
from superlocalmemory.storage.migrations import M086_fact_vectors as M086
from tests.test_diagnostics._lineage_store import capture_all, open_store, seed


def test_a_move_asked_to_hold_moves_nothing(tmp_path: Path) -> None:
    db = open_store(tmp_path / "memory.db")
    seed(db)
    with db.raw_connection() as conn:
        conn.execute("UPDATE atomic_facts SET embedding = ?", (b"\x01" * 16,))
        M086.apply(conn)
        mv.ensure_guards(conn)
        mv.hold(tmp_path)
        assert mv.move_chunk(conn).facts == 0
        assert conn.execute("SELECT count(*) FROM atomic_facts WHERE embedding IS NOT NULL").fetchone()[0] == 3


def test_lineage_rows_are_compared_and_removed_in_one_transaction(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("SLM_DIAGNOSTICS_LEVEL", "full")
    db = open_store(tmp_path / "memory.db")
    seed(db)
    capture_all(db)
    monkeypatch.setenv("SLM_DIAGNOSTICS_LEVEL", "standard")
    seen: list[bool] = []
    real = lineage_cleanup._examine

    def watch(*args, **kwargs):
        seen.append(db.in_transaction())
        return real(*args, **kwargs)

    monkeypatch.setattr(lineage_cleanup, "_examine", watch)
    assert lineage_cleanup.cleanup(db).deleted > 0
    assert seen and all(seen), "each batch is read inside the transaction that deletes from it"


def _store_with_facts(path: Path) -> None:
    conn = sqlite3.connect(path)
    conn.execute("CREATE TABLE atomic_facts(fact_id TEXT PRIMARY KEY, body TEXT)")
    conn.executemany("INSERT INTO atomic_facts VALUES (?, ?)", [(f"f{i}", "x" * 500) for i in range(50)])
    conn.commit()
    conn.close()


def test_a_save_cannot_slip_in_while_the_file_is_rewritten_and_survives_a_roll_back(tmp_path: Path,
                                                                                monkeypatch) -> None:
    path = tmp_path / "memory.db"
    _store_with_facts(path)
    outcomes: list[str] = []

    def someone_saves(_message: str) -> None:
        other = sqlite3.connect(path, timeout=0)
        try:
            other.execute("INSERT INTO atomic_facts VALUES ('late', 'saved during the rewrite')")
            other.commit()
            outcomes.append("saved")
        except sqlite3.OperationalError:
            outcomes.append("refused")
        finally:
            other.close()

    monkeypatch.setattr(compaction, "rowids_preserved", lambda before, after: False)  # force the roll back
    with pytest.raises(compaction.CompactionError, match="renumbered"):
        compaction.full_vacuum(path, progress=someone_saves)
    assert outcomes and set(outcomes) == {"refused"}, "a write accepted then would have been rolled away"
    conn = sqlite3.connect(path)
    assert conn.execute("SELECT count(*) FROM atomic_facts").fetchone()[0] == 50
    assert conn.execute("PRAGMA quick_check").fetchone()[0] == "ok"
    conn.close()
    assert list((tmp_path / "backups").glob("*.db")) == []


def test_the_rewrite_refuses_while_the_store_is_open_elsewhere(tmp_path: Path) -> None:
    path = tmp_path / "memory.db"
    _store_with_facts(path)
    holder = sqlite3.connect(path)
    holder.execute("PRAGMA journal_mode=WAL")
    holder.execute("BEGIN")
    holder.execute("SELECT count(*) FROM atomic_facts").fetchone()
    try:
        with pytest.raises(compaction.CompactionError, match="open in SuperLocalMemory or another program"):
            compaction.full_vacuum(path)
    finally:
        holder.close()


def test_the_safety_copy_of_a_killed_rewrite_is_where_erasure_looks(tmp_path: Path) -> None:
    import subprocess

    from superlocalmemory.infra.backup_obligations import scan_backup_snapshots

    path = tmp_path / "memory.db"
    conn = sqlite3.connect(path)
    conn.execute("CREATE TABLE atomic_facts(fact_id TEXT PRIMARY KEY, profile_id TEXT, body TEXT)")
    conn.execute("INSERT INTO atomic_facts VALUES ('f1', 'someone', 'private words')")
    conn.commit()
    conn.close()
    child = ("import os, sys; from superlocalmemory.storage import compaction; "
             "compaction.full_vacuum(sys.argv[1], progress=lambda m: m.startswith('rewriting') and os._exit(9))")
    done = subprocess.run([sys.executable, "-c", child, str(path)], capture_output=True,
                          env={**__import__("os").environ, "PYTHONPATH": str(Path(compaction.__file__).parents[2])},
                          timeout=120)
    assert done.returncode == 9, done.stderr
    report = scan_backup_snapshots(tmp_path / "backups", "someone")
    assert len(report.hits) + len(report.unreadable) == 1


@pytest.mark.skipif(sys.platform == "win32", reason="pipes behave differently")
def test_writing_to_a_worker_that_stopped_reading_never_blocks() -> None:
    import subprocess

    from superlocalmemory.core.bgworker.launcher import PopenWorker

    child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"],
                             stdin=subprocess.PIPE, stdout=subprocess.PIPE)
    worker = PopenWorker(child)
    try:
        started = time.monotonic()
        with pytest.raises(OSError, match="not reading"):
            for _ in range(2_000):
                worker.write(b"x" * 65_536)
        assert time.monotonic() - started < 5
    finally:
        worker.kill()
        worker.wait(10)
        worker.close()


def test_graph_metrics_are_written_through_the_second_lane(tmp_path: Path) -> None:
    from superlocalmemory.core import graph_metrics as gm
    from superlocalmemory.storage.write_lanes import WriteLanes

    db = open_store(tmp_path / "memory.db")
    seed(db)
    lanes = WriteLanes(db.db_path)
    rows = [(fact_id, "default", 0.5, 1, 0.25, 0.0) for fact_id in ("f1", "f2", "f3")]
    assert gm._write(db, "default", rows, lanes) == 0
    assert lanes.stats()["lane2_rows"] == 3
    stored = {r[0] for r in db.execute("SELECT fact_id FROM fact_importance WHERE profile_id='default'")}
    assert stored == {"f1", "f2", "f3"}


def test_waiting_for_a_worker_to_exit_does_not_hold_the_supervisor_lock() -> None:
    import threading

    from superlocalmemory.core.bgworker.supervisor import Supervisor

    free: list[bool] = []

    class _Exiting:
        pid = 0

        def poll(self):
            return None if not free else 0

        def wait(self, timeout):
            def probe() -> None:  # another thread, as a status request would be
                got = sup._lock.acquire(timeout=0.5)
                free.append(got)
                if got:
                    sup._lock.release()

            other = threading.Thread(target=probe)
            other.start()
            other.join(2)
            return 0

    sup = Supervisor(db=object(), config=object())
    sup._handle, sup._reader, sup._gone = _Exiting(), None, True
    sup._await_exit()
    assert free == [True]
