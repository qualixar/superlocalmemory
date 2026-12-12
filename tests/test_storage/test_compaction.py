# Copyright (c) 2026 Varun Pratap Bhardwaj / Qualixar
# Licensed under AGPL-3.0-or-later - see LICENSE file
"""WP-7: where the space in memory.db goes, and getting it back safely."""

from __future__ import annotations

import json
import sqlite3
from argparse import Namespace
from contextlib import closing

import pytest

from superlocalmemory.cli import compaction_cmd
from superlocalmemory.storage import compaction

from ._upgrade_store import current_store

DAY = 86400.0
_REAL_ROWID_MAP = compaction.rowid_map  # the tests that patch compaction.rowid_map must still read the truth


@pytest.fixture()
def store(tmp_path):
    _learning, memory_db = current_store(tmp_path)
    conn = sqlite3.connect(str(memory_db), isolation_level=None)
    for i in range(60):
        conn.execute("INSERT INTO atomic_facts (fact_id, memory_id, profile_id, content, embedding) "
                     "VALUES (?, 'm', 'default', ?, ?)", (f"f{i:03d}", f"fact number {i} about vacuum", bytes(3000)))
    conn.execute("DELETE FROM atomic_facts WHERE fact_id < 'f030'")  # leaves free pages and gaps in the rowids
    conn.close()
    return tmp_path, memory_db


def _rowids(path):
    with closing(sqlite3.connect(str(path))) as c:
        return _REAL_ROWID_MAP(c)


def test_the_size_report_lists_tables_with_their_indexes_and_what_a_rewrite_would_return(store) -> None:
    _root, db = store
    report = compaction.size_report(db)
    assert report["dbstat"] and report["file_bytes"] >= db.stat().st_size - 4096 * 8
    names = [t["name"] for t in report["tables"]]
    assert "atomic_facts" in names and names == sorted(names, key=lambda n: -next(
        t["bytes"] for t in report["tables"] if t["name"] == n))
    assert report["auto_vacuum"] == "none" and report["reclaimable_bytes"] >= report["free_bytes"] > 0
    assert compaction.needs_full_vacuum(report)  # not incremental yet


def test_the_growth_history_keeps_one_entry_a_day_and_reports_bytes_per_week(tmp_path) -> None:
    report = {"file_bytes": 100, "tables": [{"name": "t", "bytes": 1000, "unused_bytes": 0}]}
    compaction.record_size(tmp_path, report, now=10 * DAY)
    compaction.record_size(tmp_path, report, now=10 * DAY + 60)  # same day: not recorded again
    assert len(json.loads((tmp_path / compaction.HISTORY_FILE).read_text())) == 1
    assert compaction.growth_per_week(tmp_path, report, now=10 * DAY + 3600) == {}  # nothing a day old yet
    grown = {"file_bytes": 100, "tables": [{"name": "t", "bytes": 4000, "unused_bytes": 0},
                                           {"name": "new", "bytes": 700, "unused_bytes": 0}]}
    week = compaction.growth_per_week(tmp_path, grown, now=17 * DAY)
    assert week == {"t": 3000, "new": 700}


def test_a_full_rewrite_returns_space_keeps_every_rowid_and_switches_to_incremental(store) -> None:
    _root, db = store
    before = _rowids(db)
    result = compaction.full_vacuum(db)
    assert result.auto_vacuum == "incremental" and result.bytes_after < result.bytes_before
    assert _rowids(db) == before and result.rowids_checked == len(before)
    with closing(sqlite3.connect(str(db))) as c:
        assert c.execute("PRAGMA quick_check").fetchone()[0] == "ok"
        found = c.execute("SELECT COUNT(*) FROM atomic_facts_fts WHERE atomic_facts_fts MATCH 'vacuum'")
        assert found.fetchone()[0] == 30
    assert not db.with_name(db.name + ".pre-vacuum").exists()  # the safety copy is removed once the file is verified


def test_after_the_rewrite_free_pages_go_back_a_few_at_a_time(store) -> None:
    _root, db = store
    compaction.full_vacuum(db)
    with closing(sqlite3.connect(str(db), isolation_level=None)) as c:
        for i in range(40):
            c.execute("INSERT INTO atomic_facts (fact_id, memory_id, profile_id, content, embedding) "
                      "VALUES (?, 'm', 'default', 'x', ?)", (f"g{i:03d}", bytes(3000)))
        c.execute("DELETE FROM atomic_facts WHERE fact_id LIKE 'g%'")
        free = c.execute("PRAGMA freelist_count").fetchone()[0]
        assert free > 20
        assert compaction.incremental_vacuum(c, pages=10) == 10
        assert c.execute("PRAGMA freelist_count").fetchone()[0] == free - 10


def test_a_store_not_in_incremental_mode_returns_nothing_from_the_small_step(store) -> None:
    _root, db = store
    with closing(sqlite3.connect(str(db), isolation_level=None)) as c:
        assert compaction.incremental_vacuum(c) == 0


def test_the_rewrite_refuses_without_disk_room_and_changes_nothing(store, monkeypatch) -> None:
    _root, db = store
    before = db.read_bytes()
    monkeypatch.setattr(compaction.shutil, "disk_usage", lambda _p: type("U", (), {"free": 1024})())
    with pytest.raises(compaction.CompactionError, match="not enough free disk space"):
        compaction.full_vacuum(db)
    assert db.read_bytes() == before


def test_the_rewrite_refuses_while_a_model_switch_is_running(store, monkeypatch) -> None:
    _root, db = store
    monkeypatch.setattr("superlocalmemory.storage.vector_parity.reindex_in_progress", lambda _c: True)
    with pytest.raises(compaction.CompactionError, match="model switch"):
        compaction.full_vacuum(db)


def test_a_rewrite_that_renumbers_rows_is_undone_from_the_safety_copy(store, monkeypatch) -> None:
    _root, db = store
    before = _rowids(db)
    calls = {"n": 0}
    real = compaction.rowid_map

    def renumbering(conn, *a, **k):
        calls["n"] += 1
        got = real(conn, *a, **k)
        if calls["n"] == 1:
            return got
        conn.execute("DELETE FROM atomic_facts WHERE fact_id = 'f059'")  # damage the rewritten file for real
        return {k: v + 1 for k, v in got.items()}

    monkeypatch.setattr(compaction, "rowid_map", renumbering)
    with pytest.raises(compaction.CompactionError, match="renumbered"):
        compaction.full_vacuum(db)
    assert _rowids(db) == before  # the original file is back
    assert not db.with_name(db.name + ".pre-vacuum").exists()


def test_this_sqlite_keeps_rowids_when_it_rewrites_a_table_without_an_integer_primary_key(tmp_path) -> None:
    """The documented caveat; if a future SQLite renumbers, this fails before the full-text index can."""
    path = tmp_path / "t.db"
    with closing(sqlite3.connect(str(path), isolation_level=None)) as c:
        c.execute("CREATE TABLE t (k TEXT PRIMARY KEY, v BLOB)")
        for i in range(200):
            c.execute("INSERT INTO t VALUES (?, ?)", (f"k{i:04d}", bytes(500)))
        c.execute("DELETE FROM t WHERE rowid % 3 = 0")
        before = {k: r for r, k in c.execute("SELECT rowid, k FROM t")}
        c.execute("VACUUM")
        assert {k: r for r, k in c.execute("SELECT rowid, k FROM t")} == before


def test_the_size_command_prints_a_table_json_and_advice(store, capsys) -> None:
    root, db = store
    assert compaction_cmd.cmd_db_size(Namespace(data_root=root, json=True)) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["tables"] and out["advice"] and "slm db vacuum" in out["advice"]
    assert compaction_cmd.cmd_db_size(Namespace(data_root=root, json=False)) == 0
    text = capsys.readouterr().out
    assert "atomic_facts" in text and "slm db vacuum" in text


def test_the_vacuum_command_wants_slm_stopped_and_a_yes(store, monkeypatch, capsys) -> None:
    root, db = store
    monkeypatch.setattr(compaction_cmd, "_daemon_alive", lambda: True)
    before = db.read_bytes()
    assert compaction_cmd.cmd_db_vacuum(Namespace(data_root=root, yes=True, json=False)) == 1
    assert "Stop it first" in capsys.readouterr().err and db.read_bytes() == before
    monkeypatch.setattr(compaction_cmd, "_daemon_alive", lambda: False)
    assert compaction_cmd.cmd_db_vacuum(Namespace(data_root=root, yes=False, json=True)) == 2  # no --yes, not a tty
    assert db.read_bytes() == before
    capsys.readouterr()
    assert compaction_cmd.cmd_db_vacuum(Namespace(data_root=root, yes=True, json=True)) == 0
    out = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert out["space_returns"] == "incremental" and out["saved_bytes"] > 0


class _Scheduler:
    from superlocalmemory.core.maintenance_scheduler import MaintenanceScheduler as _M

    _ESCALATE_AFTER = _M._ESCALATE_AFTER
    _record_step = _M._record_step
    failing_steps = _M.failing_steps
    _incremental_vacuum_pass = _M._incremental_vacuum_pass
    _INCREMENTAL_VACUUM_PAGES = 10

    def __init__(self, db) -> None:
        self._db = db


def _free(path) -> int:
    with closing(sqlite3.connect(str(path))) as c:
        return c.execute("PRAGMA freelist_count").fetchone()[0]


def test_the_maintenance_cycle_returns_free_pages_only_after_the_one_time_rewrite(store) -> None:
    from superlocalmemory.storage.database import DatabaseManager

    _root, db = store
    sched = _Scheduler(DatabaseManager(db))
    before = _free(db)
    sched._incremental_vacuum_pass()
    assert _free(db) == before and sched.failing_steps() == {}  # not incremental yet: nothing happens
    compaction.full_vacuum(db)
    with closing(sqlite3.connect(str(db), isolation_level=None)) as c:
        for i in range(40):
            c.execute("INSERT INTO atomic_facts (fact_id, memory_id, profile_id, content, embedding) "
                      "VALUES (?, 'm', 'default', 'x', ?)", (f"h{i:03d}", bytes(3000)))
        c.execute("DELETE FROM atomic_facts WHERE fact_id LIKE 'h%'")
    free = _free(db)
    assert free > 20
    sched._incremental_vacuum_pass()
    assert _free(db) == free - 10 and sched.failing_steps() == {}


def test_the_doctor_row_reports_space_and_warns_only_when_it_is_worth_the_trouble(store, monkeypatch) -> None:
    from superlocalmemory.cli import doctor_storage

    _root, db = store
    status, detail, fix = doctor_storage.space_finding(db)
    assert status == "PASS" and "could be returned" in detail and "space returns none" in detail and fix == ""
    monkeypatch.setattr(doctor_storage, "WARN_BYTES", 1)
    monkeypatch.setattr(doctor_storage, "WARN_SHARE", 0.0)
    status, _detail, fix = doctor_storage.space_finding(db)
    assert status == "WARN" and "slm db vacuum" in fix


def test_the_doctor_row_says_how_far_the_vector_move_has_got(store) -> None:
    from superlocalmemory.cli import doctor_storage
    from superlocalmemory.storage import fact_vectors_move as mv

    _root, db = store
    conn = sqlite3.connect(str(db), isolation_level=None)
    try:
        for i in range(3):
            conn.execute("INSERT INTO atomic_facts (fact_id, memory_id, profile_id, content, embedding) "
                         "VALUES (?, 'm', 'default', 'c', ?)", (f"v{i}", bytes(64)))
        assert "still being moved" in doctor_storage.space_finding(db)[1]
        mv.run(conn)
    finally:
        conn.close()
    assert "in their own table" in doctor_storage.space_finding(db)[1]
