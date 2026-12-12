# Copyright (c) 2026 Varun Pratap Bhardwaj / Qualixar
# Licensed under AGPL-3.0-or-later - see LICENSE file

"""Repair undo records expire, and an undone run's skip set survives the expiry.

``entity_link_repair_undo`` was 150 MB on one store and ``integrity_repair_undo``
29 MB, with no expiry. They are rollback snapshots: after 14 days at ``standard``
(90 at ``full``) the rows go, a named refusal replaces the undo, and the backup
taken before the repair is the way back.

One reader of those rows is not a rollback: ``touched_ids`` reads the undo
payloads of *undone* runs as the set of items a person undid, which the next
health repair must not re-apply (``core/health_repairs.undone_items``). Plain
expiry would empty that set, so the ids (and only the ids) of an undone run move
to ``entity_link_repair_touched`` first. That table carries ``profile_id`` so a
profile erasure and a profile delete remove it too.
"""

from __future__ import annotations

import json
import sqlite3
from datetime import UTC, datetime, timedelta

import pytest

from superlocalmemory.storage import entity_link_repair_apply as ela
from superlocalmemory.storage import integrity_receipts as receipts
from superlocalmemory.storage.integrity_repair import Repair, UndoExpired
from tests.test_core.test_wp19_native_repair_undo import engine  # noqa: F401 (fixture)
from tests.test_storage.test_entity_link_repair import _build, _state

NOW = datetime(2026, 12, 12, 12, 0, tzinfo=UTC)


def _age(path, run_id: str, days: float) -> None:
    conn = sqlite3.connect(path)
    conn.execute(f"UPDATE {ela.RUNS} SET created_at = ? WHERE run_id = ?",
                 ((NOW - timedelta(days=days)).isoformat(), run_id))
    conn.commit()
    conn.close()


def _rows(path, sql: str, params: tuple = ()) -> list:
    conn = sqlite3.connect(path)
    try:
        return conn.execute(sql, params).fetchall()
    finally:
        conn.close()


def _expire(path, days: int) -> int:
    conn = sqlite3.connect(path)
    try:
        deleted = ela.expire_undo(conn, days, now=NOW)
        conn.commit()
        return deleted
    finally:
        conn.close()


def _undo_rows(path, run_id: str) -> int:
    return _rows(path, f"SELECT COUNT(*) FROM {ela.UNDO} WHERE run_id = ?", (run_id,))[0][0]


def _touched(path, run_id: str) -> set[str]:
    return {r[0] for r in _rows(path, "SELECT item_id FROM entity_link_repair_touched "
                                      "WHERE run_id = ?", (run_id,))}


@pytest.fixture
def db(tmp_path):
    return _build(tmp_path / "memory.db")


class TestAnUndoneRunKeepsItsSkipSet:
    def test_the_ids_survive_the_expiry_and_the_next_repair_leaves_them_alone(
            self, engine) -> None:  # noqa: F811
        """(a) The WP-6b proof: ['f1','f2'] before expiry, [] after, with no copy."""
        from superlocalmemory.core.health_repairs import (
            repair_action,
            undo_action,
            undone_items,
        )
        db = engine._db
        fixed = repair_action(engine, "entity-links", dry_run=False)
        undo_action(engine, fixed["run_id"])
        native = db.execute("SELECT native_run_id FROM memory_health_repairs "
                            "WHERE run_id=?", (fixed["run_id"],))[0]["native_run_id"]
        before = ela.touched_ids(db.execute, [native])
        assert {"f_pg", "e_users"} <= before and before == undone_items(db, "entity-links")
        # An undone run keeps its rows until the clock says so; age it, then expire.
        _age(db.db_path, native, 15)
        state = _state(db.db_path)
        assert _expire(db.db_path, 14) > 0
        assert _undo_rows(db.db_path, native) == 0
        assert ela.touched_ids(db.execute, [native]) == before
        assert undone_items(db, "entity-links") == before
        assert repair_action(engine, "entity-links", dry_run=True)["found"] == 0
        assert repair_action(engine, "entity-links", dry_run=False)["fixed"] == 0
        assert _state(db.db_path) == state

    def test_a_run_undone_before_this_version_is_copied_at_expiry(self, engine) -> None:  # noqa: F811
        """The fallback: a store whose undo ran before the touched table existed."""
        from superlocalmemory.core.health_repairs import repair_action, undo_action
        db = engine._db
        fixed = repair_action(engine, "entity-links", dry_run=False)
        undo_action(engine, fixed["run_id"])
        native = db.execute("SELECT native_run_id FROM memory_health_repairs "
                            "WHERE run_id=?", (fixed["run_id"],))[0]["native_run_id"]
        want = ela.touched_ids(db.execute, [native])
        db.execute("DELETE FROM entity_link_repair_touched")  # what 4.2.36 never wrote
        assert ela.touched_ids(db.execute, [native]) == want  # read from the payloads
        _age(db.db_path, native, 20)
        _expire(db.db_path, 14)
        assert _undo_rows(db.db_path, native) == 0
        assert ela.touched_ids(db.execute, [native]) == want

    def test_undoing_copies_the_ids_at_once(self, db) -> None:
        run = ela.apply(db.db_path)["run_id"]
        assert _touched(db.db_path, run) == set()
        ela.undo(db.db_path, run)
        assert {"f_pg", "e_users"} <= _touched(db.db_path, run)
        profiles = _rows(db.db_path, "SELECT DISTINCT profile_id FROM entity_link_repair_touched")
        assert profiles == [("default",)]


class TestEntityExpiry:
    def test_a_run_not_undone_loses_its_undo_and_is_refused(self, db) -> None:
        """(b)"""
        run = ela.apply(db.db_path)["run_id"]
        _age(db.db_path, run, 15)
        runs_before = _rows(db.db_path, f"SELECT run_id, created_at, undone_at FROM {ela.RUNS}")
        assert _expire(db.db_path, 14) > 0
        assert _undo_rows(db.db_path, run) == 0
        summary = json.loads(_rows(db.db_path, f"SELECT summary_json FROM {ela.RUNS}")[0][0])
        assert summary["undo_expired_at"] == NOW.isoformat()
        assert _rows(db.db_path, f"SELECT run_id, created_at, undone_at FROM {ela.RUNS}") \
            == runs_before
        state = _state(db.db_path)
        with pytest.raises(ela.UndoRefused, match=f"expired on 2026-12-12.*{ela.BACKUP_LABEL}"):
            ela.undo(db.db_path, run)
        assert _state(db.db_path) == state
        assert _rows(db.db_path, f"SELECT undone_at FROM {ela.RUNS}") == [(None,)]

    def test_a_younger_run_is_untouched_and_full_keeps_ninety_days(self, db) -> None:
        run = ela.apply(db.db_path)["run_id"]
        _age(db.db_path, run, 13)
        rows = _undo_rows(db.db_path, run)
        assert _expire(db.db_path, 14) == 0 and _undo_rows(db.db_path, run) == rows
        _age(db.db_path, run, 15)
        assert _expire(db.db_path, 90) == 0 and _undo_rows(db.db_path, run) == rows
        _age(db.db_path, run, 91)
        assert _expire(db.db_path, 90) == rows

    def test_the_boundary_run_is_kept(self, db) -> None:
        run = ela.apply(db.db_path)["run_id"]
        _age(db.db_path, run, 14)
        assert _expire(db.db_path, 14) == 0 and _undo_rows(db.db_path, run) > 0

    def test_zero_days_means_never(self, db) -> None:
        run = ela.apply(db.db_path)["run_id"]
        _age(db.db_path, run, 4000)
        assert _expire(db.db_path, 0) == 0 and _undo_rows(db.db_path, run) > 0

    def test_a_second_pass_changes_nothing(self, db) -> None:
        """(d)"""
        first = ela.apply(db.db_path)["run_id"]
        ela.undo(db.db_path, first)
        _age(db.db_path, first, 20)
        assert _expire(db.db_path, 14) > 0
        stamp = _rows(db.db_path, f"SELECT summary_json FROM {ela.RUNS}")
        counted = _touched(db.db_path, first)
        later = NOW + timedelta(days=3)
        conn = sqlite3.connect(db.db_path)
        assert ela.expire_undo(conn, 14, now=later) == 0
        conn.commit()
        conn.close()
        assert _rows(db.db_path, f"SELECT summary_json FROM {ela.RUNS}") == stamp
        assert _touched(db.db_path, first) == counted

    def test_an_undo_before_the_expiry_still_restores_everything(self, db) -> None:
        before = _state(db.db_path)
        run = ela.apply(db.db_path)["run_id"]
        _age(db.db_path, run, 13)
        _expire(db.db_path, 14)
        ela.undo(db.db_path, run)
        assert _state(db.db_path) == before

    def test_a_store_that_never_repaired_has_nothing_to_expire(self, tmp_path) -> None:
        path = tmp_path / "bare.db"
        conn = sqlite3.connect(path)
        assert ela.expire_undo(conn, 14, now=NOW) == 0
        conn.close()


def _integrity_store(tmp_path, *, status: str = "finished", days: float = 15):
    path = tmp_path / "integrity.db"
    conn = sqlite3.connect(path)
    conn.executescript("CREATE TABLE victims (id INTEGER PRIMARY KEY, body TEXT);")
    conn.executemany("INSERT INTO victims VALUES (?, ?)", [(1, "one"), (2, "two")])
    receipts.ensure_tables(conn)
    receipts.start_run(conn, "run1")
    row = conn.execute("SELECT id, body FROM victims WHERE id = 2").fetchone()
    receipts.keep_row(conn, "run1", "victims", receipts.row_json(["id", "body"], row))
    conn.execute("DELETE FROM victims WHERE id = 2")
    receipts.finish_run(conn, "run1", status, {"done": {"victims": 1}})
    conn.execute("UPDATE integrity_repair_runs SET finished_at = ? WHERE run_id = 'run1'",
                 ((NOW - timedelta(days=days)).timestamp(),))
    conn.commit()
    conn.close()
    return path


def _integrity_expire(path, days: int) -> int:
    conn = sqlite3.connect(path)
    try:
        deleted = receipts.expire_undo(conn, days, now=NOW)
        conn.commit()
        return deleted
    finally:
        conn.close()


class TestIntegrityExpiry:
    def test_a_finished_run_loses_its_copies_keeps_its_receipt_and_is_refused(self, tmp_path):
        """(c)"""
        path = _integrity_store(tmp_path)
        conn = sqlite3.connect(path)
        receipts.receipt(conn, "run1", "remove_orphans", "victims", "no parent",
                         {"rows": 1}, {"rows": 0}, undoable=True)
        conn.commit()
        conn.close()
        assert _integrity_expire(path, 14) == 1
        assert _rows(path, "SELECT COUNT(*) FROM integrity_repair_undo") == [(0,)]
        assert _rows(path, "SELECT COUNT(*) FROM integrity_repair_receipts") == [(1,)]
        with pytest.raises(UndoExpired, match="expired on 2026-12-12"):
            Repair(path).undo("run1")
        assert _rows(path, "SELECT status FROM integrity_repair_runs") == [("finished",)]
        assert _rows(path, "SELECT COUNT(*) FROM victims") == [(1,)]

    def test_a_running_run_is_never_expired(self, tmp_path) -> None:
        path = _integrity_store(tmp_path, status="running", days=400)
        assert _rows(path, "SELECT status FROM integrity_repair_runs") == [("running",)]
        assert _integrity_expire(path, 14) == 0
        assert _rows(path, "SELECT COUNT(*) FROM integrity_repair_undo") == [(1,)]

    def test_every_finished_state_expires(self, tmp_path) -> None:
        for status in ("finished", "stopped", "failed", "undone"):
            folder = tmp_path / status
            folder.mkdir()
            assert _integrity_expire(_integrity_store(folder, status=status), 14) == 1, status

    def test_an_undo_before_the_expiry_restores_the_row_byte_for_byte(self, tmp_path) -> None:
        path = _integrity_store(tmp_path, days=13)
        assert _integrity_expire(path, 14) == 0
        assert Repair(path).undo("run1") == {"victims": 1}
        assert _rows(path, "SELECT id, body FROM victims ORDER BY id") == [(1, "one"), (2, "two")]
        assert _rows(path, "SELECT status FROM integrity_repair_runs") == [("undone",)]

    def test_a_second_pass_deletes_nothing_and_keeps_the_first_date(self, tmp_path) -> None:
        path = _integrity_store(tmp_path)
        assert _integrity_expire(path, 14) == 1
        first = _rows(path, "SELECT summary_json FROM integrity_repair_runs")
        conn = sqlite3.connect(path)
        assert receipts.expire_undo(conn, 14, now=NOW + timedelta(days=5)) == 0
        conn.commit()
        conn.close()
        assert _rows(path, "SELECT summary_json FROM integrity_repair_runs") == first

    def test_zero_days_means_never(self, tmp_path) -> None:
        path = _integrity_store(tmp_path, days=4000)
        assert _integrity_expire(path, 0) == 0

    def test_a_store_without_the_tables_has_nothing_to_expire(self, tmp_path) -> None:
        conn = sqlite3.connect(tmp_path / "bare.db")
        assert receipts.expire_undo(conn, 14, now=NOW) == 0
        conn.close()


class TestErasureReachesTheCopiedIds:
    def _two_profiles(self, path) -> None:
        conn = sqlite3.connect(path)
        for statement in ela._DDL.split(";"):
            if statement.strip():
                conn.execute(statement)
        conn.executemany("INSERT INTO entity_link_repair_touched VALUES (?,?,?)",
                         [("r1", "A", "fa1"), ("r1", "A", "fa2"), ("r1", "B", "fb1"),
                          ("r2", "B", "fb2")])
        conn.commit()
        conn.close()

    def test_forgetting_a_profile_removes_its_ids_and_keeps_the_others(
            self, engine_with_mock_deps) -> None:
        from superlocalmemory.compliance.gdpr import GDPRCompliance

        live = engine_with_mock_deps
        db = live._db
        db.execute("INSERT OR IGNORE INTO profiles (profile_id, name) VALUES ('A', 'A')")
        self._two_profiles(db.db_path)
        counts = GDPRCompliance(db, engine=live).forget_profile("A")
        assert not counts.get("erasure_aborted"), counts
        left = _rows(db.db_path, "SELECT profile_id, item_id FROM entity_link_repair_touched "
                                 "ORDER BY item_id")
        assert left == [("B", "fb1"), ("B", "fb2")]

    def test_deleting_a_profile_removes_its_ids_and_keeps_the_others(self, tmp_path) -> None:
        from superlocalmemory.storage import profile_fold as pf

        path = tmp_path / "fold.db"
        self._two_profiles(path)
        action = pf.DECISIONS["entity_link_repair_touched"][0]
        assert action == pf.DELETE
        conn = sqlite3.connect(path)
        pf._apply(conn, "entity_link_repair_touched", action, "A", "default")
        conn.commit()
        assert [r[0] for r in conn.execute(
            "SELECT DISTINCT profile_id FROM entity_link_repair_touched")] == ["B"]
        conn.close()

    def test_an_erased_profiles_run_is_never_reapplied(self, db) -> None:
        """(e) After an erasure the run's undo rows and ids are gone, so the undo is
        empty and the skip set names nothing of the erased profile."""
        run = ela.apply(db.db_path)["run_id"]
        ela.undo(db.db_path, run)
        conn = sqlite3.connect(db.db_path)
        conn.execute(f"DELETE FROM {ela.UNDO} WHERE profile_id = 'default'")
        conn.execute("DELETE FROM entity_link_repair_touched WHERE profile_id = 'default'")
        conn.commit()
        conn.close()
        assert ela.touched_ids(db.execute, [run]) == frozenset()


class TestTheRegistryAndTheConfig:
    def test_the_undo_tables_are_pruned_by_the_expiry_functions(self) -> None:
        from superlocalmemory.storage.retention_policy import REGISTERED_POLICIES, RetentionKind

        entity = REGISTERED_POLICIES["entity_link_repair_undo"]
        assert entity.kind is RetentionKind.EXTERNAL
        assert entity.pruned_by == "storage.entity_link_repair_apply.expire_undo"
        integrity = REGISTERED_POLICIES["integrity_repair_undo"]
        assert integrity.kind is RetentionKind.EXTERNAL
        assert integrity.pruned_by == "storage.integrity_receipts.expire_undo"
        touched = REGISTERED_POLICIES["entity_link_repair_touched"]
        assert touched.kind is RetentionKind.NONE and "ids only" in touched.reason.lower()
        for policy in (entity, integrity):
            assert "backups/undo" not in policy.reason

    def test_the_undo_storage_item_is_gone(self, monkeypatch, tmp_path) -> None:
        """(f) Ruling Q2 chose rows in the store; a file option would be dead."""
        from dataclasses import fields

        from superlocalmemory.core import config as slm_config

        assert "undo_storage" not in {f.name for f in fields(slm_config.DiagnosticsConfig)}
        monkeypatch.setenv("SLM_DIAGNOSTICS_UNDO_STORAGE", "db")
        (tmp_path / "config.json").write_text(
            json.dumps({"diagnostics": {"undo_storage": "db", "undo_expiry_days": 30}}))
        cfg = slm_config.load_diagnostics_config(tmp_path)
        assert "undo_storage" not in cfg.as_dict()
        assert cfg.undo_expiry_days == 30

    def test_the_expiry_days_are_14_and_90(self, monkeypatch, tmp_path) -> None:
        from superlocalmemory.core import config as slm_config

        monkeypatch.delenv("SLM_DIAGNOSTICS_LEVEL", raising=False)
        assert slm_config.load_diagnostics_config(tmp_path).undo_expiry_days == 14
        (tmp_path / "config.json").write_text(json.dumps({"diagnostics": {"level": "full"}}))
        assert slm_config.load_diagnostics_config(tmp_path).undo_expiry_days == 90


class TestTheSchedulerRunsBothExpiries:
    class _Scheduler:
        from superlocalmemory.core.maintenance_scheduler import MaintenanceScheduler

        _ESCALATE_AFTER = MaintenanceScheduler._ESCALATE_AFTER
        _record_step = MaintenanceScheduler._record_step
        failing_steps = MaintenanceScheduler.failing_steps
        _diagnostics_retention_pass = MaintenanceScheduler._diagnostics_retention_pass

        def __init__(self, db) -> None:
            self._db = db

    def _store(self, tmp_path, monkeypatch, level: str):
        monkeypatch.delenv("SLM_DIAGNOSTICS_LEVEL", raising=False)
        monkeypatch.delenv("SLM_DIAGNOSTICS_UNDO_EXPIRY_DAYS", raising=False)
        (tmp_path / "config.json").write_text(json.dumps({"diagnostics": {"level": level}}))
        db = _build(tmp_path / "memory.db")
        run = ela.apply(db.db_path)["run_id"]
        _age_now(db.db_path, run, 20)
        conn = sqlite3.connect(db.db_path)
        receipts.ensure_tables(conn)
        receipts.start_run(conn, "ir1")
        receipts.keep_row(conn, "ir1", "profiles", json.dumps({"profile_id": "zz", "name": "zz"}))
        receipts.finish_run(conn, "ir1", "finished", {})
        conn.execute("UPDATE integrity_repair_runs SET finished_at = ?",
                     ((datetime.now(UTC) - timedelta(days=20)).timestamp(),))
        conn.commit()
        conn.close()
        return db, run

    def test_standard_expires_both_on_the_cycle(self, tmp_path, monkeypatch) -> None:
        db, run = self._store(tmp_path, monkeypatch, "standard")
        sched = self._Scheduler(db)
        sched._diagnostics_retention_pass()
        assert _undo_rows(db.db_path, run) == 0
        assert _rows(db.db_path, "SELECT COUNT(*) FROM integrity_repair_undo") == [(0,)]
        assert sched.failing_steps() == {}

    def test_full_keeps_a_twenty_day_old_record(self, tmp_path, monkeypatch) -> None:
        db, run = self._store(tmp_path, monkeypatch, "full")
        self._Scheduler(db)._diagnostics_retention_pass()
        assert _undo_rows(db.db_path, run) > 0
        assert _rows(db.db_path, "SELECT COUNT(*) FROM integrity_repair_undo") == [(1,)]


def _age_now(path, run_id: str, days: float) -> None:
    conn = sqlite3.connect(path)
    conn.execute(f"UPDATE {ela.RUNS} SET created_at = ? WHERE run_id = ?",
                 ((datetime.now(UTC) - timedelta(days=days)).isoformat(), run_id))
    conn.commit()
    conn.close()


class TestTheCommandLine:
    """(g) Both ``--undo`` paths print the refusal and exit non-zero."""

    @pytest.fixture
    def root(self, tmp_path, monkeypatch):
        monkeypatch.setenv("SLM_DATA_DIR", str(tmp_path))
        monkeypatch.setattr("superlocalmemory.cli.daemon.is_daemon_running", lambda: False)
        return tmp_path

    def _args(self, root, undo: str):
        from argparse import Namespace

        return Namespace(json=False, apply=False, undo=undo, root=str(root), batch_size=50,
                         pause_ms=0, max_seconds=30)

    def test_entity_undo_after_expiry_refuses(self, root, capsys) -> None:
        from superlocalmemory.cli.integrity_cmd import cmd_db_repair_entities

        db = _build(root / "memory.db")
        run = ela.apply(db.db_path)["run_id"]
        _age_now(db.db_path, run, 20)
        conn = sqlite3.connect(db.db_path)
        ela.expire_undo(conn, 14)
        conn.commit()
        conn.close()
        assert cmd_db_repair_entities(self._args(root, run)) == 1
        assert "expired" in capsys.readouterr().err

    def test_integrity_undo_after_expiry_refuses(self, root, capsys) -> None:
        from superlocalmemory.cli.integrity_cmd import cmd_db_repair

        path = _integrity_store(root)
        (root / "memory.db").write_bytes(path.read_bytes())
        conn = sqlite3.connect(root / "memory.db")
        receipts.expire_undo(conn, 14)
        conn.commit()
        conn.close()
        assert cmd_db_repair(self._args(root, "run1")) == 1
        assert "expired" in capsys.readouterr().err
        assert _rows(root / "memory.db", "SELECT status FROM integrity_repair_runs") \
            == [("finished",)]


def test_an_expired_native_run_is_a_named_error_on_the_health_page(engine) -> None:  # noqa: F811
    """``undo_action`` raises ValueError, which the route answers as 422 with the text,
    not a bare 500."""
    from superlocalmemory.core.health_repairs import repair_action, undo_action

    db = engine._db
    fixed = repair_action(engine, "entity-links", dry_run=False)
    native = db.execute("SELECT native_run_id FROM memory_health_repairs WHERE run_id=?",
                        (fixed["run_id"],))[0]["native_run_id"]
    _age(db.db_path, native, 20)
    _expire(db.db_path, 14)
    with pytest.raises(ValueError, match="expired"):
        undo_action(engine, fixed["run_id"])
