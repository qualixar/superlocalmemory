# Copyright (c) 2026 Varun Pratap Bhardwaj / Qualixar
# Licensed under AGPL-3.0-or-later - see LICENSE file

"""Slimming old ``tool_events`` text without moving what the miners learn.

Every row stays. After ``tool_events_slim_days`` (30 at ``standard``) a non-Skill
row loses its ``input_summary``, and its ``output_summary`` too unless it sits in a
Skill row's trace window, the ``TRACE_WINDOW`` rows after it in the same
profile, session and project: the skill miner reads exactly those rows' output
(``learning/skill_metrics.execution_windows``). Skill rows and ``metadata`` are
never touched (``metadata`` seeds the spool dedup in ``hook_event_writer``).

The proof is the one the ruling asks for: the same old history, mined once
untouched and once slimmed, must produce identical assertions, skill-health
entries and post-session candidates.
"""

from __future__ import annotations

import shutil
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from superlocalmemory.evolution.triggers import PostSessionTrigger
from superlocalmemory.learning import skill_performance_miner
from superlocalmemory.learning.assertion_miner import AssertionMiner
from superlocalmemory.learning.skill_health import skill_health
from superlocalmemory.learning.skill_performance_miner import (
    TRACE_WINDOW,
    SkillPerformanceMiner,
)
from superlocalmemory.storage.schema_v347 import _ASSERTIONS_DDL, _TOOL_EVENTS_DDL
from superlocalmemory.storage.tool_events_slim import slim_tool_events

OLD = datetime.now(timezone.utc) - timedelta(days=60)
P1, P2 = "/work/one", "/work/two"
LONG = "x" * 400
SKILL_IN = '{"skill": "tdd"}'
META_DEDUP = '{"event_id": "abc"}'


class _Rows:
    """Append events in id order; each is one second after the last."""

    def __init__(self) -> None:
        self.rows: list[tuple] = []
        self._tick = 0

    def add(self, session, project, tool, event_type="complete", output="",
            inp=LONG, meta=META_DEDUP, when=None, profile="default") -> None:
        stamp = when or OLD + timedelta(seconds=self._tick)
        self._tick += 1
        self.rows.append((session, profile, project, tool, event_type, inp, output, 0, meta,
                          stamp.strftime("%Y-%m-%d %H:%M:%S")))

    def skill(self, session, project, name="tdd", **kw) -> None:
        self.add(session, project, "Skill", inp=f'{{"skill": "{name}"}}',
                 output='{"ok": true}', **kw)


def _history() -> _Rows:
    r = _Rows()
    # S1/P1: error Bash at trace position 10 (inside), another at 11 (outside), while
    # a second project's rows (S1/P2, with errors) interleave between every row.
    r.skill("S1", P1)
    r.add("S1", P2, "Bash", output="error: other project")
    r.add("S1", P1, "Edit", output="edited")
    for _ in range(8):
        r.add("S1", P1, "Bash", output="ok")
        r.add("S1", P2, "Bash", output="failed: other project")
    r.add("S1", P1, "Bash", output="error: position ten")
    r.add("S1", P2, "Read", output="more of the other project " + LONG)
    r.add("S1", P1, "Bash", output="error: position eleven")
    for _ in range(3):
        r.add("S1", P1, "Read", output="plain " + LONG)
    # A second Skill row cuts the first one's window; the error after it belongs to it.
    r.skill("S1", P1)
    r.add("S1", P1, "Bash", output="command not found: foo")
    r.skill("S1", P1, name="review")
    r.add("S1", P1, "Bash", output="permission denied")
    r.add("S1", P1, "Write", output="written")
    for _ in range(12):
        r.add("S1", P1, "Read", output="tail " + LONG)
    # S2: NULL project_path, error at position 10.
    r.skill("S2", None)
    r.add("S2", None, "Edit", output="edited")
    for _ in range(8):
        r.add("S2", None, "Bash", output="fine")
    r.add("S2", None, "Bash", output="error: null project, position ten")
    r.add("S2", None, "Bash", output="error: null project, position eleven")
    for _ in range(12):
        r.add("S2", None, "Read", output="tail " + LONG)
    # S3/P1: five more tdd invocations, each with an error in its first three rows.
    for _ in range(5):
        r.skill("S3", P1)
        r.add("S3", P1, "Bash", output="error: boom " + LONG)
        r.add("S3", P1, "Edit", output="edited")
        for _ in range(9):
            r.add("S3", P1, "Read", output="between " + LONG)
    # A different profile in the same session id: never in anyone's window.
    r.skill("S1", P1, profile="other")
    r.add("S1", P1, "Bash", output="error: another profile", profile="other")
    for _ in range(12):
        r.add("S1", P1, "Read", output="tail " + LONG, profile="other")
    # Recent history is not touched.
    recent = datetime.now(timezone.utc) - timedelta(days=2)
    r.add("S4", P1, "Bash", output="recent output " + LONG, when=recent)
    return r


def _build(path: Path) -> Path:
    conn = sqlite3.connect(path)
    conn.executescript(_TOOL_EVENTS_DDL + _ASSERTIONS_DDL)
    conn.executemany(
        "INSERT INTO tool_events (session_id,profile_id,project_path,tool_name,event_type,"
        "input_summary,output_summary,duration_ms,metadata,created_at) VALUES (?,?,?,?,?,?,?,?,?,?)",
        _history().rows)
    conn.commit()
    conn.close()
    return path


def _factory(path: Path):
    @contextmanager
    def opener():
        conn = sqlite3.connect(path, timeout=10)
        conn.row_factory = sqlite3.Row
        try:
            yield conn
            conn.commit()
        finally:
            conn.close()
    return opener


def _what_the_miners_learn(path: Path) -> dict:
    SkillPerformanceMiner(path).mine()
    AssertionMiner(path).mine()
    conn = sqlite3.connect(path)
    assertions = conn.execute(
        "SELECT id,profile_id,project_path,trigger_condition,action,category,confidence,"
        "evidence_count,reinforcement_count,contradiction_count,source "
        "FROM behavioral_assertions ORDER BY id").fetchall()
    conn.close()
    health = skill_health(str(path), "default", None, False)["skills"]
    candidates = [PostSessionTrigger(path).scan("S3")]
    return {"assertions": assertions, "health": health, "candidates": candidates}


def _compare(tmp_path: Path, **slim_args) -> tuple[bool, dict, dict]:
    base = _build(tmp_path / "base.db")
    before = tmp_path / "before.db"
    after = tmp_path / "after.db"
    shutil.copy(base, before)
    shutil.copy(base, after)
    slim_tool_events(_factory(after), slim_days=30, **slim_args)
    left, right = _what_the_miners_learn(before), _what_the_miners_learn(after)
    return left == right, left, right


def _rows(path: Path) -> list[sqlite3.Row]:
    conn = sqlite3.connect(path)
    conn.row_factory = sqlite3.Row
    found = conn.execute("SELECT * FROM tool_events ORDER BY id").fetchall()
    conn.close()
    return found


@pytest.fixture(autouse=True)
def _no_host_memory_pressure(monkeypatch):
    """``PostSessionTrigger.scan`` returns nothing while the HOST is short of memory, which four busy test
    workers can cause; what this module compares is what the miners learn, not the machine's memory."""
    monkeypatch.setattr("superlocalmemory.evolution.triggers._check_memory_pressure", lambda: False)


class TestTheMinersLearnTheSameThing:
    def test_the_fixture_gives_the_miners_something_to_learn(self, tmp_path) -> None:
        _, learned, _ = _compare(tmp_path)
        categories = {row[5] for row in learned["assertions"]}
        assert "skill_performance" in categories
        assert learned["health"], "skill health has entries"
        assert learned["candidates"][0], "the post-session trigger produces a candidate"

    def test_identical_after_slimming(self, tmp_path) -> None:
        same, left, right = _compare(tmp_path)
        assert left["assertions"] == right["assertions"]
        assert left["health"] == right["health"]
        assert left["candidates"] == right["candidates"]
        assert same

    def test_a_window_one_row_short_changes_what_the_miner_learns(self, tmp_path) -> None:
        """Mutation: ``:w`` = 9 protects positions 1..9 and loses the error at 10."""
        same, _, _ = _compare(tmp_path, window=TRACE_WINDOW - 1)
        assert not same

    def test_emptying_every_non_skill_row_changes_it_too(self, tmp_path) -> None:
        """The plain rule the ruling rejected: nothing protected."""
        same, _, _ = _compare(tmp_path, window=0)
        assert not same

    def test_the_window_comes_from_the_miner_not_from_a_literal(
            self, tmp_path, monkeypatch) -> None:
        monkeypatch.setattr(skill_performance_miner, "TRACE_WINDOW", 3)
        path = _build(tmp_path / "w3.db")
        slim_tool_events(_factory(path), slim_days=30)
        rows = _rows(path)
        position = {}
        for row in rows:
            if row["profile_id"] == "default" and row["session_id"] == "S2":
                position[row["id"]] = row
        outputs = [r["output_summary"] for r in position.values()]
        assert outputs[1] == "edited"          # position 1, protected
        assert outputs[3] == "fine"            # position 3, protected
        assert outputs[4] == ""                # position 4, outside a window of 3


class TestWhatIsEmptied:
    @pytest.fixture()
    def slimmed(self, tmp_path):
        before = _build(tmp_path / "before.db")
        after = tmp_path / "after.db"
        shutil.copy(before, after)
        changed = slim_tool_events(_factory(after), slim_days=30)
        return _rows(before), _rows(after), changed, after

    def test_no_row_is_removed_or_moved(self, slimmed) -> None:
        before, after, _, _ = slimmed
        assert [r["id"] for r in before] == [r["id"] for r in after]
        for old, new in zip(before, after):
            for column in ("session_id", "profile_id", "project_path", "tool_name",
                           "event_type", "duration_ms", "created_at"):
                assert old[column] == new[column]

    def test_skill_rows_and_every_metadata_are_byte_identical(self, slimmed) -> None:
        before, after, _, _ = slimmed
        for old, new in zip(before, after):
            assert old["metadata"] == new["metadata"]
            if old["tool_name"] == "Skill":
                assert tuple(old) == tuple(new)

    def test_old_text_bytes_fall(self, slimmed) -> None:
        before, after, changed, _ = slimmed

        def size(rows):
            return sum(len(r["input_summary"]) + len(r["output_summary"]) for r in rows)
        assert size(after) < size(before) / 2
        assert changed > 0

    def test_position_ten_is_kept_and_position_eleven_is_emptied(self, slimmed) -> None:
        _, after, _, _ = slimmed
        s1 = [r for r in after if r["session_id"] == "S1" and r["project_path"] == P1
              and r["profile_id"] == "default"]
        by_output = {r["output_summary"] for r in s1}
        assert "error: position ten" in by_output
        assert "error: position eleven" not in by_output
        s2 = [r["output_summary"] for r in after if r["session_id"] == "S2"]
        assert "error: null project, position ten" in s2
        assert "error: null project, position eleven" not in s2

    def test_a_second_projects_rows_do_not_use_up_the_first_ones_window(
            self, slimmed) -> None:
        _, after, _, _ = slimmed
        other = [r["output_summary"] for r in after
                 if r["project_path"] == P2 and r["session_id"] == "S1"]
        assert other and set(other) == {""}

    def test_rows_inside_a_cut_window_keep_their_output(self, slimmed) -> None:
        _, after, _, _ = slimmed
        kept = {r["output_summary"] for r in after}
        assert {"command not found: foo", "permission denied"} <= kept

    def test_input_is_emptied_everywhere_old_except_skill_rows(self, slimmed) -> None:
        _, after, _, _ = slimmed
        for row in after:
            if row["session_id"] == "S4":
                continue
            if row["tool_name"] == "Skill":
                assert row["input_summary"].startswith('{"skill"')
            else:
                assert row["input_summary"] == ""

    def test_recent_rows_are_untouched(self, slimmed) -> None:
        before, after, _, _ = slimmed
        recent_before = [tuple(r) for r in before if r["session_id"] == "S4"]
        recent_after = [tuple(r) for r in after if r["session_id"] == "S4"]
        assert recent_before == recent_after and recent_after


class TestHowItRuns:
    def test_a_second_run_changes_nothing(self, tmp_path) -> None:
        path = _build(tmp_path / "a.db")
        assert slim_tool_events(_factory(path), slim_days=30) > 0
        snapshot = [tuple(r) for r in _rows(path)]
        assert slim_tool_events(_factory(path), slim_days=30) == 0
        assert [tuple(r) for r in _rows(path)] == snapshot

    def test_full_never_slims(self, tmp_path) -> None:
        path = _build(tmp_path / "a.db")
        snapshot = [tuple(r) for r in _rows(path)]
        assert slim_tool_events(_factory(path), slim_days=0) == 0
        assert [tuple(r) for r in _rows(path)] == snapshot

    def test_small_chunks_give_the_same_result_in_many_transactions(self, tmp_path) -> None:
        one = _build(tmp_path / "one.db")
        many = tmp_path / "many.db"
        shutil.copy(one, many)
        slim_tool_events(_factory(one), slim_days=30)
        opened = {"n": 0}
        inner = _factory(many)

        @contextmanager
        def counting():
            opened["n"] += 1
            with inner() as conn:
                yield conn
        slim_tool_events(counting, slim_days=30, chunk_rows=7)
        assert [tuple(r) for r in _rows(many)] == [tuple(r) for r in _rows(one)]
        assert opened["n"] > 5

    def test_a_chunk_that_never_advances_ends_the_run(self) -> None:
        """A connection that answers every chunk query with the same id (a mock, a
        broken cursor) must not loop forever: the last id has to move forward."""
        import threading
        from unittest.mock import MagicMock

        conn = MagicMock()
        conn.execute.return_value.fetchone.return_value = (1,)
        conn.execute.return_value.fetchall.return_value = [(1, 1)]
        conn.execute.return_value.__iter__.return_value = iter(())

        @contextmanager
        def opener():
            yield conn

        out: dict = {}

        def run() -> None:
            out["changed"] = slim_tool_events(opener, slim_days=30)

        worker = threading.Thread(target=run, daemon=True)
        worker.start()
        worker.join(5)
        assert not worker.is_alive(), "slim_tool_events never returned"
        assert out["changed"] <= 1

    def test_the_scheduler_with_a_spec_only_db_returns(self) -> None:
        """The shape that hung ``test_run_calls_compile_core_blocks``: a
        ``MagicMock(spec=DatabaseManager)`` whose every call answers truthy."""
        import threading
        from unittest.mock import MagicMock

        from superlocalmemory.storage.database import DatabaseManager
        from superlocalmemory.storage.tool_events_slim import slim_tool_events_for_db

        db = MagicMock(spec=DatabaseManager)
        def run() -> None:
            try:  # the scheduler records a failed step; here only "it returned" matters
                slim_tool_events_for_db(db)
            except Exception:  # noqa: BLE001
                pass

        worker = threading.Thread(target=run, daemon=True)
        worker.start()
        worker.join(5)
        assert not worker.is_alive(), "slim_tool_events_for_db never returned"

    def test_the_window_scan_runs_on_the_reader_not_the_writer(self, tmp_path) -> None:
        """F5-3: the whole-table window query must not run under the writer lock."""
        path = _build(tmp_path / "a.db")
        writer_sql: list[str] = []
        reader_sql: list[str] = []
        inner = _factory(path)

        def tracing(log):
            @contextmanager
            def opener():
                with inner() as conn:
                    conn.set_trace_callback(log.append)
                    yield conn
            return opener

        changed = slim_tool_events(tracing(writer_sql), slim_days=30,
                                   open_reader=tracing(reader_sql))
        assert changed > 0
        assert any("PARTITION BY" in sql for sql in reader_sql)
        assert not any("PARTITION BY" in sql for sql in writer_sql)
        assert any(sql.lstrip().upper().startswith("UPDATE") for sql in writer_sql)

    def test_the_writer_opens_only_for_a_batch_with_something_to_change(self, tmp_path) -> None:
        """F5-4: a re-run (or a store with nothing old) must not open, so not commit,
        and so not bump the write generation that invalidates the recall cache."""
        path = _build(tmp_path / "a.db")
        entered = {"n": 0}
        inner = _factory(path)

        @contextmanager
        def counting():
            entered["n"] += 1
            with inner() as conn:
                yield conn

        assert slim_tool_events(counting, slim_days=30, open_reader=inner) > 0
        first = entered["n"]
        assert first >= 1
        assert slim_tool_events(counting, slim_days=30, open_reader=inner) == 0
        assert entered["n"] == first

    def test_a_rerun_through_the_store_does_not_bump_the_write_generation(
            self, tmp_path, monkeypatch) -> None:
        from superlocalmemory.storage import write_generation
        from superlocalmemory.storage.tool_events_slim import slim_tool_events_for_db

        db = TestTheMaintenanceCycleRunsIt()._store(tmp_path, monkeypatch, "standard")
        assert slim_tool_events_for_db(db) > 0
        settled = write_generation.current()
        assert slim_tool_events_for_db(db) == 0
        assert write_generation.current() == settled

    def test_a_missing_table_is_a_no_op(self, tmp_path) -> None:
        path = tmp_path / "empty.db"
        sqlite3.connect(path).close()
        assert slim_tool_events(_factory(path), slim_days=30) == 0


class TestTheMaintenanceCycleRunsIt:
    """The retention pass of ``core/maintenance_scheduler`` calls the slimmer, at the
    level this store's own config.json names."""

    class _Scheduler:
        from superlocalmemory.core.maintenance_scheduler import MaintenanceScheduler

        _ESCALATE_AFTER = MaintenanceScheduler._ESCALATE_AFTER
        _record_step = MaintenanceScheduler._record_step
        failing_steps = MaintenanceScheduler.failing_steps
        _diagnostics_retention_pass = MaintenanceScheduler._diagnostics_retention_pass

        def __init__(self, db) -> None:
            self._db = db

    def _store(self, tmp_path: Path, monkeypatch, level: str):
        import json

        from superlocalmemory.storage import schema
        from superlocalmemory.storage.database import DatabaseManager

        monkeypatch.delenv("SLM_DIAGNOSTICS_LEVEL", raising=False)
        monkeypatch.delenv("SLM_DIAGNOSTICS_TOOL_EVENTS_SLIM_DAYS", raising=False)
        (tmp_path / "config.json").write_text(json.dumps({"diagnostics": {"level": level}}))
        db = DatabaseManager(tmp_path / "memory.db")
        db.initialize(schema)
        with db.raw_connection() as conn:
            conn.executescript(_TOOL_EVENTS_DDL)
            conn.executemany(
                "INSERT INTO tool_events (session_id,profile_id,project_path,tool_name,"
                "event_type,input_summary,output_summary,duration_ms,metadata,created_at) "
                "VALUES (?,?,?,?,?,?,?,?,?,?)", _history().rows)
        return db

    def _text_bytes(self, db) -> int:
        with db.raw_connection() as conn:
            return conn.execute(
                "SELECT SUM(LENGTH(input_summary)+LENGTH(output_summary)) FROM tool_events"
            ).fetchone()[0]

    def test_standard_slims_on_the_cycle(self, tmp_path, monkeypatch) -> None:
        db = self._store(tmp_path, monkeypatch, "standard")
        before = self._text_bytes(db)
        self._Scheduler(db)._diagnostics_retention_pass()
        assert self._text_bytes(db) < before / 2

    def test_full_leaves_every_byte(self, tmp_path, monkeypatch) -> None:
        db = self._store(tmp_path, monkeypatch, "full")
        before = self._text_bytes(db)
        self._Scheduler(db)._diagnostics_retention_pass()
        assert self._text_bytes(db) == before
