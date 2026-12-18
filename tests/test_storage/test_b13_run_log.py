# Copyright (c) 2026 Varun Pratap Bhardwaj / Qualixar
# Licensed under AGPL-3.0-or-later - see LICENSE file
"""4.2.42 gate maths B13: agent-run logs are a kind of their own and are never injected."""

from __future__ import annotations

import sqlite3

from superlocalmemory.storage.memory_kinds import (
    ASSIGNABLE_KINDS,
    MemoryKind,
    parse_assignable_kind,
    parse_kind,
)
from superlocalmemory.storage.migrations import M088_run_log_kind as m088
from superlocalmemory.storage.models import AtomicFact, FactType, MemoryRecord
from tests.test_core.test_coverage_backfill import _db

PID = "default"
LOG = ("[CODEX CLI run @ 2026-12-01 10:00 UTC provider=x] Topic: render the reel | "
       "cwd=/nonexistent/Documents/slm — Findings: it worked.")


def _save(db, text, kind="episodic"):
    mid = db.store_memory(MemoryRecord(profile_id=PID, content=text))
    f = AtomicFact(profile_id=PID, memory_id=mid, content=text, fact_type=FactType.EPISODIC)
    f.memory_kind, f.memory_kind_source = kind, "caller"
    return db.store_fact(f)


def _conn(db):
    c = sqlite3.connect(str(db.db_path))
    c.row_factory = sqlite3.Row
    return c


def _snapshot(conn):
    return [tuple(r) for r in conn.execute(
        "SELECT fact_id, memory_kind, memory_kind_source, memory_kind_confidence, "
        "memory_kind_recipe, memory_kind_at FROM atomic_facts ORDER BY fact_id")]


def test_run_log_is_a_kind_only_an_explicit_write_sets():
    assert MemoryKind.RUN_LOG.value == "run_log" and parse_kind("run_log") is MemoryKind.RUN_LOG
    assert parse_kind("run-log") is MemoryKind.RUN_LOG


def test_classifier_never_returns_run_log():
    assert MemoryKind.RUN_LOG not in ASSIGNABLE_KINDS
    assert parse_assignable_kind("run_log") is None
    assert parse_assignable_kind("rule") is MemoryKind.RULE


def test_migration_up_marks_all_matches(tmp_path):
    db = _db(tmp_path / "m.db")
    a, b = _save(db, LOG), _save(db, LOG + " second run")
    keep = _save(db, "Varun prefers prose.", "opinion")
    c = _conn(db)
    assert m088.count_matches(c) == 2
    assert m088.up(c) == 2
    kinds = {r[0]: r[1] for r in c.execute("SELECT fact_id, memory_kind FROM atomic_facts")}
    assert kinds[a] == kinds[b] == "run_log" and kinds[keep] == "opinion"
    assert m088.verify(c)


def test_migration_twice_no_change(tmp_path):
    db = _db(tmp_path / "m.db")
    _save(db, LOG)
    c = _conn(db)
    m088.up(c)
    after_first = _snapshot(c)
    assert m088.up(c) == 0
    assert _snapshot(c) == after_first


def test_migration_down_restores_byte_equal(tmp_path):
    db = _db(tmp_path / "m.db")
    _save(db, LOG)
    _save(db, "Varun prefers prose.", "opinion")
    c = _conn(db)
    before = _snapshot(c)
    meta_before = [tuple(r) for r in c.execute("SELECT memory_id, metadata_json FROM memories")]
    m088.up(c)
    assert _snapshot(c) != before
    assert m088.down(c) == 1
    assert _snapshot(c) == before
    assert [tuple(r) for r in c.execute("SELECT memory_id, metadata_json FROM memories")] == meta_before


def test_run_log_never_injected(tmp_path):
    from superlocalmemory.core.block_sources import source_filter
    db = _db(tmp_path / "m.db")
    _save(db, "Plain note about the render.")
    log = _save(db, "Log line about the render.", "run_log")
    sql, params = source_filter(db)
    rows = db.execute("SELECT f.fact_id FROM atomic_facts f WHERE f.profile_id=?" + sql,
                      (PID, *params))
    assert log not in {r["fact_id"] for r in rows} and len(rows) == 1
