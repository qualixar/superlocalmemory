# Copyright (c) 2026 Varun Pratap Bhardwaj / Qualixar
# Licensed under AGPL-3.0-or-later - see LICENSE file
"""Two maintenance steps that held the write lock for seconds (measured 12 Dec 2026) do only the work needed."""

from __future__ import annotations

import sqlite3

import pytest

from superlocalmemory.core.lifecycle_state import reconcile_profile_lifecycle
from superlocalmemory.storage import retention_policy as rp


@pytest.fixture()
def lifecycle_db():
    conn = sqlite3.connect(":memory:")
    conn.row_factory = sqlite3.Row
    conn.executescript(
        "CREATE TABLE atomic_facts(fact_id TEXT PRIMARY KEY, profile_id TEXT NOT NULL, lifecycle TEXT NOT NULL);"
        "CREATE TABLE fact_retention(fact_id TEXT PRIMARY KEY, profile_id TEXT NOT NULL, lifecycle_zone TEXT);"
        "CREATE TABLE touched(fact_id TEXT);"
        "CREATE TRIGGER t AFTER UPDATE OF lifecycle ON atomic_facts BEGIN "
        "INSERT INTO touched VALUES (NEW.fact_id); END;")
    conn.executemany("INSERT INTO atomic_facts VALUES (?,?,?)", [
        ("same", "p", "active"), ("drift", "p", "active"), ("gone", "p", "archived"),
        ("other", "q", "active"), ("imported", "p", "archived")])
    conn.executemany("INSERT INTO fact_retention VALUES (?,?,?)", [
        ("same", "p", "active"), ("drift", "p", "warm"), ("gone", "p", "forgotten"), ("other", "q", "cold")])
    return conn


def _state(conn) -> dict[str, str]:
    return {r[0]: r[1] for r in conn.execute("SELECT fact_id, lifecycle FROM atomic_facts")}


def test_reconcile_writes_only_the_rows_that_differ(lifecycle_db) -> None:
    changed = reconcile_profile_lifecycle(lifecycle_db, "p")
    assert changed == 1
    assert _state(lifecycle_db) == {"same": "active", "drift": "warm", "gone": "archived",
                                    "other": "active", "imported": "archived"}
    assert [r[0] for r in lifecycle_db.execute("SELECT fact_id FROM touched")] == ["drift"]


def test_reconcile_with_nothing_to_repair_writes_nothing(lifecycle_db) -> None:
    reconcile_profile_lifecycle(lifecycle_db, "p")
    lifecycle_db.execute("DELETE FROM touched")
    assert reconcile_profile_lifecycle(lifecycle_db, "p") == 0
    assert lifecycle_db.execute("SELECT count(*) FROM touched").fetchone()[0] == 0


def _cap_policy(cap: int) -> rp.RetentionPolicy:
    return rp.RetentionPolicy(table="log", kind=rp.RetentionKind.CAP_PER_KEY, key_column="object_id",
                              cap_per_key=cap, timestamp_column="at", reason="test")


def _log(not_null: bool) -> sqlite3.Connection:
    conn = sqlite3.connect(":memory:")
    null = "NOT NULL" if not_null else ""
    conn.execute(f"CREATE TABLE log(object_id TEXT {null}, at INTEGER NOT NULL)")
    conn.executemany("INSERT INTO log VALUES (?,?)",
                     [("a", i) for i in range(5)] + [("b", i) for i in range(2)] + [("c", 0)])
    if not not_null:
        conn.executemany("INSERT INTO log VALUES (?,?)", [(None, i) for i in range(4)])
    return conn


def _rows(conn) -> list:
    return sorted((str(a), b) for a, b in conn.execute("SELECT object_id, at FROM log"))


def test_the_cap_keeps_the_newest_rows_of_each_key() -> None:
    conn = _log(not_null=True)
    assert rp.apply_policy(conn, _cap_policy(2), limit=100) == 3
    assert _rows(conn) == [("a", 3), ("a", 4), ("b", 0), ("b", 1), ("c", 0)]


def test_a_nullable_key_is_still_capped_like_any_other() -> None:
    conn = _log(not_null=False)
    assert rp.apply_policy(conn, _cap_policy(2), limit=100) == 5
    assert _rows(conn) == [("None", 2), ("None", 3), ("a", 3), ("a", 4), ("b", 0), ("b", 1), ("c", 0)]


def test_dry_run_counts_the_same_rows() -> None:
    conn = _log(not_null=True)
    assert rp.apply_policy(conn, _cap_policy(2), dry_run=True) == 3
