"""Mining reads first and writes once, under the writer lock (plan 4.2.37, WP-5 (b)).

The miners wrote to memory.db without the process write lock, and ``AssertionMiner`` kept SQLite's write
transaction open while it went on mining, so a ``remember`` arriving then had to wait for it.
"""

from __future__ import annotations

import json
import sqlite3
from contextlib import closing
from datetime import timedelta
from pathlib import Path

from superlocalmemory.core.bgworker.jobs import mining
from superlocalmemory.learning.assertion_miner import AssertionMiner
from superlocalmemory.storage.write_lock import get_write_lock
from tests.test_learning.test_mining_is_idempotent_and_scoped import (  # noqa: F401 - db is a fixture
    T0,
    _assertions,
    _event,
    _workflow_store,
    db,
)


def test_nothing_holds_the_store_while_the_miner_reads(db: Path, monkeypatch) -> None:  # noqa: F811
    _workflow_store(db)
    blocked: list = []
    real = AssertionMiner._mine_temporal_patterns

    def probe(self, conn, profile_id):
        with closing(sqlite3.connect(db, timeout=0, isolation_level=None)) as other:
            try:
                other.execute("BEGIN IMMEDIATE")
                other.execute("ROLLBACK")
            except sqlite3.OperationalError as exc:
                blocked.append(str(exc))
        return real(self, conn, profile_id)

    monkeypatch.setattr(AssertionMiner, "_mine_temporal_patterns", probe)

    result = AssertionMiner(db).mine("default")

    assert result["created"] > 0 and "error" not in result
    assert blocked == []


def test_the_worker_and_the_daemon_arrive_at_the_same_rules(db: Path, tmp_path: Path) -> None:  # noqa: F811
    _workflow_store(db)
    with closing(sqlite3.connect(db)) as conn:
        for s in range(8):
            conn.execute(
                "INSERT INTO tool_events (session_id, profile_id, project_path, tool_name, event_type,"
                " input_summary, created_at) VALUES (?, 'default', '/atlas', 'Skill', 'invoke', ?, ?)",
                (f"atlas-{s % 4}", json.dumps({"skill": "review" if s % 2 else "test"}),
                 (T0 + timedelta(hours=s, minutes=9)).isoformat()))
        conn.commit()
    twin = tmp_path / "twin.db"
    with closing(sqlite3.connect(db)) as src, closing(sqlite3.connect(twin)) as dst:
        src.backup(dst)

    mining.run_here(str(db), "default")
    in_daemon = _assertions(db)
    assert in_daemon

    for family in (mining.ASSERTIONS, mining.SKILLS):
        payload = json.loads(json.dumps(family.compute({"db_path": str(twin), "profile_id": "default"})))
        family.validate(payload)
        family.apply(_Db(twin), payload, None)

    assert _assertions(twin) == in_daemon


def test_computing_writes_nothing(db: Path) -> None:  # noqa: F811
    _workflow_store(db)
    for family in (mining.ASSERTIONS, mining.SKILLS):
        family.compute({"db_path": str(db), "profile_id": "default"})
    assert _assertions(db) == {}


def test_applying_takes_the_writer_lock(db: Path, monkeypatch) -> None:  # noqa: F811
    _workflow_store(db)
    payload = json.loads(json.dumps(mining.ASSERTIONS.compute({"db_path": str(db), "profile_id": "default"})))
    seen: list = []
    real = AssertionMiner.store

    def spy(self, conn, profile_id, rows):
        seen.append(get_write_lock(db)._is_owned())
        return real(self, conn, profile_id, rows)

    monkeypatch.setattr(AssertionMiner, "store", spy)
    mining.ASSERTIONS.apply(_Db(db), payload, None)

    assert seen == [True]


class _Db:
    def __init__(self, path: Path) -> None:
        self.db_path = path
