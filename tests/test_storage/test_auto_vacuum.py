"""The one-time rewrite runs by itself at daemon start, only when nothing else has the store (plan 4.2.37, 5.2)."""

from __future__ import annotations

import sqlite3
import time
from contextlib import closing
from pathlib import Path

import pytest

from superlocalmemory.storage import compaction


def _store(path: Path, *, incremental: bool = False, rows: int = 400) -> Path:
    db = path / "memory.db"
    with closing(sqlite3.connect(db)) as conn:
        if incremental:
            conn.execute("PRAGMA auto_vacuum = INCREMENTAL")
        conn.execute("PRAGMA journal_mode = WAL")
        conn.execute("CREATE TABLE atomic_facts (fact_id TEXT PRIMARY KEY, content TEXT)")
        conn.executemany("INSERT INTO atomic_facts VALUES (?, ?)",
                         [(f"f{i}", "x" * 4000) for i in range(rows)])
        conn.commit()
    return db


def _mode(db: Path) -> int:
    with closing(sqlite3.connect(db)) as conn:
        return conn.execute("PRAGMA auto_vacuum").fetchone()[0]


def test_a_store_that_cannot_give_space_back_is_rewritten_once(tmp_path: Path) -> None:
    db = _store(tmp_path)

    first = compaction.auto_full_vacuum(db)
    second = compaction.auto_full_vacuum(db)

    assert first["ran"] is True
    assert _mode(db) == 2
    assert second == {"ran": False, "reason": "not needed"}


def test_it_never_waits_for_a_program_that_has_the_store_open(tmp_path: Path) -> None:
    db = _store(tmp_path)
    with closing(sqlite3.connect(db)) as other:
        other.execute("SELECT count(*) FROM atomic_facts").fetchone()
        started = time.monotonic()

        report = compaction.auto_full_vacuum(db)

        assert time.monotonic() - started < 5
    assert report["ran"] is False
    assert "open" in report["reason"]
    assert _mode(db) == 0


def test_it_can_be_switched_off(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    db = _store(tmp_path)
    monkeypatch.setenv("SLM_AUTO_VACUUM", "0")

    assert compaction.auto_full_vacuum(db) == {"ran": False, "reason": "switched off"}
    assert _mode(db) == 0


def test_a_rewritten_store_is_rewritten_again_only_when_most_of_it_is_empty(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    db = _store(tmp_path, incremental=True)
    monkeypatch.setattr(compaction, "AUTO_RECLAIM_FLOOR_BYTES", 256 * 1024)
    assert compaction.auto_full_vacuum(db)["ran"] is False

    with closing(sqlite3.connect(db)) as conn:
        conn.execute("DELETE FROM atomic_facts WHERE rowid % 4 != 0")
        conn.commit()

    assert compaction.auto_full_vacuum(db)["ran"] is True


def test_without_disk_room_it_says_so_and_changes_nothing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    db = _store(tmp_path)
    monkeypatch.setattr(compaction, "disk_check", lambda _p: (False, 1, 2))

    report = compaction.auto_full_vacuum(db)

    assert report["ran"] is False
    assert "disk" in report["reason"]
    assert _mode(db) == 0


def test_a_file_that_is_not_a_store_never_stops_the_daemon(tmp_path: Path) -> None:
    broken = tmp_path / "memory.db"
    broken.write_bytes(b"not a database" * 100)

    assert compaction.auto_full_vacuum(broken)["ran"] is False
    assert compaction.auto_full_vacuum(tmp_path / "missing.db") == {"ran": False, "reason": "no store"}
