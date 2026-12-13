# Copyright (c) 2026 Varun Pratap Bhardwaj / Qualixar
# Licensed under AGPL-3.0-or-later - see LICENSE file
"""External audit M6: the storage gate must fail when a person's saved text is blanked, even though every
extracted fact is still intact."""

from __future__ import annotations

import shutil
import sys
from pathlib import Path

from tests.test_diagnostics._lineage_store import open_store, seed

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts" / "bench"))
import g6_storage as gate  # noqa: E402


def _pair(tmp_path: Path) -> tuple[Path, Path, list[str]]:
    source = tmp_path / "before.db"
    db = open_store(source)
    seed(db)
    with db.raw_connection() as conn:
        conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
        columns = [r[1] for r in conn.execute("PRAGMA table_info(atomic_facts)") if r[1] not in gate.VECTORS]
    after = tmp_path / "after.db"
    shutil.copy(source, after)
    return source, after, columns


def test_an_untouched_copy_loses_nothing(tmp_path: Path) -> None:
    source, after, columns = _pair(tmp_path)
    assert gate.losses(gate.row_diff(source, after, columns)) == []


def test_blanked_saved_text_is_a_loss(tmp_path: Path) -> None:
    import sqlite3

    source, after, columns = _pair(tmp_path)
    conn = sqlite3.connect(after)
    conn.execute("UPDATE memories SET content = '' WHERE memory_id = 'm1'")
    conn.commit()
    conn.close()
    assert gate.losses(gate.row_diff(source, after, columns)) == ["saved memories: 0 removed, 1 altered"]
    assert gate.fingerprint(source, columns)["memories"] != gate.fingerprint(after, columns)["memories"]
