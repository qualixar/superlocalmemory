# Copyright (c) 2026 Varun Pratap Bhardwaj / Qualixar
# Licensed under AGPL-3.0-or-later - see LICENSE file
"""WP-8: going back to 4.2.36 after the vectors were moved out of atomic_facts.

4.2.36 does not read ``fact_vectors``, so `prepare-downgrade` must refuse while any memory keeps its vector
only there, `slm db restore-inline-vectors` must put them back (and hold the sweeper off), and then the
downgrade is allowed. The check reads the DATA, not a migration log, so there is nothing to forget to reset.
"""

from __future__ import annotations

import json
import sqlite3
from argparse import Namespace

import pytest

import superlocalmemory.storage._schema_version as sv
from superlocalmemory.cli import upgrade_cmd
from superlocalmemory.storage import _snapshot_manifest as sm
from superlocalmemory.storage import fact_vectors_move as mv
from superlocalmemory.storage import upgrade_restore as ur
from superlocalmemory.storage._restore_types import DowngradeRefusedError

from ._upgrade_store import current_store

TARGET = 85  # what 4.2.36 stamps


@pytest.fixture()
def store(tmp_path, monkeypatch):
    learning_db, memory_db = current_store(tmp_path)
    (tmp_path / ".last_version").write_text("4.2.37", encoding="utf-8")
    monkeypatch.setattr(sm, "package_version", lambda: "4.2.37")
    monkeypatch.setattr(sv, "_detect_all_installs", lambda: [])
    conn = sqlite3.connect(str(memory_db), isolation_level=None)
    for i in range(5):
        conn.execute(
            "INSERT INTO atomic_facts (fact_id, memory_id, profile_id, content, embedding, fisher_mean) "
            "VALUES (?, 'm', 'default', 'c', ?, ?)", (f"f{i}", bytes([i]) * 32, bytes([i + 9]) * 32))
    conn.close()
    return tmp_path, learning_db, memory_db


def _prepare(root, learning_db, memory_db):
    return ur.prepare_downgrade(target_schema=TARGET, requested_by="test", data_root=root,
                                memory_db=memory_db, learning_db=learning_db)


def _move_all(memory_db) -> None:
    conn = sqlite3.connect(str(memory_db), isolation_level=None)
    try:
        assert mv.run(conn)["complete"] == 1
    finally:
        conn.close()


def test_a_downgrade_is_allowed_while_nothing_has_been_moved(store) -> None:
    root, learning_db, memory_db = store
    assert mv.moved_out(memory_db) == 0
    assert _prepare(root, learning_db, memory_db).as_dict()


def test_a_downgrade_is_refused_after_the_move_and_the_message_names_the_way_back(store) -> None:
    root, learning_db, memory_db = store
    _move_all(memory_db)
    assert mv.moved_out(memory_db) == 5
    with pytest.raises(DowngradeRefusedError, match=r"restore-inline-vectors"):
        _prepare(root, learning_db, memory_db)
    assert sv.read_schema_version(memory_db) == sv.SUPPORTED_SCHEMA_VERSION  # nothing was stamped


def test_the_restore_command_puts_the_vectors_back_holds_the_sweeper_and_unblocks_the_downgrade(store, capsys) -> None:
    root, learning_db, memory_db = store
    _move_all(memory_db)
    rc = upgrade_cmd.cmd_db_restore_inline_vectors(Namespace(data_root=root, yes=True, json=True))
    out = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert rc == 0 and out["restored"] is True and out["remaining"] == 0 and out["facts"] == 5
    assert mv.held(root) and mv.moved_out(memory_db) == 0
    assert _prepare(root, learning_db, memory_db).as_dict()
    conn = sqlite3.connect(str(memory_db))
    assert conn.execute("SELECT COUNT(*) FROM atomic_facts WHERE embedding IS NOT NULL").fetchone()[0] == 5
    conn.close()


def test_cancelling_the_prepared_downgrade_lets_the_sweeper_resume(store) -> None:
    root, learning_db, memory_db = store
    mv.hold(root)
    _prepare(root, learning_db, memory_db)
    assert ur.cancel_downgrade(root) is True
    assert not mv.held(root)


def test_the_restore_command_asks_before_it_acts(store, capsys) -> None:
    root, _learning_db, memory_db = store
    _move_all(memory_db)
    rc = upgrade_cmd.cmd_db_restore_inline_vectors(Namespace(data_root=root, yes=False, json=True))
    assert rc == 2 and mv.moved_out(memory_db) == 5 and not mv.held(root)
    capsys.readouterr()
