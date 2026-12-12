# Copyright (c) 2026 Varun Pratap Bhardwaj / Qualixar
# Licensed under AGPL-3.0-or-later - see LICENSE file
"""WP-8: a model switch on a store whose vectors live in fact_vectors.

The switch swaps the live columns with their twins by RENAME COLUMN. After the background move the
columns are fact_vectors', so the same machinery must work there, and the triggers that SQLite rewrites
on a rename (the mirror triggers name fact_vectors.embedding) must still point at the live column.
"""

# ruff: noqa: E402 (imports follow pytest.importorskip so the module skips without the dependency)

from __future__ import annotations

import json
import sqlite3
import time

import pytest

sqlite_vec = pytest.importorskip("sqlite_vec")

from tests.helpers.env_capabilities import NO_VECTOR_SEARCH_REASON, vector_search_available

pytestmark = pytest.mark.skipif(not vector_search_available(), reason=NO_VECTOR_SEARCH_REASON)

from superlocalmemory.core import embedding_reindex as er
from superlocalmemory.core import embedding_reindex_steps as steps
from superlocalmemory.storage import embedding_canonical_slots as slots
from superlocalmemory.storage import embedding_spaces as sp
from superlocalmemory.storage import fact_vectors
from superlocalmemory.storage import fact_vectors_move as mv
from superlocalmemory.storage.migrations import M086_fact_vectors as M086

from .test_embedding_reindex_units import FakeEmbedder, _run, _target, store  # noqa: F401  (fixture)

N = 20


def _open(db_path):
    return sqlite3.connect(str(db_path), isolation_level=None)


@pytest.fixture()
def split_store(store):  # noqa: F811
    root, db_path = store
    conn = _open(db_path)
    try:
        M086.apply(conn)
        assert mv.run(conn, limit=7)["complete"] == 1
    finally:
        conn.close()
    return root, db_path


def _counts(db_path, length):
    conn = _open(db_path)
    try:
        count = "SELECT COUNT(*) FROM fact_vectors WHERE length({}) = ?"
        side = conn.execute(count.format("embedding"), (length,)).fetchone()[0]
        twin = conn.execute(count.format("embedding_next"), (length,)).fetchone()[0]
        inline = conn.execute("SELECT COUNT(*) FROM atomic_facts WHERE embedding IS NOT NULL").fetchone()[0]
        return side, twin, inline
    finally:
        conn.close()


def test_the_layout_is_told_apart_before_during_and_after_the_move(store) -> None:  # noqa: F811
    _root, db_path = store
    conn = _open(db_path)
    try:
        assert slots.layout(conn) == "inline"  # no side table yet
        M086.apply(conn)
        assert slots.layout(conn) == "inline"  # mirror triggers only; nothing moved out
        mv.run(conn, limit=5, max_chunks=1)
        assert slots.layout(conn) == "mixed"
        mv.run(conn, limit=5)
        assert slots.layout(conn) == "side"
    finally:
        conn.close()


def test_a_switch_on_a_split_store_lands_the_new_vectors_in_fact_vectors(split_store, monkeypatch) -> None:
    root, db_path = split_store
    assert _counts(db_path, 32) == (N, 0, 0)  # 8-d float32 = 32 bytes, all on the side, none inline
    view = _run(root, db_path, {"new-model": FakeEmbedder(4, "new")}, monkeypatch)
    assert view["state"] == "activated", view
    side_new, twin_old, inline = _counts(db_path, 16)  # 4-d = 16 bytes
    assert side_new == N, "every live vector is the new model's"
    conn = _open(db_path)
    try:
        old_twins = conn.execute("SELECT COUNT(*) FROM fact_vectors WHERE length(embedding_next) = 32")
        assert old_twins.fetchone()[0] == N
        assert inline == 0, "the hot table stayed slim"
        got = fact_vectors.get_many(conn, [f"f{i:03d}" for i in range(N)], ["embedding"])
        assert all(len(v["embedding"]) == 16 for v in got.values())
        assert sp.vec_dimension(conn, "fact_embeddings") == 4
        changed = conn.execute("SELECT COUNT(DISTINCT fact_id) FROM fact_search_changes WHERE what = 'v'")
        assert changed.fetchone()[0] == N
    finally:
        conn.close()


def test_the_mirror_triggers_still_write_the_live_column_after_the_switch(split_store, monkeypatch) -> None:
    root, db_path = split_store
    _run(root, db_path, {"new-model": FakeEmbedder(4, "new")}, monkeypatch)
    conn = _open(db_path)
    try:
        sql = conn.execute(
            "SELECT sql FROM sqlite_master WHERE name = 'trg_fact_vectors_mirror_embedding'").fetchone()[0]
        assert "embedding_next" not in sql
        conn.execute("UPDATE atomic_facts SET embedding = ? WHERE fact_id = 'f003'", (b"\x01" * 16,))
        row = conn.execute("SELECT embedding, embedding_next FROM fact_vectors WHERE fact_id = 'f003'").fetchone()
        # the live column took the write; the twin kept the old vector
        assert row[0] == b"\x01" * 16 and len(row[1]) == 32
    finally:
        conn.close()


def test_a_second_switch_clears_the_replaced_vectors_from_fact_vectors(split_store, monkeypatch) -> None:
    root, db_path = split_store
    _run(root, db_path, {"new-model": FakeEmbedder(4, "new")}, monkeypatch)
    monkeypatch.setattr(steps, "build_embedder", lambda cfg: FakeEmbedder(6, "third"))
    runner = er.ReindexRunner(db_path=db_path, data_root=root)
    runner.request_switch(_target("third-model", 6))
    runner.start()
    try:
        deadline = time.monotonic() + 30
        while time.monotonic() < deadline:
            conn = _open(db_path)
            try:
                job = runner.status()["job"]
                stats = conn.execute(f"SELECT stats FROM {sp.JOBS} ORDER BY job_id DESC LIMIT 1").fetchone()[0]
                if job["state"] == "activated" and json.loads(stats).get("clear") == "done":
                    break
            finally:
                conn.close()
            time.sleep(0.05)
    finally:
        runner.stop()
    conn = _open(db_path)
    try:
        assert conn.execute("SELECT COUNT(*) FROM fact_vectors WHERE embedding_next IS NOT NULL "
                            "OR fisher_mean_next IS NOT NULL").fetchone()[0] == 0
        assert conn.execute("SELECT COUNT(*) FROM fact_vectors WHERE length(embedding) = 24").fetchone()[0] == N  # 6-d
    finally:
        conn.close()


def _vectors(conn) -> dict:
    got = fact_vectors.get_many(conn, [r[0] for r in conn.execute("SELECT fact_id FROM atomic_facts")],
                                ["embedding", "fisher_mean"])
    return {k: (v["embedding"], v["fisher_mean"]) for k, v in got.items()}


def test_a_switch_on_a_half_moved_store_finishes_the_move_and_loses_nothing(store) -> None:  # noqa: F811
    _root, db_path = store
    conn = _open(db_path)
    try:
        M086.apply(conn)
        mv.run(conn, limit=5, max_chunks=1)
        assert slots.layout(conn) == "mixed"
        before = _vectors(conn)
        slots.ensure_next_columns(conn)
        assert slots.layout(conn) == "side"
        assert _vectors(conn) == before and len(before) == N
    finally:
        conn.close()


def test_a_switch_is_refused_while_vectors_are_being_put_back_for_a_downgrade(store) -> None:  # noqa: F811
    root, db_path = store
    conn = _open(db_path)
    try:
        M086.apply(conn)
        mv.run(conn, limit=5, max_chunks=1)
        mv.hold(db_path.parent)
        before = _vectors(conn)
        with pytest.raises(fact_vectors.SplitStoreSwitchError, match="downgrade"):
            slots.ensure_next_columns(conn)
        assert _vectors(conn) == before
    finally:
        conn.close()


class _SavesDuringTheSwitch(FakeEmbedder):
    """The new model's embedder, with one memory saved the ordinary way while it is working."""

    def __init__(self, db_path) -> None:
        super().__init__(4, "new")
        self.db_path, self.saved = db_path, False

    def _save_one(self) -> None:
        if self.saved:
            return
        self.saved = True
        conn = _open(self.db_path)
        try:
            columns = [r[1] for r in conn.execute("PRAGMA table_info(atomic_facts)")]
            row = dict(zip(columns, conn.execute("SELECT * FROM atomic_facts LIMIT 1").fetchone(), strict=True))
            row.update(fact_id="saved-mid-switch", content="saved while the model was being switched",
                       embedding=b"\x02" * 32, fisher_mean=b"\x03" * 32, fisher_variance=b"\x04" * 32)
            for twin in ("embedding_next", "fisher_mean_next", "fisher_variance_next"):
                if twin in row:
                    row[twin] = None
            conn.execute(f"INSERT INTO atomic_facts ({', '.join(row)}) VALUES ({', '.join('?' for _ in row)})",
                         tuple(row.values()))
        finally:
            conn.close()

    def embed_batch(self, texts, *args, **kwargs):
        self._save_one()
        return super().embed_batch(texts, *args, **kwargs)

    def embed(self, text, *args, **kwargs):
        self._save_one()
        return super().embed(text, *args, **kwargs)


def test_a_save_during_the_switch_does_not_fail_it(split_store, monkeypatch) -> None:
    root, db_path = split_store
    embedder = _SavesDuringTheSwitch(db_path)
    view = _run(root, db_path, {"new-model": embedder}, monkeypatch)
    assert embedder.saved, "the save must have happened while the job ran"
    assert view["state"] == "activated", view
    conn = _open(db_path)
    try:
        got = fact_vectors.get_many(conn, ["saved-mid-switch"], ["embedding"])["saved-mid-switch"]
        assert len(got["embedding"]) == 16, "the memory saved mid-switch holds the new model's vector"
        assert conn.execute("SELECT count(*) FROM atomic_facts WHERE embedding IS NOT NULL").fetchone()[0] == 0
    finally:
        conn.close()


def test_the_move_stands_down_while_a_model_switch_is_running(store, monkeypatch) -> None:  # noqa: F811
    _root, db_path = store
    conn = _open(db_path)
    try:
        M086.apply(conn)
        mv.ensure_guards(conn)
        monkeypatch.setattr("superlocalmemory.storage.vector_parity.reindex_in_progress", lambda c: True)
        with pytest.raises(mv.MoveError, match="model switch"):
            mv.move_chunk(conn)
        with pytest.raises(mv.MoveError, match="model switch"):
            mv.restore_chunk(conn)
        assert mv.status(conn)["inline"] == N
    finally:
        conn.close()


class _SavesAndErasesDuringTheBulkPass(_SavesDuringTheSwitch):
    """Saves a memory once staging has started, then erases every memory that had already been moved."""

    def __init__(self, db_path) -> None:
        super().__init__(db_path)
        self.calls = 0

    def _save_one(self) -> None:
        self.calls += 1
        if self.calls < 2 or self.saved:  # the first call is the probe, before anything is staged
            return
        super()._save_one()
        conn = _open(self.db_path)
        try:
            conn.execute("DELETE FROM atomic_facts WHERE fact_id <> 'saved-mid-switch'")
        finally:
            conn.close()


def test_erasing_the_moved_memories_mid_switch_leaves_no_old_vector_live(split_store, monkeypatch) -> None:
    root, db_path = split_store
    embedder = _SavesAndErasesDuringTheBulkPass(db_path)
    view = _run(root, db_path, {"new-model": embedder}, monkeypatch)
    assert embedder.saved
    conn = _open(db_path)
    try:
        got = fact_vectors.get_many(conn, ["saved-mid-switch"], ["embedding"])["saved-mid-switch"]
        if view["state"] == "activated":
            assert len(got["embedding"]) == 16, "the live index is the new model's, so the fact must be too"
        else:
            assert len(got["embedding"]) == 32, "a job that did not finish leaves the old vector in place"
        assert view["state"] == "activated", view
    finally:
        conn.close()


def test_twins_an_older_version_staged_inline_are_carried_to_the_side(store) -> None:  # noqa: F811
    _root, db_path = store
    conn = _open(db_path)
    try:
        M086.apply(conn)
        for column in ("embedding_next",):
            have = {r[1] for r in conn.execute("PRAGMA table_info(atomic_facts)")}
            if column not in have:
                conn.execute(f"ALTER TABLE atomic_facts ADD COLUMN {column} BLOB")
        conn.execute("UPDATE atomic_facts SET embedding_next = ? WHERE fact_id = 'f001'", (b"\x07" * 16,))
        slots.ensure_next_columns(conn)
        row = conn.execute("SELECT embedding_next FROM fact_vectors WHERE fact_id = 'f001'").fetchone()
        assert row[0] == b"\x07" * 16
        assert conn.execute("SELECT count(*) FROM atomic_facts WHERE embedding_next IS NOT NULL").fetchone()[0] == 0
    finally:
        conn.close()
