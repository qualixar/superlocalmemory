# Copyright (c) 2026 Varun Pratap Bhardwaj / Qualixar
# Licensed under AGPL-3.0-or-later - see LICENSE file
"""Recall uses the Lance copy only when it holds every memory, in every profile (#368).

Real sqlite-vec and real Lance: the copy is deleted, emptied, damaged (zero-byte
files, as after a power cut) and partly filled, and must end complete or unused.
"""

from __future__ import annotations

import importlib.util
import threading
from types import SimpleNamespace

import numpy as np
import pytest

from superlocalmemory.core import vector_projection_check as check
from superlocalmemory.core.backend_orchestrator import BackendOrchestrator
from superlocalmemory.retrieval.vector_store import VectorStore, VectorStoreConfig
from superlocalmemory.storage import schema as real_schema
from superlocalmemory.storage.database import DatabaseManager

pytestmark = [
    pytest.mark.native,
    pytest.mark.skipif(importlib.util.find_spec("lancedb") is None, reason="LanceDB not installed"),
]
DIM, PER_PROFILE = 16, 30
PROFILES = ("default", "work")


@pytest.fixture()
def store(tmp_path):
    db = DatabaseManager(tmp_path / "memory.db")
    db.initialize(real_schema)
    vectors = VectorStore(tmp_path / "memory.db", VectorStoreConfig(dimension=DIM))
    from superlocalmemory.storage.schema_v3411 import apply_v3411_schema

    with db.raw_connection() as conn:
        apply_v3411_schema(conn)
    if not vectors.available:
        pytest.skip("sqlite-vec cannot load here")
    rng = np.random.default_rng(1)
    with db.raw_connection() as conn:
        conn.execute("INSERT OR IGNORE INTO profiles (profile_id, name) VALUES ('work', 'work')")
        for p in PROFILES:
            conn.execute("INSERT INTO memories (memory_id, profile_id, content) VALUES (?, ?, 'x')", (p, p))
            for i in range(PER_PROFILE):
                conn.execute("INSERT INTO atomic_facts (fact_id, memory_id, profile_id, content) "
                             "VALUES (?, ?, ?, 'x')", (f"{p}{i}", p, p))
    for p in PROFILES:
        for i in range(PER_PROFILE):
            assert vectors.upsert(f"{p}{i}", p, rng.normal(size=DIM).tolist())
    with db.raw_connection() as conn:
        if conn.execute("SELECT 1 FROM sqlite_master WHERE name='projection_outbox'").fetchone():
            conn.execute("DELETE FROM projection_outbox")
    yield SimpleNamespace(db=db, vectors=vectors, root=tmp_path, rng=rng)
    db.close()


@pytest.fixture()
def start(store):
    running = []

    def _start(wait=True):
        orch = BackendOrchestrator(SimpleNamespace(
            base_dir=store.root, data_dir=store.root, embedding=SimpleNamespace(dimension=DIM),
            vector_backend="lancedb", graph_backend="sqlite", scale_engine_state="promoted"), store.db)
        orch._init_lancedb()
        if orch._lancedb is not None:
            orch._admit_vector_copy()
        running.append(orch)
        if wait and orch._vector_thread:
            orch._vector_thread.join(60)
        return orch

    yield _start
    for orch in running:
        orch.stop()


def _status(store):
    return tuple(store.db.execute("SELECT status, record_count FROM backend_status "
                                  "WHERE backend_name = 'lancedb'")[0])


def _agrees(store, backend):
    for p in PROFILES:
        for _ in range(5):
            q = store.rng.normal(size=DIM).tolist()
            want = [f for f, _ in store.vectors.search(q, 10, p)]
            got = [f for f, _ in backend.similarity_search(q, 10, profile_id=p)]
            assert got == want


def test_a_deleted_copy_is_filled_for_every_profile_before_it_is_used(store, start):
    backend = start().get_vector_backend()
    assert set(backend.fact_ids()) == {f"{p}{i}" for p in PROFILES for i in range(PER_PROFILE)}
    assert _status(store) == ("active", 60)
    _agrees(store, backend)


def test_recall_does_not_get_the_copy_while_it_is_incomplete(store, start, monkeypatch):
    go, real = threading.Event(), check.add_rows
    monkeypatch.setattr(check, "add_rows", lambda *a, **k: go.wait(30) and real(*a, **k))
    orch, attached = start(wait=False), []
    orch.when_vectors_ready(attached.append)
    assert orch.get_vector_backend() is None and attached == [] and _status(store)[0] == "rebuilding"
    go.set()
    orch._vector_thread.join(60)
    assert attached == [orch.get_vector_backend()] and attached[0] is not None


def test_a_copy_of_the_default_profile_only_is_completed(store, start):
    orch = start()
    orch._lancedb.remove_vectors([f"work{i}" for i in range(PER_PROFILE)])
    orch.stop()
    _agrees(store, start().get_vector_backend())


def test_a_complete_copy_is_used_at_once(store, start):
    start().stop()
    orch = start(wait=False)
    assert orch._vector_thread is None and orch.get_vector_backend() is not None
    seen = []
    orch.when_vectors_ready(seen.append)
    assert seen == [orch.get_vector_backend()]


@pytest.mark.parametrize("which", ["*.lance", "*.manifest"])
def test_a_damaged_copy_is_moved_aside_and_rebuilt(store, start, which):
    start().stop()
    files = list((store.root / "lance").rglob(which))
    files = [f for f in files if f.is_file()]
    assert files
    for f in files:
        f.write_bytes(b"")
    backend = start().get_vector_backend()
    assert backend is not None and _status(store) == ("active", 60)
    _agrees(store, backend)
    assert len(list(store.root.glob("lance.unreadable-*"))) == 1, "kept, not deleted"


def test_a_copy_that_cannot_be_completed_is_never_used(store, start, monkeypatch):
    monkeypatch.setattr(check, "add_rows", lambda *a, **k: (_ for _ in ()).throw(OSError("disk full")))
    assert start().get_vector_backend() is None and _status(store)[0] == "error"


def test_withheld_and_queued_memories_do_not_count_as_missing(store, start):
    start().stop()
    with store.db.raw_connection() as conn:
        conn.execute("UPDATE atomic_facts SET quarantined = 1 WHERE fact_id = 'work3'")
    held = {f"{p}{i}" for p in PROFILES for i in range(PER_PROFILE)} - {"work3", "work4"}
    assert len(check.missing_rows(store.db.db_path, held)) == 1
    store.db.execute("INSERT OR REPLACE INTO projection_outbox (fact_id, profile_id, op, enqueued_at) "
                     "VALUES ('work4', 'work', 'upsert', '2026-12-31')")
    assert check.missing_rows(store.db.db_path, held) == []


def test_doctor_reports_a_copy_that_is_not_in_use(store, monkeypatch):
    from superlocalmemory.core import component_registry as registry

    monkeypatch.setenv("SLM_DATA_DIR", str(store.root))
    assert registry.probe_lancedb().status == registry.STATUS_OK
    store.db.execute("INSERT OR REPLACE INTO backend_status (backend_name, status, record_count, "
                     "error_message) VALUES ('lancedb', 'error', 0, 'unreadable: x')")
    found = registry.probe_lancedb()
    assert found.status == registry.STATUS_DEGRADED and "unreadable" in found.detail


def test_stopping_during_a_rebuild_does_not_hang_or_activate(store, start, monkeypatch):
    orch = start(wait=False)
    orch.stop()
    assert orch.get_vector_backend() is None
