# Copyright (c) 2026 Varun Pratap Bhardwaj / Qualixar
# Licensed under AGPL-3.0-or-later - see LICENSE file
"""The findings of the external release audit of 4.2.37 (12-13 Dec 2026), each with a test that fails without
its fix."""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest

from superlocalmemory.core import graph_collapse, lineage_cleanup
from superlocalmemory.core.graph_collapse import plan_collapse
from tests.test_diagnostics._lineage_store import capture_all, open_store, seed


def _another_process_can_write(path: Path) -> bool:
    other = sqlite3.connect(str(path), timeout=0)
    try:
        other.execute("BEGIN IMMEDIATE")
        other.rollback()
        return True
    except sqlite3.OperationalError:
        return False
    finally:
        other.close()


# ---- H4 --------------------------------------------------------------------------------------------------
def _hub(n: int, m: int, name: str = "hub") -> list[tuple[str, str, str, float]]:
    into = [(f"{name}i{i}", f"{name}a{i}", name, 1.0) for i in range(n)]
    return into + [(f"{name}o{j}", name, f"{name}c{j}", 1.0) for j in range(m)]


def test_a_hub_with_many_links_each_way_is_not_multiplied() -> None:
    plan = plan_collapse(_hub(300, 300))
    assert len(plan.insert) == 0 and len(plan.delete_ids) == 0, "90,000 shortcuts for 300 edges removed"


def test_one_pass_writes_a_bounded_number_of_shortcuts_and_says_it_stopped() -> None:
    edges = [e for k in range(30) for e in _hub(14, 14, f"h{k:02d}")]  # 30 nodes of 196 shortcuts: 5,880
    plan = plan_collapse(edges)
    assert 0 < len(plan.insert) <= graph_collapse.MAX_PASS_SHORTCUTS and plan.capped
    # every node that was touched was collapsed completely: nothing half done
    assert len(plan.insert) % 196 == 0 and len(plan.delete_ids) == 14 * len(plan.insert) // 196


# ---- H6 --------------------------------------------------------------------------------------------------
def test_the_collapse_is_planned_while_no_other_process_can_write(tmp_path: Path, monkeypatch) -> None:
    from superlocalmemory.core import graph_pruner

    db = open_store(tmp_path / "memory.db")
    seed(db)
    for edge_id, source, target in (("s1", "f1", "f2"), ("s2", "f2", "f3")):
        db.execute("INSERT INTO graph_edges (edge_id,profile_id,source_id,target_id,edge_type,weight) "
                   "VALUES (?, 'default', ?, ?, 'supersedes', 1.0)", (edge_id, source, target))
    seen: list[bool] = []
    real = graph_collapse.plan_collapse

    def watch(edges, *args, **kwargs):
        seen.append(_another_process_can_write(db.db_path))
        return real(edges, *args, **kwargs)

    monkeypatch.setattr(graph_collapse, "plan_collapse", watch)
    assert graph_pruner._collapse_supersedes_chains_batched(db, "default") == 1
    assert seen == [False], "another process could have erased a fact between the plan and the write"


# ---- H1 --------------------------------------------------------------------------------------------------
def test_lineage_is_judged_while_no_other_process_can_write(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("SLM_DIAGNOSTICS_LEVEL", "full")
    db = open_store(tmp_path / "memory.db")
    seed(db)
    capture_all(db)
    monkeypatch.setenv("SLM_DIAGNOSTICS_LEVEL", "standard")
    seen: list[bool] = []
    real = lineage_cleanup._objects

    def watch(*args, **kwargs):
        seen.append(_another_process_can_write(db.db_path))
        return real(*args, **kwargs)

    monkeypatch.setattr(lineage_cleanup, "_objects", watch)
    assert lineage_cleanup.cleanup(db).deleted > 0
    assert seen and not any(seen)


def test_a_fact_lineage_correction_made_after_the_pass_started_is_the_one_compared(tmp_path: Path,
                                                                                monkeypatch) -> None:
    monkeypatch.setenv("SLM_DIAGNOSTICS_LEVEL", "full")
    db = open_store(tmp_path / "memory.db")
    seed(db)
    capture_all(db)
    monkeypatch.setenv("SLM_DIAGNOSTICS_LEVEL", "standard")
    real = lineage_cleanup._examine
    calls: list[int] = []

    def correct_before_the_first_slice(*args, **kwargs):
        if not calls:
            db.execute("UPDATE derivation_lineage SET unresolved_reason='fixed provenance', "
                       "source_status='unresolved' WHERE object_type='fact' AND object_id='f2'")
        calls.append(1)
        return real(*args, **kwargs)

    monkeypatch.setattr(lineage_cleanup, "_examine", correct_before_the_first_slice)
    lineage_cleanup.cleanup(db)
    # f2's lexical row was written from the OLD fact lineage: derivation can no longer produce it, so it stays
    kept = db.execute("SELECT count(*) FROM derivation_lineage WHERE object_type='index_bm25' AND object_id='f2'")
    assert kept[0][0] == 1


@pytest.mark.parametrize("name", ["immediate", "deferred"])
def test_only_an_immediate_transaction_owns_the_write_lock_from_its_first_line(tmp_path: Path, name) -> None:
    db = open_store(tmp_path / "memory.db")
    with db.transaction(immediate=name == "immediate"):
        db.execute("SELECT 1")
        assert _another_process_can_write(db.db_path) is (name == "deferred")


# ---- H3, M5, L2: the downgrade and the move -----------------------------------------------------------------
def _split_store(tmp_path: Path):
    from superlocalmemory.storage import fact_vectors_move as mv
    from superlocalmemory.storage.migrations import M086_fact_vectors as M086

    db = open_store(tmp_path / "memory.db")
    seed(db)
    with db.raw_connection() as conn:
        conn.execute("UPDATE atomic_facts SET embedding = ?", (b"\x01" * 16,))
        M086.apply(conn)
        mv.ensure_guards(conn)
    return db


def test_preparing_to_go_back_holds_the_mover_before_it_checks_and_lets_go_when_refused(tmp_path,
                                                                                       monkeypatch) -> None:
    from superlocalmemory.storage import _downgrade
    from superlocalmemory.storage import fact_vectors_move as mv

    db = _split_store(tmp_path)
    seen: list[bool] = []

    def refuses(learning_db, memory_db, target):
        seen.append(mv.held(tmp_path))
        return ["something is not ready"]

    monkeypatch.setattr(_downgrade, "_blockers", refuses)
    with pytest.raises(_downgrade.DowngradeRefusedError):
        _downgrade.prepare_downgrade(requested_by="test", data_root=tmp_path, memory_db=db.db_path,
                                     learning_db=tmp_path / "learning.db")
    assert seen == [True] and not mv.held(tmp_path)


def test_the_census_waits_for_a_chunk_being_moved(tmp_path: Path) -> None:
    import threading
    import time

    from superlocalmemory.storage import fact_vectors_move as mv

    db = _split_store(tmp_path)
    mover = sqlite3.connect(db.db_path, isolation_level=None, check_same_thread=False)
    mover.execute("BEGIN IMMEDIATE")
    mv.move_chunk(mover)  # moved, not yet committed
    threading.Thread(target=lambda: (time.sleep(0.5), mover.execute("COMMIT")), daemon=True).start()
    assert mv.moved_out(db.db_path) == 3
    mover.close()


def test_a_model_switch_admitted_just_before_the_move_is_seen(tmp_path: Path, monkeypatch) -> None:
    from superlocalmemory.storage import fact_vectors_move as mv

    db = _split_store(tmp_path)
    asked: list[bool] = []

    def switch_running(conn) -> bool:
        asked.append(conn.in_transaction)
        return True

    monkeypatch.setattr(mv, "reindex_active", switch_running)
    with db.raw_connection() as conn:
        for chunk in (mv.move_chunk, mv.restore_chunk):
            with pytest.raises(mv.MoveError, match="model switch"):
                chunk(conn)
    assert asked == [True, True], "asked while this connection holds the write transaction"


def test_a_full_disk_reports_itself_not_the_clean_up(tmp_path: Path) -> None:
    from superlocalmemory.storage import fact_vectors_move as mv

    db = _split_store(tmp_path)
    conn = sqlite3.connect(db.db_path, isolation_level=None)
    conn.execute("UPDATE atomic_facts SET embedding = zeroblob(600000)")
    conn.execute("DELETE FROM fact_vectors")  # drop the mirrored copies, so the move needs new pages
    conn.execute("VACUUM")
    pages = conn.execute("PRAGMA page_count").fetchone()[0]
    conn.execute(f"PRAGMA max_page_count = {pages}")
    with pytest.raises(sqlite3.OperationalError, match="full"):
        mv.move_chunk(conn)
    assert conn.execute("SELECT count(*) FROM atomic_facts WHERE length(embedding) = 600000").fetchone()[0] == 3
    conn.close()


# ---- H2 --------------------------------------------------------------------------------------------------
def test_a_keychain_that_refuses_the_secret_leaves_nothing_on_disk(tmp_path: Path, monkeypatch) -> None:
    import sys

    import superlocalmemory.infra.cloud_backup as cb
    from superlocalmemory.ingestion import credentials as ingestion
    from superlocalmemory.trust import signing_key as sk

    class _Locked:
        def set_password(self, *args):
            raise RuntimeError("errSecInteractionNotAllowed")

    monkeypatch.setitem(sys.modules, "keyring", _Locked())
    monkeypatch.setattr(sk, "keychain_blocked", lambda: None)
    monkeypatch.setattr(cb, "MEMORY_DIR", tmp_path / "data")
    monkeypatch.setattr(ingestion, "_CRED_DIR", tmp_path / "creds")
    assert cb._store_credential("github_pat", "ghp_secret") is False
    assert ingestion.store_credential("svc", "k", "another-secret") is False
    assert [p for p in tmp_path.rglob("*") if p.is_file() and b"secret" in p.read_bytes()] == []


# ---- M3 --------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("query", [
    "पिछली तस्वीर दिखाओ", "Zeig mir das letzte Foto", "muéstrame la última imagen", "上次的照片",
    "покажи последнее фото", "show me the last screenshot"])
def test_a_picture_request_in_another_language_still_wakes_the_picture_worker(query) -> None:
    from superlocalmemory.retrieval.media_channel import media_intent

    assert media_intent(query)


@pytest.mark.parametrize("query", ["what did we decide about the database", "पिछले हफ्ते क्या तय हुआ",
                                   "wann ist die Frist", "我们决定了什么"])
def test_an_ordinary_question_does_not(query) -> None:
    from superlocalmemory.retrieval.media_channel import media_intent

    assert not media_intent(query)


# ---- M1 --------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("path", ["heartbeat", "stop"])
def test_status_answers_while_the_supervisor_waits_for_a_worker_to_die(path) -> None:
    import threading

    from superlocalmemory.core.bgworker.supervisor import Supervisor

    free: list[bool] = []

    class _Slow:
        pid = 0

        def poll(self):
            return None

        def kill(self):
            pass

        def write(self, data):
            pass

        def close(self):
            pass

        def wait(self, timeout):
            def probe() -> None:  # another thread, as a status request is
                got = sup._lock.acquire(timeout=0.5)
                free.append(got)
                if got:
                    sup._lock.release()

            other = threading.Thread(target=probe)
            other.start()
            other.join(2)
            return 0

    sup = Supervisor(db=object(), config=object(), sleep=lambda s: None) if "sleep" in (
        Supervisor.__init__.__code__.co_varnames) else Supervisor(db=object(), config=object())
    sup._handle, sup._reader = _Slow(), None
    with sup._lock:
        sup._kill_and_crash(0.0, "HEARTBEAT: test") if path == "heartbeat" else sup._reap()
    assert free and all(free), "a status request would have hung behind the wait"


# ---- M2 --------------------------------------------------------------------------------------------------
def test_finding_the_waiting_vectors_does_not_read_the_whole_table(tmp_path: Path) -> None:
    from superlocalmemory.storage import fact_vectors_move as mv

    db = _split_store(tmp_path)
    with db.raw_connection() as conn:
        mv.run(conn)
        seen: list[str] = []
        conn.set_trace_callback(seen.append)
        assert mv.is_complete(conn)
        mv.move_chunk(conn)
        conn.set_trace_callback(None)
        lookups = [s for s in seen if "embedding IS NOT NULL" in s and s.lstrip().startswith("SELECT")]
        assert len(lookups) == 2
        for sql in lookups:
            plan = [row[3] for row in conn.execute(f"EXPLAIN QUERY PLAN {sql}")]
            assert any("idx_facts_inline_vectors" in step for step in plan), plan
