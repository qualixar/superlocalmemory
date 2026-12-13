# Copyright (c) 2026 Varun Pratap Bhardwaj / Qualixar
# Licensed under AGPL-3.0-or-later - see LICENSE file
"""WP-8: the mover. Copy, verify byte for byte, then empty; resumable, idempotent, reversible.

Runs on the product's own migrated schema (every real trigger present), because the point of the guard is
what the REAL triggers would do when the inline columns are emptied.
"""

from __future__ import annotations

import sqlite3

import pytest

from superlocalmemory.storage import fact_vectors
from superlocalmemory.storage import fact_vectors_move as mv

from ._upgrade_store import current_store

N = 7


def _blob(i: int, tag: int) -> bytes:
    return bytes([(i * 7 + tag * 13 + k) % 251 for k in range(64)])


@pytest.fixture()
def conn(tmp_path):
    _learning, memory_db = current_store(tmp_path)
    c = sqlite3.connect(str(memory_db), isolation_level=None)  # we manage transactions explicitly
    c.row_factory = None
    for i in range(N):
        c.execute(
            "INSERT INTO atomic_facts (fact_id, memory_id, profile_id, content, embedding, fisher_mean, "
            "fisher_variance) VALUES (?, 'm', 'default', ?, ?, ?, ?)",
            (f"f{i:02d}", f"c{i}", _blob(i, 1), _blob(i, 2), _blob(i, 3)))
    c.execute("INSERT INTO atomic_facts (fact_id, memory_id, profile_id, content) VALUES ('bare', 'm', 'default', 'x')")
    yield c
    c.close()


def _inline(c):
    return {r[0]: r[1:] for r in c.execute(
        "SELECT fact_id, embedding, fisher_mean, fisher_variance FROM atomic_facts ORDER BY fact_id")}


def _side(c):
    return {r[0]: r[1:] for r in c.execute(
        "SELECT fact_id, embedding, fisher_mean, fisher_variance FROM fact_vectors ORDER BY fact_id")}


def test_a_full_move_empties_inline_keeps_every_byte_and_leaves_baselines_and_the_change_log_alone(conn) -> None:
    before = _inline(conn)
    cols = [r[1] for r in conn.execute("PRAGMA table_info(fact_hub_baseline)")]
    row = dict.fromkeys(cols, 0)
    row.update({"fact_id": "f03", "profile_id": "default", "space": "s", "probe_version": "v"})
    conn.execute(f"INSERT INTO fact_hub_baseline ({', '.join(row)}) VALUES ({', '.join('?' * len(row))})",
                 tuple(row.values()))
    log_before = conn.execute("SELECT COUNT(*) FROM fact_search_changes").fetchone()[0]

    totals = mv.run(conn, limit=3)

    assert totals["complete"] == 1 and totals["facts"] == N and totals["mismatched"] == 0
    assert mv.is_complete(conn)
    assert all(v == (None, None, None) for v in _inline(conn).values())
    side = _side(conn)
    assert {k: v for k, v in side.items()} == {k: v for k, v in before.items() if v != (None, None, None)}
    assert conn.execute("SELECT COUNT(*) FROM fact_hub_baseline WHERE fact_id='f03'").fetchone()[0] == 1
    assert conn.execute("SELECT COUNT(*) FROM fact_search_changes").fetchone()[0] == log_before
    assert conn.execute("SELECT sweeping FROM fact_vectors_flags").fetchone()[0] == 0


def test_a_second_run_finds_nothing_to_do(conn) -> None:
    mv.run(conn)
    again = mv.run(conn)
    assert again["facts"] == 0 and again["complete"] == 1


def test_a_run_stopped_after_one_chunk_resumes_and_finishes(conn) -> None:
    first = mv.run(conn, limit=3, max_chunks=1)
    assert first["facts"] == 3 and first["complete"] == 0 and not mv.is_complete(conn)
    rest = mv.run(conn, limit=3)
    assert rest["complete"] == 1 and mv.is_complete(conn)
    assert len(_side(conn)) == N


def test_a_failed_verification_rolls_the_chunk_back_and_empties_nothing(conn, monkeypatch) -> None:
    mv.ensure_guards(conn)
    before_inline, before_side = _inline(conn), _side(conn)
    real_put = fact_vectors.put

    def corrupting_put(c, fact_id, profile_id, **kw):
        kw = {k: (v[:-1] + b"\x00" if k == "fisher_mean" and fact_id == "f02" else v) for k, v in kw.items()}
        return real_put(c, fact_id, profile_id, **kw)

    monkeypatch.setattr(mv._fv, "put", corrupting_put)
    with pytest.raises(mv.MoveError, match="verification failed"):
        mv.move_chunk(conn, limit=N)
    assert _inline(conn) == before_inline  # nothing emptied
    assert _side(conn) == before_side      # nothing half-written
    assert conn.execute("SELECT sweeping FROM fact_vectors_flags").fetchone()[0] == 0


def test_the_mover_refuses_to_start_on_triggers_that_have_no_guard(conn) -> None:
    sql = conn.execute("SELECT sql FROM sqlite_master WHERE name='trg_atomic_facts_search_change_update_vector'"
                       ).fetchone()[0]
    assert mv._fsc.is_guarded(sql) is False  # a store that opened before M086 existed
    assert not mv.guards_in_place(conn)
    with pytest.raises(mv.MoveError, match="guard"):
        mv.move_chunk(conn)
    mv.ensure_guards(conn)
    assert mv.guards_in_place(conn)
    mv.ensure_guards(conn)  # idempotent
    assert mv.guards_in_place(conn)


def test_a_side_value_that_differs_from_inline_is_overwritten_and_counted(conn) -> None:
    mv.ensure_guards(conn)
    conn.execute("UPDATE fact_vectors_flags SET sweeping = 1")
    conn.execute("UPDATE fact_vectors SET embedding = ? WHERE fact_id = 'f01'", (b"stale",))
    conn.execute("UPDATE fact_vectors_flags SET sweeping = 0")
    original = _inline(conn)["f01"][0]
    result = mv.move_chunk(conn, limit=N)
    assert result.mismatched == 1
    assert _side(conn)["f01"][0] == original


def test_restore_puts_every_vector_back_inline_and_the_side_rows_stay(conn) -> None:
    original = _inline(conn)
    mv.run(conn, limit=4)
    assert mv.is_complete(conn)
    back = mv.run(conn, restore=True, limit=4)
    assert back["complete"] == 1 and back["facts"] == N
    assert _inline(conn) == original
    assert len(_side(conn)) == N
    assert conn.execute("SELECT sweeping FROM fact_vectors_flags").fetchone()[0] == 0
    assert mv.run(conn, restore=True)["facts"] == 0  # idempotent


def test_a_write_after_the_move_is_mirrored_again_and_a_real_clear_still_clears(conn) -> None:
    mv.run(conn)
    conn.execute("UPDATE atomic_facts SET embedding = ? WHERE fact_id = 'f00'", (b"re-embedded",))
    assert fact_vectors.get(conn, "f00")["embedding"] == b"re-embedded"
    assert not mv.is_complete(conn)  # a stray inline copy: the sweeper moves it again
    mv.run(conn)
    assert mv.is_complete(conn) and _side(conn)["f00"][0] == b"re-embedded"
    conn.execute("UPDATE atomic_facts SET embedding = NULL WHERE fact_id = 'f00'")
    assert fact_vectors.get(conn, "f00")["embedding"] is None


def test_status_counts(conn) -> None:
    s = mv.status(conn)
    assert s == {"facts": N + 1, "inline": N, "side": N}  # the mirror triggers already copied them
    mv.run(conn)
    assert mv.status(conn) == {"facts": N + 1, "inline": 0, "side": N}


def test_deleting_a_memory_and_deleting_a_profile_take_the_side_vectors_with_their_facts(conn) -> None:
    """Erasure reaches facts by cascade (a memory) and by profile; the delete trigger sits on the fact."""
    conn.execute("PRAGMA foreign_keys = ON")
    conn.execute("INSERT OR IGNORE INTO memories (memory_id, profile_id, content) VALUES ('m', 'default', 'x')")
    mv.run(conn)
    assert len(_side(conn)) == N
    conn.execute("DELETE FROM memories WHERE memory_id = 'm'")
    assert conn.execute("SELECT COUNT(*) FROM atomic_facts WHERE memory_id = 'm'").fetchone()[0] == 0
    assert _side(conn) == {}, "a cascade delete left vectors behind"
    conn.execute("INSERT OR IGNORE INTO profiles (profile_id, name) VALUES ('gone', 'gone')")
    conn.execute("INSERT INTO memories (memory_id, profile_id, content) VALUES ('m2', 'gone', 'x')")
    conn.execute("INSERT INTO atomic_facts (fact_id, memory_id, profile_id, content, embedding) "
                 "VALUES ('p1', 'm2', 'gone', 'c', ?)", (b"\x05" * 32,))
    mv.run(conn)
    assert "p1" in _side(conn)
    conn.execute("DELETE FROM atomic_facts WHERE profile_id = 'gone'")
    assert "p1" not in _side(conn)
