# Copyright (c) 2026 Varun Pratap Bhardwaj / Qualixar
# Licensed under AGPL-3.0-or-later - see LICENSE file
"""WP-8 phase A: the fact_vectors side table (M086) and its accessor.

M086 is additive and moves no data: it creates the table, an erase trigger and mirror triggers, so a vector
written inline by any writer is also held in the side table, and erasing a fact leaves no vector behind.
"""

from __future__ import annotations

import sqlite3

import pytest

from superlocalmemory.storage import _schema_version, fact_vectors
from superlocalmemory.storage._migration_internals import _MODULES
from superlocalmemory.storage.migration_runner import DEFERRED_MIGRATIONS
from superlocalmemory.storage.migrations import M085_import_runs as M085
from superlocalmemory.storage.migrations import M086_fact_vectors as M086

_FACTS = (
    "CREATE TABLE atomic_facts (fact_id TEXT PRIMARY KEY, profile_id TEXT NOT NULL DEFAULT 'default', "
    "content TEXT, embedding BLOB, fisher_mean BLOB, fisher_variance BLOB, lifecycle TEXT DEFAULT 'active')"
)


def _db(*, apply: bool = True) -> sqlite3.Connection:
    conn = sqlite3.connect(":memory:")
    conn.execute(_FACTS)
    if apply:
        M086.apply(conn)
    return conn


def _side(conn, fact_id):
    return conn.execute(
        "SELECT embedding, fisher_mean, fisher_variance FROM fact_vectors WHERE fact_id = ?",
        (fact_id,)).fetchone()


def test_m086_is_registered_after_m085_additive_and_repairable() -> None:
    assert _MODULES[M086.NAME] is M086
    catalogued = {m.name: m for m in DEFERRED_MIGRATIONS}
    assert M086.NAME in catalogued and catalogued[M086.NAME].dependencies == (M085.NAME,)
    assert M086.DOWNGRADE_FLOOR == 51 and M086.DB_TARGET == "memory"
    assert _schema_version.SUPPORTED_SCHEMA_VERSION >= 86
    conn = _db(apply=False)
    assert not M086.verify(conn)
    M086.apply(conn)
    M086.apply(conn)  # idempotent
    assert M086.verify(conn)
    conn.execute("DROP TRIGGER trg_fact_vectors_mirror_embedding")
    assert not M086.verify(conn)
    M086.repair(conn)
    assert M086.verify(conn)


def test_a_vector_written_inline_is_mirrored_bit_exact_on_insert_and_on_update() -> None:
    conn = _db()
    conn.execute("INSERT INTO atomic_facts (fact_id, embedding, fisher_mean) VALUES ('a', ?, ?)",
                 (b"\x00\x01\x02\xff", b"mean"))
    assert _side(conn, "a") == (b"\x00\x01\x02\xff", b"mean", None)
    conn.execute("UPDATE atomic_facts SET fisher_variance = ? WHERE fact_id = 'a'", (b"var",))
    assert _side(conn, "a") == (b"\x00\x01\x02\xff", b"mean", b"var")
    conn.execute("UPDATE atomic_facts SET embedding = ? WHERE fact_id = 'a'", (b"new",))
    assert _side(conn, "a") == (b"new", b"mean", b"var")


def test_a_fact_without_vectors_gets_no_side_row_even_when_a_null_is_written_to_it() -> None:
    conn = _db()
    conn.execute("INSERT INTO atomic_facts (fact_id) VALUES ('none')")
    conn.execute("UPDATE atomic_facts SET embedding = NULL WHERE fact_id = 'none'")
    assert _side(conn, "none") is None


def test_writing_null_inline_clears_the_side_value_so_it_cannot_answer_for_a_cleared_vector() -> None:
    conn = _db()
    conn.execute("INSERT INTO atomic_facts (fact_id, embedding, fisher_mean) VALUES ('b', ?, ?)", (b"e", b"m"))
    conn.execute("UPDATE atomic_facts SET embedding = NULL WHERE fact_id = 'b'")
    assert _side(conn, "b") == (None, b"m", None)  # only the cleared column
    assert fact_vectors.get(conn, "b")["embedding"] is None


def test_the_move_can_empty_the_inline_columns_without_clearing_the_side_row() -> None:
    conn = _db()
    conn.execute("INSERT INTO atomic_facts (fact_id, embedding) VALUES ('s', ?)", (b"keep",))
    conn.execute("UPDATE fact_vectors_flags SET sweeping = 1")
    conn.execute("UPDATE atomic_facts SET embedding = NULL")
    conn.execute("UPDATE fact_vectors_flags SET sweeping = 0")
    assert _side(conn, "s")[0] == b"keep"
    assert fact_vectors.get(conn, "s")["embedding"] == b"keep"
    conn.execute("UPDATE atomic_facts SET embedding = NULL WHERE fact_id = 's'")  # outside the move: a real clear
    assert _side(conn, "s")[0] is None


def test_erasing_a_fact_leaves_no_vector_behind() -> None:
    conn = _db()
    conn.execute("INSERT INTO atomic_facts (fact_id, embedding) VALUES ('x', ?)", (b"e",))
    assert _side(conn, "x") is not None
    conn.execute("DELETE FROM atomic_facts WHERE fact_id = 'x'")
    assert conn.execute("SELECT count(*) FROM fact_vectors").fetchone()[0] == 0


def test_an_inline_insert_never_blanks_a_vector_the_side_row_already_holds() -> None:
    """A side row can exist before its fact is (re)inserted; a NULL column in that insert is not news."""
    conn = _db()
    fact_vectors.put(conn, "pre", "default", embedding=b"old-e", fisher_mean=b"old-m")
    conn.execute("INSERT INTO atomic_facts (fact_id, embedding) VALUES ('pre', ?)", (b"new-e",))
    assert _side(conn, "pre") == (b"new-e", b"old-m", None)


def test_replacing_a_fact_keeps_exactly_one_side_row() -> None:
    conn = _db()
    conn.execute("INSERT INTO atomic_facts (fact_id, embedding) VALUES ('r', ?)", (b"old",))
    conn.execute("INSERT OR REPLACE INTO atomic_facts (fact_id, embedding) VALUES ('r', ?)", (b"new",))
    assert conn.execute("SELECT count(*) FROM fact_vectors").fetchone()[0] == 1
    assert _side(conn, "r")[0] == b"new"


def test_reads_prefer_the_side_row_and_fall_back_to_the_inline_column() -> None:
    conn = _db()
    conn.execute("INSERT INTO atomic_facts (fact_id, embedding, fisher_mean) VALUES ('both', ?, ?)",
                 (b"inline", b"m"))
    conn.execute("INSERT INTO atomic_facts (fact_id, embedding) VALUES ('inline_only', ?)", (b"i",))
    conn.execute("DELETE FROM fact_vectors WHERE fact_id = 'inline_only'")  # a store M087 has not reached
    conn.execute("INSERT INTO atomic_facts (fact_id) VALUES ('side_only')")
    fact_vectors.put(conn, "side_only", "default", embedding=b"side")
    conn.execute("INSERT INTO atomic_facts (fact_id) VALUES ('neither')")
    fact_vectors.put(conn, "both", "default", embedding=b"side-wins")
    got = fact_vectors.get_many(conn, ["both", "inline_only", "side_only", "neither", "missing"])
    assert got["both"] == {"embedding": b"side-wins", "fisher_mean": b"m", "fisher_variance": None}
    assert got["inline_only"]["embedding"] == b"i"
    assert got["side_only"]["embedding"] == b"side"
    assert got["neither"] == {"embedding": None, "fisher_mean": None, "fisher_variance": None}
    assert "missing" not in got


def test_get_works_on_a_store_before_m086() -> None:
    conn = _db(apply=False)
    conn.execute("INSERT INTO atomic_facts (fact_id, embedding) VALUES ('p', ?)", (b"e",))
    assert not fact_vectors.has_table(conn)
    assert fact_vectors.get(conn, "p")["embedding"] == b"e"
    assert list(fact_vectors.iter_vectors(conn, "default")) == [("p", b"e")]


def test_put_changes_only_the_columns_given_and_clear_empties_both_places() -> None:
    conn = _db()
    conn.execute("INSERT INTO atomic_facts (fact_id, embedding, fisher_mean) VALUES ('c', ?, ?)",
                 (b"e", b"m"))
    fact_vectors.put(conn, "c", "default", fisher_variance=b"v")
    assert _side(conn, "c") == (b"e", b"m", b"v")
    fact_vectors.clear(conn, "c", ["embedding"])
    assert fact_vectors.get(conn, "c") == {"embedding": None, "fisher_mean": b"m", "fisher_variance": b"v"}
    assert conn.execute("SELECT embedding FROM atomic_facts WHERE fact_id='c'").fetchone()[0] is None


def test_put_and_clear_refuse_a_column_that_is_not_a_vector() -> None:
    conn = _db()
    with pytest.raises(ValueError):
        fact_vectors.get(conn, "a", ["content"])
    with pytest.raises(ValueError):
        fact_vectors.clear(conn, "a", ["lifecycle"])


def test_iter_vectors_pages_by_fact_id_and_skips_facts_without_one() -> None:
    conn = _db()
    for i in range(7):
        conn.execute("INSERT INTO atomic_facts (fact_id, embedding) VALUES (?, ?)",
                     (f"f{i}", None if i == 3 else bytes([i])))
    conn.execute("INSERT INTO atomic_facts (fact_id, profile_id, embedding) VALUES ('other', 'p2', ?)", (b"o",))
    got = list(fact_vectors.iter_vectors(conn, "default", chunk=2))
    assert [f for f, _ in got] == ["f0", "f1", "f2", "f4", "f5", "f6"]
    assert dict(got)["f5"] == bytes([5])


def test_rebind_recreates_the_triggers_after_a_rename_made_them_follow_the_old_column() -> None:
    conn = _db()
    conn.execute("ALTER TABLE atomic_facts ADD COLUMN embedding_next BLOB")
    # an embedding switch: live <-> next by rename; SQLite rewrites the triggers to follow the old column
    conn.execute("ALTER TABLE atomic_facts RENAME COLUMN embedding TO embedding_old")
    conn.execute("ALTER TABLE atomic_facts RENAME COLUMN embedding_next TO embedding")
    conn.execute("ALTER TABLE atomic_facts RENAME COLUMN embedding_old TO embedding_next")
    followed = conn.execute(
        "SELECT sql FROM sqlite_master WHERE name='trg_fact_vectors_mirror_embedding'").fetchone()[0]
    assert "embedding_next" in followed  # the damage rebind exists to repair
    fact_vectors.rebind_triggers(conn)
    fixed = conn.execute(
        "SELECT sql FROM sqlite_master WHERE name='trg_fact_vectors_mirror_embedding'").fetchone()[0]
    assert "embedding_next" not in fixed
    conn.execute("INSERT INTO atomic_facts (fact_id, embedding) VALUES ('s', ?)", (b"after-switch",))
    assert _side(conn, "s")[0] == b"after-switch"


def test_the_real_runner_creates_the_table_and_triggers_and_mirrors_a_real_write(tmp_path) -> None:
    """End to end on the product's own schema, built by the real migration runner."""
    from ._upgrade_store import current_store

    _learning_db, memory_db = current_store(tmp_path)
    assert _schema_version.read_schema_version(memory_db) == _schema_version.SUPPORTED_SCHEMA_VERSION
    conn = sqlite3.connect(str(memory_db))
    try:
        assert M086.verify(conn)
        conn.execute(
            "INSERT INTO atomic_facts (fact_id, memory_id, profile_id, content, embedding, fisher_mean) "
            "VALUES ('real', 'm1', 'default', 'c', ?, ?)", (b"\x01\x02", b"\x03"))
        assert _side(conn, "real") == (b"\x01\x02", b"\x03", None)
        conn.execute("DELETE FROM atomic_facts WHERE fact_id = 'real'")
        assert _side(conn, "real") is None
    finally:
        conn.close()


def _switchable() -> sqlite3.Connection:
    conn = _db()
    for c in ("embedding", "fisher_mean", "fisher_variance"):
        conn.execute(f"ALTER TABLE atomic_facts ADD COLUMN {c}_next BLOB")
    return conn


def test_an_embedding_switch_leaves_no_stale_side_vector_and_keeps_the_triggers_live() -> None:
    from superlocalmemory.storage import embedding_canonical_slots as slots

    conn = _switchable()
    conn.execute("INSERT INTO atomic_facts (fact_id, embedding, embedding_next) VALUES ('a', ?, ?)",
                 (b"old-model", b"new-model"))
    assert _side(conn, "a")[0] == b"old-model"
    assert slots.swap(conn)
    assert fact_vectors.get(conn, "a")["embedding"] == b"new-model"  # not the old model's vector
    conn.execute("INSERT INTO atomic_facts (fact_id, embedding) VALUES ('b', ?)", (b"after",))
    assert _side(conn, "b")[0] == b"after"  # the mirror still watches the live column


def test_a_switch_on_a_split_store_is_refused_before_it_changes_anything() -> None:
    from superlocalmemory.storage import embedding_canonical_slots as slots

    conn = _switchable()
    conn.execute("INSERT INTO atomic_facts (fact_id, embedding, embedding_next) VALUES ('m', ?, ?)",
                 (b"e", b"n"))
    conn.execute("UPDATE fact_vectors_flags SET sweeping = 1")  # what the move does
    conn.execute("UPDATE atomic_facts SET embedding = NULL WHERE fact_id = 'm'")
    conn.execute("UPDATE fact_vectors_flags SET sweeping = 0")
    with pytest.raises(fact_vectors.SplitStoreSwitchError):
        fact_vectors.after_inline_swap(conn)
    assert _side(conn, "m")[0] == b"e"  # nothing was dropped
    del slots


def test_col_expr_reads_side_first_then_inline_inside_a_caller_s_own_query() -> None:
    conn = _db()
    conn.execute("INSERT INTO atomic_facts (fact_id, embedding) VALUES ('a', ?)", (b"inline",))
    conn.execute("INSERT INTO atomic_facts (fact_id) VALUES ('b')")
    fact_vectors.put(conn, "b", "default", embedding=b"side-only")
    fact_vectors.put(conn, "a", "default", embedding=b"side-wins")
    expr = fact_vectors.col_expr(conn, "embedding")
    got = dict(conn.execute(f"SELECT fact_id, {expr} AS embedding FROM atomic_facts ORDER BY fact_id"))
    assert got == {"a": b"side-wins", "b": b"side-only"}
    aliased = fact_vectors.col_expr(conn, "embedding", table="af")
    assert conn.execute(f"SELECT count(*) FROM atomic_facts af WHERE {aliased} IS NOT NULL").fetchone()[0] == 2
    with pytest.raises(ValueError):
        fact_vectors.col_expr(conn, "content")


def test_col_expr_on_a_store_without_the_side_table_is_the_plain_column() -> None:
    conn = _db(apply=False)
    assert fact_vectors.col_expr(conn, "embedding") == "atomic_facts.embedding"
