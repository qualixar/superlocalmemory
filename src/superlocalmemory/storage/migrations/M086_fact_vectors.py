# Copyright (c) 2026 Varun Pratap Bhardwaj / Qualixar
# Licensed under AGPL-3.0-or-later - see LICENSE file
"""M086: ``fact_vectors``, the side table for the cold vector columns of ``atomic_facts`` (4.2.37, WP-8).

``atomic_facts`` rows carry ~9 KB of vectors (embedding, fisher_mean, fisher_variance), declared before
the columns every scan reads (lifecycle, created_at, pinned, scope ...). SQLite keeps only the first few
hundred bytes of an oversized row in the main page, so every such scan walks overflow pages. The vectors
therefore get a table of their own, 1:1 with ``atomic_facts`` by ``fact_id``.

This migration is the SCHEMA half and is additive; it moves no data and changes no reader:

* ``fact_vectors`` carries all six vector columns (the three live ones and their ``*_next`` shadows),
  because an embedding switch swaps live and next by renaming columns, and that rename must happen on
  this table once the vectors live here.
* ``trg_fact_vectors_fact_erased``: deleting a fact deletes its vectors at the database, not only in code.
* Mirror triggers: a vector written inline (by any writer, including a 4.2.36 build run against this
  store) is copied here, ``WHEN NEW.<col> IS NOT NULL`` so a NULL write is never mirrored and the
  triggers cannot loop whether or not ``recursive_triggers`` is on. An explicit clear goes through
  ``storage.fact_vectors.clear``.

Moving the existing vectors and emptying the inline columns is M087 (a background job, not startup).
4.2.36 ignores the table, so ``DOWNGRADE_FLOOR`` is 51.

SQLite rewrites a trigger that names a renamed column (see ``storage/hub_baseline_trigger``): an embedding
switch must call ``storage.fact_vectors.rebind_triggers`` after its renames. ``TRIGGERS`` is the single
definition both this migration and that function use.
"""

from __future__ import annotations

import sqlite3

NAME = "M086_fact_vectors"
DB_TARGET = "memory"
#: Additive: a table and triggers an older build never reads.
DOWNGRADE_FLOOR = 51

#: Live vector columns that exist on both tables and are mirrored.
LIVE_COLUMNS = ("embedding", "fisher_mean", "fisher_variance")

DDL = """
CREATE TABLE IF NOT EXISTS fact_vectors (
    fact_id             TEXT PRIMARY KEY,
    profile_id          TEXT NOT NULL,
    embedding           BLOB,
    fisher_mean         BLOB,
    fisher_variance     BLOB,
    embedding_next      BLOB,
    fisher_mean_next    BLOB,
    fisher_variance_next BLOB
);
CREATE INDEX IF NOT EXISTS idx_fact_vectors_profile ON fact_vectors (profile_id)
"""


def _upsert(column: str) -> str:
    return (
        "INSERT INTO fact_vectors (fact_id, profile_id, {c}) VALUES (NEW.fact_id, NEW.profile_id, NEW.{c}) "
        "ON CONFLICT(fact_id) DO UPDATE SET profile_id = excluded.profile_id, {c} = excluded.{c}"
    ).format(c=column)


_ERASE = (
    "CREATE TRIGGER trg_fact_vectors_fact_erased AFTER DELETE ON atomic_facts "
    "BEGIN DELETE FROM fact_vectors WHERE fact_id = OLD.fact_id; END"
)

_MIRROR_INSERT = (
    "CREATE TRIGGER trg_fact_vectors_mirror_insert AFTER INSERT ON atomic_facts "
    "WHEN NEW.embedding IS NOT NULL OR NEW.fisher_mean IS NOT NULL OR NEW.fisher_variance IS NOT NULL "
    "BEGIN "
    "INSERT INTO fact_vectors (fact_id, profile_id, embedding, fisher_mean, fisher_variance) "
    "VALUES (NEW.fact_id, NEW.profile_id, NEW.embedding, NEW.fisher_mean, NEW.fisher_variance) "
    "ON CONFLICT(fact_id) DO UPDATE SET profile_id = excluded.profile_id, "
    "embedding = COALESCE(excluded.embedding, fact_vectors.embedding), "
    "fisher_mean = COALESCE(excluded.fisher_mean, fact_vectors.fisher_mean), "
    "fisher_variance = COALESCE(excluded.fisher_variance, fact_vectors.fisher_variance); "
    "END"
)


def _mirror_update(column: str) -> str:
    return (
        f"CREATE TRIGGER trg_fact_vectors_mirror_{column} AFTER UPDATE OF {column} ON atomic_facts "
        f"WHEN NEW.{column} IS NOT NULL BEGIN {_upsert(column)}; END"
    )


#: name -> CREATE statement. The only definition of these triggers.
TRIGGERS: dict[str, str] = {
    "trg_fact_vectors_fact_erased": _ERASE,
    "trg_fact_vectors_mirror_insert": _MIRROR_INSERT,
    **{f"trg_fact_vectors_mirror_{c}": _mirror_update(c) for c in LIVE_COLUMNS},
}


def _has_table(conn: sqlite3.Connection, name: str) -> bool:
    return bool(conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name=?", (name,)).fetchone())


def _live_columns_present(conn: sqlite3.Connection) -> bool:
    have = {r[1] for r in conn.execute("PRAGMA table_info(atomic_facts)")}
    return set(LIVE_COLUMNS) <= have


def create_triggers(conn: sqlite3.Connection, *, replace: bool = False) -> None:
    """Create the triggers; ``replace`` drops each first (used after a column rename)."""
    if not _has_table(conn, "atomic_facts") or not _live_columns_present(conn):
        return
    for name, sql in TRIGGERS.items():
        if replace:
            conn.execute(f"DROP TRIGGER IF EXISTS {name}")
        elif conn.execute("SELECT 1 FROM sqlite_master WHERE type='trigger' AND name=?",
                          (name,)).fetchone():
            continue
        conn.execute(sql)


def _schema(conn: sqlite3.Connection) -> None:
    for statement in DDL.split(";"):
        if statement.strip():
            conn.execute(statement)
    create_triggers(conn)


def repair(conn: sqlite3.Connection) -> None:
    """Schema only: nothing here is data to rebuild."""
    _schema(conn)


def apply(conn: sqlite3.Connection) -> None:
    _schema(conn)


def verify(conn: sqlite3.Connection) -> bool:
    names = {r[0] for r in conn.execute("SELECT name FROM sqlite_master")}
    if not {"fact_vectors", "idx_fact_vectors_profile"} <= names:
        return False
    if _has_table(conn, "atomic_facts") and _live_columns_present(conn):
        return set(TRIGGERS) <= names
    return True
