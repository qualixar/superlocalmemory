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
  store) is copied here, and an inline write of NULL ("this fact has no embedding") clears the side value,
  so the side table can never answer with a vector the product has just cleared. The background move
  that EMPTIES the inline columns is the one write that must not clear: it sets ``fact_vectors_flags.
  sweeping`` to 1 inside its own transaction and back to 0 before it commits, so no other connection ever
  sees the flag set, and a crash rolls it back with everything else.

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
CREATE TABLE IF NOT EXISTS fact_vectors_flags (
    id       INTEGER PRIMARY KEY CHECK (id = 1),
    sweeping INTEGER NOT NULL DEFAULT 0 CHECK (sweeping IN (0, 1))
);
INSERT OR IGNORE INTO fact_vectors_flags (id, sweeping) VALUES (1, 0);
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
    """A write to the inline column reaches the side row: a value is upserted, a NULL clears it (and
    creates nothing). Skipped while the background move is emptying the inline columns."""
    return (
        f"CREATE TRIGGER trg_fact_vectors_mirror_{column} AFTER UPDATE OF {column} ON atomic_facts "
        f"WHEN (SELECT sweeping FROM fact_vectors_flags WHERE id = 1) = 0 BEGIN "
        f"INSERT INTO fact_vectors (fact_id, profile_id, {column}) "
        f"SELECT NEW.fact_id, NEW.profile_id, NEW.{column} WHERE NEW.{column} IS NOT NULL "
        f"ON CONFLICT(fact_id) DO UPDATE SET profile_id = excluded.profile_id, "
        f"{column} = excluded.{column}; "
        f"UPDATE fact_vectors SET {column} = NULL WHERE fact_id = NEW.fact_id AND NEW.{column} IS NULL; "
        f"END"
    )


#: name -> CREATE statement. The only definition of these triggers.
TRIGGERS: dict[str, str] = {
    "trg_fact_vectors_fact_erased": _ERASE,
    "trg_fact_vectors_mirror_insert": _MIRROR_INSERT,
    **{f"trg_fact_vectors_mirror_{c}": _mirror_update(c) for c in LIVE_COLUMNS},
}


#: Finds the facts still holding an inline vector without reading the table. The mover asks every minute, under
#: the write lock; on 56,000 facts that was a full scan each time. Its WHERE is written exactly as the mover
#: writes its own, which is what lets SQLite use it.
INDEX_NAME = "idx_facts_inline_vectors"
INDEX_SQL = (f"CREATE INDEX {INDEX_NAME} ON atomic_facts(fact_id) WHERE "
             + " OR ".join(f"{c} IS NOT NULL" for c in LIVE_COLUMNS))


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
    if replace:
        conn.execute(f"DROP INDEX IF EXISTS {INDEX_NAME}")
    if not conn.execute("SELECT 1 FROM sqlite_master WHERE type='index' AND name=?", (INDEX_NAME,)).fetchone():
        conn.execute(INDEX_SQL)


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
    if not {"fact_vectors", "fact_vectors_flags", "idx_fact_vectors_profile"} <= names:
        return False
    if _has_table(conn, "atomic_facts") and _live_columns_present(conn):
        return set(TRIGGERS) <= names
    return True
