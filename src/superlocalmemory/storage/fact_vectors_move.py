# Copyright (c) 2026 Varun Pratap Bhardwaj / Qualixar
# Licensed under AGPL-3.0-or-later - see LICENSE file
"""Move the vectors of every fact out of ``atomic_facts`` into ``fact_vectors``, and back (4.2.37, WP-8).

One chunk is one transaction. It copies the inline vectors of up to ``limit`` facts to the side table,
READS THEM BACK and compares every column byte for byte, and only then empties the inline columns of
exactly those facts. A difference raises ``MoveError`` and the transaction rolls back: nothing was emptied.
There is no cursor table. The work list is "facts that still hold an inline vector", so a killed run
resumes where it stopped and a second run finds nothing to do.

The inline copy is the source of truth until it has been emptied, so a side value that differs from it
(which the mirror triggers make impossible in normal use) is overwritten and counted.

Emptying the inline columns would fire two triggers that mean "this vector changed": the hub-baseline one
(it deletes the baseline) and the search-change one (it queues the fact for re-indexing). Neither is
true here, so both stand down while ``fact_vectors_flags.sweeping`` is 1, and so do the mirror triggers.
The flag is set and cleared inside the chunk's transaction, so no other connection ever sees it set;
``ensure_guards`` makes sure the triggers carry the guard BEFORE the first chunk, because a store opened
before M086 existed has them without it.

Emptying frees pages but does not shrink the file or repack the rows. That is compaction's job
(``storage/compaction``); the speed-up of the split is measured after it, not after this.
"""

from __future__ import annotations

import hashlib
import sqlite3
import time
from collections.abc import Callable
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from superlocalmemory.storage import fact_search_changes as _fsc
from superlocalmemory.storage import fact_vectors as _fv
from superlocalmemory.storage import hub_baseline_trigger as _hbt

COLUMNS: tuple[str, ...] = _fv.COLUMNS
DEFAULT_CHUNK = 200

_ANY_INLINE = " OR ".join(f"{c} IS NOT NULL" for c in COLUMNS)
_ANY_SIDE = " OR ".join(f"{c} IS NOT NULL" for c in COLUMNS)
_COLS = ", ".join(COLUMNS)


class MoveError(RuntimeError):
    """A chunk could not be moved safely; it was rolled back and nothing was emptied."""


@dataclass(frozen=True)
class ChunkResult:
    facts: int          #: facts this chunk handled
    mismatched: int     #: side values that differed from the inline value and were overwritten
    cursor: str | None  #: fact_id to continue after; None when nothing was left


def _digest(value: Any) -> str | None:
    if value is None:
        return None
    data = value if isinstance(value, (bytes, bytearray)) else str(value).encode("utf-8")
    return hashlib.blake2b(bytes(data), digest_size=16).hexdigest()


def _one(conn: sqlite3.Connection, sql: str, params: tuple = ()) -> Any:
    return conn.execute(sql, params).fetchone()


def ready(conn: sqlite3.Connection) -> bool:
    """M086 has run: the side table and the flag table exist."""
    names = {r[0] for r in conn.execute(
        "SELECT name FROM sqlite_master WHERE type = 'table' AND name IN ('fact_vectors', 'fact_vectors_flags')")}
    return names == {"fact_vectors", "fact_vectors_flags"}


def reindex_active(conn: sqlite3.Connection) -> bool:
    """A model switch is building a new space. It stages its twin columns in whichever table holds the
    vectors when it starts, so the vectors must not change tables until it is over."""
    from superlocalmemory.storage import vector_parity

    return vector_parity.reindex_in_progress(conn)


def guards_in_place(conn: sqlite3.Connection) -> bool:
    """Both "this vector changed" triggers stand down while the move runs (or do not exist)."""
    for name, check in ((_fsc.trigger_name("update_vector"), _fsc.is_guarded),
                        (_hbt.NAME, _hbt.is_guarded)):
        row = _one(conn, "SELECT sql FROM sqlite_master WHERE type = 'trigger' AND name = ?", (name,))
        if row is not None and not check(row[0]):
            return False
    return True


def repair_mirror_triggers(conn: sqlite3.Connection) -> bool:
    """Put the mirror and erase triggers back when they are not the ones this version writes.

    SQLite rewrites a trigger when a column it names is renamed. A 4.2.36 model switch (after a downgrade)
    renames ``embedding`` and its twin, so the mirror triggers then watch the twin: clearing the twins would
    set every side vector to NULL. Whatever rewrote them also wrote inline vectors the side table never saw,
    so where a column has an inline value, that value wins. Returns whether anything was repaired.
    """
    from superlocalmemory.storage.migrations import M086_fact_vectors as m086

    if not ready(conn):
        return False

    def squeeze(sql: str) -> str:
        return " ".join(sql.replace("IF NOT EXISTS ", "").split()).rstrip(";")

    stored = {str(r[0]): str(r[1]) for r in conn.execute(
        "SELECT name, sql FROM sqlite_master WHERE (type='trigger' AND name LIKE 'trg_fact_vectors_%') "
        "OR name = ?", (m086.INDEX_NAME,))}
    wanted = {**m086.TRIGGERS, m086.INDEX_NAME: m086.INDEX_SQL}
    if all(squeeze(stored.get(name, "")) == squeeze(sql) for name, sql in wanted.items()):
        return False
    present = {str(r[1]) for r in conn.execute("PRAGMA table_info(atomic_facts)")}
    for column in m086.LIVE_COLUMNS:
        if column in present:
            conn.execute(f"UPDATE fact_vectors SET {column} = NULL WHERE {column} IS NOT NULL AND fact_id IN "
                         f"(SELECT fact_id FROM atomic_facts WHERE {column} IS NOT NULL)")
    m086.create_triggers(conn, replace=True)
    return True


def ensure_guards(conn: sqlite3.Connection) -> None:
    """Re-create the two triggers with the guard. Caller owns the transaction. Idempotent."""
    if not ready(conn):
        raise MoveError("fact_vectors is not set up (M086 has not run)")
    repair_mirror_triggers(conn)
    _hbt.rebind(conn)
    row = _one(conn, "SELECT sql FROM sqlite_master WHERE type = 'trigger' AND name = ?",
               (_fsc.trigger_name("update_vector"),))
    if row is not None and not _fsc.is_guarded(row[0]):
        present = {str(r[1]) for r in conn.execute("PRAGMA table_info(atomic_facts)")}
        watched = tuple(c for c in _fsc.VECTOR_COLUMNS if c in present)
        conn.execute(f"DROP TRIGGER IF EXISTS {_fsc.trigger_name('update_vector')}")
        conn.execute(_fsc.vector_trigger_sql(conn, watched))


def status(conn: sqlite3.Connection) -> dict[str, int]:
    """Where the move stands: facts, facts still holding an inline vector, side rows, and facts with no
    vector anywhere (which is normal for a fact that was never embedded)."""
    return {
        "facts": _one(conn, "SELECT COUNT(*) FROM atomic_facts")[0],
        "inline": _one(conn, f"SELECT COUNT(*) FROM atomic_facts WHERE {_ANY_INLINE}")[0],
        "side": _one(conn, f"SELECT COUNT(*) FROM fact_vectors WHERE {_ANY_SIDE}")[0],
    }


def is_complete(conn: sqlite3.Connection) -> bool:
    """No fact holds an inline vector any more."""
    return _one(conn, f"SELECT 1 FROM atomic_facts WHERE {_ANY_INLINE} LIMIT 1") is None


#: While this file exists in the data folder the background sweeper does not move vectors out again.
#: ``slm db restore-inline-vectors`` writes it (the person is going back to 4.2.36) and removing it, or
#: cancelling the prepared downgrade, lets the sweeper resume.
HOLD_FILE = ".fact_vectors_hold"


def hold(data_root: Path) -> None:
    (Path(data_root) / HOLD_FILE).write_text("restored for a downgrade; the sweeper stands down\n", encoding="utf-8")


def release(data_root: Path) -> bool:
    path = Path(data_root) / HOLD_FILE
    if not path.exists():
        return False
    path.unlink()
    return True


def held(data_root: Path) -> bool:
    return (Path(data_root) / HOLD_FILE).exists()


def moved_out(db_path: str | Path) -> int:
    """How many facts keep a vector ONLY in ``fact_vectors`` (their inline column is empty). 4.2.36 does
    not read that table, so a downgrade is refused while this is above zero. ``-1``: the store could not be
    read, which also refuses the downgrade."""
    if not Path(db_path).exists():
        return 0
    try:
        conn = sqlite3.connect(f"file:{db_path}?mode=rw", uri=True, timeout=30, isolation_level=None)
    except sqlite3.Error:
        return -1
    try:
        conn.execute("BEGIN IMMEDIATE")  # a chunk being moved right now commits first, then is counted
        if not ready(conn):
            return 0
        only_side = " OR ".join(f"(v.{c} IS NOT NULL AND a.{c} IS NULL)" for c in COLUMNS)
        return int(conn.execute("SELECT COUNT(*) FROM fact_vectors v JOIN atomic_facts a "
                                f"ON a.fact_id = v.fact_id WHERE {only_side}").fetchone()[0])
    except sqlite3.Error:
        return -1
    finally:
        conn.close()


def _flag(conn: sqlite3.Connection, value: int) -> None:
    conn.execute("UPDATE fact_vectors_flags SET sweeping = ? WHERE id = 1", (value,))


def _data_root(conn: sqlite3.Connection) -> Path | None:
    main = next((row[2] for row in conn.execute("PRAGMA database_list") if row[1] == "main"), "")
    return Path(main).parent if main else None


def move_chunk(conn: sqlite3.Connection, *, after: str = "", limit: int = DEFAULT_CHUNK,
               for_switch: bool = False) -> ChunkResult:
    """Move up to ``limit`` facts (by fact_id, after ``after``) inline -> side, verified, then empty inline."""
    if not ready(conn):
        raise MoveError("fact_vectors is not set up (M086 has not run)")
    if not guards_in_place(conn):
        raise MoveError("the vector-change triggers have no guard yet; call ensure_guards first")
    root = _data_root(conn)
    conn.execute("SAVEPOINT fv_move")
    try:
        _flag(conn, 1)
        if not for_switch and reindex_active(conn):  # asked once the write lock is ours
            raise MoveError("a model switch is in progress; vectors stay where they are until it is over")
        if root is not None and held(root):  # asked to stay inline (a downgrade): move nothing more
            _flag(conn, 0)
            conn.execute("RELEASE fv_move")
            return ChunkResult(0, 0, None)
        rows = conn.execute(
            f"SELECT fact_id, profile_id, {_COLS} FROM atomic_facts "
            f"WHERE fact_id > ? AND ({_ANY_INLINE}) ORDER BY fact_id LIMIT ?", (after, int(limit))).fetchall()
        if not rows:
            _flag(conn, 0)
            conn.execute("RELEASE fv_move")
            return ChunkResult(0, 0, None)
        mismatched = 0
        for row in rows:
            fact_id, profile_id, inline = row[0], row[1], dict(zip(COLUMNS, row[2:], strict=True))
            have = _one(conn, f"SELECT {_COLS} FROM fact_vectors WHERE fact_id = ?", (fact_id,))
            if have is not None:
                mismatched += sum(1 for c, v in zip(COLUMNS, have, strict=True)
                                  if inline[c] is not None and v is not None and v != inline[c])
            _fv.put(conn, fact_id, profile_id, **{c: v for c, v in inline.items() if v is not None})
        marks = ",".join("?" for _ in rows)
        ids = [r[0] for r in rows]
        sides = {r[0]: r[1:] for r in conn.execute(
            f"SELECT fact_id, {_COLS} FROM fact_vectors WHERE fact_id IN ({marks})", ids)}
        for row in rows:  # VERIFY: every column that was inline is on the side, byte for byte
            got = sides.get(row[0])
            for i, c in enumerate(COLUMNS):
                want = row[2 + i]
                if want is not None and (got is None or _digest(got[i]) != _digest(want)):
                    raise MoveError(f"verification failed for fact {row[0]} column {c}; nothing was emptied")
        conn.execute(f"UPDATE atomic_facts SET {', '.join(f'{c} = NULL' for c in COLUMNS)} "
                     f"WHERE fact_id IN ({marks})", ids)
        _flag(conn, 0)
        conn.execute("RELEASE fv_move")
    except BaseException:
        # A full disk makes SQLite end the transaction itself; the savepoint is then already gone and the
        # first error is the one worth raising.
        with suppress(sqlite3.OperationalError):
            conn.execute("ROLLBACK TO fv_move")
            conn.execute("RELEASE fv_move")
        raise
    return ChunkResult(len(rows), mismatched, rows[-1][0])


def restore_chunk(conn: sqlite3.Connection, *, after: str = "", limit: int = DEFAULT_CHUNK) -> ChunkResult:
    """The way back for a downgrade: copy side vectors into the inline columns that are empty, verified.

    The side rows are left in place (4.2.36 ignores the table, and 4.2.37 prefers them again if the store
    is upgraded later). Facts whose inline value exists already are not touched.
    """
    if not ready(conn):
        raise MoveError("fact_vectors is not set up (M086 has not run)")
    if not guards_in_place(conn):
        raise MoveError("the vector-change triggers have no guard yet; call ensure_guards first")
    conn.execute("SAVEPOINT fv_restore")
    try:
        _flag(conn, 1)
        if reindex_active(conn):  # asked once the write lock is ours
            raise MoveError("a model switch is in progress; vectors stay where they are until it is over")
        rows = conn.execute(
            f"SELECT v.fact_id, {', '.join('v.' + c for c in COLUMNS)} FROM fact_vectors v "
            f"JOIN atomic_facts a ON a.fact_id = v.fact_id "
            f"WHERE v.fact_id > ? AND ({' OR '.join(f'(v.{c} IS NOT NULL AND a.{c} IS NULL)' for c in COLUMNS)}) "
            f"ORDER BY v.fact_id LIMIT ?", (after, int(limit))).fetchall()
        if not rows:
            _flag(conn, 0)
            conn.execute("RELEASE fv_restore")
            return ChunkResult(0, 0, None)
        for row in rows:
            for i, c in enumerate(COLUMNS):
                if row[1 + i] is not None:
                    conn.execute(f"UPDATE atomic_facts SET {c} = ? WHERE fact_id = ? AND {c} IS NULL",
                                 (row[1 + i], row[0]))
        marks = ",".join("?" for _ in rows)
        back = {r[0]: r[1:] for r in conn.execute(
            f"SELECT fact_id, {_COLS} FROM atomic_facts WHERE fact_id IN ({marks})", [r[0] for r in rows])}
        for row in rows:
            for i, c in enumerate(COLUMNS):
                if row[0] not in back:  # erased while this ran: there is nothing to put back
                    continue
                if row[1 + i] is not None and _digest(back[row[0]][i]) != _digest(row[1 + i]):
                    raise MoveError(f"restore verification failed for fact {row[0]} column {c}")
        _flag(conn, 0)
        conn.execute("RELEASE fv_restore")
    except BaseException:
        # A full disk makes SQLite end the transaction itself; the savepoint is then already gone and the
        # first error is the one worth raising.
        with suppress(sqlite3.OperationalError):
            conn.execute("ROLLBACK TO fv_restore")
            conn.execute("RELEASE fv_restore")
        raise
    return ChunkResult(len(rows), 0, rows[-1][0])


def run(conn: sqlite3.Connection, *, restore: bool = False, limit: int = DEFAULT_CHUNK,
        max_chunks: int | None = None, pause_s: float = 0.0,
        should_stop: Callable[[], bool] | None = None) -> dict[str, int]:
    """Run chunks until none is left (or ``max_chunks``/``should_stop``). Returns totals.

    A bounded run is a normal outcome (``complete`` False): the next run continues. ``pause_s`` is the
    breath between chunks that keeps this behind the foreground's writes.
    """
    step = restore_chunk if restore else move_chunk
    ensure_guards(conn)
    conn.commit()
    total = {"chunks": 0, "facts": 0, "mismatched": 0, "complete": 0}
    cursor = ""
    while max_chunks is None or total["chunks"] < max_chunks:
        if should_stop is not None and should_stop():
            return total
        result = step(conn, after=cursor, limit=limit)
        conn.commit()
        if result.cursor is None:
            total["complete"] = 1
            return total
        total["chunks"] += 1
        total["facts"] += result.facts
        total["mismatched"] += result.mismatched
        cursor = result.cursor
        if pause_s:
            time.sleep(pause_s)
    return total


__all__ = ["ChunkResult", "DEFAULT_CHUNK", "HOLD_FILE", "MoveError", "ensure_guards", "guards_in_place",
           "held", "hold", "is_complete", "move_chunk", "moved_out", "ready", "reindex_active", "release",
           "restore_chunk", "run", "status"]
