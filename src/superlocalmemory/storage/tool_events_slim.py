# Copyright (c) 2026 Varun Pratap Bhardwaj / Qualixar
# Licensed under AGPL-3.0-or-later - see LICENSE file

"""Empty the long text of old ``tool_events`` rows without moving any miner.

``tool_events`` keeps every row (the miners count the whole history). What grows
is the text: ``input_summary`` and ``output_summary`` of Bash rows were 106 MB of
one store, and 58 MB of it was older than 30 days.

The rule, at ``diagnostics.tool_events_slim_days`` (30 at ``standard``, never at
``full``):

1. Only rows older than the cutoff, in the retention policy's own form,
   ``created_at < datetime('now', '-N days')``.
2. ``input_summary`` of every non-Skill row is emptied.
3. ``output_summary`` of a non-Skill row is emptied unless the row is *protected*:
   one of the ``TRACE_WINDOW`` rows after a Skill row in the same profile, session
   and project. That is exactly what ``learning.skill_metrics.execution_windows``
   hands the skill miner, which reads those rows' output for four error words.
   The window is a superset of what the miner reads (the miner stops at the next
   Skill row), and a superset is still exact. Window membership depends only on
   rows with smaller ids in the same partition and ids only grow, so a row that
   is not protected today is never protected later.
4. Skill rows and ``metadata`` are never touched: ``metadata`` seeds the spool
   dedup in ``server/hook_event_writer`` and a quiet install's newest 20,000 rows
   reach past 30 days.
5. Only rows whose text is still non-empty are updated, so a second run changes
   nothing, and the updates go in id chunks, one transaction each, so the write
   lock is handed back between them.
6. Everything that only reads (the whole-table window scan, the chunk lookups)
   runs on a read-only connection. The writer lock is taken only for a chunk
   that has rows to change, so an idle re-run takes it never and leaves the
   recall answer cache alone.

The window is read from ``skill_performance_miner.TRACE_WINDOW`` when the job
runs. A literal here would let the two drift apart without a test failing.
"""

from __future__ import annotations

import logging
import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

#: Rows one transaction rewrites before the write lock is handed back.
CHUNK_ROWS = 2000

_PROTECTED_SQL = """
SELECT id FROM (
    SELECT id, MAX(tool_name = 'Skill') OVER (
        PARTITION BY profile_id, session_id, project_path
        ORDER BY id ROWS BETWEEN :w PRECEDING AND 1 PRECEDING) AS in_window
    FROM tool_events)
WHERE in_window = 1
"""

# ``:w`` may be 0 (nothing protected): "0 PRECEDING AND 1 PRECEDING" is an empty
# frame in SQLite, so the aggregate is NULL and no row is selected.

_NEXT_CHUNK_SQL = """
SELECT id, COALESCE(input_summary, '') <> '' AS has_input FROM tool_events
WHERE id > :after
  AND created_at < datetime('now', :age)
  AND tool_name <> 'Skill'
  AND (COALESCE(input_summary, '') <> '' OR COALESCE(output_summary, '') <> '')
ORDER BY id LIMIT :n
"""


def _trace_window() -> int:
    from superlocalmemory.learning import skill_performance_miner

    return int(skill_performance_miner.TRACE_WINDOW)


def _has_table(conn: sqlite3.Connection) -> bool:
    row = conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name='tool_events'"
    ).fetchone()
    return row is not None


def protected_ids(conn: sqlite3.Connection, window: int) -> set[int]:
    """Ids of the rows that sit inside some Skill row's trace window."""
    return {int(row[0]) for row in conn.execute(_PROTECTED_SQL, {"w": int(window)})}


def _next_batch(reader: sqlite3.Connection, age: str, after: int, chunk_rows: int,
                protected: set[int]) -> tuple[list[int], list[int], int | None]:
    """Read the next chunk. Returns (ids to empty fully, ids to empty the input of,
    last id seen or None when the table is done). Nothing is written here."""
    rows = reader.execute(
        _NEXT_CHUNK_SQL, {"after": after, "age": age, "n": int(chunk_rows)}
    ).fetchall()
    if not rows:
        return [], [], None
    # A protected row whose input is already empty has nothing left to change;
    # it is skipped here rather than counted, so a re-run reports 0.
    empty_both = [int(r[0]) for r in rows if int(r[0]) not in protected]
    empty_input = [int(r[0]) for r in rows if int(r[0]) in protected and r[1]]
    return empty_both, empty_input, int(rows[-1][0])


def _apply_batch(conn: sqlite3.Connection, empty_both: list[int],
                 empty_input: list[int]) -> None:
    if empty_both:
        conn.executemany(
            "UPDATE tool_events SET input_summary = '', output_summary = '' WHERE id = ?",
            [(i,) for i in empty_both],
        )
    if empty_input:
        conn.executemany(
            "UPDATE tool_events SET input_summary = '' WHERE id = ?",
            [(i,) for i in empty_input],
        )


def slim_tool_events(
    open_connection: Any,
    *,
    slim_days: int,
    chunk_rows: int = CHUNK_ROWS,
    window: int | None = None,
    open_reader: Any = None,
) -> int:
    """Slim old rows in chunks. Returns how many rows were visited and changed.

    ``open_connection`` is a context-manager factory (the database manager's
    ``raw_connection``): the writer. It is entered only for a chunk that has
    something to change, because every entry takes the single-writer lock and
    bumps the write generation that invalidates kept recall answers.
    ``open_reader`` is the same kind of factory for a read-only connection; the
    whole-table window scan and every chunk lookup run there, off the writer
    lock (WAL lets a reader run beside the writer). It defaults to the writer's
    factory, which is what a test with one plain connection wants.
    ``slim_days`` of 0 or less means "never" (``full``).
    """
    if slim_days <= 0:
        return 0
    width = _trace_window() if window is None else int(window)
    age = f"-{int(slim_days)} days"
    read = open_reader if open_reader is not None else open_connection
    with read() as reader:
        if not _has_table(reader):
            return 0
        protected = protected_ids(reader, width)
    changed = 0
    after = 0
    while True:
        with read() as reader:
            empty_both, empty_input, last = _next_batch(
                reader, age, after, chunk_rows, protected)
        # The last id must move forward. A real table always does; a cursor that
        # answers the same chunk forever (a mock, a broken connection) would
        # otherwise hold the maintenance cycle for good.
        if last is None or last <= after:
            break
        if empty_both or empty_input:
            with open_connection() as conn:
                _apply_batch(conn, empty_both, empty_input)
            changed += len(empty_both) + len(empty_input)
        after = last
    if changed:
        logger.info("tool_events: emptied old text on %d rows", changed)
    return changed


@contextmanager
def _read_only(db_path: Any) -> Iterator[sqlite3.Connection]:
    """A read-only connection to the store file, outside the writer lock."""
    uri = Path(db_path).resolve().as_uri() + "?mode=ro"
    conn = sqlite3.connect(uri, uri=True, timeout=10)
    try:
        yield conn
    finally:
        conn.close()


def slim_tool_events_for_db(db: Any) -> int:
    """The scheduler's entry: this store's own ``diagnostics`` setting decides."""
    from superlocalmemory.core.config import diagnostics_for_db

    days = diagnostics_for_db(db).tool_events_slim_days
    return slim_tool_events(
        db.raw_connection, slim_days=days, open_reader=lambda: _read_only(db.db_path))
