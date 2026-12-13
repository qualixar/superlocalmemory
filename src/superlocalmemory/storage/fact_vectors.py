# Copyright (c) 2026 Varun Pratap Bhardwaj / Qualixar
# Licensed under AGPL-3.0-or-later - see LICENSE file
"""The one place that reads and writes the cold vector columns of a fact (4.2.37, WP-8).

The vectors of a fact (``embedding``, ``fisher_mean``, ``fisher_variance``) live in ``fact_vectors``
(M086) and, until the background move (M087) has emptied them and for any build that still writes
inline, also in ``atomic_facts``. Reads therefore see BOTH: the side row wins, the inline column
answers when the side row has no value. A fact has a vector if either holds one.

Values are the stored form (the float32 BLOB the codecs in ``embedding_codec`` produce), bit exact:
this module never decodes, so a round trip cannot change a byte. Callers decode as they always did.

Every function takes an open connection and does not commit: the caller owns the transaction, which is
what lets a vector write sit in the same transaction as the fact it belongs to.
"""

from __future__ import annotations

import sqlite3
from collections.abc import Iterable, Iterator, Sequence
from typing import Any

from superlocalmemory.storage.migrations import M086_fact_vectors as _M086

#: The live vector columns, in the order this module returns them.
COLUMNS: tuple[str, ...] = _M086.LIVE_COLUMNS

_MISSING: Any = object()
_CHUNK = 500


def _q(conn: Any, sql: str, params: Sequence[Any] = ()) -> list[Any]:
    """Run a read and return its rows. Works on a sqlite3 connection (cursor) and on ``DatabaseManager``
    (which already returns a list), so the accessor serves both."""
    out = conn.execute(sql, tuple(params))
    return out.fetchall() if hasattr(out, "fetchall") else list(out)


def _check_columns(columns: Iterable[str]) -> tuple[str, ...]:
    cols = tuple(columns)
    bad = [c for c in cols if c not in COLUMNS]
    if bad:
        raise ValueError(f"not a vector column: {bad}")
    return cols


def has_table(conn: sqlite3.Connection) -> bool:
    """True once M086 has created the side table on this store."""
    return bool(_q(conn, "SELECT 1 FROM sqlite_master WHERE type='table' AND name='fact_vectors'"))


def inline_columns(conn: sqlite3.Connection) -> tuple[str, ...]:
    """The vector columns that still physically exist on ``atomic_facts`` (all of them today)."""
    have = {r[1] for r in _q(conn, "PRAGMA table_info(atomic_facts)")}
    return tuple(c for c in COLUMNS if c in have)


def get(conn: sqlite3.Connection, fact_id: str, columns: Sequence[str] = COLUMNS) -> dict[str, Any] | None:
    """The stored vectors of one fact, or None when the fact does not exist.

    A fact that exists but has no vector returns a dict of None values.
    """
    return get_many(conn, [fact_id], columns).get(fact_id)


def get_many(conn: sqlite3.Connection, fact_ids: Sequence[str],
             columns: Sequence[str] = COLUMNS) -> dict[str, dict[str, Any]]:
    """Vectors for ``fact_ids``: ``{fact_id: {column: stored value or None}}``.

    Facts that do not exist are absent from the result. Side value first, inline value as the fallback.
    """
    cols = _check_columns(columns)
    out: dict[str, dict[str, Any]] = {}
    ids = list(dict.fromkeys(fact_ids))
    side = has_table(conn)
    inline = inline_columns(conn)
    for start in range(0, len(ids), _CHUNK):
        chunk = ids[start:start + _CHUNK]
        marks = ",".join("?" * len(chunk))
        parts = []
        for c in cols:
            inl = f"f.{c}" if c in inline else "NULL"
            parts.append(f"COALESCE(v.{c}, {inl}) AS {c}" if side else f"{inl} AS {c}")
        join = "LEFT JOIN fact_vectors v ON v.fact_id = f.fact_id" if side else ""
        sql = (f"SELECT f.fact_id AS fact_id, {', '.join(parts)} FROM atomic_facts f {join} "
               f"WHERE f.fact_id IN ({marks})")
        for row in _q(conn, sql, chunk):
            out[row[0]] = {c: row[i + 1] for i, c in enumerate(cols)}
    return out


def col_expr(conn: Any, column: str, *, table: str = "atomic_facts") -> str:
    """The SQL expression for one vector column of a fact, for use inside a query over ``table``.

    Side value first, inline value as the fallback: ``COALESCE((SELECT v.c FROM fact_vectors v WHERE
    v.fact_id = t.fact_id), t.c)``. A correlated subquery, so it adds no column names to the query and the
    caller's own WHERE and ORDER BY stay exactly as they were. On a store without M086 it is just ``t.c``.
    Put it in a SELECT list (``{expr} AS embedding``) or a condition (``{expr} IS NULL``). ``table`` is the
    name or alias the query gives ``atomic_facts``.
    """
    (col,) = _check_columns([column])
    if not has_table(conn):
        return f"{table}.{col}"
    return (f"COALESCE((SELECT v.{col} FROM fact_vectors v WHERE v.fact_id = {table}.fact_id), "
            f"{table}.{col})")


def overlay(conn: Any, rows: Sequence[dict[str, Any]]) -> None:
    """Fill the vector columns of fact row dicts (``SELECT *`` results) from the side table, in place.

    Only a column that is empty on the row is filled, so a store that has not been split (inline values
    present) costs nothing and a row whose inline value still exists keeps it. One query per 500 rows,
    and none when the side table is absent or every row already has all its vectors.
    """
    need = [r for r in rows if "fact_id" in r and "embedding" in r
            and any(r.get(c) is None for c in COLUMNS)]
    if not need or not has_table(conn):
        return
    found = get_many(conn, [r["fact_id"] for r in need])
    for r in need:
        got = found.get(r["fact_id"])
        if got:
            for c in COLUMNS:
                if r.get(c) is None and got[c] is not None:
                    r[c] = got[c]


def put(conn: sqlite3.Connection, fact_id: str, profile_id: str, *,
        embedding: Any = _MISSING, fisher_mean: Any = _MISSING,
        fisher_variance: Any = _MISSING) -> None:
    """Write the given vectors of a fact to the side table; omitted columns are left as they are.

    ``None`` is a value here and stores NULL; use ``clear`` to say that on purpose. Requires M086.
    """
    given = {k: v for k, v in (("embedding", embedding), ("fisher_mean", fisher_mean),
                               ("fisher_variance", fisher_variance)) if v is not _MISSING}
    if not given:
        return
    cols = list(given)
    sets = ", ".join(f"{c} = excluded.{c}" for c in cols)
    conn.execute(
        f"INSERT INTO fact_vectors (fact_id, profile_id, {', '.join(cols)}) "
        f"VALUES (?, ?, {', '.join('?' * len(cols))}) "
        f"ON CONFLICT(fact_id) DO UPDATE SET profile_id = excluded.profile_id, {sets}",
        (fact_id, profile_id, *given.values()))


def clear(conn: sqlite3.Connection, fact_id: str, columns: Sequence[str] = COLUMNS) -> None:
    """Remove vectors on purpose, from BOTH places (a NULL inline write is never mirrored).

    The inline column is set to NULL too, so a fallback read cannot bring the old value back.
    """
    cols = _check_columns(columns)
    if has_table(conn):
        conn.execute(f"UPDATE fact_vectors SET {', '.join(f'{c} = NULL' for c in cols)} WHERE fact_id = ?",
                     (fact_id,))
    inline = [c for c in cols if c in inline_columns(conn)]
    if inline:
        conn.execute(f"UPDATE atomic_facts SET {', '.join(f'{c} = NULL' for c in inline)} WHERE fact_id = ?",
                     (fact_id,))


def delete(conn: sqlite3.Connection, fact_id: str) -> None:
    """Drop the side row of a fact. The database trigger does this on erasure; this is for tools."""
    if has_table(conn):
        conn.execute("DELETE FROM fact_vectors WHERE fact_id = ?", (fact_id,))


def iter_vectors(conn: sqlite3.Connection, profile_id: str, column: str = "embedding",
                 chunk: int = _CHUNK) -> Iterator[tuple[str, Any]]:
    """Yield ``(fact_id, stored value)`` for every fact of a profile that has one, keyset-paged by fact_id."""
    (col,) = _check_columns([column])
    last = ""
    inline = col in inline_columns(conn)
    side = has_table(conn)
    expr = (f"COALESCE(v.{col}, f.{col})" if side and inline else
            f"v.{col}" if side else f"f.{col}")
    join = "LEFT JOIN fact_vectors v ON v.fact_id = f.fact_id" if side else ""
    sql = (f"SELECT f.fact_id, {expr} AS val FROM atomic_facts f {join} "
           f"WHERE f.profile_id = ? AND f.fact_id > ? AND {expr} IS NOT NULL "
           f"ORDER BY f.fact_id LIMIT ?")
    while True:
        rows = _q(conn, sql, (profile_id, last, chunk))
        if not rows:
            return
        for fid, val in rows:
            yield fid, val
        last = rows[-1][0]


def rebind_triggers(conn: sqlite3.Connection) -> None:
    """Re-create the mirror and erase triggers on the live column names.

    An embedding switch swaps columns with ``ALTER TABLE ... RENAME COLUMN`` and SQLite rewrites a trigger
    that names a renamed column, so the triggers follow the OLD vector. Call this after any rename. The
    caller owns the transaction.
    """
    _M086.create_triggers(conn, replace=True)


class SplitStoreSwitchError(RuntimeError):
    """An embedding switch met vectors that no longer exist inline (the store is split)."""


def after_inline_swap(conn: sqlite3.Connection) -> int:
    """Make the side table agree with an embedding switch that swapped the INLINE columns.

    The switch renames ``atomic_facts`` columns, which fires no ``UPDATE OF`` trigger, so every side row
    still holds the vector from BEFORE the switch while the inline column now holds the new one, and a
    read that prefers the side value would answer with the old model's vectors. So: re-create the triggers
    (the rename moved them onto the old column) and drop the side rows that an inline value backs; reads
    then fall back to the new inline value and the background move copies it again.

    Returns the number of side rows dropped. Raises ``SplitStoreSwitchError`` BEFORE changing anything when
    a side row has no inline value (the background move already emptied it): that vector cannot be
    re-derived by dropping, and the switch must run on ``fact_vectors`` itself.
    """
    if not has_table(conn):
        return 0
    inline = inline_columns(conn)
    if not inline:
        return 0
    backed = " OR ".join(f"a.{c} IS NOT NULL" for c in inline)
    moved = _q(conn, f"SELECT 1 FROM fact_vectors v JOIN atomic_facts a ON a.fact_id = v.fact_id "
                     f"WHERE NOT ({backed}) LIMIT 1")
    if moved:
        raise SplitStoreSwitchError(
            "vectors of this store have been moved out of atomic_facts; the embedding switch must run on "
            "fact_vectors, not on the inline columns")
    rebind_triggers(conn)
    return conn.execute(
        f"DELETE FROM fact_vectors WHERE fact_id IN (SELECT a.fact_id FROM atomic_facts a WHERE {backed})"
    ).rowcount


__all__ = ["COLUMNS", "SplitStoreSwitchError", "after_inline_swap", "clear", "col_expr", "delete", "get",
           "get_many", "has_table", "inline_columns", "iter_vectors", "overlay", "put", "rebind_triggers"]
