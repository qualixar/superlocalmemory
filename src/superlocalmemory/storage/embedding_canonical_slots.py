# Copyright (c) 2026 Varun Pratap Bhardwaj / Qualixar
# Licensed under AGPL-3.0-or-later - see LICENSE file
# Part of SuperLocalMemory V3 | https://qualixar.com | https://varunpratap.com

"""The canonical vector columns, swapped by name instead of rewritten.

``atomic_facts.embedding / fisher_mean / fisher_variance`` are part of the
live space. Rewriting them for every fact inside the swap took 6.2 s of a
7.3 s transaction on a 22,284-fact store (rows average 9.5 KB), while every
request waited. So each has a ``*_next`` twin: ``ADD COLUMN`` is O(1), the job
fills the twin batch by batch, and the swap is three ``RENAME COLUMN``
statements per column (32 ms measured on that store) -- the old values end in
``*_next`` and are cleared in the background afterwards.

A rename fires no trigger and rewrites the triggers that name the column, so
:func:`swap` re-creates the vector change-log trigger and the hub-baseline
trigger, and logs a vector change for every fact, which every change-tracked
cache reads.

WHERE THE COLUMNS ARE (WP-8). Once the background move has emptied the inline vector columns, the
live columns and their twins are the columns of ``fact_vectors`` (M086 creates all six), and every
function here works on that table; before that they work on ``atomic_facts`` as always. :func:`layout`
says which. A store half way through the move ("mixed") is refused with a plain message, because
twins staged in one table and swapped in the other would lose the new vectors.
"""

from __future__ import annotations

from typing import Any

from superlocalmemory.storage import fact_vectors as _fv

CANONICAL = ("embedding", "fisher_mean", "fisher_variance")
NEXT_SUFFIX = "_next"
_SWAP_SUFFIX = "_swap"
CLEAR_CHUNK = 256


def _columns(conn: Any) -> set[str]:
    return {str(r[1]) for r in conn.execute("PRAGMA table_info(atomic_facts)")}


def layout(conn: Any) -> str:
    """``"inline"`` (vectors live in ``atomic_facts``), ``"side"`` (the move finished: they live in
    ``fact_vectors``) or ``"mixed"`` (the move is part way)."""
    if not _fv.has_table(conn):
        return "inline"
    inline = [c for c in CANONICAL if c in _columns(conn)]
    if not inline:
        return "side"
    held_inline = " OR ".join(f"a.{c} IS NOT NULL" for c in inline)
    only_side = " OR ".join(f"(v.{c} IS NOT NULL AND a.{c} IS NULL)" for c in inline)
    if conn.execute("SELECT 1 FROM fact_vectors v JOIN atomic_facts a ON a.fact_id = v.fact_id "
                    f"WHERE {only_side} LIMIT 1").fetchone() is None:
        return "inline"
    if conn.execute(f"SELECT 1 FROM atomic_facts a WHERE {held_inline} LIMIT 1").fetchone() is None:
        return "side"
    return "mixed"


def _where(conn: Any) -> str:
    """The table a switch stages and swaps in: ``fact_vectors`` whenever the store has it (M086).

    It is decided by the schema, never by where the rows happen to be. Deciding from the data flipped the
    answer mid-switch when the facts already moved were erased, and the job went live with its new index
    while a surviving fact kept the old model's vector. Vectors still inline are taken across first
    (:func:`_settle`).
    """
    return "fact_vectors" if _fv.has_table(conn) else "atomic_facts"


def _settle(conn: Any) -> None:
    """Take every vector still inline to the side table. Caller holds the write transaction."""
    from superlocalmemory.storage import fact_vectors_move as mv

    if _where(conn) != "fact_vectors":
        return
    present = _columns(conn)
    live = [c for c in CANONICAL if c in present]
    twins = [next_name(c) for c in CANONICAL if next_name(c) in present]
    waiting = " OR ".join(f"{c} IS NOT NULL" for c in (*live, *twins))
    if not waiting or conn.execute(f"SELECT 1 FROM atomic_facts WHERE {waiting} LIMIT 1").fetchone() is None:
        return
    root = mv._data_root(conn)
    if root is not None and mv.held(root):
        raise _fv.SplitStoreSwitchError(
            "the vectors are being put back for a downgrade; finish that (or cancel it) before a model switch")
    mv.ensure_guards(conn)
    if twins:  # staged inline by an older version's switch that had not finished
        staged = " OR ".join(f"{t} IS NOT NULL" for t in twins)
        conn.execute(
            f"INSERT INTO fact_vectors (fact_id, profile_id, {', '.join(twins)}) "
            f"SELECT fact_id, profile_id, {', '.join(twins)} FROM atomic_facts WHERE {staged} "
            "ON CONFLICT(fact_id) DO UPDATE SET "
            + ", ".join(f"{t} = COALESCE(excluded.{t}, fact_vectors.{t})" for t in twins))
        conn.execute(f"UPDATE atomic_facts SET {', '.join(f'{t} = NULL' for t in twins)} WHERE {staged}")
    cursor = ""
    while True:
        result = mv.move_chunk(conn, after=cursor, for_switch=True)
        if result.cursor is None:
            break
        cursor = result.cursor


def next_expr(conn: Any, column: str, alias: str = "f") -> str:
    """SQL for the twin of ``column`` of the fact ``alias`` (a row of ``atomic_facts``), wherever it is."""
    twin = next_name(column)
    if _where(conn) == "fact_vectors":
        return f"(SELECT v.{twin} FROM fact_vectors v WHERE v.fact_id = {alias}.fact_id)"
    return f"{alias}.{twin}"


def live_columns(conn: Any) -> list[str]:
    if _where(conn) == "fact_vectors":
        return list(CANONICAL)
    present = _columns(conn)
    return [c for c in CANONICAL if c in present]


def next_name(column: str) -> str:
    return column + NEXT_SUFFIX


def ensure_next_columns(conn: Any) -> list[str]:
    """Add the ``*_next`` twins that are missing (O(1) each). Returns the live names."""
    _settle(conn)
    if _where(conn) == "fact_vectors":
        return list(CANONICAL)  # M086 made every twin
    present = _columns(conn)
    live = [c for c in CANONICAL if c in present]
    for column in live:
        if next_name(column) not in present:
            conn.execute(f"ALTER TABLE atomic_facts ADD COLUMN {next_name(column)} BLOB")
    return live


def write_next(conn: Any, fact_id: str, values: dict[str, bytes | None]) -> None:
    live = [c for c in CANONICAL if c in values]
    if _where(conn) == "fact_vectors":
        twins = [next_name(c) for c in live]
        conn.execute(
            f"INSERT INTO fact_vectors (fact_id, profile_id, {', '.join(twins)}) "
            f"SELECT fact_id, profile_id, {', '.join('?' for _ in twins)} FROM atomic_facts "
            "WHERE fact_id = ? "
            f"ON CONFLICT(fact_id) DO UPDATE SET {', '.join(f'{t} = excluded.{t}' for t in twins)}",
            (*(values[c] for c in live), fact_id))
        return
    sets = ", ".join(f"{next_name(c)} = ?" for c in live)
    conn.execute(f"UPDATE atomic_facts SET {sets} WHERE fact_id = ?",
                 (*(values[c] for c in live), fact_id))


def _recreate_vector_trigger(conn: Any) -> None:
    from superlocalmemory.storage import fact_search_changes as fsc

    present = _columns(conn)
    watched = tuple(c for c in fsc.VECTOR_COLUMNS if c in present)
    conn.execute(f"DROP TRIGGER IF EXISTS {fsc.trigger_name('update_vector')}")
    conn.execute(fsc.vector_trigger_sql(conn, watched))


def _rebind_hub_baseline_trigger(conn: Any) -> None:
    """The hub-baseline trigger names ``embedding`` too, and a rename carries it
    to the twin (see ``hub_baseline_trigger``): left there, the background clear
    of the twin deleted every baseline the switch had just published."""
    from superlocalmemory.storage import hub_baseline_trigger

    hub_baseline_trigger.rebind(conn)


def _sync_side_table(conn: Any) -> None:
    """The swap renamed the inline columns; ``fact_vectors`` (M086) must not keep the old model's vectors."""
    from superlocalmemory.storage import fact_vectors

    fact_vectors.after_inline_swap(conn)


def _log_every_vector_changed(conn: Any) -> None:
    from superlocalmemory.storage import fact_search_changes as fsc

    if not conn.execute("SELECT 1 FROM sqlite_master WHERE name = ?", (fsc.TABLE,)).fetchone():
        return
    conn.execute(f"INSERT INTO {fsc.TABLE} (profile_id, fact_id, what) "
                 "SELECT profile_id, fact_id, 'v' FROM atomic_facts")
    conn.execute(f"DELETE FROM {fsc.TABLE} WHERE seq <= "
                 f"(SELECT MAX(seq) FROM {fsc.TABLE}) - {fsc.RETAINED_CHANGES}")


def swap(conn: Any) -> list[str]:
    """Exchange every live column with its twin. Caller holds the write txn."""
    swapped = []
    _settle(conn)  # what was saved during the switch goes across first, so the rename covers it
    table = _where(conn)
    present = ({str(r[1]) for r in conn.execute(f"PRAGMA table_info({table})")})
    for column in CANONICAL:
        twin = next_name(column)
        if column not in present or twin not in present:
            continue
        conn.execute(f"ALTER TABLE {table} RENAME COLUMN {column} TO {column}{_SWAP_SUFFIX}")
        conn.execute(f"ALTER TABLE {table} RENAME COLUMN {twin} TO {column}")
        conn.execute(f"ALTER TABLE {table} RENAME COLUMN {column}{_SWAP_SUFFIX} TO {twin}")
        swapped.append(column)
    if table == "fact_vectors" and len(swapped) != len(CANONICAL):
        raise _fv.SplitStoreSwitchError(f"only {swapped} of the vector columns could be swapped; nothing changed")
    _recreate_vector_trigger(conn)
    _rebind_hub_baseline_trigger(conn)
    if table == "fact_vectors":
        # the mirror triggers' bodies name fact_vectors.embedding; the renames carried them to the twin
        _fv.rebind_triggers(conn)
    else:
        _sync_side_table(conn)
    _log_every_vector_changed(conn)
    return swapped


def missing_next(conn: Any, column: str = "embedding") -> int:
    """Facts whose twin is still empty (a row replaced after it was staged)."""
    twin = next_name(column)
    if _where(conn) == "fact_vectors":
        return int(conn.execute(
            f"SELECT COUNT(*) FROM atomic_facts a LEFT JOIN fact_vectors v ON v.fact_id = a.fact_id "
            f"WHERE v.{twin} IS NULL").fetchone()[0])
    if twin not in _columns(conn):
        return -1
    return int(conn.execute(f"SELECT COUNT(*) FROM atomic_facts WHERE {twin} IS NULL")
               .fetchone()[0])


def clear_next_chunk(conn: Any, after_rowid: int) -> int | None:
    """NULL the twins of the next CLEAR_CHUNK rows; the new cursor, None when done."""
    rows = conn.execute("SELECT rowid FROM atomic_facts WHERE rowid > ? ORDER BY rowid LIMIT ?",
                        (after_rowid, CLEAR_CHUNK)).fetchall()
    if not rows:
        return None
    last = int(rows[-1][0])
    # Both places, always: the move may have finished while the replaced values were still waiting to be
    # cleared, and a twin left behind in either is 3 KB of dead weight for every fact.
    twins = [next_name(c) for c in CANONICAL if next_name(c) in _columns(conn)]
    if twins:
        sets = ", ".join(f"{t} = NULL" for t in twins)
        where = " OR ".join(f"{t} IS NOT NULL" for t in twins)
        conn.execute(f"UPDATE atomic_facts SET {sets} WHERE rowid > ? AND rowid <= ? AND ({where})",
                     (after_rowid, last))
    if _fv.has_table(conn):
        side = [next_name(c) for c in CANONICAL]
        sets = ", ".join(f"{t} = NULL" for t in side)
        where = " OR ".join(f"{t} IS NOT NULL" for t in side)
        conn.execute(
            f"UPDATE fact_vectors SET {sets} WHERE fact_id IN (SELECT fact_id FROM atomic_facts "
            f"WHERE rowid > ? AND rowid <= ?) AND ({where})", (after_rowid, last))
    return last


__all__ = ["CANONICAL", "CLEAR_CHUNK", "clear_next_chunk", "ensure_next_columns", "layout",
           "live_columns", "missing_next", "next_expr", "next_name", "swap", "write_next"]
