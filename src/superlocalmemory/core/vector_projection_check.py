# Copyright (c) 2026 Varun Pratap Bhardwaj / Qualixar
# Licensed under AGPL-3.0-or-later - see LICENSE file
# Part of SuperLocalMemory V3 | https://qualixar.com | https://varunpratap.com

"""Is the Lance copy of the vectors complete, and how it is made so (#368).

Lance is a derived copy that recall reads instead of sqlite-vec on a promoted store,
with one search in fifty compared. Nothing compared its CONTENT with the store: a
copy emptied by hand, or made for the ``default`` profile only, was marked active
and recall quietly missed every memory it did not hold.

A memory counts as missing when recall may return it, it has a sqlite-vec row, the
copy has no row for it, and it is not already queued for projection. Only missing
rows are written, straight from sqlite-vec, so the copy ends with the same vectors.
"""

from __future__ import annotations

import logging
import sqlite3
from collections.abc import Callable
from pathlib import Path
from typing import Any

from superlocalmemory.storage.sqlite_vectors import (
    CanonicalVectorError,
    _visible_facts,
    load_sqlite_vec_extension,
)

logger = logging.getLogger(__name__)

_CHUNK = 500
#: Each write is one Lance version, so batches are large; about 6 MB of floats.
_WRITE_ROWS = 2_000


def _connect(db_path: str | Path) -> sqlite3.Connection:
    conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True, timeout=30.0)
    try:
        conn.execute("PRAGMA query_only=ON")
    except BaseException:
        conn.close()
        raise
    return conn


def _has_table(conn: sqlite3.Connection, name: str) -> bool:
    return conn.execute("SELECT 1 FROM sqlite_master WHERE name = ?", (name,)).fetchone() is not None


def _indexed(conn: sqlite3.Connection) -> dict[str, int]:
    """fact id -> sqlite-vec row of every memory recall may return, not queued."""
    if not (_has_table(conn, "embedding_metadata") and _has_table(conn, "atomic_facts")):
        return {}
    queued = ""
    if _has_table(conn, "projection_outbox"):
        queued = " AND em.fact_id NOT IN (SELECT fact_id FROM projection_outbox)"
    return {str(f): int(r) for f, r in conn.execute(
        "SELECT em.fact_id, em.vec_rowid FROM embedding_metadata em "
        "JOIN atomic_facts af ON af.fact_id = em.fact_id AND af.profile_id = em.profile_id "
        "WHERE em.vec_rowid IS NOT NULL" + _visible_facts(conn) + queued)}


def missing_rows(db_path: str | Path, held: set[str]) -> list[int]:
    """sqlite-vec rows of the memories the copy does not hold.

    A metadata row whose vector is gone is not missing: sqlite-vec cannot find that
    memory either. Raises when the vectors cannot be read, and only then."""
    conn = _connect(db_path)
    try:
        rowids = [row for fact_id, row in _indexed(conn).items() if fact_id not in held]
        if not rowids:
            return []
        load_sqlite_vec_extension(conn)
        real: list[int] = []
        for start in range(0, len(rowids), _CHUNK):
            part = rowids[start:start + _CHUNK]
            marks = ",".join("?" * len(part))
            real += [int(r[0]) for r in conn.execute(
                f"SELECT rowid FROM fact_embeddings WHERE rowid IN ({marks})", part)]
        return real
    finally:
        conn.close()


def _records(conn: sqlite3.Connection, rowids: list[int], decode: Callable[[bytes], list[float]]
             ) -> dict[str, list[tuple[str, list[float], str]]]:
    """profile -> ``(fact id, vector, tier)`` for these rows, re-checked as visible."""
    out: dict[str, list[tuple[str, list[float], str]]] = {}
    for start in range(0, len(rowids), _CHUNK):
        part = rowids[start:start + _CHUNK]
        marks = ",".join("?" * len(part))
        for fact_id, profile_id, tier, blob in conn.execute(
                "SELECT em.fact_id, af.profile_id, COALESCE(af.lifecycle, 'active'), fe.embedding "
                "FROM fact_embeddings fe JOIN embedding_metadata em ON em.vec_rowid = fe.rowid "
                "JOIN atomic_facts af ON af.fact_id = em.fact_id AND af.profile_id = em.profile_id "
                f"WHERE fe.rowid IN ({marks})" + _visible_facts(conn), part):
            out.setdefault(str(profile_id), []).append((str(fact_id), decode(blob), str(tier)))
    return out


def add_rows(db_path: str | Path, backend: Any, rowids: list[int],
             stop: Callable[[], bool] = lambda: False) -> int:
    """Write these vectors to the copy, every profile; the number written."""
    written = 0
    conn = _connect(db_path)
    try:
        load_sqlite_vec_extension(conn)
        for start in range(0, len(rowids), _WRITE_ROWS):
            if stop():
                break
            batch = _records(conn, rowids[start:start + _WRITE_ROWS], backend._decode_vector_blob)
            for profile_id, rows in batch.items():
                written += backend.add_vectors(
                    [r[0] for r in rows], [r[1] for r in rows], [r[2] for r in rows], profile_id)
    finally:
        conn.close()
    return written


def complete(db_path: str | Path, backend: Any, stop: Callable[[], bool] = lambda: False,
             passes: int = 5) -> bool:
    """Add what is missing until nothing is; False when it could not be finished."""
    for _ in range(passes):
        rows = missing_rows(db_path, set(backend.fact_ids()))
        if not rows:
            return True
        if stop() or not add_rows(db_path, backend, rows, stop):
            return False
    return not missing_rows(db_path, set(backend.fact_ids()))


__all__ = ["CanonicalVectorError", "add_rows", "complete", "missing_rows"]
