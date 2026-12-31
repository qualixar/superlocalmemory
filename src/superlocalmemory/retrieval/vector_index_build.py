# Copyright (c) 2026 Varun Pratap Bhardwaj / Qualixar
# Licensed under AGPL-3.0-or-later - see LICENSE file
# Part of SuperLocalMemory V3 | https://qualixar.com | https://varunpratap.com

"""Decode a profile's stored vectors for the in-memory index in a child process.

WHY
---
Most stored embeddings are JSON text. Building the in-memory vector index
decodes every one of them -- on a copy of a 22k-fact store, about 2 s of pure
interpreter time on the daemon's warm-up thread, just as the first recalls
arrive. Sampled: a recall 7.5 s after the daemon became ready took 3.7 s while
its database reads waited on the interpreter lock behind that decoding.

WHAT THIS DOES
--------------
A spawned low-priority child (core/background_process) reads the same rows
with the same predicate and decodes them with the same function
(``canonical_vector_index.normalized_vector``), writing each row to a private
file beside the store. The daemon maps that file and deletes its name at once, so
nothing outlives the process. The freshness rule is untouched: the cache read the
change-log head before asking, and the child reads the rows after, so a write
in between is applied again on the next read, never skipped
(retrieval/change_tracked.py). If the child cannot run, the caller builds in
place exactly as before.

WHY A MAPPED FILE
-----------------
Until 4.2.46 the matrix came back through a pipe: the received bytes, then a
writable copy. For 64k memories that was 196 MB of index and 390 MB of freed blocks
the macOS allocator kept. Mapped pages hold the same bytes, exist once, and can be
dropped and read again when a small machine needs the room. The map is private
(copy on write): a changed vector touches only its own page, never the file. It has
spare rows, as the grown matrix does, so new memories do not copy it either.
Windows cannot delete a mapped file, so it keeps the pipe.
"""

from __future__ import annotations

import logging
import os
import sqlite3
import sys
import tempfile
from contextlib import closing
from pathlib import Path
from typing import Any

import numpy as np

from superlocalmemory.storage import fact_vectors as _fv

logger = logging.getLogger(__name__)

TIMEOUT_SECONDS = 300.0
_FILE_PREFIX = ".slm-vector-index-"
_WRITE_ROWS = 512


def _rows(conn: sqlite3.Connection, profile_id: str) -> Any:
    """The profile's visible ``(fact_id, embedding)`` rows, in index order."""
    from superlocalmemory.storage.database import visible_fact_clause_for_connection

    conn.execute("PRAGMA query_only=ON")
    return conn.execute(
        f"SELECT fact_id, {_fv.col_expr(conn, 'embedding')} AS embedding FROM atomic_facts "
        f"WHERE profile_id = ?{visible_fact_clause_for_connection(conn)} ORDER BY fact_id",
        (profile_id,))


def child_file(db_path: str, profile_id: str, dim: int, out_path: str) -> list[str]:
    """Runs in the child: writes the matrix to ``out_path`` row by row; returns the ids."""
    from superlocalmemory.retrieval.canonical_vector_index import normalized_vector

    ids: list[str] = []
    with (closing(sqlite3.connect(f"file:{db_path}?mode=ro", uri=True, timeout=10.0)) as conn,
          open(out_path, "r+b", buffering=_WRITE_ROWS * dim * 4) as out):
        for fact_id, raw in _rows(conn, profile_id):
            vec = normalized_vector(raw, fact_id, dim)
            if vec is not None:
                ids.append(str(fact_id))
                out.write(vec.tobytes())
    return ids


def child_arrays(db_path: str, profile_id: str, dim: int) -> tuple[list[str], bytes]:
    """Runs in the child: ``(ids, matrix bytes)`` for the profile's visible facts."""
    from superlocalmemory.retrieval.canonical_vector_index import partition_arrays

    with closing(sqlite3.connect(f"file:{db_path}?mode=ro", uri=True, timeout=10.0)) as conn:
        ids, matrix = partition_arrays(_rows(conn, profile_id), dim)
    return ids, matrix.astype(np.float32, copy=False).tobytes()


def arrays_in_child(db: Any, profile_id: str, dim: int) -> tuple[list[str], np.ndarray] | None:
    """The child's ``(ids, matrix)``, or None to build in place.

    The matrix may have more rows than there are ids: room for new memories.
    """
    db_path = getattr(db, "db_path", None)
    if db_path is None:
        return None
    try:
        if sys.platform == "win32":
            return _through_a_pipe(str(db_path), profile_id, int(dim))
        return _through_a_file(Path(str(db_path)), profile_id, int(dim))
    except Exception as exc:  # noqa: BLE001 -- the in-place build is the fallback
        logger.warning("vector index decode in a separate process failed (%s); "
                       "building in place", type(exc).__name__)
        return None


def _through_a_pipe(db_path: str, profile_id: str, dim: int) -> tuple[list[str], np.ndarray]:
    from superlocalmemory.core.background_process import run_in_child

    ids, raw = run_in_child(child_arrays, db_path, profile_id, dim, timeout=TIMEOUT_SECONDS)
    return ids, np.frombuffer(bytearray(raw), dtype=np.float32).reshape(len(ids), dim)


def _through_a_file(db_path: Path, profile_id: str, dim: int) -> tuple[list[str], np.ndarray]:
    from superlocalmemory.core.background_process import run_in_child

    _remove_leftovers(db_path.parent)
    handle, name = tempfile.mkstemp(prefix=_FILE_PREFIX, dir=db_path.parent)  # mode 0600
    try:
        ids = run_in_child(child_file, str(db_path), profile_id, dim, name, timeout=TIMEOUT_SECONDS)
        if os.fstat(handle).st_size != len(ids) * dim * 4:
            raise ValueError("the decoded matrix does not fit its ids")
        if not ids:
            return [], np.zeros((0, dim), dtype=np.float32)
        capacity = len(ids) + max(64, len(ids) // 2)
        os.ftruncate(handle, capacity * dim * 4)  # sparse: the spare rows take no space
        with os.fdopen(os.dup(handle), "rb") as opened:
            mapped = np.memmap(opened, dtype=np.float32, mode="c", shape=(capacity, dim))
        return ids, np.asarray(mapped)
    finally:
        os.close(handle)
        os.unlink(name)


def _remove_leftovers(folder: Path) -> None:
    """Files of a daemon killed mid-build. One daemon owns a store, and it builds one
    index at a time under the cache lock, so any that exist now are nobody's."""
    for stale in folder.glob(f"{_FILE_PREFIX}*"):
        try:
            stale.unlink()
        except OSError:
            logger.debug("could not remove a leftover vector index file", exc_info=True)


__all__ = ["arrays_in_child", "child_arrays", "child_file"]
