# Copyright (c) 2026 Varun Pratap Bhardwaj / Qualixar
# Licensed under AGPL-3.0-or-later - see LICENSE file
"""The ``slm doctor`` row for space in memory.db (4.2.37).

Says how big the file is, how much a one-time rewrite would return, whether free pages already go back to the
disk on their own, and how far the move of vectors into their own table has got. A WARN only when the space
is worth the trouble (at least 1 GB and a fifth of the file); otherwise the same facts as a PASS. Read-only.
"""

from __future__ import annotations

import sqlite3
from contextlib import closing
from pathlib import Path

from superlocalmemory.storage import compaction

#: A rewrite is flagged when it would return at least this much AND at least this share of the file.
WARN_BYTES = 1024 ** 3
WARN_SHARE = 0.20

FIX = "Stop SuperLocalMemory and run `slm db vacuum` (`slm db size` shows where the space is)"


def _mb(n: int) -> str:
    return f"{n / 1048576:,.0f} MB"


def _vectors(db_path: Path) -> str:
    from superlocalmemory.storage import fact_vectors_move as mv

    try:
        with closing(sqlite3.connect(f"file:{db_path}?mode=ro", uri=True, timeout=30)) as conn:
            if not mv.ready(conn):
                return ""
            s = mv.status(conn)
    except sqlite3.Error:
        return ""
    if s["inline"] == 0:
        return f"; {s['side']} memories' vectors are in their own table"
    return f"; {s['inline']} memories' vectors are still being moved to their own table"


def space_finding(db_path: str | Path) -> tuple[str, str, str]:
    """``(status, detail, fix)`` for the memory store at ``db_path``."""
    path = Path(db_path)
    report = compaction.size_report(path, top=3)
    size, reclaim = report["file_bytes"], report["reclaimable_bytes"]
    detail = (f"{_mb(size)}; {_mb(reclaim)} could be returned by a one-time rewrite; "
              f"space returns {report['auto_vacuum']}{_vectors(path)}")
    if reclaim >= WARN_BYTES and reclaim >= size * WARN_SHARE:
        return "WARN", detail, FIX
    return "PASS", detail, ""


__all__ = ["FIX", "WARN_BYTES", "WARN_SHARE", "space_finding"]
