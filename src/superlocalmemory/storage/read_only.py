# Copyright (c) 2026 Varun Pratap Bhardwaj / Qualixar
# Licensed under AGPL-3.0-or-later - see LICENSE file
"""A connection to a store that cannot write, for work that only reads."""

from __future__ import annotations

import sqlite3
from pathlib import Path


def open_read_only(db_path: str | Path, *, timeout: float = 10.0) -> sqlite3.Connection:
    conn = sqlite3.connect(f"{Path(db_path).resolve().as_uri()}?mode=ro", uri=True, timeout=timeout)
    try:
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA query_only=ON")
    except BaseException:
        conn.close()
        raise
    return conn


__all__ = ["open_read_only"]
