# Copyright (c) 2026 Varun Pratap Bhardwaj / Qualixar
# Licensed under AGPL-3.0-or-later - see LICENSE file
"""Where the space in memory.db goes, and giving it back (4.2.37, WP-7).

* :func:`size_report` says, per table (its indexes rolled into it), how many MB it holds and how much of that
  is empty space inside pages, plus the free pages and how much a rewrite would return.
* :func:`record_size` keeps a short history in the data folder so ``slm db size`` can say what is growing.
* :func:`full_vacuum` rewrites the file once, switching it to ``auto_vacuum = INCREMENTAL`` on the way, so
  that from then on :func:`incremental_vacuum` can hand free pages back a few at a time in idle moments.

A full rewrite needs about 2.2x the file's size free on the disk and holds the store for roughly a minute per
3 GB; it checks the disk first and never starts without room. It must not run while a model switch is
building a new space (the switch stages its twin columns in the file as it is).

Row ids: SQLite documents that ``VACUUM`` MAY renumber the rowid of a table without an INTEGER PRIMARY KEY,
and the full-text index of ``atomic_facts`` is keyed by that rowid. This build's SQLite keeps rowids when it
copies a table; ``rowids_preserved`` is what proves it on the real file, and :func:`full_vacuum` refuses to
leave a file behind that fails it (the original is restored from the copy it took).
"""

from __future__ import annotations

import json
import os
import shutil
import sqlite3
import time
from collections.abc import Callable
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path
from typing import Any

#: Free disk needed, as a multiple of the database file, to rewrite it (the copy plus the log it grows).
MIN_FREE_FACTOR = 2.2
#: Below this much reclaimable space a full rewrite is not worth offering.
RECLAIM_FLOOR_BYTES = 64 * 1024 * 1024
#: The automatic rewrite runs again on an already-converted store only when this much of it is free.
AUTO_RECLAIM_FLOOR_BYTES = 256 * 1024 * 1024
AUTO_RECLAIM_SHARE = 0.25
HISTORY_FILE = "size_history.json"
HISTORY_KEEP = 60
_DAY_S = 86400.0


class CompactionError(RuntimeError):
    """A rewrite was refused or failed; the store is as it was."""


@dataclass(frozen=True)
class TableSize:
    name: str
    bytes: int
    unused_bytes: int


def _pragma(conn: sqlite3.Connection, name: str) -> int:
    return int(conn.execute(f"PRAGMA {name}").fetchone()[0])


def dbstat_available(conn: sqlite3.Connection) -> bool:
    try:
        conn.execute("SELECT 1 FROM dbstat LIMIT 1").fetchall()
        return True
    except sqlite3.Error:
        return False


def table_sizes(conn: sqlite3.Connection) -> list[TableSize]:
    """Every table with its indexes added in, largest first. Empty when this SQLite has no ``dbstat``."""
    if not dbstat_available(conn):
        return []
    owner = {str(n): str(t) for n, t in conn.execute(
        "SELECT name, tbl_name FROM sqlite_master WHERE type IN ('table', 'index')")}
    totals: dict[str, list[int]] = {}
    for name, pages, unused in conn.execute(
            "SELECT name, COUNT(*) * (SELECT page_size FROM pragma_page_size), COALESCE(SUM(unused), 0) "
            "FROM dbstat GROUP BY name"):
        table = owner.get(str(name), str(name))
        bucket = totals.setdefault(table, [0, 0])
        bucket[0] += int(pages)
        bucket[1] += int(unused)
    return sorted((TableSize(n, b, u) for n, (b, u) in totals.items()), key=lambda t: -t.bytes)


def size_report(db_path: str | Path, top: int = 15) -> dict[str, Any]:
    """A read-only picture of the file: totals, free pages, the biggest tables, and what a rewrite returns."""
    path = Path(db_path)
    with closing(sqlite3.connect(f"file:{path}?mode=ro", uri=True, timeout=60)) as conn:
        page_size, pages = _pragma(conn, "page_size"), _pragma(conn, "page_count")
        free = _pragma(conn, "freelist_count")
        tables = table_sizes(conn)
        auto_vacuum = _pragma(conn, "auto_vacuum")
    wal = Path(str(path) + "-wal")
    unused = sum(t.unused_bytes for t in tables)
    return {
        "file_bytes": pages * page_size,
        "wal_bytes": wal.stat().st_size if wal.exists() else 0,
        "page_size": page_size,
        "free_pages": free,
        "free_bytes": free * page_size,
        "unused_in_pages_bytes": unused,
        "reclaimable_bytes": free * page_size + unused,
        "auto_vacuum": {0: "none", 1: "full", 2: "incremental"}.get(auto_vacuum, str(auto_vacuum)),
        "dbstat": bool(tables),
        "tables": [{"name": t.name, "bytes": t.bytes, "unused_bytes": t.unused_bytes} for t in tables[:top]],
    }


def disk_check(db_path: str | Path) -> tuple[bool, int, int]:
    """``(enough, free bytes, needed bytes)`` for a full rewrite of this file."""
    size = Path(db_path).stat().st_size
    needed = int(size * MIN_FREE_FACTOR)
    free = shutil.disk_usage(Path(db_path).parent).free
    return free >= needed, free, needed


# -- growth history -----------------------------------------------------------------------------------------

def record_size(data_root: Path, report: dict[str, Any], now: float | None = None) -> None:
    """Append today's sizes (at most one entry a day), keeping the last ``HISTORY_KEEP``."""
    now = time.time() if now is None else now
    path = Path(data_root) / HISTORY_FILE
    try:
        history = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        history = []
    if history and now - float(history[-1]["at"]) < _DAY_S:
        return
    history.append({"at": now, "file_bytes": report["file_bytes"],
                    "tables": {t["name"]: t["bytes"] for t in report["tables"]}})
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(history[-HISTORY_KEEP:]), encoding="utf-8")
    os.replace(tmp, path)


def growth_per_week(data_root: Path, report: dict[str, Any], now: float | None = None) -> dict[str, int]:
    """Bytes gained per week by each table, from the oldest entry at least a day old; {} with no history."""
    now = time.time() if now is None else now
    try:
        history = json.loads((Path(data_root) / HISTORY_FILE).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    old = next((h for h in history if now - float(h["at"]) >= _DAY_S), None)
    if old is None:
        return {}
    weeks = max((now - float(old["at"])) / (7 * _DAY_S), 1 / 7)
    return {t["name"]: int((t["bytes"] - old["tables"].get(t["name"], 0)) / weeks) for t in report["tables"]}


# -- rewriting ----------------------------------------------------------------------------------------------

def rowid_map(conn: sqlite3.Connection, table: str = "atomic_facts", key: str = "fact_id") -> dict[str, int]:
    return {str(k): int(r) for r, k in conn.execute(f"SELECT rowid, {key} FROM {table}")}


def rowids_preserved(before: dict[str, int], after: dict[str, int]) -> bool:
    return before == after


@dataclass(frozen=True)
class VacuumResult:
    bytes_before: int
    bytes_after: int
    seconds: float
    auto_vacuum: str
    rowids_checked: int


def needs_full_vacuum(report: dict[str, Any]) -> bool:
    """Worth offering: the file is not yet in incremental mode, or a rewrite would return real space."""
    return report["auto_vacuum"] != "incremental" or report["reclaimable_bytes"] >= RECLAIM_FLOOR_BYTES


#: The safety copy a rewrite takes, in the folder erasure already searches, so a copy left by a killed run is
#: never a copy of the store that nothing knows about.
SAFETY_PREFIX = "pre-vacuum-"


def _take_the_store(conn: sqlite3.Connection) -> None:
    """Hold SQLite's exclusive lock until ``conn`` closes: no other connection, in this process or another,
    can read or write the file, so neither the safety copy nor a roll back can miss someone else's save."""
    try:
        conn.execute("PRAGMA locking_mode = EXCLUSIVE")
        conn.execute("BEGIN IMMEDIATE")
        conn.execute("COMMIT")
    except sqlite3.OperationalError as exc:
        raise CompactionError("the store is open in SuperLocalMemory or another program. Stop it, close the "
                              "editors and agents that use it (their SLM connection keeps the file open), and "
                              "run this again. Nothing was changed.") from exc


def full_vacuum(db_path: str | Path, *, progress: Callable[[str], None] | None = None,
                busy_timeout_s: float = 30.0) -> VacuumResult:
    """Rewrite the file once, in incremental mode, holding the store exclusively throughout.

    Refuses without disk room, while anything else has the store open, or while a model switch is staging
    vectors. Verifies the result (integrity, and that every fact kept its rowid, which the full-text index
    depends on) and rolls back from its safety copy, through the same locked connection, if the check fails.
    """
    say = progress or (lambda _m: None)
    path = Path(db_path)
    enough, free, needed = disk_check(path)
    if not enough:
        raise CompactionError(
            f"not enough free disk space: {free:,} bytes free, {needed:,} needed. Nothing was changed.")
    folder = path.parent / "backups"
    with closing(sqlite3.connect(str(path), timeout=busy_timeout_s, isolation_level=None)) as conn:
        from superlocalmemory.storage import vector_parity

        _take_the_store(conn)
        if vector_parity.reindex_in_progress(conn):
            raise CompactionError("a model switch is in progress; try again when it is over. Nothing was changed.")
        conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
        before_ids = rowid_map(conn) if _has(conn, "atomic_facts") else {}
        before_bytes = path.stat().st_size
        say("taking a safety copy first")
        folder.mkdir(exist_ok=True)
        for stale in folder.glob(f"{SAFETY_PREFIX}*.db"):  # left by a run that was killed
            stale.unlink()
        backup = folder / f"{SAFETY_PREFIX}{time.strftime('%Y%m%dT%H%M%S')}.db"
        with closing(sqlite3.connect(str(backup))) as copy:
            conn.backup(copy)
        try:
            started = time.monotonic()
            say("rewriting the file")
            conn.execute("PRAGMA auto_vacuum = INCREMENTAL")
            conn.execute("VACUUM")
            conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
            seconds = time.monotonic() - started
            if conn.execute("PRAGMA quick_check").fetchone()[0] != "ok":
                raise CompactionError("the rewritten file failed its integrity check")
            after_ids = rowid_map(conn) if _has(conn, "atomic_facts") else {}
            if not rowids_preserved(before_ids, after_ids):
                raise CompactionError("the rewrite renumbered rows the full-text index depends on")
            mode = {0: "none", 1: "full", 2: "incremental"}[_pragma(conn, "auto_vacuum")]
        except BaseException as exc:
            try:
                with closing(sqlite3.connect(str(backup))) as copy:
                    copy.backup(conn)
            except sqlite3.Error as restore_error:
                raise CompactionError(f"the rewrite failed and the store could not be rolled back "
                                      f"({restore_error}); a copy from before it is at {backup}") from exc
            backup.unlink(missing_ok=True)
            raise
        backup.unlink(missing_ok=True)
    return VacuumResult(before_bytes, path.stat().st_size, round(seconds, 1), mode, len(before_ids))


def _auto_enabled(data_root: Path) -> bool:
    env = os.environ.get("SLM_AUTO_VACUUM")
    if env is not None:
        return env.strip().lower() not in {"0", "off", "false", "no"}
    from superlocalmemory.core.config import config_flag

    return config_flag("maintenance", "auto_vacuum", True, base_dir=data_root) is not False


def _auto_due(path: Path) -> bool:
    """Not yet able to give space back a little at a time, or mostly empty."""
    with closing(sqlite3.connect(f"{path.resolve().as_uri()}?mode=ro", uri=True, timeout=0)) as conn:
        if _pragma(conn, "auto_vacuum") != 2:
            return True
        free = _pragma(conn, "freelist_count")
        pages = _pragma(conn, "page_count")
        size = _pragma(conn, "page_size")
    return free * size >= AUTO_RECLAIM_FLOOR_BYTES and free >= pages * AUTO_RECLAIM_SHARE


def auto_full_vacuum(db_path: str | Path) -> dict[str, Any]:
    """The daemon's one-time rewrite, run at start before it opens the store (plan 4.2.37, 5.2).

    Skips at once, without waiting, when any other program has the store open. Never raises: whatever goes
    wrong, the daemon starts and ``slm doctor`` still offers ``slm db vacuum``.
    """
    path = Path(db_path)
    try:
        if not path.is_file():
            return {"ran": False, "reason": "no store"}
        if not _auto_enabled(path.parent):
            return {"ran": False, "reason": "switched off"}
        if not _auto_due(path):
            return {"ran": False, "reason": "not needed"}
        result = full_vacuum(path, busy_timeout_s=0)
    except Exception as exc:  # noqa: BLE001 - tidying never stops the daemon
        return {"ran": False, "reason": str(exc)}
    return {"ran": True, "bytes_before": result.bytes_before, "bytes_after": result.bytes_after,
            "seconds": result.seconds}


def incremental_vacuum(conn: sqlite3.Connection, pages: int = 256) -> int:
    """Hand up to ``pages`` free pages back to the disk; the number actually returned (0 when none, or when the
    file is not in incremental mode)."""
    if _pragma(conn, "auto_vacuum") != 2:
        return 0
    before = _pragma(conn, "freelist_count")
    if before == 0:
        return 0
    conn.execute(f"PRAGMA incremental_vacuum({int(pages)})").fetchall()
    return before - _pragma(conn, "freelist_count")


def _has(conn: sqlite3.Connection, table: str) -> bool:
    return bool(conn.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name=?", (table,)).fetchone())


__all__ = ["AUTO_RECLAIM_FLOOR_BYTES", "auto_full_vacuum", "CompactionError", "HISTORY_FILE", "MIN_FREE_FACTOR", "RECLAIM_FLOOR_BYTES", "TableSize", "VacuumResult",
           "dbstat_available", "disk_check", "full_vacuum", "growth_per_week", "incremental_vacuum",
           "needs_full_vacuum", "record_size", "rowid_map", "rowids_preserved", "size_report", "table_sizes"]
