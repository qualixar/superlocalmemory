# Copyright (c) 2026 Varun Pratap Bhardwaj / Qualixar
# Licensed under AGPL-3.0-or-later - see LICENSE file
# Part of SuperLocalMemory V3 | https://qualixar.com

"""Process-level per-path write-lock registry for memory.db.

ALL code that writes to a given SQLite file MUST acquire the lock returned
by ``get_write_lock(db_path)`` BEFORE opening a sqlite3 connection for
writing.  This serialises writes at the Python layer so that only ONE
sqlite3 connection holds the SQLite WAL write lock at any instant, which
eliminates all SQLITE_BUSY retries within the process.

Invariant
---------
Every memory.db write path in the process acquires the same RLock before
touching sqlite3.  Because SQLite WAL mode allows one writer at a time, a
Python-level RLock gives us the same serialisation guarantee while
completely avoiding the SQLITE_BUSY / busy_timeout retry loop.

Lock ordering rule (must never be violated)
-------------------------------------------
    get_write_lock(memory.db)  ←  OUTERMOST
        ↳  VectorStore._lock   (inner — VectorStore in-memory state)
            ↳  sqlite3 write transaction (BEGIN … COMMIT)

Re-entrancy
-----------
``threading.RLock`` is used so that the same thread can re-acquire the
lock without deadlocking.  This is required by the self-heal backfill
pattern::

    with db._lock:          # db._lock IS get_write_lock(memory.db)
        vs.upsert(...)      # also calls get_write_lock → re-entrant OK

A save goes first
-----------------
``remember``'s durable write must not queue behind background writers
(maintenance, enrichment, consolidation each re-take the lock in loops).
A thread marked foreground (the canonical writer) takes the next release;
while it is waiting every other writer stands aside, for at most
``BACKGROUND_PATIENCE_S`` so background work is delayed, never shut out.
A thread that already holds the lock is never made to stand aside.

Usage
-----
    from superlocalmemory.storage.write_lock import get_write_lock

    with get_write_lock(db_path):
        conn = sqlite3.connect(str(db_path))
        conn.execute("INSERT INTO ...")
        conn.commit()
        conn.close()
"""
from __future__ import annotations

import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

#: How long a background writer stands aside before it queues like anyone else.
BACKGROUND_PATIENCE_S = 5.0
#: How often a background writer looks again while it stands aside.
_LOOK_AGAIN_S = 0.002

_role = threading.local()


def is_foreground() -> bool:
    return getattr(_role, "foreground", False)


def mark_thread_foreground() -> None:
    """For a thread whose whole job is the foreground write (the canonical writer)."""
    _role.foreground = True


@contextmanager
def foreground() -> Iterator[None]:
    """Writes made inside go ahead of background writers."""
    before = is_foreground()
    _role.foreground = True
    try:
        yield
    finally:
        _role.foreground = before


class WriteLock:
    """A re-entrant lock in which foreground writers go first."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._guard = threading.Lock()
        self._foreground_waiting = 0

    def acquire(self, blocking: bool = True, timeout: float = -1) -> bool:
        if self._lock._is_owned():  # re-entry never waits for anyone
            return self._lock.acquire()
        if is_foreground():
            return self._acquire_first(blocking, timeout)
        return self._acquire_after_foreground(blocking, timeout)

    def _acquire_first(self, blocking: bool, timeout: float) -> bool:
        if self._lock.acquire(blocking=False):
            return True
        if not blocking:
            return False
        with self._guard:
            self._foreground_waiting += 1
        try:
            return self._lock.acquire(timeout=timeout)
        finally:
            with self._guard:
                self._foreground_waiting -= 1

    def _acquire_after_foreground(self, blocking: bool, timeout: float) -> bool:
        started = time.monotonic()
        give_up = None if timeout is None or timeout < 0 else started + timeout
        while True:
            if not self._foreground_waiting and self._lock.acquire(blocking=False):
                return True
            now = time.monotonic()
            if not blocking or (give_up is not None and now >= give_up):
                return False
            if now - started >= BACKGROUND_PATIENCE_S:  # waited long enough: queue like anyone else
                return self._lock.acquire(timeout=-1 if give_up is None else give_up - now)
            time.sleep(_LOOK_AGAIN_S)

    def release(self) -> None:
        self._lock.release()

    __enter__ = acquire

    def __exit__(self, *exc: object) -> None:
        self.release()

    def _is_owned(self) -> bool:
        return self._lock._is_owned()


# Registry: resolved absolute path string → lock.
# Protected by its own Lock so the registry itself is thread-safe.
_registry: dict[str, WriteLock] = {}
_registry_lock = threading.Lock()


def get_write_lock(db_path: str | Path) -> WriteLock:
    """Return the process-level write-serialisation lock for *db_path*.

    Resolves the path to its canonical absolute form before hashing so
    that relative paths, ``.`` components, and symlinks all map to the
    same lock as their resolved target.  Creates a new ``RLock`` on first
    call for each unique resolved path.  Thread-safe.

    Parameters
    ----------
    db_path:
        Path to the SQLite database file.  The file need not exist yet.

    Returns
    -------
    WriteLock
        The shared write-serialisation lock for *db_path*.  All writers
        of this file in the current process share the same object.
    """
    p = Path(db_path)
    try:
        key = str(p.resolve())
    except OSError:
        # File doesn't exist yet; use absolute path as best-effort key.
        key = str(p.absolute())

    with _registry_lock:
        if key not in _registry:
            _registry[key] = WriteLock()
        return _registry[key]


__all__ = ["BACKGROUND_PATIENCE_S", "WriteLock", "foreground", "get_write_lock", "is_foreground",
           "mark_thread_foreground"]
