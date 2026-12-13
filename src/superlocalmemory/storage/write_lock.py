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
A thread marked foreground (the canonical writer) gets the next release,
ahead of every background writer already waiting. One that has waited
``BACKGROUND_PATIENCE_S`` is served next, so background work is delayed,
never shut out. A thread that already holds the lock never waits.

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
from collections import deque
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

#: A background writer that has waited this long is served next, ahead of any foreground writer.
BACKGROUND_PATIENCE_S = 5.0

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


class _Waiter:
    """One thread waiting its turn. ``signal`` is released by whoever hands the lock to it."""

    __slots__ = ("ident", "signal", "since", "granted")

    def __init__(self) -> None:
        self.ident = threading.get_ident()
        self.signal = threading.Lock()
        self.signal.acquire()
        self.since = time.monotonic()
        self.granted = False


class WriteLock:
    """A re-entrant lock that is handed on in arrival order, foreground writers first.

    ``release`` gives the lock straight to the next waiter, so a thread that releases and takes it again in a
    loop goes to the back of the queue. ``threading.RLock`` does not promise that: on Python 3.12 and 3.13 a
    looping writer kept a waiting one out for seconds. So the lock is free only when nobody is waiting.
    """

    def __init__(self) -> None:
        self._guard = threading.Lock()
        self._owner: int | None = None
        self._depth = 0
        self._first: deque[_Waiter] = deque()
        self._others: deque[_Waiter] = deque()

    def acquire(self, blocking: bool = True, timeout: float = -1) -> bool:
        me = threading.get_ident()
        with self._guard:
            if self._owner == me:  # re-entry never waits for anyone
                self._depth += 1
                return True
            if self._owner is None:
                self._owner, self._depth = me, 1
                return True
            if not blocking:
                return False
            waiter = _Waiter()
            queue = self._first if is_foreground() else self._others
            queue.append(waiter)
        try:
            if waiter.signal.acquire(timeout=-1 if timeout is None or timeout < 0 else timeout):
                return True
        except BaseException:
            with self._guard:
                if waiter.granted:
                    self._hand_over()
                else:
                    queue.remove(waiter)
            raise
        with self._guard:
            if waiter.granted:  # handed over just as it gave up
                return True
            queue.remove(waiter)
            return False

    def release(self) -> None:
        with self._guard:
            if self._owner != threading.get_ident():
                raise RuntimeError("cannot release a write lock this thread does not hold")
            self._depth -= 1
            if not self._depth:
                self._hand_over()

    def _hand_over(self) -> None:
        """Give the lock to the next waiter, or free it. The caller holds ``_guard``."""
        queue = self._first
        overdue = self._others and time.monotonic() - self._others[0].since >= BACKGROUND_PATIENCE_S
        if self._others and (not queue or overdue):
            queue = self._others
        if not queue:
            self._owner, self._depth = None, 0
            return
        waiter = queue.popleft()
        waiter.granted = True
        self._owner, self._depth = waiter.ident, 1
        waiter.signal.release()

    __enter__ = acquire

    def __exit__(self, *exc: object) -> None:
        self.release()

    def _is_owned(self) -> bool:
        return self._owner == threading.get_ident()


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
