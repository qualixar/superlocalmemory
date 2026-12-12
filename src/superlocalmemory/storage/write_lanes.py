# Copyright (c) 2026 Varun Pratap Bhardwaj / Qualixar
# Licensed under AGPL-3.0-or-later - see LICENSE file
"""Two lanes onto one SQLite file: foreground writes always win, background batches yield.

Every writer of ``memory.db`` in the daemon takes ONE lock (``write_lock.get_write_lock``): remember's
durable write, a correction, a delete. Those paths are many and are the heart of the product; this
module does not touch them. It gives background work (lane 2) a way to write that can never make a
foreground write wait long:

* Lane 2 is never a WAITER. It tries the lock without blocking and, when it is busy, sleeps 5 ms and
  tries again, so every foreground thread already queued for the lock is served first.
* One chunk is one transaction, at most ``max_rows`` rows and sized so it takes at most ``max_ms``
  (the chunk shrinks when a write ran over, grows back when it ran well under). The lock is released
  at the end of the chunk and lane 2 sleeps ``yield_ms`` before it tries again, so the longest a
  foreground write can wait behind lane 2 is one chunk.
* Rows are produced before the lock is taken, never while holding it.
* If lane 2 cannot get the lock for ``lane2_patience_s`` it records ``lane2_starved`` (shown by
  ``status``) and keeps trying. It never forces its way in: background work may be late, remember
  may not be slow.

A priority or fair lock in place of the RLock would touch every writer; that risk to the heart was
rejected (WP-4 spec D3).
"""

from __future__ import annotations

import logging
import threading
import time
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from superlocalmemory.storage.write_lock import get_write_lock

logger = logging.getLogger(__name__)

_POLL_S = 0.005


@dataclass(frozen=True)
class LaneResult:
    rows: int
    chunks: int
    starved: int
    stopped: bool = False


class WriteLanes:
    """The lane-2 writer for one database file."""

    def __init__(self, db_path: str | Path, *, max_ms: float = 50.0, max_rows: int = 500, yield_ms: float = 10.0,
                 lane2_patience_s: float = 30.0, lock: Any = None, clock: Callable[[], float] = time.monotonic,
                 sleep: Callable[[float], None] = time.sleep) -> None:
        self._max_s = max_ms / 1000.0
        self._max_rows = max(1, int(max_rows))
        self._yield_s = yield_ms / 1000.0
        self._patience_s = lane2_patience_s
        self._lock = lock if lock is not None else get_write_lock(db_path)
        self._clock, self._sleep = clock, sleep
        self._target = self._max_rows
        self._stats_lock = threading.Lock()
        self._stats = {"lane2_rows": 0, "lane2_chunks": 0, "lane2_starved": 0, "lane2_last_chunk_ms": 0.0}

    def stats(self) -> dict[str, Any]:
        with self._stats_lock:
            return {**self._stats, "lane2_chunk_rows": self._target}

    def lane2_chunk(self, rows: Iterable[Any], write_fn: Callable[[list[Any]], Any], *,
                    should_stop: Callable[[], bool] | None = None) -> LaneResult:
        """Write ``rows`` in chunks through ``write_fn(chunk)``, which makes ONE transaction per call.

        ``write_fn`` runs while the store's write lock is held; it must open its own connection (or use
        the store's re-entrant one) and commit before returning. Returns when ``rows`` is exhausted, or
        early when ``should_stop()`` turns true between chunks (a drain).
        """
        source = iter(rows)
        written = chunks = starved = 0
        while True:
            chunk = self._gather(source)
            if not chunk:
                return LaneResult(written, chunks, starved)
            outcome = self._acquire(should_stop)
            starved += outcome.starved
            if not outcome.got:
                return LaneResult(written, chunks, starved, stopped=True)
            began = self._clock()
            try:
                write_fn(chunk)
            finally:
                held = self._clock() - began
                self._lock.release()
            written += len(chunk)
            chunks += 1
            self._tune(held, len(chunk))
            self._sleep(self._yield_s)
            if should_stop is not None and should_stop():
                return LaneResult(written, chunks, starved, stopped=True)

    def _gather(self, source: Any) -> list[Any]:
        chunk: list[Any] = []
        began = self._clock()
        with self._stats_lock:
            target = self._target
        while len(chunk) < target and (not chunk or self._clock() - began < self._max_s):
            try:
                chunk.append(next(source))
            except StopIteration:
                break
        return chunk

    def _acquire(self, should_stop: Callable[[], bool] | None) -> "_Acquired":
        waited_since: float | None = None
        flagged = False
        while True:
            if self._lock.acquire(False):
                return _Acquired(True, 1 if flagged else 0)
            if should_stop is not None and should_stop():
                return _Acquired(False, 1 if flagged else 0)
            now = self._clock()
            if waited_since is None:
                waited_since = now
            if not flagged and now - waited_since >= self._patience_s:
                flagged = True
                with self._stats_lock:
                    self._stats["lane2_starved"] += 1
                logger.warning("background writes waited %.0f s for the store's write lock (they keep waiting)",
                               now - waited_since)
            self._sleep(_POLL_S)

    def _tune(self, held_s: float, rows: int) -> None:
        with self._stats_lock:
            self._stats["lane2_rows"] += rows
            self._stats["lane2_chunks"] += 1
            self._stats["lane2_last_chunk_ms"] = round(held_s * 1000, 2)
            if held_s > self._max_s:
                self._target = max(1, int(rows * self._max_s / held_s * 0.8))
            elif held_s < self._max_s / 2 and self._target < self._max_rows:
                self._target = min(self._max_rows, self._target * 2)


@dataclass(frozen=True)
class _Acquired:
    got: bool
    starved: int


__all__ = ["LaneResult", "WriteLanes"]
