# Copyright (c) 2026 Varun Pratap Bhardwaj / Qualixar
# Licensed under AGPL-3.0-or-later - see LICENSE file
"""The in-daemon host: the same ``compute`` then ``apply`` functions, on a thread, no second process.

This is what runs when ``background.process`` is off (a small machine, Windows, or the rollback
switch). A job is computed on a worker thread of the DAEMON, so it shares the interpreter with
recall: that is the price of not having the process, and the reason the process is the default. The
payload goes through JSON exactly as it would over the pipe, so both hosts hand ``apply`` the same
values and write the same rows.
"""

from __future__ import annotations

import json
import logging
import queue
import threading
import time
import uuid
from concurrent.futures import Future
from typing import Any

from superlocalmemory.core.bgworker import registry
from superlocalmemory.core.bgworker.accounting import FamilyStats
from superlocalmemory.core.bgworker.supervisor import BackgroundUnavailable, JobFailed, _set

logger = logging.getLogger(__name__)


class ThreadHost:
    """Runs jobs one at a time on a thread of this process."""

    def __init__(self, db: Any, config: Any, *, lanes: Any = None) -> None:
        self._db, self._config, self._lanes = db, config, lanes
        self._queue: queue.PriorityQueue = queue.PriorityQueue()
        self._lock = threading.Lock()
        self._thread = threading.Thread(target=self._run, name="slm-bgworker-thread", daemon=True)
        self._stats: dict[str, FamilyStats] = {}
        self._state = "STARTING"
        self._seq = 0
        self._started_at = time.monotonic()

    def start(self) -> "ThreadHost":
        registry.load_builtin()
        self._thread.start()
        self._state = "READY"
        return self

    def submit(self, family: str, args: dict[str, Any], *, key: str | None = None, priority: int | None = None,
               timeout_s: float | None = None) -> Future:
        fam = registry.get(family)
        if self._state != "READY":
            raise BackgroundUnavailable(f"the background thread host is {self._state}")
        if not self._config.job_enabled(fam.name):
            raise BackgroundUnavailable(f"job family {fam.name!r} is switched off ({fam.flag})")
        future: Future = Future()
        with self._lock:
            self._seq += 1
            seq = self._seq
        self._queue.put((fam.priority if priority is None else priority, seq,
                         (fam, dict(args), key or f"{family}:{uuid.uuid4().hex}", future)))
        return future

    def stop(self) -> None:
        if self._state == "STOPPED":
            return
        self._state = "STOPPED"
        self._queue.put((10**9, 0, None))
        if self._thread.is_alive():
            self._thread.join(30.0)
        while True:  # whatever never started
            try:
                _prio, _seq, item = self._queue.get_nowait()
            except queue.Empty:
                break
            if item is not None:
                _set(item[3], error=BackgroundUnavailable("the background thread host was stopped"))

    def status(self) -> dict[str, Any]:
        writer = self._lanes.stats() if self._lanes is not None else None
        return {"host": "thread", "state": self._state, "reason": None, "pid": None,
                "since_s": round(time.monotonic() - self._started_at, 1), "queue": self._queue.qsize(),
                "families": {name: stats.as_dict() for name, stats in self._stats.items()}, "writer": writer}

    def _run(self) -> None:
        while True:
            _prio, _seq, item = self._queue.get()
            if item is None:
                return
            fam, args, key, future = item
            try:
                _set(future, result=self._execute(fam, args, key))
            except Exception as exc:  # noqa: BLE001 - reported to the caller
                _set(future, error=exc)

    def _execute(self, fam: registry.JobFamily, args: dict[str, Any], key: str) -> Any:
        stats = self._stats.setdefault(fam.name, FamilyStats())
        began_cpu, began = time.thread_time(), time.monotonic()
        try:
            payload = json.loads(json.dumps(fam.compute(args)))  # the pipe's round trip, so both hosts agree
        except Exception as exc:  # noqa: BLE001
            stats.record(ok=False, cpu_s=time.thread_time() - began_cpu, wall_s=time.monotonic() - began, key=key,
                         error=str(exc), at=time.time())
            raise JobFailed(f"{fam.name}: {type(exc).__name__}: {exc}") from exc
        stats.record(ok=True, cpu_s=time.thread_time() - began_cpu, wall_s=time.monotonic() - began, key=key,
                     error=None, at=time.time())
        registry.check_payload(fam, payload)
        return fam.apply(self._db, payload, self._lanes)
