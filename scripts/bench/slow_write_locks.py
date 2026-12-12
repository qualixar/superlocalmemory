#!/usr/bin/env python3
"""Start the daemon with its single-writer lock timed: every hold over ``SLM_SLOW_LOCK_MS`` (default 300) is logged
with the code that held it. Used by ``daemon_gates.py`` through ``SLM_GATE_LAUNCHER`` to find what a slow
``remember`` waited for. It changes nothing but the timing of the lock."""

from __future__ import annotations

import os
import runpy
import sys
import threading
import time
import traceback

from superlocalmemory.storage import write_lock

_THRESHOLD = float(os.environ.get("SLM_SLOW_LOCK_MS", "300")) / 1000
_real = write_lock.get_write_lock
_wrapped: dict[int, object] = {}
_guard = threading.Lock()


class _Timed:
    def __init__(self, lock) -> None:
        self._lock, self._local = lock, threading.local()

    def acquire(self, *args, **kwargs):
        asked = time.monotonic()
        got = self._lock.acquire(*args, **kwargs)
        if got:
            depth = getattr(self._local, "depth", 0)
            if depth == 0:
                self._local.since = time.monotonic()
                if self._local.since - asked > _THRESHOLD:
                    self._say("WAITED", self._local.since - asked)
            self._local.depth = depth + 1
        return got

    def release(self) -> None:
        depth = getattr(self._local, "depth", 1) - 1
        self._local.depth = depth
        held = time.monotonic() - getattr(self._local, "since", time.monotonic())
        self._lock.release()
        if depth == 0 and held > _THRESHOLD:
            self._say("HELD", held)

    @staticmethod
    def _say(what: str, seconds: float) -> None:
        frames = [f"{os.path.basename(f.filename)}:{f.lineno}:{f.name}" for f in traceback.extract_stack()[:-3]
                  if "superlocalmemory" in f.filename]
        print(f"SLOWLOCK {what} {seconds * 1000:.0f}ms at={time.strftime('%H:%M:%S')} "
              f"thread={threading.current_thread().name} via {' < '.join(reversed(frames[-6:]))}", flush=True)

    __enter__ = acquire

    def __exit__(self, *exc) -> None:
        self.release()

    def __getattr__(self, name):
        return getattr(self._lock, name)


def _timed(db_path):
    lock = _real(db_path)
    with _guard:
        return _wrapped.setdefault(id(lock), _Timed(lock))


write_lock.get_write_lock = _timed


def _time_coordinator_jobs() -> None:
    """The canonical writer's thread shows one stack for every job, so name the job."""
    from superlocalmemory.storage import write_coordinator as wc

    real = wc.WriteCoordinator._execute_item

    def timed(self, conn, item):
        started = time.monotonic()
        ident = threading.get_ident()

        def sample() -> None:  # where the job is while it is still slow
            frame = sys._current_frames().get(ident)
            if frame is not None:
                stack = [f"{os.path.basename(f.filename)}:{f.lineno}:{f.name}:{(f.line or '')[:60]}"
                         for f in traceback.extract_stack(frame)[-5:]]
                print(f"SLOWSTACK at={time.strftime('%H:%M:%S')} {' < '.join(reversed(stack))}", flush=True)

        watch = threading.Timer(_THRESHOLD, sample)
        watch.daemon = True
        watch.start()
        try:
            return real(self, conn, item)
        finally:
            watch.cancel()
            took = time.monotonic() - started
            if took > _THRESHOLD:
                command = item.command
                what = (f"command {type(command).__name__} {getattr(command, 'command_type', '')}" if command
                        else "sql " + " ".join(str(item.sql).split())[:110])
                print(f"SLOWJOB {took * 1000:.0f}ms at={time.strftime('%H:%M:%S')} lane={item.lane} {what}",
                      flush=True)

    wc.WriteCoordinator._execute_item = timed


_time_coordinator_jobs()

if __name__ == "__main__":
    sys.argv = ["unified_daemon", *sys.argv[1:]]
    runpy.run_module("superlocalmemory.server.unified_daemon", run_name="__main__", alter_sys=True)
