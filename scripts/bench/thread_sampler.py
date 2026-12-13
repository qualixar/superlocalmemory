#!/usr/bin/env python3
"""Start the daemon and record what its busy threads are doing, to see which work a slow ``remember`` shares the
interpreter with. Used by ``daemon_gates.py`` through ``SLM_GATE_LAUNCHER``. It observes only.

Every ``SLM_SAMPLE_MS`` (default 20) it reads each thread's stack. A thread parked in a wait is ignored; the
rest are counted per wall-clock second under (family, deepest SuperLocalMemory functions). The counts are
written to ``SLM_SAMPLE_OUT`` every few seconds. A sample inside a C call that has released the GIL (a long
SQL statement) is counted too, so read the numbers as "busy in", not "holding the interpreter"."""

from __future__ import annotations

import json
import os
import runpy
import sys
import threading
import time
from collections import Counter

_OUT = os.environ.get("SLM_SAMPLE_OUT", "thread_samples.json")
_PERIOD = float(os.environ.get("SLM_SAMPLE_MS", "20")) / 1000
_IDLE = {"wait", "select", "poll", "sleep", "accept", "_wait_for_tstate_lock", "_worker", "get", "readline",
         "recv", "recv_into", "read", "kqueue", "_recv_bytes", "communicate", "acquire", "run_forever",
         "_run_once", "join", "_read_loop", "_write_loop", "_read", "_beat"}
# first match wins, tested against "file:function" of every frame, outermost first
_FAMILIES = (
    ("maintenance", "maintenance_scheduler.py:"),
    ("consolidation", "consolidation_"),
    ("kind", "kind_reconcile"), ("kind", "memory_kind_backfill"),
    ("projection", "projection_drain"),
    ("admission", "deferred_admission"),
    ("materialize", "pending_materializer"), ("materialize", "_materialize_"),
    ("ingest", "ingestion_command.py:materialize"),
    ("write_coordinator", "write_coordinator.py:"),
    ("bgworker_apply", "bgworker/"),
    ("answer_check", "answer_check"),
    ("health", "health_monitor"),
    ("embedding", "embeddings.py:"),
    ("request", "starlette/"), ("request", "fastapi/"), ("request", "anyio/"),
)


def _stack(frame) -> list[str]:
    frames = []
    while frame is not None:
        code = frame.f_code
        frames.append(f"{code.co_filename}:{code.co_name}")
        frame = frame.f_back
    return frames[::-1]


def _short(entry: str) -> str:
    path, _, func = entry.rpartition(":")
    return f"{os.path.basename(path)}:{func}"


def _classify(stack: list[str]) -> str:
    for family, mark in _FAMILIES:
        if any(mark in entry for entry in stack):
            return family
    return "other"


def _sample(seconds: dict, me: int) -> None:
    now = int(time.time())
    for ident, frame in list(sys._current_frames().items()):
        if ident == me or frame.f_code.co_name in _IDLE:
            continue
        stack = _stack(frame)
        ours = [_short(e) for e in stack if "superlocalmemory" in e and "thread_sampler" not in e]
        if not ours:
            continue
        seconds.setdefault(now, Counter())[f"{_classify(stack)}|{' > '.join(ours[-3:])}"] += 1


def _run() -> None:
    seconds: dict[int, Counter] = {}
    me, last = threading.get_ident(), time.monotonic()
    while True:
        time.sleep(_PERIOD)
        try:
            _sample(seconds, me)
        except Exception as exc:  # noqa: BLE001 - a measuring tool must never hurt the thing measured
            print(f"SAMPLER error {exc!r}", flush=True)
        if time.monotonic() - last > 5:
            last = time.monotonic()
            tmp = f"{_OUT}.tmp"
            with open(tmp, "w", encoding="utf-8") as handle:
                json.dump({"period_s": _PERIOD, "seconds": seconds}, handle)
            os.replace(tmp, _OUT)


if __name__ == "__main__":
    threading.Thread(target=_run, daemon=True, name="bench-sampler").start()
    sys.argv = ["unified_daemon", *sys.argv[1:]]
    runpy.run_module("superlocalmemory.server.unified_daemon", run_name="__main__", alter_sys=True)
