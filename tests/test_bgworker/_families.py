# Copyright (c) 2026 Varun Pratap Bhardwaj / Qualixar
# Licensed under AGPL-3.0-or-later - see LICENSE file
"""Test-only job families. The worker process imports this module through ``SLM_BGWORKER_EXTRA_FAMILIES``.

``apply`` of the writing families takes a plain ``sqlite3`` connection as ``db`` and inserts into
``t_out`` WITHOUT a unique key, so a job applied twice shows as duplicate rows.
"""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path
from typing import Any

from superlocalmemory.core.bgworker import registry


def _echo(args: dict[str, Any]) -> dict[str, Any]:
    return {"rows": [[args.get("value", 1)]], "echo": args}


def _slow(args: dict[str, Any]) -> dict[str, Any]:
    """Works in 0.1 s chunks, polling for a drain between them."""
    steps = int(args.get("steps", 10))
    for done in range(steps):
        if registry.should_stop():
            raise registry.Drained(f"stopped after {done} of {steps} steps")
        time.sleep(0.1)
    return {"rows": [[args.get("tag", "slow"), steps]]}


def _stubborn(args: dict[str, Any]) -> dict[str, Any]:
    """Cannot be interrupted: one long sleep, never polls."""
    time.sleep(float(args.get("seconds", 30)))
    return {"rows": [["stubborn", 1]]}


def _noisy(args: dict[str, Any]) -> dict[str, Any]:
    print("a library printing on stdout", flush=True)
    sys.stdout.write("and again without a newline")
    return {"rows": [["noisy", 1]]}


def _boom(args: dict[str, Any]) -> dict[str, Any]:
    raise RuntimeError("compute exploded")


def _crash_once(args: dict[str, Any]) -> dict[str, Any]:
    """Kills its own process with SIGKILL semantics the first time (a marker file says it has)."""
    marker = Path(args["marker"])
    if not marker.exists():
        marker.write_text("crashed")
        os._exit(137)
    return {"rows": [[args.get("tag", "crash"), 1]]}


def _hang_until_marker(args: dict[str, Any]) -> dict[str, Any]:
    """Announces it is running, then waits (the test kills the worker here)."""
    Path(args["running"]).write_text(str(os.getpid()))
    deadline = time.monotonic() + float(args.get("seconds", 60))
    while time.monotonic() < deadline and not Path(args["release"]).exists():
        time.sleep(0.05)
    return {"rows": [[args.get("tag", "hang"), 1]]}


def _many_rows(args: dict[str, Any]) -> dict[str, Any]:
    count = int(args["count"])
    return {"rows": [[f"row-{i:07d}", "x" * 30, i] for i in range(count)], "count": count}


def _apply_rows(db: Any, payload: dict[str, Any], lanes: Any) -> int:
    rows = payload.get("rows", [])
    db.execute("CREATE TABLE IF NOT EXISTS t_out (a TEXT, b TEXT, c TEXT)")
    db.executemany("INSERT INTO t_out VALUES (?, ?, ?)",
                   [(str(r[0]), str(r[1]) if len(r) > 1 else "", str(r[2]) if len(r) > 2 else "") for r in rows])
    db.commit()
    return len(rows)


def _family(name: str, compute, **kw) -> registry.JobFamily:
    return registry.register(registry.JobFamily(
        name=name, compute=compute, apply=_apply_rows, allow=frozenset({"t_out"}), **kw))


ECHO = _family("t_echo", _echo)
SLOW = _family("t_slow", _slow)
STUBBORN = _family("t_stubborn", _stubborn)
NOISY = _family("t_noisy", _noisy)
BOOM = _family("t_boom", _boom)
CRASH_ONCE = _family("t_crash_once", _crash_once)
HANG = _family("t_hang", _hang_until_marker)
MANY = _family("t_many", _many_rows)
