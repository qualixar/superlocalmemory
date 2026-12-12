#!/usr/bin/env python3
"""Where does the live daemon's time go? Stack-sampling by code family (plan 4.2.37, WP-0).

The daemon installs a SIGUSR1 handler that dumps every thread's stack (``faulthandler``, see
``install_thread_dump_signal`` in server/unified_daemon.py). This tool sends that signal N times
and counts, per sample, which module family each NON-IDLE thread is executing. Idle threads
(waiting on a lock, queue, socket or sleep) are excluded, so the shares are shares of the
threads that actually want the CPU/GIL, which is what steals time from a recall.

It is read-only: the signal makes the daemon write to ``thread-dump.log``; nothing else changes.
Run it WHILE the daemon is busy (an active session, ingestion, enrichment). At idle it reports
"daemon idle" and exits 0 rather than printing misleading shares.

    python scripts/bench/daemon_profile.py --samples 30 --interval 1.0 --out profile.json
"""

from __future__ import annotations

import argparse
import json
import os
import re
import signal
import sys
import time
from collections import Counter
from pathlib import Path

ROOT = Path(os.environ.get("SLM_DATA_DIR", Path.home() / ".superlocalmemory"))
DUMP = ROOT / "thread-dump.log"
THREAD = re.compile(r"^(?:Thread|Current thread) (0x[0-9a-f]+) .*\(most recent call first\):")
FRAME = re.compile(r'^\s+File "([^"]+)", line (\d+) in (\S+)')
# Python reports the innermost PYTHON frame, so a thread parked in a C call (queue.get, sleep,
# select) shows its caller's line. Waiting is therefore detected by the thread NOT MOVING between
# samples (same thread id, same top file:line), not by function name.
FAMILIES = (
    ("recall", ("retrieval/", "recall_")),
    ("remember/ingest", ("core/store_pipeline", "core/engine_ingestion", "ingestion", "remember")),
    ("enrichment/llm", ("llm/", "enrichment", "fact_extractor", "typesafe", "ollama")),
    ("consolidation", ("consolidation", "maintenance_scheduler", "evolution")),
    ("graph", ("graph_", "spreading", "community", "pagerank")),
    ("learning", ("learning/", "assertion_miner", "bandit", "reward")),
    ("media", ("media", "picture", "multimodal")),
    ("storage", ("storage/", "sqlite")),
    ("http", ("uvicorn", "starlette", "fastapi", "h11", "httpx", "anyio")),
)


def family_of(path: str) -> str:
    low = path.lower()
    for name, needles in FAMILIES:
        if any(needle in low for needle in needles):
            return name
    return "other"


def parse_dump(text: str) -> list[tuple[str, str, str]]:
    """Return (thread_id, family, top "file:line") for every thread in one dump."""
    threads: list[tuple[str, str, str]] = []
    lines = text.splitlines()
    for index, line in enumerate(lines):
        header = THREAD.match(line)
        if not header:
            continue
        frames = []
        for follow in lines[index + 1:index + 40]:
            match = FRAME.match(follow)
            if not match:
                break
            frames.append(match.groups())
        if frames:
            file, lineno, _func = frames[0]
            walk = " ".join(f[0] for f in frames)
            threads.append((header.group(1), family_of(walk), f"{file}:{lineno}"))
    return threads


def handler_is_armed(pid: int) -> bool:
    """True only if the daemon logged that it armed the dump handler for THIS pid.

    SIGUSR1 kills a process that has no handler, so the sampler never signals on a guess.
    """
    needle = f"thread dump armed: kill -USR1 {pid}"
    for name in ("daemon-error.log", "daemon-error.log.1"):
        path = ROOT / "logs" / name
        try:
            with path.open("rb") as handle:
                handle.seek(0, os.SEEK_END)
                size = handle.tell()
                handle.seek(max(0, size - 4_000_000))
                if needle in handle.read().decode("utf-8", "replace"):
                    return True
        except OSError:
            continue
    return False


def sample(pid: int) -> list[tuple[str, str, str]]:
    before = DUMP.stat().st_size if DUMP.exists() else 0
    os.kill(pid, signal.SIGUSR1)
    deadline = time.monotonic() + 3
    while time.monotonic() < deadline:
        if DUMP.exists() and DUMP.stat().st_size > before:
            time.sleep(0.2)  # let the dump finish writing
            break
        time.sleep(0.05)
    if not DUMP.exists():
        return []
    with DUMP.open("rb") as handle:
        handle.seek(before)
        return parse_dump(handle.read().decode("utf-8", "replace"))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--samples", type=int, default=30)
    parser.add_argument("--interval", type=float, default=1.0)
    parser.add_argument("--pid", type=int, default=0)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    pid = args.pid or int((ROOT / "daemon.pid").read_text().split()[0])
    if not handler_is_armed(pid):
        print(f"refusing: no proof that daemon {pid} armed its SIGUSR1 handler (SIGUSR1's default action "
              "terminates a process). Start the daemon with a version that logs 'thread dump armed'.")
        return 2
    active: Counter = Counter()
    total_threads = busy_threads = 0
    previous: dict[str, str] = {}
    for index in range(args.samples):
        rows = sample(pid)
        for tid, family, where in rows:
            if index == 0:
                continue  # first sample has nothing to compare against
            total_threads += 1
            if previous.get(tid) == where:
                continue  # parked at the same line as last sample: waiting, not working
            busy_threads += 1
            active[family] += 1
        previous = {tid: where for tid, _family, where in rows}
        time.sleep(args.interval)
    per_sample = busy_threads / max(1, args.samples - 1)
    report = {
        "pid": pid, "samples": args.samples, "threads_compared": total_threads,
        "busy_thread_samples": busy_threads, "busy_threads_per_sample": round(per_sample, 2),
        "share_of_busy": {k: round(v / busy_threads, 3) for k, v in active.most_common()} if busy_threads else {},
        "verdict": "daemon idle, shares not meaningful" if per_sample < 2 else "measured",
    }
    text = json.dumps(report, indent=2)
    if args.out:
        args.out.write_text(text)
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
