#!/usr/bin/env python3
"""Daemon chaos gate (plan 4.2.37, G7): `kill -9` the daemon's workers and the daemon itself.

Starts ONE isolated daemon the way ``daemon_gates.py`` does (consistent copy, its own HOME, port and data root,
cloud destinations removed; the live folder and port are refused) and then, for every child process it has:
kills it with SIGKILL, times the next recalls and remembers, and records whether a new child of the same kind
appears. Last it kills the daemon itself and times how long its background worker takes to exit.

What it does NOT show: that a job killed half way is redone without duplicates (no job can be held open from
outside); the unit tests of ``core.bgworker`` cover that.

    export PYTHONPATH=src; PY=~/.superlocalmemory/venv/bin/python; R=.backup/4.2.37
    $PY scripts/bench/daemon_chaos.py --source $R/baseline-root --workdir $R/chaos \\
        --queries-file $R/bench-queries-100.txt --out $R/chaos.json
"""

from __future__ import annotations

import argparse
import json
import os
import signal
import sys
import time
import urllib.parse
from pathlib import Path

import psutil

sys.path.insert(0, str(Path(__file__).resolve().parent))
from daemon_gates import get, post, prepare, refuse_live, scan_logs, start_daemon  # noqa: E402

#: substring of a child's command line -> the name it is reported under
KINDS = (("bgworker", "background worker"), ("reranker", "reranker"), ("recall_worker", "recall worker"),
         ("embedding", "embedding worker"), ("media", "media worker"), ("picture", "picture worker"))


def kind_of(proc: psutil.Process) -> str:
    try:
        line = " ".join(proc.cmdline())
    except (psutil.NoSuchProcess, psutil.AccessDenied, psutil.ZombieProcess):
        return "gone"
    for needle, name in KINDS:
        if needle in line:
            return name
    return "other: " + line[-60:]


def children(pid: int) -> dict[int, str]:
    try:
        procs = psutil.Process(pid).children(recursive=True)
    except psutil.NoSuchProcess:
        return {}
    return {p.pid: kind_of(p) for p in procs}


def probe(base: str, queries: list[str], n: int) -> dict:
    """``n`` recalls and ``n`` remembers in turn; what came back and the slowest of each."""
    recalls, remembers = [], []
    for i in range(n):
        # A query never asked before: a cached answer would hide that the embedder did not come back.
        q = urllib.parse.quote(f"{queries[i % len(queries)]} {time.time_ns()}")
        recalls.append(get(f"{base}/recall?q={q}&limit=5&profile_id=default&fast=true", timeout=60))
        remembers.append(post(f"{base}/remember", {
            "content": f"chaos probe fact {time.time_ns()}: the lighthouse keeper counts {i} ships",
            "profile": "default"}))
    return {
        "recall_statuses": sorted({s for s, _ in recalls}),
        "recall_max_ms": round(max(ms for _, ms in recalls), 1),
        "remember_statuses": sorted({s for s, _ in remembers}),
        "remember_max_ms": round(max(ms for _, ms in remembers), 1),
    }


def run(args: argparse.Namespace) -> int:
    source, workdir = refuse_live(args.source), refuse_live(args.workdir)
    if args.port == 8765:
        raise SystemExit("port 8765 is the live daemon's")
    workdir.mkdir(parents=True, exist_ok=True)
    queries = [q.strip() for q in args.queries_file.read_text().splitlines() if q.strip()]
    root, home = prepare(source, workdir, "branch", "a", args.interval_min)
    log = workdir / "chaos-daemon.log"
    proc = start_daemon("branch", root, home, args.port, log)
    base = f"http://127.0.0.1:{args.port}"
    report: dict = {"root": str(root), "kills": []}
    seen_children: set[int] = set()
    try:
        deadline = time.monotonic() + args.start_timeout
        while time.monotonic() < deadline and proc.poll() is None:
            if get(f"{base}/health", timeout=5)[0] == 200:
                break
            time.sleep(3)
        else:
            report["error"] = "the daemon did not become healthy"
            return 1
        report["before"] = probe(base, queries, 5)
        time.sleep(args.settle)
        found = children(proc.pid)
        report["children"] = sorted(found.values())
        seen_children.update(found)
        # By kind, and the process id looked up at the moment of the kill: a worker may have been
        # replaced since the list above. The background worker goes first.
        order = [name for _, name in KINDS]
        for name in sorted({n for n in found.values() if n in order}, key=order.index):
            current = [p for p, k in children(proc.pid).items() if k == name]
            if not current:
                report["kills"].append({"killed": name, "note": "not running at its turn"})
                continue
            pid = current[0]
            seen_children.add(pid)
            os.kill(pid, signal.SIGKILL)
            killed_at = time.monotonic()
            entry = {"killed": name, "after": probe(base, queries, 10)}
            back = None
            while time.monotonic() - killed_at < args.restart_wait:
                now = children(proc.pid)
                if any(k == name and p != pid for p, k in now.items()):
                    back = round(time.monotonic() - killed_at, 1)
                    break
                time.sleep(2)
            entry["new_one_after_s"] = back
            entry["daemon_alive"] = proc.poll() is None
            report["kills"].append(entry)
        survivors = children(proc.pid)
        seen_children.update(survivors)
        os.kill(proc.pid, signal.SIGKILL)
        started = time.monotonic()
        proc.wait(timeout=10)
        left, exited = dict(survivors), {}
        while left and time.monotonic() - started < 45:
            for p, k in list(left.items()):
                try:
                    over = psutil.Process(p).status() == psutil.STATUS_ZOMBIE
                except psutil.NoSuchProcess:
                    over = True
                if over:
                    exited[f"{k} ({p})"] = round(time.monotonic() - started, 1)
                    del left[p]
            time.sleep(0.1)
        report["after_daemon_kill"] = {"exited_after_s": exited, "still_running": sorted(left.values())}
    finally:
        if proc.poll() is None:
            os.killpg(proc.pid, signal.SIGKILL)
        for pid in seen_children:  # only processes this run saw as children of its own daemon
            try:
                child = psutil.Process(pid)
                if str(args.port) in " ".join(child.cmdline()) or "superlocalmemory" in " ".join(child.cmdline()):
                    if child.ppid() == 1:
                        child.kill()
                        report.setdefault("orphans_killed", []).append(pid)
            except (psutil.NoSuchProcess, psutil.AccessDenied, psutil.ZombieProcess):
                pass
        report["log_markers"] = scan_logs(log, root / "logs" / "daemon.log")
        args.out.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--workdir", type=Path, required=True)
    parser.add_argument("--queries-file", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--port", type=int, default=8797)
    parser.add_argument("--interval-min", type=int, default=2)
    parser.add_argument("--settle", type=float, default=150.0, help="wait so a maintenance cycle starts workers")
    parser.add_argument("--restart-wait", type=float, default=90.0)
    parser.add_argument("--start-timeout", type=float, default=420.0)
    return run(parser.parse_args(argv))


if __name__ == "__main__":
    raise SystemExit(main())
