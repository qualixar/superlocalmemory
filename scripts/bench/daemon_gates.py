#!/usr/bin/env python3
"""Daemon contention gate (plan 4.2.37, G2 and G4): do `remember` and `recall` stay fast and error-free while the
daemon runs its own maintenance cycle?

One run starts ONE daemon on an isolated copy of a bench root, drives a steady foreground load for a few minutes
and writes what happened. Run it twice, ``--code branch`` (this checkout) and ``--code installed`` (the released
package in the live venv, i.e. 4.2.36), and compare the two files with ``compare``.

Isolation, all of it enforced here: the store is a consistent copy (SQLite backup API) under ``--workdir``;
``HOME``, ``SLM_DATA_DIR`` and ``SLM_DAEMON_PORT`` are overridden, so every ``~/.superlocalmemory`` path and the
port resolve into the copy; the live data folder and port 8765 are refused outright. The embedding model cache is
read from the real ``HF_HOME`` (read only). The foreground load is one ``remember`` a second and two concurrent
recall streams; the maintenance cycle is shortened to ``--interval-min`` minutes so several land in the window.

    export PYTHONPATH=src; PY=~/.superlocalmemory/venv/bin/python; R=.backup/4.2.37
    $PY scripts/bench/daemon_gates.py run --code branch --source $R/bench-root --workdir $R/gates \\
        --queries-file $R/bench-queries-100.txt --out $R/gate-branch.json
    $PY scripts/bench/daemon_gates.py run --code installed --port 8798 ... --out $R/gate-installed.json
    $PY scripts/bench/daemon_gates.py compare $R/gate-installed.json $R/gate-branch.json
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import signal
import sqlite3
import subprocess
import sys
import threading
import time
import urllib.parse
import urllib.request
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
LIVE_ROOT = (Path.home() / ".superlocalmemory").resolve()
#: Log text that means a request was hurt or a safety net fired. Counted per run, never summed into a verdict.
LOG_MARKERS = {
    "write_deadline": re.compile(r"WriteDeadlineExceeded|not committed yet", re.I),
    "degraded": re.compile(r"degraded", re.I),
    "embedder_not_ready": re.compile(r"not ready within|embedding model not ready", re.I),
    "reranker_cold_spawn": re.compile(r"reranker.*(cold|spawn|timed? ?out)", re.I),
    "database_locked": re.compile(r"database is locked", re.I),
    "traceback": re.compile(r"Traceback \(most recent call last\)"),
    "error_lines": re.compile(r"\bERROR\b"),
}


def refuse_live(path: Path) -> Path:
    resolved = path.resolve()
    if resolved == LIVE_ROOT or LIVE_ROOT in resolved.parents:
        raise SystemExit(f"{path} is inside the live data folder; this tool never touches it")
    return resolved


def percentile(values: list[float], pct: float) -> float:
    if not values:
        return float("nan")
    ordered = sorted(values)
    return ordered[max(0, math.ceil(len(ordered) * pct / 100) - 1)]


def summarize(samples: list[dict]) -> dict:
    ok = [s["ms"] for s in samples if 200 <= s["status"] < 300]  # 202 = accepted and queued, a success
    bad = [s for s in samples if not 200 <= s["status"] < 300]
    return {
        "calls": len(samples), "ok": len(ok), "failed": len(bad),
        "failed_statuses": sorted({s["status"] for s in bad}),
        "p50": round(percentile(ok, 50), 1), "p95": round(percentile(ok, 95), 1),
        "p99": round(percentile(ok, 99), 1), "max": round(max(ok, default=float("nan")), 1),
    }


def prepare(source: Path, workdir: Path, code: str, mode: str, interval_min: int) -> tuple[Path, Path]:
    """A consistent copy of ``source`` as the data root of this run, and an empty HOME beside it."""
    root, home = workdir / f"{code}-root", workdir / f"{code}-home"
    for p in (root, home):
        refuse_live(p)
    if root.exists() and any(root.iterdir()):
        raise SystemExit(f"{root} exists and is not empty; remove it first (this tool does not delete)")
    root.mkdir(parents=True, exist_ok=True)
    home.mkdir(parents=True, exist_ok=True)
    for name in ("memory.db", "learning.db"):
        if (source / name).exists():
            src = sqlite3.connect(f"file:{source / name}?mode=ro", uri=True, timeout=120)
            dst = sqlite3.connect(str(root / name))
            src.backup(dst)
            dst.close()
            src.close()
    cut_off_cloud_backups(root / "memory.db")
    config = json.loads((source / "config.json").read_text())
    config["base_dir"] = str(root)
    config["mode"] = mode
    config.setdefault("forgetting", {})["scheduler_interval_minutes"] = interval_min
    config.setdefault("evolution", {})["enabled"] = False  # never start an outside model from a test copy
    (root / "config.json").write_text(json.dumps(config, indent=2))
    return root, home


def cut_off_cloud_backups(memory_db: Path) -> None:
    """Remove the copied cloud backup destinations. The maintenance cycle pushes a backup to every enabled
    destination, and the copy carries the real ones (GitHub, Google Drive). With the real HOME the test daemon
    would upload to them; with a made-up HOME it asks macOS for a keychain that is not there and the person at the
    computer sees a "Keychain Not Found" dialog (this happened on 12 Dec 2026). Deleted from the COPY only."""
    if not memory_db.exists():
        return  # a fresh store has nothing to push anywhere
    conn = sqlite3.connect(str(memory_db))
    try:
        has = conn.execute("SELECT 1 FROM sqlite_master WHERE name='backup_destinations'").fetchone()
        if has:
            conn.execute("DELETE FROM backup_destinations")
            conn.commit()
        left = conn.execute("SELECT count(*) FROM backup_destinations").fetchone()[0] if has else 0
    finally:
        conn.close()
    if left:
        raise SystemExit("cloud backup destinations are still present in the gate copy; refusing to start")


def start_daemon(code: str, root: Path, home: Path, port: int, log: Path) -> subprocess.Popen:
    env = dict(os.environ)
    env.update({
        "HOME": str(home), "SLM_DATA_DIR": str(root), "SLM_DAEMON_PORT": str(port),
        "HF_HOME": str(Path(os.environ.get("HF_HOME") or Path.home() / ".cache" / "huggingface")),
        "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", "PYTHONUNBUFFERED": "1",
    })
    for stale in ("SLM_HOME", "SL_MEMORY_PATH"):
        env.pop(stale, None)
    cwd = REPO
    if code == "branch":
        env["PYTHONPATH"] = str(REPO / "src")
    else:  # the released package installed in the venv: no PYTHONPATH, and a cwd that shadows nothing
        env.pop("PYTHONPATH", None)
        cwd = root
    launcher = os.environ.get("SLM_GATE_LAUNCHER")  # e.g. slow_write_locks.py, to see what a slow save waited for
    target = [str(Path(launcher).resolve())] if launcher else ["-m", "superlocalmemory.server.unified_daemon"]
    cmd = [sys.executable, *target, "--start", f"--port={port}"]
    return subprocess.Popen(cmd, env=env, cwd=cwd, stdout=log.open("w"), stderr=subprocess.STDOUT,
                            start_new_session=True)


def get(url: str, timeout: float = 60.0) -> tuple[int, float]:
    started = time.monotonic()
    try:
        with urllib.request.urlopen(url, timeout=timeout) as response:
            response.read()
            return response.status, (time.monotonic() - started) * 1000
    except urllib.error.HTTPError as exc:
        return exc.code, (time.monotonic() - started) * 1000
    except Exception:  # noqa: BLE001 - a timeout or reset is a failed call, reported as status 0
        return 0, (time.monotonic() - started) * 1000


def post(url: str, body: dict, timeout: float = 60.0) -> tuple[int, float]:
    started = time.monotonic()
    request = urllib.request.Request(url, json.dumps(body).encode(), {"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            response.read()
            return response.status, (time.monotonic() - started) * 1000
    except urllib.error.HTTPError as exc:
        return exc.code, (time.monotonic() - started) * 1000
    except Exception:  # noqa: BLE001
        return 0, (time.monotonic() - started) * 1000


#: Every this many saves, one carries a word nothing else has and is looked for until recall returns it.
FIND_EVERY = 30
FIND_LIMIT_S = 30.0


def find_saved(base: str, marker: str, saved_at: float) -> float:
    """Seconds from the save until recall returns it; ``FIND_LIMIT_S`` when it never did."""
    url = f"{base}/recall?q={urllib.parse.quote(marker)}&limit=10&profile_id=default&fast=true"
    while time.monotonic() - saved_at < FIND_LIMIT_S:
        try:
            with urllib.request.urlopen(url, timeout=10) as response:  # noqa: S310 - loopback, built above
                if marker in response.read().decode("utf-8", "replace"):
                    return round(time.monotonic() - saved_at, 2)
        except OSError:
            pass
        time.sleep(0.25)
    return FIND_LIMIT_S


def drive(port: int, minutes: float, queries: list[str], recall_streams: int = 2) -> dict[str, list[dict]]:
    base = f"http://127.0.0.1:{port}"
    stop_at = time.monotonic() + minutes * 60
    started = time.monotonic()
    out: dict[str, list[dict]] = {"remember": [], "recall": [], "found_after_s": []}
    lock = threading.Lock()
    lookups: list[threading.Thread] = []

    def look(marker: str, saved_at: float) -> None:
        seconds = find_saved(base, marker, saved_at)
        if seconds > 5:  # when it happened, to line it up with the daemon log
            print(f"LATE at={time.strftime('%H:%M:%S')} found_after_s={seconds}", flush=True)
        with lock:
            out["found_after_s"].append(seconds)

    def remember_loop() -> None:
        i = 0
        while time.monotonic() < stop_at:
            tick = time.monotonic()
            content = f"daemon gate load fact {i}: the quick brown fox number {i} jumps over lazy dog {i * 7}"
            marker = f"zqmark{i}vx{int(started)}" if i % FIND_EVERY == 0 else ""
            status, ms = post(f"{base}/remember", {"content": f"{content} {marker}".rstrip(), "profile": "default"})
            if marker and 200 <= status < 300:
                lookups.append(threading.Thread(target=look, args=(marker, tick)))
                lookups[-1].start()
            with lock:
                out["remember"].append({"t": round(tick - started, 1), "ms": ms, "status": status})
            i += 1
            time.sleep(max(0.0, 1.0 - (time.monotonic() - tick)))

    def recall_loop(offset: int) -> None:
        i = offset
        while time.monotonic() < stop_at:
            tick = time.monotonic()
            q = urllib.parse.quote(queries[i % len(queries)])
            status, ms = get(f"{base}/recall?q={q}&limit=5&profile_id=default&fast=true")
            with lock:
                out["recall"].append({"t": round(tick - started, 1), "ms": ms, "status": status})
            i += 2
            time.sleep(max(0.0, 1.5 - (time.monotonic() - tick)))

    threads = [threading.Thread(target=remember_loop)]
    threads += [threading.Thread(target=recall_loop, args=(n,)) for n in range(recall_streams)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    for t in lookups:
        t.join()
    return out


def per_minute(samples: list[dict]) -> list[dict]:
    buckets: dict[int, list[float]] = {}
    for s in samples:
        if 200 <= s["status"] < 300:
            buckets.setdefault(int(s["t"] // 60), []).append(s["ms"])
    return [{"minute": m, "n": len(v), "p95": round(percentile(v, 95), 1), "max": round(max(v), 1)}
            for m, v in sorted(buckets.items())]


def scan_logs(*paths: Path) -> dict[str, int]:
    counts = {k: 0 for k in LOG_MARKERS}
    for path in paths:
        if not path.exists():
            continue
        for line in path.read_text(errors="replace").splitlines():
            for name, pattern in LOG_MARKERS.items():
                if pattern.search(line):
                    counts[name] += 1
    return counts


def run(args: argparse.Namespace) -> int:
    source, workdir = refuse_live(args.source), refuse_live(args.workdir)
    if args.port == 8765:
        raise SystemExit("port 8765 is the live daemon's")
    workdir.mkdir(parents=True, exist_ok=True)
    queries = [q.strip() for q in args.queries_file.read_text().splitlines() if q.strip()]
    root, home = prepare(source, workdir, args.code, args.mode, args.interval_min)
    log = workdir / f"{args.code}-daemon.log"
    proc = start_daemon(args.code, root, home, args.port, log)
    report: dict = {"code": args.code, "mode": args.mode, "minutes": args.minutes, "interval_min": args.interval_min,
                    "recall_streams": args.recall_streams,
                    "root": str(root), "port": args.port}
    try:
        deadline = time.monotonic() + args.start_timeout
        healthy = False
        while time.monotonic() < deadline and proc.poll() is None:
            status, _ = get(f"http://127.0.0.1:{args.port}/health", timeout=5)
            if status == 200:
                healthy = True
                break
            time.sleep(3)
        report["healthy"] = healthy
        report["start_s"] = round(time.monotonic() - (deadline - args.start_timeout), 1)
        if not healthy:
            report["error"] = "the daemon did not become healthy"
            return 1
        for q in queries[:3]:  # warm the recall path before timing anything
            get(f"http://127.0.0.1:{args.port}/recall?q={urllib.parse.quote(q)}&limit=5&profile_id=default&fast=true",
                timeout=180)
        report["load_started_at"] = time.time()  # lines each save's "t" up with other measurements
        samples = drive(args.port, args.minutes, queries, args.recall_streams)
        report["remember_samples"] = samples["remember"]
        report["remember"] = summarize(samples["remember"])
        report["recall"] = summarize(samples["recall"])
        report["remember_per_minute"] = per_minute(samples["remember"])
        report["recall_per_minute"] = per_minute(samples["recall"])
        report["gate_remember_p95_under_300ms"] = report["remember"]["p95"] < 300
        found = sorted(samples["found_after_s"])
        report["found_after_s"] = {"checked": len(found), "worst": found[-1] if found else None,
                                   "over_5s": sum(s > 5 for s in found)}
    finally:
        try:
            os.killpg(proc.pid, signal.SIGTERM)
            proc.wait(timeout=45)
        except Exception:  # noqa: BLE001
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except Exception:  # noqa: BLE001
                pass
        report["log_markers"] = scan_logs(log, root / "logs" / "daemon.log")
        args.out.write_text(json.dumps(report, indent=2))
    keys = ("code", "remember", "recall", "found_after_s", "log_markers")
    print(json.dumps({k: report[k] for k in keys if k in report}, indent=2))
    return 0


def compare(a: dict, b: dict) -> int:
    rows = []
    for kind in ("remember", "recall"):
        for key in ("p50", "p95", "p99", "max", "failed"):
            rows.append((f"{kind} {key}", a[kind][key], b[kind][key]))
    for key in a["log_markers"]:
        rows.append((f"log: {key}", a["log_markers"][key], b["log_markers"][key]))
    print(f"{'':28s} {a['code']:>12s} {b['code']:>12s}")
    for name, left, right in rows:
        print(f"{name:28s} {left:>12} {right:>12}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--code", choices=["branch", "installed"], required=True)
    r.add_argument("--source", type=Path, required=True)
    r.add_argument("--workdir", type=Path, required=True)
    r.add_argument("--queries-file", type=Path, required=True)
    r.add_argument("--out", type=Path, required=True)
    r.add_argument("--port", type=int, default=8799)
    r.add_argument("--minutes", type=float, default=8.0)
    r.add_argument("--interval-min", type=int, default=2)
    r.add_argument("--mode", default="a")
    r.add_argument("--recall-streams", type=int, default=2, help="0 = remember only; 2 = the contention load")
    r.add_argument("--start-timeout", type=float, default=420.0)
    c = sub.add_parser("compare")
    c.add_argument("a", type=Path)
    c.add_argument("b", type=Path)
    args = parser.parse_args(argv)
    if args.cmd == "run":
        return run(args)
    return compare(json.loads(args.a.read_text()), json.loads(args.b.read_text()))


if __name__ == "__main__":
    raise SystemExit(main())
