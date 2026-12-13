#!/usr/bin/env python3
"""Recall-at-scale benchmark for SLM (plan 4.2.37, WP-0).

Measures real recall latency on a CONSISTENT SNAPSHOT of a real store, never on the live
store. Three modes:

    snapshot  copy a store into an isolated root (VACUUM INTO + config with base_dir rewritten)
    quiet     recall rounds on the snapshot, nothing else running
    contention  the same rounds while live-like background load runs in the same process
    scale     recall rounds on a snapshot grown to ~N x (see ``scale_clone``)
    coldstart gate G1: kill the reranker worker, then time the next 10 recalls and how long the
              model takes to come back (4.2.36 spawned a cold worker INSIDE the request: ~15 s each)

Why it is built this way (every point cost a wrong number once, 2026-12-11):
  * The store root is an explicit ``--root``; ``SLM_DATA_DIR`` and the config's ``base_dir``
    both point at it, and the run aborts if the resolved data root is not inside it. The live
    ``~/.superlocalmemory`` is refused outright.
  * The embedder is warmed BEFORE any timing. Otherwise recall logs "Embedding model not ready"
    and the vector channels silently do not run, which makes the numbers look 3x better.
  * Log lines that invalidate a run ("not ready within", "did not finish within", keyword
    fallback) are counted and reported as ``validity``; a run with any of them is flagged.

Usage:
    python scripts/bench/recall_at_scale.py snapshot --root /tmp/slm-bench
    python scripts/bench/recall_at_scale.py quiet --root /tmp/slm-bench --out quiet.json
    python scripts/bench/recall_at_scale.py contention --root /tmp/slm-bench --out cont.json
    python scripts/bench/recall_at_scale.py scale --root /tmp/slm-bench --factor 4 --out scale.json

Run with ``PYTHONPATH=src`` so the benchmark measures the code of the checked-out branch.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import math
import os
import resource
import shutil
import sqlite3
import statistics
import sys
import threading
import time
from pathlib import Path

LIVE_ROOT = Path.home() / ".superlocalmemory"
# Generic fallback only. For real comparisons pass --queries-file (one query per line) so every
# run, before and after a change, uses the SAME private query set. Never commit real queries.
DEFAULT_QUERIES = (
    "project decision and the reason for it",
    "release plan and open risks",
    "who owns this work",
    "preferences for how to work",
    "what went wrong last time",
)
# Log fragments that mean "this run did not exercise the full pipeline".
INVALIDATING = {
    "embedder_not_ready": "not ready within",
    "channel_timeout": "did not finish within",
    "keyword_fallback": "keyword fallback",
    "degraded": "degraded_lexical",
}
FILES_TO_COPY = (
    "profiles.json", "mode_a.json", "mode_b.json", "mode_c.json", "optimize.json",
    "turbo_rotation_768.npy", "answer_check.json",
)
DBS_TO_SNAPSHOT = ("memory.db", "learning.db")


# --------------------------------------------------------------------------- safety


def assert_not_live(path: Path) -> Path:
    """Refuse the live store and anything inside it: a benchmark must never write there."""
    resolved = path.expanduser().resolve()
    live = LIVE_ROOT.resolve()
    if resolved == live or live in resolved.parents:
        raise SystemExit(f"refusing to use the live store root: {resolved}")
    return resolved


def assert_data_root_inside(root: Path, data_root: Path) -> None:
    root, data_root = root.resolve(), Path(data_root).resolve()
    if data_root != root and root not in data_root.parents:
        raise SystemExit(f"data root {data_root} escaped the benchmark root {root}; aborting")


# --------------------------------------------------------------------------- snapshot


def snapshot(root: Path, source: Path, force: bool) -> dict:
    """Copy ``source`` into ``root``: consistent DB copies plus the config the engine needs."""
    root = assert_not_live(root)
    if root.exists() and any(root.iterdir()):
        if not force:
            raise SystemExit(f"{root} is not empty; pass --force to rebuild it")
        shutil.rmtree(root)
    root.mkdir(parents=True, exist_ok=True)
    manifest: dict = {"source": str(source), "root": str(root), "dbs": {}, "created": time.time()}
    for name in DBS_TO_SNAPSHOT:
        src = source / name
        if not src.exists():
            continue
        started = time.monotonic()
        con = sqlite3.connect(f"file:{src}?mode=ro", uri=True, timeout=120)
        con.execute("PRAGMA busy_timeout=120000")
        con.execute(f"VACUUM INTO '{root / name}'")
        con.close()
        manifest["dbs"][name] = {
            "bytes": (root / name).stat().st_size,
            "seconds": round(time.monotonic() - started, 1),
        }
    for name in FILES_TO_COPY:
        if (source / name).exists():
            shutil.copy2(source / name, root / name)
    if (source / "lance").is_dir():
        shutil.copytree(source / "lance", root / "lance")
    _write_config(source / "config.json", root)
    (root / "SNAPSHOT.json").write_text(json.dumps(manifest, indent=2))
    return manifest


def _write_config(src_config: Path, root: Path) -> None:
    config = json.loads(src_config.read_text(), strict=False)
    config["base_dir"] = str(root)
    (root / "config.json").write_text(json.dumps(config, indent=2))


# --------------------------------------------------------------------------- measurement


class LogCounter(logging.Handler):
    """Counts log lines that mean the pipeline did not run in full."""

    def __init__(self) -> None:
        super().__init__(level=logging.WARNING)
        self.counts = {key: 0 for key in INVALIDATING}
        self.samples: list[str] = []

    def emit(self, record: logging.LogRecord) -> None:
        text = record.getMessage()
        for key, needle in INVALIDATING.items():
            if needle in text:
                self.counts[key] += 1
                if len(self.samples) < 5:
                    self.samples.append(text[:160])


def open_engine(root: Path):
    """Create an engine bound to the snapshot ``root``; returns (engine, counter)."""
    os.environ["SLM_DATA_DIR"] = str(root)
    os.environ.setdefault("SLM_RECALL_TIMING", "1")
    counter = LogCounter()
    logging.getLogger().addHandler(counter)
    from superlocalmemory.cli.commands import _without_answer_check
    from superlocalmemory.core.config import SLMConfig
    from superlocalmemory.core.engine import MemoryEngine

    config = _without_answer_check(SLMConfig.load())
    assert_data_root_inside(root, Path(getattr(config, "base_dir", root)))
    engine = MemoryEngine(config)
    engine.initialize()
    return engine, counter


def warm_embedder(engine, limit_s: int = 180) -> float:
    """Block until the embedder answers; without this the vector channels do not run."""
    embedder = getattr(engine, "_embedder", None)
    started = time.monotonic()
    while time.monotonic() - started < limit_s:
        try:
            vector = embedder.embed("warm up the model please")
            if vector is not None and len(vector) > 0:
                return time.monotonic() - started
        except Exception:  # noqa: BLE001 - still loading; retry
            pass
        time.sleep(1)
    raise SystemExit(f"embedder did not warm within {limit_s}s; the benchmark would be invalid")


def percentile(values: list[float], pct: float) -> float:
    ordered = sorted(values)
    return ordered[max(0, math.ceil(len(ordered) * pct / 100) - 1)]


def run_rounds(engine, profile: str, queries: tuple[str, ...], rounds: int, limit: int,
               deadline: float | None = None) -> dict:
    """Time ``rounds`` passes over ``queries``; round 1 is reported separately (cold)."""
    samples: list[dict] = []
    for round_no in range(1, rounds + 1):
        for query in queries:
            if deadline and time.monotonic() > deadline:
                raise SystemExit(f"time budget exceeded after {len(samples)} calls on {profile}; "
                                 "run aborted (a partial run is not a baseline)")
            started = time.monotonic()
            result = engine.recall(query, profile_id=profile, limit=limit, fast=True)
            samples.append({
                "round": round_no,
                "ms": (time.monotonic() - started) * 1000,
                "stage_ms": getattr(result, "stage_ms", {}) or {},
                "n": len(result.results),
                "incomplete": list(getattr(result, "incomplete_channels", []) or []),
            })
    return summarize(profile, samples)


def summarize(profile: str, samples: list[dict]) -> dict:
    warm = [s["ms"] for s in samples if s["round"] > 1] or [s["ms"] for s in samples]
    stages: dict[str, list[float]] = {}
    for sample in samples:
        for name, value in sample["stage_ms"].items():
            stages.setdefault(name, []).append(float(value))
    return {
        "profile": profile,
        "calls": len(samples),
        "all_ms": {"p50": statistics.median(s["ms"] for s in samples),
                   "p95": percentile([s["ms"] for s in samples], 95),
                   "max": max(s["ms"] for s in samples)},
        "warm_ms": {"p50": statistics.median(warm), "p95": percentile(warm, 95), "max": max(warm)},
        "stage_mean_ms": {name: round(statistics.fmean(v), 1) for name, v in stages.items()},
        "empty_results": sum(1 for s in samples if s["n"] == 0),
        "incomplete_channel_calls": sum(1 for s in samples if s["incomplete"]),
    }


def measure(root: Path, profiles: list[str], rounds: int, queries: tuple[str, ...],
            limit: int, load: "BackgroundLoad | None" = None, max_seconds: int = 900,
            coldstart: bool = False) -> dict:
    root = assert_not_live(root)
    started = time.monotonic()
    engine, counter = open_engine(root)
    init_s = time.monotonic() - started
    warm_s = warm_embedder(engine)
    if (root / "SCALE.json").exists():
        assert_sqlite_vec_only(engine)
    for _ in range(2):  # prime caches that the first recall builds
        engine.recall("warmup query about anything", profile_id=profiles[0], limit=limit, fast=True)
    if coldstart:
        cold = run_coldstart(engine, profiles[0], queries, limit)
        return {"mode": "coldstart", "root": str(root), "valid": counter.counts["embedder_not_ready"] == 0,
                "log_events": counter.counts, "coldstart": cold}
    counter.counts = {key: 0 for key in counter.counts}  # warm-up noise does not count
    if load:
        load.start()
    try:
        deadline = time.monotonic() + max_seconds
        results = [run_rounds(engine, p, queries, rounds, limit, deadline) for p in profiles]
    finally:
        accounting = load.stop() if load else None
    report = {
        "root": str(root), "init_s": round(init_s, 1), "embedder_warm_s": round(warm_s, 1),
        "profiles": results, "log_events": counter.counts, "log_samples": counter.samples,
        "valid": counter.counts["embedder_not_ready"] == 0,
        "clean": not any(counter.counts.values()),
        "background_load": accounting,
        "maxrss_mb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024 * 1024),
    }
    close = getattr(engine, "close", None)
    if callable(close):
        close()
    return report


# --------------------------------------------------------------------------- cold start (G1)


def kill_reranker_workers() -> list[int]:
    """SIGKILL this process's reranker worker children, as the memory-pressure release did."""
    import psutil

    killed: list[int] = []
    for child in psutil.Process().children(recursive=True):
        try:
            if "reranker_worker" in " ".join(child.cmdline()):
                child.kill()
                killed.append(child.pid)
        except psutil.Error:
            continue
    return killed


def run_coldstart(engine, profile: str, queries: tuple[str, ...], limit: int, calls: int = 10,
                  warm_limit_s: int = 60) -> dict:
    """G1: after a forced reranker kill, ``calls`` recalls must each be fast and the model must return."""
    deadline_ok = False
    killed = kill_reranker_workers()
    started = time.monotonic()
    samples = []
    for index in range(calls):
        t0 = time.monotonic()
        result = engine.recall(queries[index % len(queries)], profile_id=profile, limit=limit, fast=True)
        samples.append({"ms": round((time.monotonic() - t0) * 1000), "reranker_status": result.reranker_status,
                        "mode": getattr(result, "retrieval_mode", None)})
    warm_after = None
    while time.monotonic() - started < warm_limit_s + sum(s["ms"] for s in samples) / 1000:
        result = engine.recall(queries[0], profile_id=profile, limit=limit, fast=True)
        if getattr(result, "reranker_applied", False):
            warm_after = round(time.monotonic() - started, 1)
            break
        time.sleep(1)
    times = [s["ms"] for s in samples]
    deadline_ok = max(times) < 3000 and not any("degrad" in str(s["mode"]).lower() for s in samples)
    return {"profile": profile, "killed_pids": killed, "calls": samples, "max_ms": max(times),
            "p50_ms": statistics.median(times), "reranker_warm_again_after_s": warm_after,
            "G1_pass": bool(deadline_ok and warm_after is not None and warm_after <= warm_limit_s)}


# --------------------------------------------------------------------------- contention


class CpuAccountant:
    """Per-component CPU seconds for the load generator (thread CPU time, not wall time)."""

    def __init__(self) -> None:
        self._cpu: dict[str, float] = {}
        self._wall_start = time.monotonic()
        self._lock = threading.Lock()

    def add(self, component: str, cpu_s: float) -> None:
        with self._lock:
            self._cpu[component] = self._cpu.get(component, 0.0) + cpu_s

    def report(self) -> dict:
        wall = time.monotonic() - self._wall_start
        return {"wall_s": round(wall, 1),
                "cpu_s": {k: round(v, 2) for k, v in self._cpu.items()},
                "cpu_share_of_one_core": {k: round(v / wall, 2) for k, v in self._cpu.items()}}


class BackgroundLoad:
    """Live-like background work inside the benchmark process.

    4.2.36 runs Mode B enrichment, consolidation and graph work on threads of the SAME process
    as recall, with the GIL on. This reproduces that shape: GIL-holding Python threads (JSON,
    hashing, regex like the extraction path), a small-transaction writer, and a scanning reader.
    It is a simulation; the real-daemon contention gate (G2) is measured on the live daemon.
    """

    def __init__(self, root: Path, cpu_threads: int = 2, writer: bool = True, reader: bool = True,
                 duty: float = 0.5):
        self.root = root
        self.cpu_threads = cpu_threads
        self.duty = duty
        self.writer, self.reader = writer, reader
        self.stop_flag = threading.Event()
        self.threads: list[threading.Thread] = []
        self.accountant = CpuAccountant()

    def start(self) -> None:
        for i in range(self.cpu_threads):
            self._spawn(f"cpu-{i}", self._burn)
        if self.writer:
            self._spawn("writer", self._write)
        if self.reader:
            self._spawn("reader", self._scan)

    def stop(self) -> dict:
        self.stop_flag.set()
        for thread in self.threads:
            thread.join(timeout=10)
        return self.accountant.report()

    def _spawn(self, name: str, target) -> None:
        thread = threading.Thread(target=self._timed, args=(name, target), name=name, daemon=True)
        thread.start()
        self.threads.append(thread)

    def _timed(self, name: str, target) -> None:
        started = time.thread_time()
        try:
            target()
        finally:
            self.accountant.add(name.split("-")[0], time.thread_time() - started)

    def _burn(self) -> None:
        """GIL-holding work at a duty cycle: ~``duty`` of each 10 ms slice, then a real sleep.

        A burner that never sleeps starves recall completely (the first version hung for 53
        minutes); a daemon's enrichment threads also wait on the LLM between bursts.
        """
        payload = json.dumps({"text": "enrichment " * 40, "n": list(range(50))})
        slice_s = 0.010
        while not self.stop_flag.is_set():
            end = time.perf_counter() + slice_s * self.duty
            while time.perf_counter() < end:
                json.loads(payload)
                hashlib.sha256(payload.encode()).hexdigest()
            time.sleep(slice_s * (1 - self.duty))

    def _write(self) -> None:
        con = sqlite3.connect(self.root / "learning.db", timeout=30)
        con.execute("CREATE TABLE IF NOT EXISTS bench_noise(id INTEGER PRIMARY KEY, v TEXT)")
        while not self.stop_flag.is_set():
            con.execute("INSERT INTO bench_noise(v) VALUES (?)", ("x" * 200,))
            con.commit()
            time.sleep(0.005)
        con.close()

    def _scan(self) -> None:
        con = sqlite3.connect(f"file:{self.root / 'memory.db'}?mode=ro", uri=True, timeout=30)
        while not self.stop_flag.is_set():
            con.execute("SELECT COUNT(*) FROM graph_edges WHERE edge_type='semantic'").fetchone()
            time.sleep(0.05)
        con.close()


# --------------------------------------------------------------------------- scale


def scale_clone(root: Path, factor: int, hopfield_unlimited: bool = False) -> dict:
    """Grow the snapshot at ``root`` to ``factor`` x (see scale_clone.py for the recipe and biases)."""
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import scale_clone as cloner

    return cloner.clone(root, factor, hopfield_unlimited=hopfield_unlimited)


def assert_scale_manifest(root: Path) -> dict:
    """measure() on a scale root refuses to run unless the clone finished and verified."""
    manifest = root / "SCALE.json"
    if not manifest.exists():
        raise SystemExit(f"{root} has no SCALE.json; run the scale mode to build it first")
    return json.loads(manifest.read_text())


def assert_sqlite_vec_only(engine) -> None:
    """The scale root must not attach a Lance projection (it would hold 1x ids)."""
    retrieval = getattr(engine, "_retrieval_engine", None)
    semantic = getattr(retrieval, "_semantic", None)
    if semantic is not None and getattr(semantic, "_scale_vector_backend", None) is not None:
        raise SystemExit("a scale vector backend is attached; the 4x measurement would be invalid")


# --------------------------------------------------------------------------- cli


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("mode", choices=["snapshot", "quiet", "contention", "scale", "coldstart"])
    parser.add_argument("--root", required=True, type=Path, help="isolated benchmark store root")
    parser.add_argument("--source", type=Path, default=LIVE_ROOT, help="store to snapshot (read-only)")
    parser.add_argument("--profiles", nargs="+", default=["default"])
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--limit", type=int, default=5)
    parser.add_argument("--queries-file", type=Path, help="one query per line")
    parser.add_argument("--cpu-threads", type=int, default=2)
    parser.add_argument("--duty", type=float, default=0.5, help="burner duty cycle 0..1")
    parser.add_argument("--max-seconds", type=int, default=900, help="abort a run that exceeds this budget")
    parser.add_argument("--factor", type=int, default=4)
    parser.add_argument("--hopfield-unlimited", action="store_true",
                        help="scale mode: raise hopfield.skip_threshold so the channel runs at 4x")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args(argv)

    root = assert_not_live(args.root)
    queries = DEFAULT_QUERIES
    if args.queries_file:
        queries = tuple(line.strip() for line in args.queries_file.read_text().splitlines() if line.strip())
    if args.mode == "snapshot":
        report = snapshot(root, args.source, args.force)
    else:
        scale_info = None
        if args.mode == "scale":
            scale_clone(root, args.factor, args.hopfield_unlimited)
            scale_info = assert_scale_manifest(root)
        load = BackgroundLoad(root, cpu_threads=args.cpu_threads, duty=args.duty) if args.mode == "contention" else None
        report = measure(root, args.profiles, args.rounds, queries, args.limit, load, args.max_seconds,
                         coldstart=args.mode == "coldstart")
        report["mode"] = args.mode
        if scale_info:
            report["scale"] = scale_info
    text = json.dumps(report, indent=2, default=str)
    if args.out:
        args.out.write_text(text)
    print(text)
    return 0 if report.get("valid", True) else 3


if __name__ == "__main__":
    sys.exit(main())
