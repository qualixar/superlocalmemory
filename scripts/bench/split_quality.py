#!/usr/bin/env python3
"""Quality gate for the cold-column split (plan 4.2.37, WP-8, gate G5): does recall return the SAME memories
when the vectors live in ``fact_vectors`` instead of ``atomic_facts``?

    prepare   copy a bench root to a new root, bring the copy to the current schema (M086) and run the
              mover on it. Prints sizes, timings and the move's own verification counts.
    topk      recall every query on one root and write the top-K fact ids per profile and query.
    compare   two ``topk`` files: top-K overlap per query, and whether the order is identical.

The queries come from ``--queries-file`` (one per line); nothing real is stored in the repository.
Never touches the live store: both roots must be bench roots (the harness refuses ``~/.superlocalmemory``).

    export PYTHONPATH=src; PY=~/.superlocalmemory/venv/bin/python; R=.backup/4.2.37
    $PY scripts/bench/split_quality.py prepare --source $R/bench-root --dest $R/bench-root-split
    Q="--queries-file $R/bench-queries.txt"
    $PY scripts/bench/split_quality.py topk --root $R/bench-root $Q --out $R/topk-inline.json
    $PY scripts/bench/split_quality.py topk --root $R/bench-root-split $Q --out $R/topk-split.json
    $PY scripts/bench/split_quality.py compare $R/topk-inline.json $R/topk-split.json
"""

from __future__ import annotations

import argparse
import json
import shutil
import sqlite3
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import recall_at_scale as harness  # noqa: E402

#: Gate G5 of the plan: mean top-5 overlap between the two layouts must be at least this.
GATE_OVERLAP = 0.95


def _size(path: Path) -> int:
    return sum(p.stat().st_size for p in path.glob("*.db*") if p.is_file())


def prepare(source: Path, dest: Path, force: bool, chunk: int) -> dict:
    source, dest = harness.assert_not_live(source), harness.assert_not_live(dest)
    if dest.exists() and any(dest.iterdir()):
        if not force:
            raise SystemExit(f"{dest} is not empty; pass --force to rebuild it")
        shutil.rmtree(dest)
    started = time.monotonic()
    shutil.copytree(source, dest)
    harness._write_config(source / "config.json", dest)  # base_dir must name the copy, not the source
    report: dict = {"source": str(source), "dest": str(dest), "copy_s": round(time.monotonic() - started, 1)}

    from superlocalmemory.storage import fact_vectors_move as mv
    from superlocalmemory.storage import migration_runner as migrations

    memory_db, learning_db = dest / "memory.db", dest / "learning.db"
    started = time.monotonic()
    failed = migrations.apply_all(learning_db, memory_db)["failed"] + \
        migrations.apply_deferred(learning_db, memory_db)["failed"]
    if failed:
        raise SystemExit(f"migrations failed on the copy: {failed}")
    report["migrate_s"] = round(time.monotonic() - started, 1)
    report["bytes_before_move"] = _size(dest)

    conn = sqlite3.connect(str(memory_db), timeout=120, isolation_level=None)
    try:
        report["status_before"] = mv.status(conn)
        started = time.monotonic()
        totals = mv.run(conn, limit=chunk)
        report["move_s"] = round(time.monotonic() - started, 1)
        report["move"] = totals
        report["status_after"] = mv.status(conn)
        report["complete"] = mv.is_complete(conn)
        report["quick_check"] = conn.execute("PRAGMA quick_check").fetchone()[0]
        conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
    finally:
        conn.close()
    report["bytes_after_move"] = _size(dest)
    return report


def topk(root: Path, queries: tuple[str, ...], profiles: list[str], limit: int) -> dict:
    root = harness.assert_not_live(root)
    engine, counter = harness.open_engine(root)
    harness.warm_embedder(engine)
    for _ in range(2):  # prime the caches the first recall builds, as the latency harness does
        engine.recall("warmup query about anything", profile_id=profiles[0], limit=limit, fast=True)
    out: dict = {"root": str(root), "limit": limit, "profiles": {}}
    for profile in profiles:
        per_query = {}
        for query in queries:
            result = engine.recall(query, profile_id=profile, limit=limit, fast=True)
            per_query[query] = [str(r.fact.fact_id) for r in result.results[:limit]]
        out["profiles"][profile] = per_query
    out["log_events"] = counter.counts
    out["valid"] = counter.counts["embedder_not_ready"] == 0
    close = getattr(engine, "close", None)
    if callable(close):
        close()
    return out


def compare(a: dict, b: dict) -> dict:
    report: dict = {"gate_overlap": GATE_OVERLAP, "profiles": {}, "valid": bool(a.get("valid") and b.get("valid"))}
    all_overlaps: list[float] = []
    for profile, queries in a["profiles"].items():
        other = b["profiles"].get(profile, {})
        overlaps, identical, worst, empty_both = [], 0, [], 0
        for query, ids in queries.items():
            ids_b = other.get(query, [])
            if not ids and not ids_b:  # recall found nothing on either layout: the same answer
                empty_both += 1
                overlap = 1.0
            else:
                overlap = len(set(ids) & set(ids_b)) / max(len(ids), len(ids_b))
            overlaps.append(overlap)
            identical += int(ids == ids_b)
            if overlap < 1.0:
                worst.append({"query_index": list(queries).index(query), "overlap": round(overlap, 3)})
        all_overlaps += overlaps
        report["profiles"][profile] = {
            "queries": len(overlaps), "mean_overlap": round(sum(overlaps) / max(len(overlaps), 1), 4),
            "min_overlap": round(min(overlaps, default=1.0), 3), "identical_order": identical,
            "empty_on_both": empty_both,
            "differing": worst[:10],
        }
    mean = sum(all_overlaps) / max(len(all_overlaps), 1)
    report["mean_overlap"] = round(mean, 4)
    report["pass"] = bool(report["valid"] and mean >= GATE_OVERLAP and all_overlaps)
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("prepare")
    p.add_argument("--source", required=True, type=Path)
    p.add_argument("--dest", required=True, type=Path)
    p.add_argument("--force", action="store_true")
    p.add_argument("--chunk", type=int, default=200)
    p.add_argument("--out", type=Path)
    t = sub.add_parser("topk")
    t.add_argument("--root", required=True, type=Path)
    t.add_argument("--queries-file", type=Path)
    t.add_argument("--profiles", nargs="+", default=["default"])
    t.add_argument("--limit", type=int, default=5)
    t.add_argument("--out", required=True, type=Path)
    c = sub.add_parser("compare")
    c.add_argument("a", type=Path)
    c.add_argument("b", type=Path)
    c.add_argument("--out", type=Path)
    args = parser.parse_args(argv)

    if args.cmd == "prepare":
        report = prepare(args.source, args.dest, args.force, args.chunk)
    elif args.cmd == "topk":
        queries = harness.DEFAULT_QUERIES
        if args.queries_file:
            queries = tuple(x.strip() for x in args.queries_file.read_text().splitlines() if x.strip())
        report = topk(args.root, queries, args.profiles, args.limit)
        args.out.write_text(json.dumps(report, indent=2))
        print(f"wrote {args.out}: {sum(len(v) for v in report['profiles'].values())} recalls, valid={report['valid']}")
        return 0 if report["valid"] else 1
    else:
        report = compare(json.loads(args.a.read_text()), json.loads(args.b.read_text()))
    text = json.dumps(report, indent=2)
    if getattr(args, "out", None):
        args.out.write_text(text)
    print(text)
    return 0 if report.get("pass", True) else 1


if __name__ == "__main__":
    raise SystemExit(main())
