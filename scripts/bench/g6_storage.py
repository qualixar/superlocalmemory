#!/usr/bin/env python3
"""Storage gate (plan 4.2.37, G6). Everything runs on copies under ``--workdir``; the live folder is refused.

``existing``: a copy of a 4.2.36 store is opened once by the branch daemon (the upgrade), then the vectors are
moved, the redundant lineage removed and the file rewritten. Passes when the file is at least 500 MB smaller
and every fact, edge, fact-lineage row and vector is the same as in the source.

``fresh``: one new store per version (``--code``), ``--saves`` memories each; reports how much memory.db grew.

    export PYTHONPATH=src; PY=~/.superlocalmemory/venv/bin/python; R=.backup/4.2.37
    $PY scripts/bench/g6_storage.py existing --source $R/baseline-root --workdir $R/g6 --out $R/g6-existing.json
    $PY scripts/bench/g6_storage.py fresh --code installed --source $R/baseline-root --workdir $R/g6 \\
        --out $R/g6-fresh-installed.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import signal
import sqlite3
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from daemon_gates import get, post, prepare, refuse_live, start_daemon  # noqa: E402

VECTORS = ("embedding", "fisher_mean", "fisher_variance")


def stop(proc: subprocess.Popen) -> None:
    try:
        os.killpg(proc.pid, signal.SIGTERM)
        proc.wait(timeout=60)
    except Exception:  # noqa: BLE001
        os.killpg(proc.pid, signal.SIGKILL)


def open_once(code: str, root: Path, home: Path, port: int, log: Path) -> subprocess.Popen:
    proc = start_daemon(code, root, home, port, log)
    deadline = time.monotonic() + 600
    while time.monotonic() < deadline and proc.poll() is None:
        if get(f"http://127.0.0.1:{port}/health", timeout=5)[0] == 200:
            return proc
        time.sleep(3)
    stop(proc)
    raise SystemExit(f"the {code} daemon did not become healthy; see {log}")


def size_of(db: Path) -> int:
    conn = sqlite3.connect(str(db))
    conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
    conn.close()
    return db.stat().st_size


def digest(conn: sqlite3.Connection, sql: str) -> tuple[int, str]:
    h, n = hashlib.sha256(), 0
    for row in conn.execute(sql):
        h.update(repr(row).encode())
        n += 1
    return n, h.hexdigest()


def fingerprint(db: Path, columns: list[str]) -> dict[str, tuple[int, str]]:
    conn = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    side = conn.execute("SELECT 1 FROM sqlite_master WHERE name='fact_vectors'").fetchone()
    out = {
        "memories": digest(conn, "SELECT memory_id,profile_id,content FROM memories ORDER BY memory_id"),
        "operations": digest(conn, "SELECT operation_id,profile_id,raw_content FROM ingestion_operations "
                                   "ORDER BY operation_id"),
        "facts": digest(conn, f"SELECT {','.join(columns)} FROM atomic_facts ORDER BY fact_id"),
        "edges": digest(conn, "SELECT edge_id,profile_id,source_id,target_id,edge_type,weight FROM graph_edges "
                              "ORDER BY edge_id"),
        "fact_lineage": digest(conn, "SELECT * FROM derivation_lineage WHERE object_type='fact' "
                                     "ORDER BY lineage_id"),
    }
    for name in VECTORS:
        value = f"COALESCE(v.{name}, f.{name})" if side else f"f.{name}"
        join = " LEFT JOIN fact_vectors v ON v.fact_id=f.fact_id" if side else ""
        out[name] = digest(conn, f"SELECT f.fact_id, {value} FROM atomic_facts f{join} "
                                 f"WHERE {value} IS NOT NULL ORDER BY f.fact_id")
    conn.close()
    return out


def existing_store_steps(db) -> tuple[int, int]:
    """The other things the maintenance cycle does to a store that predates them, with this store's own settings."""
    from superlocalmemory.core.config import diagnostics_for_db
    from superlocalmemory.storage import entity_link_repair_apply, integrity_receipts
    from superlocalmemory.storage.tool_events_slim import slim_tool_events_for_db

    slimmed = slim_tool_events_for_db(db)
    expired = 0
    for module in (entity_link_repair_apply, integrity_receipts):
        with db.raw_connection() as conn:
            expired += module.expire_undo(conn, diagnostics_for_db(db).undo_expiry_days)
    return slimmed, expired


#: Columns the daemon itself refreshes when it opens a store; a change in them loses nothing.
BOOKKEEPING = {"memory_kind_at"}


def losses(diff: dict) -> list[str]:
    """What the upgrade took away or altered. Rows the daemon added while it was open are not a loss."""
    found = []
    for name in ("facts", "fact_lineage"):
        part = diff[name]
        if part["removed"]:
            found.append(f"{part['removed']} {name} row(s) removed")
        changed = sorted(set(part["changed_columns"]) - BOOKKEEPING)
        if changed:
            found.append(f"{name} changed in {changed}")
    for name in ("memories", "operations"):  # what the person actually saved
        part = diff[name]
        if part["removed"] or part["changed"]:
            found.append(f"saved {name}: {part['removed']} removed, {part['changed']} altered")
    if diff["embedding"]["changed"]:
        found.append(f"{diff['embedding']['changed']} vector(s) changed")
    return found


def row_diff(source: Path, after: Path, columns: list[str]) -> dict:
    """Which rows were added, removed or changed, and in which columns (first ids only)."""
    conn = sqlite3.connect(f"file:{after}?mode=ro", uri=True)
    conn.execute("ATTACH DATABASE ? AS s", (f"file:{source}?mode=ro",))
    out: dict = {}
    vector = ("COALESCE(v.embedding, m.embedding)"
              if conn.execute("SELECT 1 FROM main.sqlite_master WHERE name='fact_vectors'").fetchone()
              else "m.embedding")
    for name, table, key, where in (("facts", "atomic_facts", "fact_id", "1"),
                                    ("fact_lineage", "derivation_lineage", "lineage_id", "object_type='fact'")):
        ids = f"SELECT {key} FROM {{db}}.{table} WHERE {where}"
        added = conn.execute(f"SELECT count(*), min({key}) FROM ({ids.format(db='main')} EXCEPT "
                             f"{ids.format(db='s')})").fetchone()
        removed = conn.execute(f"SELECT count(*), min({key}) FROM ({ids.format(db='s')} EXCEPT "
                               f"{ids.format(db='main')})").fetchone()
        cols = columns if name == "facts" else [r[1] for r in conn.execute(f"PRAGMA s.table_info({table})")]
        changed = {}
        for col in cols:
            n = conn.execute(f"SELECT count(*) FROM main.{table} m JOIN s.{table} o USING ({key}) "
                             f"WHERE m.{col} IS NOT o.{col}").fetchone()[0]
            if n:
                changed[col] = n
        out[name] = {"added": added[0], "removed": removed[0], "changed_columns": changed,
                     "example_added": added[1], "example_removed": removed[1]}
    join = "LEFT JOIN main.fact_vectors v ON v.fact_id=m.fact_id" if "v." in vector else ""
    for name, table, key, text in (("memories", "memories", "memory_id", "content"),
                                   ("operations", "ingestion_operations", "operation_id", "raw_content")):
        out[name] = {
            "removed": conn.execute(f"SELECT count(*) FROM s.{table} o WHERE NOT EXISTS "
                                    f"(SELECT 1 FROM main.{table} m WHERE m.{key}=o.{key})").fetchone()[0],
            "changed": conn.execute(f"SELECT count(*) FROM main.{table} m JOIN s.{table} o USING ({key}) "
                                    f"WHERE m.{text} IS NOT o.{text}").fetchone()[0]}
    out["embedding"] = {"changed": conn.execute(
        f"SELECT count(*) FROM main.atomic_facts m {join} JOIN s.atomic_facts o ON o.fact_id=m.fact_id "
        f"WHERE o.embedding IS NOT NULL AND {vector} IS NOT o.embedding").fetchone()[0], "added": conn.execute(
        f"SELECT count(*) FROM main.atomic_facts m {join} LEFT JOIN s.atomic_facts o ON o.fact_id=m.fact_id "
        f"WHERE o.embedding IS NULL AND {vector} IS NOT NULL").fetchone()[0]}
    conn.close()
    return out


def existing(args: argparse.Namespace) -> int:
    source, workdir = refuse_live(args.source), refuse_live(args.workdir)
    workdir.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(f"file:{source / 'memory.db'}?mode=ro", uri=True)
    columns = [r[1] for r in conn.execute("PRAGMA table_info(atomic_facts)") if r[1] not in VECTORS]
    conn.close()
    before = fingerprint(source / "memory.db", columns)
    before_bytes = (source / "memory.db").stat().st_size

    root, home = prepare(source, workdir, "existing", "a", 360)  # 360: no maintenance cycle while it is open
    stop(open_once("branch", root, home, args.port, workdir / "existing-daemon.log"))

    check = sqlite3.connect(f"file:{root / 'memory.db'}?mode=ro", uri=True)
    rewritten_at_start = check.execute("PRAGMA auto_vacuum").fetchone()[0] == 2
    check.close()
    # In a process of their own: anything still open here would make `slm db vacuum` refuse, as it should.
    offline = subprocess.run([sys.executable, __file__, "steps", "--source", str(source), "--workdir", str(root),
                              "--out", str(workdir / "steps.json")],
                             env={**os.environ, "SLM_DATA_DIR": str(root), "HOME": str(home)},
                             capture_output=True, text=True, timeout=1800)
    if offline.returncode != 0:
        raise SystemExit(f"the offline steps failed: {offline.stderr.strip()[-600:]}")
    done_steps = json.loads((workdir / "steps.json").read_text())
    # As a person runs it: the real command, in its own process (this one still holds connections).
    started = time.monotonic()
    done = subprocess.run([sys.executable, "-m", "superlocalmemory.cli.main", "db", "vacuum", "--yes"],
                          env={**os.environ, "SLM_DATA_DIR": str(root), "HOME": str(home),
                               "SLM_DAEMON_PORT": str(args.port), "SLM_SKIP_LAYA": "1"},
                          capture_output=True, text=True, timeout=900)
    if done.returncode != 0:
        raise SystemExit(f"slm db vacuum failed: {done.stderr.strip()[-600:]}")
    vacuum_s = round(time.monotonic() - started, 1)
    after_bytes = size_of(root / "memory.db")
    after = fingerprint(root / "memory.db", columns)
    report = {
        "bytes_before": before_bytes, "bytes_after": after_bytes,
        "saved_mb": round((before_bytes - after_bytes) / 1048576),
        **done_steps, "rewritten_at_first_start": rewritten_at_start,
        "vacuum_s": vacuum_s, "counts": {k: v[0] for k, v in after.items()},
        "different": sorted(k for k in before if before[k] != after[k]),
    }
    report["diff"] = row_diff(source / "memory.db", root / "memory.db", columns)
    lost = losses(report["diff"])
    lost += [f"{k} differ" for k in ("edges", "fisher_mean", "fisher_variance") if k in report["different"]]
    report["losses"] = lost
    report["pass"] = not lost and before_bytes - after_bytes >= 500 * 1048576
    args.out.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
    return 0 if report["pass"] else 1


def steps(args: argparse.Namespace) -> int:
    """What the daemon's cycle does to an upgraded store, run to completion on the copy at ``--workdir``."""
    root = refuse_live(args.workdir)
    from superlocalmemory.core import lineage_cleanup
    from superlocalmemory.storage import fact_vectors_move
    from superlocalmemory.storage.database import DatabaseManager

    db = DatabaseManager(root / "memory.db")
    started = time.monotonic()
    with db.raw_connection() as raw:
        fact_vectors_move.ensure_guards(raw)
        fact_vectors_move.run(raw)
    moved_s = round(time.monotonic() - started, 1)
    started = time.monotonic()
    cleaned = lineage_cleanup.cleanup(db, scope="fact")
    cleaned_s = round(time.monotonic() - started, 1)
    slimmed, expired = existing_store_steps(db)
    args.out.write_text(json.dumps({
        "vector_move_s": moved_s, "lineage_cleanup_s": cleaned_s, "lineage_rows_removed": cleaned.deleted,
        "tool_events_slimmed": slimmed, "undo_rows_expired": expired}))
    return 0


def fresh(args: argparse.Namespace) -> int:
    source, workdir = refuse_live(args.source), refuse_live(args.workdir)
    empty = workdir / "empty-source"
    empty.mkdir(parents=True, exist_ok=True)
    (empty / "config.json").write_text((source / "config.json").read_text())
    root, home = prepare(empty, workdir, f"fresh-{args.code}", "a", 360)
    proc = open_once(args.code, root, home, args.port, workdir / f"fresh-{args.code}-daemon.log")
    try:
        time.sleep(30)
        start_bytes = size_of(root / "memory.db")
        failed, waited = 0, 0
        for i in range(args.saves):
            body = {"content": f"Team note {i}: service {i % 37} moved to region {i % 11} on day {i % 28 + 1}; "
                               f"owner {i % 23} confirmed the rollback plan and the budget of {i * 13 % 997} units.",
                    "profile": "default"}
            status, _ = post(f"http://127.0.0.1:{args.port}/remember", body)
            for _ in range(60):  # the write rate limit answers 429: wait, as a client would
                if status != 429:
                    break
                waited += 1
                time.sleep(2)
                status, _ = post(f"http://127.0.0.1:{args.port}/remember", body)
            failed += 0 if 200 <= status < 300 else 1
        last, still = -1, 0
        deadline = time.monotonic() + 1800
        while still < 4 and time.monotonic() < deadline:  # settled: unchanged for two minutes
            time.sleep(30)
            now = size_of(root / "memory.db")
            still, last = (still + 1 if now == last else 0), now
    finally:
        stop(proc)
    end_bytes = size_of(root / "memory.db")
    conn = sqlite3.connect(f"file:{root / 'memory.db'}?mode=ro", uri=True)
    counts = {t: conn.execute(f"SELECT count(*) FROM {t}").fetchone()[0]
              for t in ("atomic_facts", "graph_edges", "derivation_lineage")}
    conn.close()
    report = {"code": args.code, "saves": args.saves, "failed": failed, "rate_limit_waits": waited,
              "start_bytes": start_bytes,
              "end_bytes": end_bytes, "growth_mb": round((end_bytes - start_bytes) / 1048576, 2), "counts": counts}
    args.out.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("what", choices=["existing", "fresh", "steps"])
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--workdir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--code", choices=["branch", "installed"], default="branch")
    parser.add_argument("--saves", type=int, default=1000)
    parser.add_argument("--port", type=int, default=8796)
    args = parser.parse_args(argv)
    return {"existing": existing, "fresh": fresh, "steps": steps}[args.what](args)


if __name__ == "__main__":
    raise SystemExit(main())
