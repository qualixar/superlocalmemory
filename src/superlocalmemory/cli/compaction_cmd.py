# Copyright (c) 2026 Varun Pratap Bhardwaj / Qualixar
# Licensed under AGPL-3.0-or-later - see LICENSE file
"""``slm db size`` and ``slm db vacuum`` (4.2.37, WP-7): where the space in memory.db goes, and getting it back."""

from __future__ import annotations

import json
import sys
from argparse import Namespace
from pathlib import Path

from superlocalmemory.cli.upgrade_cmd import _confirmed, _paths
from superlocalmemory.storage import compaction


def _mb(n: int) -> str:
    return f"{n / 1048576:,.0f} MB"


def _daemon_alive() -> bool:
    try:
        from superlocalmemory.cli.daemon import owned_daemon_process_alive

        return bool(owned_daemon_process_alive())
    except Exception:  # noqa: BLE001 - if we cannot tell, say it is running: the safe answer
        return True


def _advice(report: dict, memory_db: Path) -> str | None:
    if not compaction.needs_full_vacuum(report):
        return None
    enough, free, needed = compaction.disk_check(memory_db)
    seconds = max(10, int(report["file_bytes"] / 1073741824 * 15))
    reason = ("it is not yet set up to return space a little at a time" if report["auto_vacuum"] != "incremental"
              else f"about {_mb(report['reclaimable_bytes'])} can be returned")
    room = ("" if enough else f" It needs {_mb(needed)} free and only {_mb(free)} is.")
    return (f"A one-time rewrite is worth doing: {reason}. Stop SuperLocalMemory, then run `slm db vacuum` "
            f"(about {seconds} seconds).{room}")


def cmd_db_size(args: Namespace) -> int:
    root, memory_db, _learning_db = _paths(args)
    if not memory_db.exists():
        print("No memory store here.", file=sys.stderr)
        return 1
    report = compaction.size_report(memory_db)
    growth: dict[str, int] = {}
    try:
        growth = compaction.growth_per_week(root, report)
        compaction.record_size(root, report)
    except OSError:
        pass
    advice = _advice(report, memory_db)
    if getattr(args, "json", False):
        print(json.dumps({**report, "growth_bytes_per_week": growth, "advice": advice}))
        return 0
    print(f"memory.db: {_mb(report['file_bytes'])} on disk"
          + (f" (+ {_mb(report['wal_bytes'])} in the write-ahead log)" if report["wal_bytes"] else ""))
    print(f"free pages: {_mb(report['free_bytes'])}; empty space inside pages: {_mb(report['unused_in_pages_bytes'])}; "
          f"space returns {report['auto_vacuum']}")
    if not report["dbstat"]:
        print("This SQLite cannot list per-table sizes.")
    else:
        print(f"\n{'table':42s} {'size':>10s} {'empty':>9s} {'per week':>10s}")
        for t in report["tables"]:
            week = growth.get(t["name"])
            gain = f"{week / 1048576:+,.1f} MB" if week is not None else ""
            print(f"{t['name']:42s} {_mb(t['bytes']):>10s} {_mb(t['unused_bytes']):>9s} {gain:>10s}")
    if advice:
        print("\n" + advice)
    return 0


def cmd_db_vacuum(args: Namespace) -> int:
    _root, memory_db, _learning_db = _paths(args)
    if not memory_db.exists():
        print("No memory store here.", file=sys.stderr)
        return 1
    if _daemon_alive():
        print("SuperLocalMemory is running. Stop it first (`slm serve stop`), then run this again: "
              "the rewrite needs the file to itself and nothing was changed.", file=sys.stderr)
        return 1
    enough, free, needed = compaction.disk_check(memory_db)
    if not enough:
        print(f"Not enough free disk space: {_mb(free)} free, {_mb(needed)} needed. Nothing was changed.",
              file=sys.stderr)
        return 1
    if not _confirmed(args, "VACUUM"):
        return 2
    try:
        result = compaction.full_vacuum(memory_db, progress=lambda m: print(f"  {m}..."),
                                        safe_to_restore=lambda: not _daemon_alive())
    except compaction.CompactionError as exc:
        print(f"Stopped: {exc}", file=sys.stderr)
        return 1
    saved = result.bytes_before - result.bytes_after
    out = {"bytes_before": result.bytes_before, "bytes_after": result.bytes_after, "saved_bytes": saved,
           "seconds": result.seconds, "space_returns": result.auto_vacuum, "rows_checked": result.rowids_checked}
    if getattr(args, "json", False):
        print(json.dumps(out))
    else:
        print(f"Done in {result.seconds:.0f} s: {_mb(result.bytes_before)} -> {_mb(result.bytes_after)} "
              f"({_mb(max(saved, 0))} returned). From now on free space is handed back a little at a time.")
    return 0


def _lineage_db(memory_db: Path):
    from superlocalmemory.storage.database import DatabaseManager

    return DatabaseManager(memory_db)


def cmd_db_prune_lineage(args: Namespace) -> int:
    """Remove the provenance rows that are derived on demand at ``diagnostics.level = standard``."""
    from superlocalmemory.core import lineage_cleanup

    _root, memory_db, _learning_db = _paths(args)
    if not memory_db.exists():
        print("No memory store here.", file=sys.stderr)
        return 1
    dry_run = bool(getattr(args, "dry_run", False))
    if not dry_run and not _confirmed(args, "PRUNE"):
        return 2
    report = lineage_cleanup.cleanup(_lineage_db(memory_db), dry_run=dry_run)
    out = {"redundant": report.redundant, "kept": report.kept, "deleted": report.deleted,
           "skipped": report.skipped_reason, "dry_run": dry_run}
    if getattr(args, "json", False):
        print(json.dumps(out))
    elif report.skipped_reason:
        print(f"Nothing was changed: {report.skipped_reason}.")
    else:
        verb = "can be removed" if dry_run else "removed"
        print(f"{report.total_redundant:,} rows {verb} (they are worked out on demand); "
              f"{sum(report.kept.values()):,} kept because they cannot be worked out again.")
        if not dry_run:
            print("Space is returned by `slm db vacuum`. Before going back to an older version, "
                  "run `slm db backfill-lineage`.")
    return 0


def cmd_db_backfill_lineage(args: Namespace) -> int:
    """Store the rows ``standard`` leaves out (for ``full``, or before going back to an older version)."""
    from superlocalmemory.core.derivation_lineage import backfill_derived_lineage

    _root, memory_db, _learning_db = _paths(args)
    if not memory_db.exists():
        print("No memory store here.", file=sys.stderr)
        return 1
    written = backfill_derived_lineage(_lineage_db(memory_db))
    if getattr(args, "json", False):
        print(json.dumps({"written": written}))
    else:
        print(f"{sum(written.values()):,} rows written.")
    return 0


__all__ = ["cmd_db_backfill_lineage", "cmd_db_prune_lineage", "cmd_db_size", "cmd_db_vacuum"]
