# Copyright (c) 2026 Varun Pratap Bhardwaj / Qualixar
# Licensed under AGPL-3.0-or-later - see LICENSE file
"""Take the redundant lineage out of a store that was written at ``full`` (plan 4.2.37, section 2.4).

At ``diagnostics.level = standard`` only fact lineage is stored; the lineage of graph edges, entity summaries,
scenes, lexical rows and the profile is derived when asked for (:func:`derive_lineage_rows`). Stores written
before 4.2.37 hold all of it, hundreds of megabytes of rows that derivation would reproduce.

A stored row is removed only when it IS what derivation would produce now: same object, same operation, and
the same values in every compared column, built by the very functions derivation uses. A row that derivation
cannot reproduce (an edge that no longer exists, a different list of source facts, a reason written by an older
rule) stays. Fact rows are never read for deletion and never deleted. ``created_at`` is not compared: a derived
row carries the clock of its operation's first fact row.

It runs only at ``standard``, in short transactions, and stops when told to; running it twice removes nothing the
second time. ``slm db backfill-lineage`` writes the rows back.
"""

from __future__ import annotations

import logging
import os
import time
from collections.abc import Callable
from contextlib import nullcontext
from dataclasses import dataclass, field
from typing import Any

from superlocalmemory.core import derivation_lineage as dl

logger = logging.getLogger(__name__)

__all__ = ["CleanupReport", "cleanup", "enabled"]

#: Rows examined per transaction.
_BATCH = 1_000
#: Set to ``0`` to stop the background pass (the command still works).
ENV_SWITCH = "SLM_LINEAGE_CLEANUP"


@dataclass(frozen=True)
class CleanupReport:
    """What was found, by object type. ``done`` is False when the run stopped before the last row."""

    redundant: dict[str, int] = field(default_factory=dict)
    kept: dict[str, int] = field(default_factory=dict)
    deleted: int = 0
    done: bool = True
    skipped_reason: str = ""

    @property
    def total_redundant(self) -> int:
        return sum(self.redundant.values())


def enabled() -> bool:
    return os.environ.get(ENV_SWITCH, "1") != "0"


def _marks(values: list[str]) -> str:
    return ",".join("?" for _ in values)


def _objects(db: Any, profile_id: str, rows: list[Any]) -> dict[str, dict[str, Any]]:
    """What the objects named by this batch look like now, read by id."""
    wanted: dict[str, set[str]] = {}
    for row in rows:
        wanted.setdefault(str(row["object_type"]), set()).add(str(row["object_id"]))
    found: dict[str, dict[str, Any]] = {}

    def read(object_type: str, table: str, sql: str, value: Callable[[Any], Any]) -> None:
        ids = sorted(wanted.get(object_type, ()))
        if not ids or not dl._table_exists(db, table):
            return
        for chunk in dl._chunks(tuple(ids)):
            for row in db.execute(sql.format(marks=_marks(list(chunk))), (profile_id, *chunk)):
                found.setdefault(object_type, {})[str(row[0])] = value(row)

    # ``+profile_id``: with a few hundred ids SQLite otherwise walks the profile index and reads the whole
    # table for every chunk (764,000 edges: 270 microseconds a row instead of 2).
    read("graph_edge", "graph_edges",
         "SELECT edge_id,source_id,target_id FROM graph_edges WHERE +profile_id=? AND edge_id IN ({marks})",
         lambda r: (str(r[1]), str(r[2])))
    read("entity_summary", "entity_profiles",
         "SELECT profile_entry_id,fact_ids_json FROM entity_profiles "
         "WHERE +profile_id=? AND profile_entry_id IN ({marks})", lambda r: r[1])
    read("memory_scene", "memory_scenes",
         "SELECT scene_id,fact_ids_json FROM memory_scenes WHERE +profile_id=? AND scene_id IN ({marks})",
         lambda r: r[1])
    read("index_bm25", "bm25_tokens",
         "SELECT DISTINCT fact_id FROM bm25_tokens WHERE +profile_id=? AND fact_id IN ({marks})",
         lambda r: True)
    return found


def _expected(row: Any, profile_id: str, operation: dict[str, Any],
              objects: dict[str, dict[str, Any]]) -> dict[str, Any] | None:
    """The record derivation would produce for this stored row, or ``None`` when it would produce none."""
    object_type, object_id = str(row["object_type"]), str(row["object_id"])
    base = dict(profile_id=profile_id, operation_id=str(row["operation_id"]),
                derivation_version=operation["version"])
    fact_ids = operation["fact_ids"]
    if object_type == "profile":
        return dl._profile_record(base) if object_id == profile_id else None
    state = objects.get(object_type, {}).get(object_id)
    if state is None:
        return None
    if object_type == "graph_edge":
        return dl.edge_record(base, object_id, state, fact_ids)
    if object_type in ("entity_summary", "memory_scene"):
        return dl.summary_record(base, object_type, object_id, state, fact_ids)
    if object_type == "index_bm25" and object_id in fact_ids:
        return dl.lexical_record(base, object_id, operation["facts"][object_id])
    return None


def _operations(db: Any, profile_id: str, operation_ids: list[str]) -> dict[str, dict[str, Any]]:
    """The fact lineage of these operations, read now: a correction made a moment ago counts."""
    operations = dl._stored_operations(db, profile_id, operation_ids)
    for entry in operations.values():
        entry["fact_ids"] = frozenset(entry["facts"])
    return operations


def _examine(db: Any, profile_id: str, after: int, batch: int,
             redundant: dict[str, int], kept: dict[str, int]) -> tuple[list[Any], list[str]]:
    """One batch after table row ``after``: the rows read, and the ids of those derivation reproduces."""
    columns = ",".join(dl._COMPARED)
    rows = list(db.execute(
        f"SELECT rowid AS position,lineage_id,object_type,object_id,operation_id,{columns} "
        "FROM derivation_lineage WHERE rowid>? AND +profile_id=? AND +object_type<>'fact' "
        "ORDER BY rowid LIMIT ?", (after, profile_id, batch)))
    if not rows:
        return [], []
    objects = _objects(db, profile_id, rows)
    operations = _operations(db, profile_id, sorted({str(r["operation_id"]) for r in rows}))
    doomed: list[str] = []
    for row in rows:
        operation = operations.get(str(row["operation_id"]))
        record = None if operation is None else _expected(row, profile_id, operation, objects)
        same = record is not None and dl._row_values(record) == tuple(row[c] for c in dl._COMPARED)
        counts = redundant if same else kept
        counts[str(row["object_type"])] = counts.get(str(row["object_type"]), 0) + 1
        if same:
            doomed.append(str(row["lineage_id"]))
    return rows, doomed


def cleanup(
    db: Any,
    *,
    dry_run: bool = False,
    budget_s: float | None = None,
    should_stop: Callable[[], bool] | None = None,
    batch: int = _BATCH,
    scope: str | None = None,
    after: dict[str, int] | None = None,
) -> CleanupReport:
    """Remove (or with ``dry_run`` only count) the rows derivation reproduces.

    ``after`` maps a profile to the last table row already examined and is updated in place, so a caller that
    runs in slices (the maintenance cycle) goes on where it stopped. Rows are walked in table order: the ids are
    hashes, and walking them in id order read a 3 GB store at random.
    """
    if not dl._table_exists(db, "derivation_lineage"):
        return CleanupReport()
    if dl._lineage_scope(db, scope) != "fact":
        return CleanupReport(skipped_reason="diagnostics.level stores all lineage; nothing is removed")
    started = time.monotonic()
    cursor = after if after is not None else {}
    redundant: dict[str, int] = {}
    kept: dict[str, int] = {}
    deleted = 0
    profiles = [str(r["profile_id"]) for r in db.execute(
        "SELECT DISTINCT profile_id FROM derivation_lineage ORDER BY profile_id")]
    for profile_id in profiles:
        while True:
            if (budget_s is not None and time.monotonic() - started >= budget_s) or (
                    should_stop is not None and should_stop()):
                return CleanupReport(redundant, kept, deleted, done=False)
            # Read, compare and delete in one transaction: an edge erased or a summary changed in between
            # must not leave a row removed that derivation can no longer produce.
            with (db.transaction(immediate=True) if not dry_run else nullcontext()):
                rows, doomed = _examine(db, profile_id, cursor.get(profile_id, 0), batch, redundant, kept)
                if doomed and not dry_run:
                    db.execute(f"DELETE FROM derivation_lineage WHERE object_type<>'fact' "
                               f"AND lineage_id IN ({_marks(doomed)})", tuple(doomed))
                    deleted += len(doomed)
            if not rows:
                break
            cursor[profile_id] = int(rows[-1]["position"])
    if deleted:
        logger.info("lineage cleanup removed %d row(s) that are derived on demand", deleted)
    return CleanupReport(redundant, kept, deleted)
