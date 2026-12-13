# Copyright (c) 2026 Varun Pratap Bhardwaj / Qualixar
# Licensed under AGPL-3.0-or-later - see LICENSE file
"""The retention sweep as a job family: the worker finds the expired rows, the daemon removes them.

``compute`` asks every registered policy for up to :data:`BATCH` rows on a read-only connection; ``apply``
removes each table's rows in its own short hold of the writer lock. Which rows may go is decided only by
``storage.retention_policy``: the worker names row numbers of registered tables and nothing else.
"""

from __future__ import annotations

import logging
import uuid
from contextlib import closing
from typing import Any

from superlocalmemory.core import bgworker
from superlocalmemory.core.bgworker import registry
from superlocalmemory.storage import retention_policy as rp
from superlocalmemory.storage.read_only import open_read_only

logger = logging.getLogger(__name__)

NAME = "retention"
BATCH = rp.BOUNDED_BATCH
_MAX_ROUNDS = 500
_WAIT_SECONDS = 600.0
#: Tables that have a rule to remove by. The registry also lists tables deliberately kept (facts among them).
_REMOVABLE = frozenset(t for t, p in rp.REGISTERED_POLICIES.items() if p.kind in (
    rp.RetentionKind.TTL, rp.RetentionKind.TTL_AND_CAP, rp.RetentionKind.CAP_PER_KEY, rp.RetentionKind.ORPHAN))


def compute(args: dict[str, Any]) -> dict[str, Any]:
    batch = int(args["batch"])
    selected: dict[str, Any] = {}
    with closing(open_read_only(str(args["db_path"]))) as conn:
        for table, policy in rp.REGISTERED_POLICIES.items():
            try:
                found = rp.select_expired(conn, policy, batch)
            except Exception as exc:  # noqa: BLE001 - one bad table never stops the rest
                logger.warning("retention: %s skipped (%s)", table, exc)
                continue
            if found:
                selected[table] = found
    return {"batch": batch, "selected": selected}


def validate(payload: dict[str, Any]) -> None:
    selected = payload.get("selected")
    if not isinstance(payload.get("batch"), int) or not isinstance(selected, dict):
        raise ValueError("retention: batch and selected are required")
    for table, found in selected.items():
        rowids = found.get("rowids") if isinstance(found, dict) else None
        if table not in _REMOVABLE:
            raise ValueError(f"retention: {table} has no policy")
        if not isinstance(rowids, list) or not all(type(r) is int for r in rowids):
            raise ValueError(f"retention: {table} must list row numbers")


def apply(db: Any, payload: dict[str, Any], lanes: Any) -> dict[str, Any]:
    removed: dict[str, int] = {}
    more = False
    for table, found in payload["selected"].items():
        try:
            with db.raw_connection() as conn:
                count = rp.delete_selected(conn, rp.REGISTERED_POLICIES[table], found)
        except Exception as exc:  # noqa: BLE001 - one bad table never stops the rest
            logger.warning("retention: %s skipped (%s)", table, exc)
            continue
        if count:
            removed[table] = count
            more = more or len(found["rowids"]) >= payload["batch"]
    return {"removed": removed, "more": more}


FAMILY = registry.register(registry.JobFamily(
    name=NAME, compute=compute, apply=apply, validate=validate,
    allow=_REMOVABLE, priority=10, default_on=True, deadline_s=_WAIT_SECONDS,
    rows_key="selected", notes="which rows are past their keeping time",
))


def sweep(db: Any) -> dict[str, int]:
    """One full retention sweep: found in the worker when it can, else here, always removed by the daemon."""
    total: dict[str, int] = {}
    for _ in range(_MAX_ROUNDS):
        future = bgworker.try_submit(NAME, {"db_path": str(db.db_path), "batch": BATCH},
                                     key=f"{NAME}:{uuid.uuid4().hex}")
        if future is None:
            break
        try:
            piece = future.result(timeout=_WAIT_SECONDS)
        except TimeoutError:
            logger.warning("retention did not finish in %.0f s; the rest is swept next cycle", _WAIT_SECONDS)
            return total
        except Exception as exc:  # noqa: BLE001 - the same sweep runs here
            logger.info("background worker could not run retention (%s); running it here", exc)
            break
        for table, count in piece["removed"].items():
            total[table] = total.get(table, 0) + count
        if not piece["more"]:
            return total
    here = rp.run_retention_bounded(db.raw_connection, batch_size=BATCH,
                                    open_reader=lambda: closing(open_read_only(db.db_path)))
    for table, count in here.items():
        total[table] = total.get(table, 0) + count
    return total
