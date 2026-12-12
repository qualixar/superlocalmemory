# Copyright (c) 2026 Varun Pratap Bhardwaj / Qualixar
# Licensed under AGPL-3.0-or-later - see LICENSE file
"""The first job family: ``fact_importance`` (PageRank, communities, bridge scores).

``compute`` is exactly what the 4.2.36 helper process computes
(``core.graph_metrics_process.child_compute``: read-only store in, rows out), so the rows are
identical wherever it runs. ``apply`` is the daemon's ordinary write-back
(``core.graph_metrics._store_computed`` over ``_write``: chunked upserts, stale rows removed).
"""

from __future__ import annotations

import time
from typing import Any

from superlocalmemory.core.bgworker import registry

NAME = "graph_metrics"
_COUNTS = ("facts", "edges")
_ROW_COUNTS = ("connected", "isolated", "communities")


def compute(args: dict[str, Any]) -> dict[str, Any]:
    """The metric rows for one profile, from a read-only view of the store at ``args['db_path']``."""
    from superlocalmemory.core.graph_metrics_process import child_compute

    profile_id = str(args["profile_id"])
    payload = child_compute(str(args["db_path"]), profile_id, float(args["damping"]))
    payload["profile_id"] = profile_id
    return payload


def _fail(message: str) -> None:
    raise ValueError(f"graph_metrics: {message}")


def validate(payload: dict[str, Any]) -> None:
    profile = payload.get("profile_id")
    if not isinstance(profile, str) or not profile:
        _fail("profile_id is missing")
    for key in _COUNTS:
        if not isinstance(payload.get(key), int) or isinstance(payload.get(key), bool):
            _fail(f"{key} must be an integer")
    if payload.get("empty"):
        return
    rows = payload.get("rows")
    if not isinstance(rows, list):
        _fail("rows must be a list")
    for key in _ROW_COUNTS:
        if not isinstance(payload.get(key), int) or isinstance(payload.get(key), bool):
            _fail(f"{key} must be an integer")
    for row in rows:
        if not isinstance(row, (list, tuple)) or len(row) != 6:
            _fail("a row must have six values")
        fact_id, row_profile, score, community, degree, bridge = row
        if not isinstance(fact_id, str) or not fact_id or row_profile != profile:
            _fail("a row names the wrong fact or profile")
        if community is not None and (not isinstance(community, int) or isinstance(community, bool)):
            _fail("a community must be an integer or null")
        for number in (score, degree, bridge):
            if not isinstance(number, (int, float)) or isinstance(number, bool):
                _fail("a score must be a number")


def apply(db: Any, payload: dict[str, Any], lanes: Any) -> Any:
    """Write the rows through the store's own write-back and return its ``GraphMetricsReport``.

    Lane 2 (``lanes``) sizes each transaction to stay short and stands aside for a save; the
    write-back also waits for a running recall between chunks.
    """
    from superlocalmemory.core import graph_metrics as gm

    return gm._store_computed(db, str(payload["profile_id"]), time.monotonic(), [], payload, lanes)


FAMILY = registry.register(registry.JobFamily(
    name=NAME, compute=compute, apply=apply, validate=validate,
    allow=frozenset({"fact_importance"}), priority=20, default_on=True, deadline_s=900.0,
    notes="PageRank + Louvain + bridge scores; the 4.2.36 helper process, now one family of the worker",
))
