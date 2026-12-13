# Copyright (c) 2026 Varun Pratap Bhardwaj / Qualixar
# Licensed under AGPL-3.0-or-later - see LICENSE file
"""The learning miners as job families: behavioural assertions and skill performance.

``compute`` reads ``tool_events`` through a read-only connection and returns what the miner would write;
``apply`` writes it in one short transaction under the writer lock. Both halves are the miner's own
``collect`` and ``store``, the same pair its ``mine`` runs in one process.
"""

from __future__ import annotations

import sqlite3
from contextlib import closing
from typing import Any

from superlocalmemory.core import bgworker
from superlocalmemory.core.bgworker import registry
from superlocalmemory.storage.read_only import open_read_only
from superlocalmemory.storage.write_lock import get_write_lock

_WAIT_SECONDS = 600.0
_TABLES = frozenset({"behavioral_assertions"})


def _miner(kind: str, db_path: str) -> Any:
    if kind == "assertion_mining":
        from superlocalmemory.learning.assertion_miner import AssertionMiner

        return AssertionMiner(db_path)
    from superlocalmemory.learning.skill_performance_miner import SkillPerformanceMiner

    return SkillPerformanceMiner(db_path)


def _compute(kind: str, args: dict[str, Any]) -> dict[str, Any]:
    profile_id = str(args["profile_id"])
    miner = _miner(kind, str(args["db_path"]))
    with closing(open_read_only(str(args["db_path"]))) as conn:
        return {"profile_id": profile_id, "found": miner.collect(conn, profile_id)}


def _apply(kind: str, db: Any, payload: dict[str, Any]) -> dict:
    path = str(db.db_path)
    with get_write_lock(path), closing(sqlite3.connect(path, timeout=10)) as conn:
        conn.row_factory = sqlite3.Row
        with conn:
            return _miner(kind, path).store(conn, str(payload["profile_id"]), payload["found"])


def _validator(kind: str, shape: type):
    def validate(payload: dict[str, Any]) -> None:
        if not isinstance(payload.get("profile_id"), str) or not payload["profile_id"]:
            raise ValueError(f"{kind}: profile_id is missing")
        if not isinstance(payload.get("found"), shape):
            raise ValueError(f"{kind}: found must be a {shape.__name__}")

    return validate


def _family(kind: str, shape: type, notes: str) -> registry.JobFamily:
    return registry.register(registry.JobFamily(
        name=kind, compute=lambda args: _compute(kind, args),
        apply=lambda db, payload, lanes: _apply(kind, db, payload), validate=_validator(kind, shape),
        allow=_TABLES, priority=30, default_on=True, deadline_s=_WAIT_SECONDS, rows_key="found", notes=notes,
    ))


ASSERTIONS = _family("assertion_mining", list, "behavioural rules mined from tool events")
SKILLS = _family("skill_mining", dict, "skill performance and pairings mined from tool events")


def _run(kind: str, db: Any, profile_id: str) -> dict:
    from superlocalmemory.storage import write_generation

    path = str(db.db_path)
    return bgworker.run_or_here(
        kind, {"db_path": path, "profile_id": profile_id}, key=f"{kind}:{profile_id}:{write_generation.current()}",
        here=lambda: _miner(kind, path).mine(profile_id), wait_s=_WAIT_SECONDS, still_running={"deferred": True})


def mine_assertions(db: Any, profile_id: str) -> dict:
    return _run("assertion_mining", db, profile_id)


def mine_skills(db: Any, profile_id: str) -> dict:
    return _run("skill_mining", db, profile_id)


def run_here(db_path: str, profile_id: str) -> tuple[dict, dict]:
    """Both miners in this process, as a daemon without a worker runs them."""
    return (_miner("assertion_mining", db_path).mine(profile_id),
            _miner("skill_mining", db_path).mine(profile_id))
