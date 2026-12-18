# Copyright (c) 2026 Varun Pratap Bhardwaj / Qualixar
# Licensed under AGPL-3.0-or-later - see LICENSE file
"""M088: mark the memories an external agent run left behind as ``run_log`` (4.2.42, gate maths B13).

An agent run (``run_external_agent_with_slm.py``) saves "[CODEX CLI run @ 2026-12-01 10:00 UTC ...]
Topic ... cwd=... Findings: ..." as a memory. Each of those is a log line, not knowledge: it was
saved as ``episodic`` and then came back at every session start (64 of them on the author's
store). ``run_log`` is a kind that no injection query reads.

The match is ONE marker, taken from the writer: a memory whose text starts with
``[<ENGINE> CLI run @ ``. ``up`` marks every fact of such a memory (facts inherit the kind of their
memory), keeps what each fact had in ``run_log_relabel`` and, when the run's cwd is inside a git
repository, tags the memory with that project. ``down`` puts everything back. Both are idempotent.

This is an explicit command (``slm run-log-relabel [--dry-run] [--down]``), not a startup
migration: it rewrites rows a person may want to look at first, and it is never run by a test on a
live store.
"""

from __future__ import annotations

import json
import re
import sqlite3
from pathlib import Path

NAME = "M088_run_log_kind"
DB_TARGET = "memory"
#: Older builds ignore the kind ``run_log`` (they show it as an untyped memory): safe to downgrade.
DOWNGRADE_FLOOR = 51

#: Not a startup migration (see the docstring): there is nothing for the migration runner to repair.
REPAIR_NOT_APPLICABLE = "explicit command: slm run-log-relabel; never applied at startup"

KIND = "run_log"
SOURCE = "migration"
#: The writer's own marker: ``[CODEX CLI run @ <time> ...]`` at the start of the memory.
MARKER = re.compile(r"^\[[A-Za-z0-9_.-]+ CLI run @ ")
_CWD = re.compile(r"\bcwd=(\S+)")

_SIDE = """
CREATE TABLE IF NOT EXISTS run_log_relabel (
    fact_id            TEXT PRIMARY KEY,
    memory_id          TEXT NOT NULL,
    prior_kind         TEXT,
    prior_source       TEXT,
    prior_confidence   REAL,
    prior_recipe       TEXT,
    prior_at           TEXT,
    project_added      TEXT
)
"""


def _matches(conn: sqlite3.Connection) -> list[tuple[str, str, str]]:
    """``(fact_id, memory_id, memory_content)`` of every fact of a run-log memory not yet marked."""
    rows = conn.execute(
        "SELECT f.fact_id, f.memory_id, m.content FROM atomic_facts f "
        "JOIN memories m ON m.memory_id = f.memory_id "
        "WHERE m.content LIKE '[% CLI run @ %' AND COALESCE(f.memory_kind, '') != ?", (KIND,))
    return [(r[0], r[1], r[2]) for r in rows if MARKER.match(str(r[2] or ""))]


def count_matches(conn: sqlite3.Connection) -> int:
    """How many facts ``up`` would mark."""
    return len(_matches(conn))


def _project_of(content: str) -> str | None:
    from superlocalmemory.core.session_brief import resolve_project

    found = _CWD.search(content or "")
    return resolve_project(Path(found.group(1))) if found else None


def up(conn: sqlite3.Connection) -> int:
    """Mark the run-log facts; return how many were marked. Idempotent."""
    conn.execute(_SIDE)
    marked = 0
    seen_memory: set[str] = set()
    for fact_id, memory_id, content in _matches(conn):
        prior = conn.execute(
            "SELECT memory_kind, memory_kind_source, memory_kind_confidence, memory_kind_recipe, "
            "memory_kind_at FROM atomic_facts WHERE fact_id = ?", (fact_id,)).fetchone()
        project_added = ""
        if memory_id not in seen_memory:
            seen_memory.add(memory_id)
            project = _project_of(content)
            meta_row = conn.execute("SELECT metadata_json FROM memories WHERE memory_id = ?",
                                    (memory_id,)).fetchone()
            try:
                meta = json.loads(meta_row[0] or "{}") if meta_row else {}
            except ValueError:
                meta = {}
            if project and isinstance(meta, dict) and not meta.get("project"):
                meta["project"] = project
                conn.execute("UPDATE memories SET metadata_json = ? WHERE memory_id = ?",
                             (json.dumps(meta), memory_id))
                project_added = project
        conn.execute(
            "INSERT OR IGNORE INTO run_log_relabel (fact_id, memory_id, prior_kind, prior_source, "
            "prior_confidence, prior_recipe, prior_at, project_added) VALUES (?,?,?,?,?,?,?,?)",
            (fact_id, memory_id, *tuple(prior), project_added))
        conn.execute(
            "UPDATE atomic_facts SET memory_kind = ?, memory_kind_source = ? WHERE fact_id = ?",
            (KIND, SOURCE, fact_id))
        marked += 1
    conn.commit()
    return marked


def down(conn: sqlite3.Connection) -> int:
    """Put every marked fact (and every project tag ``up`` added) back; return the fact count."""
    if not conn.execute("SELECT 1 FROM sqlite_master WHERE name = 'run_log_relabel'").fetchone():
        return 0
    restored = 0
    for row in conn.execute("SELECT fact_id, memory_id, prior_kind, prior_source, "
                            "prior_confidence, prior_recipe, prior_at, project_added "
                            "FROM run_log_relabel").fetchall():
        conn.execute(
            "UPDATE atomic_facts SET memory_kind = ?, memory_kind_source = ?, "
            "memory_kind_confidence = ?, memory_kind_recipe = ?, memory_kind_at = ? "
            "WHERE fact_id = ?", (row[2], row[3], row[4], row[5], row[6], row[0]))
        if row[7]:
            meta_row = conn.execute("SELECT metadata_json FROM memories WHERE memory_id = ?",
                                    (row[1],)).fetchone()
            try:
                meta = json.loads(meta_row[0] or "{}") if meta_row else {}
            except ValueError:
                meta = {}
            if isinstance(meta, dict) and meta.get("project") == row[7]:
                meta.pop("project")
                conn.execute("UPDATE memories SET metadata_json = ? WHERE memory_id = ?",
                             (json.dumps(meta), row[1]))
        restored += 1
    conn.execute("DELETE FROM run_log_relabel")
    conn.commit()
    return restored


def verify(conn: sqlite3.Connection) -> bool:
    """True when no run-log memory is left unmarked."""
    return count_matches(conn) == 0
