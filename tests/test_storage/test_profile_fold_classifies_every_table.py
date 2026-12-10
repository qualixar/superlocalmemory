# Copyright (c) 2026 Varun Pratap Bhardwaj / Qualixar
# Licensed under AGPL-3.0-or-later - see LICENSE file

"""Every table that can hold a profile's rows has a recorded fold decision (#356).

Deleting a profile is fail-closed: a table with a ``profile_id`` column and no
decision stops the delete with a 409. The old completeness test ran on a fresh
store, but many tables are created lazily by the feature that uses them (the
event bus, retention rules, skill evolution, workflow mining, source quality),
so a data folder that had been in use for months refused every delete while the
test stayed green.

This test reads the source instead of a live schema: every ``CREATE TABLE`` in
the package that declares a ``profile_id`` column must be classified, whichever
code path creates it and whenever. A new table fails here in CI, not on a
user's machine.
"""

from __future__ import annotations

import re
from pathlib import Path

import superlocalmemory
from superlocalmemory.storage.profile_fold import DECISIONS
from superlocalmemory.storage.profile_fold_sidecars import (
    LEARNING_DECISIONS,
    SIDECAR_DECISIONS,
)

_PACKAGE = Path(superlocalmemory.__file__).parent
_CREATE = re.compile(
    r'CREATE TABLE(?: IF NOT EXISTS)?\s+"?(\w+)"?\s*\((.*?)\)\s*(?:;|"""|\'\'\'|"\)|\'\))',
    re.S | re.I)
_PROFILE_COLUMN = re.compile(r"(?:^|[\s,(])profile_id\s+(?:TEXT|VARCHAR|CHAR)", re.I)


def _profile_scoped_tables_in_source() -> dict[str, set[str]]:
    found: dict[str, set[str]] = {}
    for path in _PACKAGE.rglob("*.py"):
        text = path.read_text(encoding="utf-8", errors="ignore")
        for match in _CREATE.finditer(text):
            name, body = match.group(1), match.group(2)
            if _PROFILE_COLUMN.search(body):
                found.setdefault(name, set()).add(str(path.relative_to(_PACKAGE)))
    return found


def _classified() -> set[str]:
    return set(DECISIONS) | set(LEARNING_DECISIONS) | set(SIDECAR_DECISIONS)


def test_the_scan_sees_the_tables_it_must_see():
    """Guard the regex itself: a scan that finds nothing would pass vacuously."""
    found = _profile_scoped_tables_in_source()
    for table in ("atomic_facts", "memory_events", "retention_rules", "workflow_patterns",
                  "_store_patterns", "evolution_cycle_state", "admission_journal"):
        assert table in found, f"the source scan no longer sees {table}"
    assert len(found) > 100


def test_every_profile_scoped_table_in_the_source_has_a_fold_decision():
    found = _profile_scoped_tables_in_source()
    missing = {t: sorted(where) for t, where in found.items() if t not in _classified()}
    assert not missing, (
        "deleting a profile would be refused (409) on a store that has these tables; "
        f"give each one a decision in profile_fold.py or profile_fold_sidecars.py: {missing}")


def test_each_decision_is_a_known_action():
    from superlocalmemory.storage import profile_fold as pf
    from superlocalmemory.storage import profile_fold_sidecars as sc

    assert {d[0] for d in DECISIONS.values()} <= {pf.MOVE, pf.MERGE, pf.REKEY, pf.VEC,
                                                   pf.DELETE, pf.KEEP}
    assert set(LEARNING_DECISIONS.values()) <= {sc.DELETE, sc.PURGED, sc.KEEP}
    assert set(SIDECAR_DECISIONS.values()) <= set(sc.SIDECAR_ACTIONS)


def test_removing_any_one_decision_is_caught(monkeypatch):
    """Acceptance 5: the check really depends on each entry."""
    found = _profile_scoped_tables_in_source()
    victim = "memory_events"
    assert victim in found
    trimmed = {k: v for k, v in DECISIONS.items() if k != victim}
    monkeypatch.setattr("superlocalmemory.storage.profile_fold.DECISIONS", trimmed)
    from superlocalmemory.storage import profile_fold

    missing = [t for t in found if t not in (set(profile_fold.DECISIONS)
                                             | set(LEARNING_DECISIONS) | set(SIDECAR_DECISIONS))]
    assert missing == [victim]
