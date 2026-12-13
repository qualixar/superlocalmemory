# Copyright (c) 2026 Varun Pratap Bhardwaj / Qualixar
# Licensed under AGPL-3.0-or-later - see LICENSE file

"""Every table the diagnostics packet writes has a retention policy.

The registry (``storage/retention_policy.py``) is how a table that only appends
is kept from filling a user's disk. This fails when one of the bookkeeping
tables written by the lineage, tool-event, undo-snapshot, artifact-version and
audit items has no entry, which is the way a sixth unbounded table gets found
before a disk-usage report finds it.
"""

from __future__ import annotations

import sqlite3

import pytest

from superlocalmemory.storage.retention_policy import (
    REGISTERED_POLICIES,
    RetentionKind,
    undeclared_growing_tables,
)

#: table -> where its real DDL lives (so the scan runs against the shipped shape).
WRITTEN_BY_DIAGNOSTICS = (
    "derivation_lineage", "tool_events", "entity_link_repair_runs", "entity_link_repair_undo",
    "entity_link_repair_touched", "integrity_repair_receipts", "integrity_repair_undo", "artifact_versions",
    "artifact_version_facts", "audit_chain",
)


def _shipped_ddl() -> str:
    from superlocalmemory.compliance.audit import _SCHEMA as audit
    from superlocalmemory.storage import entity_link_repair_apply, integrity_receipts
    from superlocalmemory.storage.migrations import M019_derivation_lineage, M080_versions_and_proposals
    from superlocalmemory.storage.schema_v347 import _TOOL_EVENTS_DDL

    return "\n".join((audit, M019_derivation_lineage.DDL, _TOOL_EVENTS_DDL,
                      entity_link_repair_apply._DDL, integrity_receipts.DDL,
                      M080_versions_and_proposals.DDL))


@pytest.mark.parametrize("table", WRITTEN_BY_DIAGNOSTICS)
def test_the_table_has_a_policy(table) -> None:
    assert table in REGISTERED_POLICIES, f"{table}: written by WP-6 and not in the registry"


def test_no_diagnostics_table_looks_unbounded_in_its_shipped_shape() -> None:
    conn = sqlite3.connect(":memory:")
    conn.executescript(_shipped_ddl())
    missing = [t for t in undeclared_growing_tables(conn) if t in WRITTEN_BY_DIAGNOSTICS]
    assert missing == []
    present = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    assert set(WRITTEN_BY_DIAGNOSTICS) <= present, "the scan ran against the shipped shapes"


def test_a_table_the_packet_writes_but_nobody_registered_is_reported() -> None:
    """The gate itself: a diagnostics-shaped table with no entry shows up."""
    conn = sqlite3.connect(":memory:")
    conn.execute("CREATE TABLE some_new_diagnostics_log (id INTEGER, created_at TEXT)")
    assert undeclared_growing_tables(conn) == ["some_new_diagnostics_log"]


def test_the_undo_snapshots_are_pruned_by_the_functions_that_expire_them() -> None:
    expected = {"entity_link_repair_undo": "storage.entity_link_repair_apply.expire_undo",
                "integrity_repair_undo": "storage.integrity_receipts.expire_undo"}
    for table, function in expected.items():
        policy = REGISTERED_POLICIES[table]
        assert policy.kind is RetentionKind.EXTERNAL
        assert policy.pruned_by == function
        assert any(ch.isdigit() for ch in policy.reason)  # the measurement stays on record


def test_the_audit_chain_is_never_pruned_by_age() -> None:
    policy = REGISTERED_POLICIES["audit_chain"]
    assert policy.kind is RetentionKind.NONE
    assert "hash" in policy.reason.lower()
