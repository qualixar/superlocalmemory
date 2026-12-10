# Copyright (c) 2026 Varun Pratap Bhardwaj / Qualixar
# Licensed under AGPL-3.0-or-later - see LICENSE file

"""Deleting a profile works on a data folder that has been in use for months (#356).

Ordinary use creates tables that a fresh store does not have: the event bus's
``memory_events``, retention rules, skill-evolution state in memory.db, and the
behavioural, workflow, source-quality and cross-project tables in learning.db,
plus the admission journal and the optimize cache beside them. Each had no fold
decision, so ``DELETE /api/profiles/<name>`` answered 409 on every such folder.

These tests age a real engine store with the real code that creates those
tables, give the profile a row in each, delete it through the dashboard route,
and check the acceptance criteria of the issue.
"""

from __future__ import annotations

import sqlite3
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace

import pytest

from tests.test_server.test_profile_delete_moves_everything import (
    _DEFAULT_TEXT,
    _X,
    _count,
    _delete_via_route,
    _store,
)
from tests.test_server.test_profile_delete_moves_everything import _naming as _all_naming
from tests.test_server.test_profile_delete_moves_everything import pytestmark as _needs_vectors

# The same skip as the module it builds on: stores here load sqlite-vec.
pytestmark = _needs_vectors

#: Immutable logs that keep naming a deleted profile ON PURPOSE (this test's own oracle):
#: a trigger forbids UPDATE and DELETE on each, so the hash chain cannot be truncated.
_IMMUTABLE = {"skill_evolution_transitions", "loop_execution_receipts", "loop_gate_jobs",
              "correction_cases_erased"}


def _naming(db, profile: str) -> dict[str, int]:
    return {t: n for t, n in _all_naming(db, profile).items() if t not in _IMMUTABLE}

_LAZY_MEMORY_TABLES = ("memory_events", "retention_rules", "evolution_cycle_state",
                       "skill_evolution_log", "skill_evolution_transitions")
_LAZY_LEARNING_TABLES = ("_store_patterns", "engagement_events", "source_quality",
                         "source_quality_observations", "source_quality_repair_state",
                         "transferable_patterns", "memories", "workflow_actions",
                         "workflow_patterns")
_FILL = {"INTEGER": 1, "INT": 1, "REAL": 1.0, "FLOAT": 1.0, "BLOB": b"x", "NUMERIC": 1}


def _insert_row(conn: sqlite3.Connection, table: str, profile: str, **given) -> None:
    """One row for ``profile`` in ``table``, every required column filled."""
    values: dict = {}
    for _cid, name, ctype, notnull, default, pk in conn.execute(f'PRAGMA table_info("{table}")'):
        if name == "profile_id":
            values[name] = profile
        elif name in given:
            values[name] = given[name]
        elif pk and "INT" in (ctype or "").upper():
            continue
        elif (notnull and default is None) or pk:
            values[name] = _FILL.get((ctype or "").split("(")[0].upper(), f"{table}-{name}-{profile}")
    cols = ",".join(f'"{c}"' for c in values)
    conn.execute(f'INSERT INTO "{table}" ({cols}) VALUES ({",".join("?" * len(values))})',
                 tuple(values.values()))


def _age_store(db, learning) -> None:
    """Create the lazily-made tables with the code that makes them in real use."""
    from superlocalmemory.compliance.retention import RetentionEngine
    from superlocalmemory.evolution.evolution_store import EvolutionStore
    from superlocalmemory.infra.event_bus import EventBus
    from superlocalmemory.learning.behavioral import BehavioralPatternStore
    from superlocalmemory.learning.cross_project import CrossProjectAggregator
    from superlocalmemory.learning.engagement import EngagementTracker
    from superlocalmemory.learning.source_quality import SourceQualityScorer
    from superlocalmemory.learning.workflows import WorkflowMiner
    from superlocalmemory.storage import migration_runner

    migration_runner.apply_all(learning, db)
    EventBus(db)
    with sqlite3.connect(str(db)) as conn:
        RetentionEngine(conn)
    EvolutionStore(db)
    for maker in (BehavioralPatternStore, CrossProjectAggregator, EngagementTracker,
                  SourceQualityScorer, WorkflowMiner):
        maker(learning)


def _tables(path) -> set[str]:
    with sqlite3.connect(str(path)) as conn:
        return {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}


def _rows_for(path, table: str, profile: str) -> int:
    with sqlite3.connect(str(path)) as conn:
        return conn.execute(f'SELECT COUNT(*) FROM "{table}" WHERE profile_id = ?',
                            (profile,)).fetchone()[0]


@pytest.fixture
def aged(engine_with_mock_deps, tmp_path, monkeypatch):
    engine = engine_with_mock_deps
    engine._db.execute("INSERT OR IGNORE INTO profiles (profile_id, name) VALUES (?, ?)", (_X, _X))
    _store(engine, _DEFAULT_TEXT, "default")
    texts = ("Orvelle Danthorpe repaints the synthetic lighthouse in Tromso every spring.",
             "Quillon Marasco tunes the synthetic pipe organ at the Gdansk hall.",
             "Ysolde Brackwater catalogues synthetic seed vaults near Svalbard.")
    facts = [_store(engine, text, _X) for text in texts]
    assert len(set(facts)) == 3, "the fixture's facts must be distinct"
    db = engine._config.db_path
    learning = db.parent / "learning.db"
    _age_store(db, learning)
    assert set(_LAZY_MEMORY_TABLES) <= _tables(db), "the store was not aged"
    assert set(_LAZY_LEARNING_TABLES) <= _tables(learning), "learning.db was not aged"
    old = (datetime.now(UTC) - timedelta(days=90)).isoformat()
    with sqlite3.connect(str(db)) as conn:
        for table in _LAZY_MEMORY_TABLES:
            if table == "retention_rules":
                _insert_row(conn, table, _X, rule_name="ninety-day", days=30, action="archive",
                            framework="gdpr")
            else:
                _insert_row(conn, table, _X)
        conn.execute("UPDATE atomic_facts SET created_at = ? WHERE fact_id = ?", (old, facts[0]))
    with sqlite3.connect(str(learning)) as conn:
        for table in _LAZY_LEARNING_TABLES:
            _insert_row(conn, table, _X)
    return SimpleNamespace(engine=engine, db=db, learning=learning, facts=facts,
                           tmp_path=tmp_path, monkeypatch=monkeypatch)


def test_a_long_lived_store_folds_and_leaves_nothing_under_the_profile(aged):
    result = _delete_via_route(aged.engine, aged.tmp_path, aged.monkeypatch, _X)
    assert result["success"] is True
    assert _naming(aged.db, _X) == {}
    assert _count(aged.db, "SELECT COUNT(*) FROM profiles WHERE profile_id = ?", (_X,)) == 0
    for table in _LAZY_LEARNING_TABLES:
        assert _rows_for(aged.learning, table, _X) == 0, f"learning.db {table} kept the profile"


def test_its_facts_are_still_fetchable_under_default(aged):
    _delete_via_route(aged.engine, aged.tmp_path, aged.monkeypatch, _X)
    for fact_id in aged.facts:
        assert _count(aged.db, "SELECT COUNT(*) FROM atomic_facts WHERE fact_id = ? "
                               "AND profile_id = 'default'", (fact_id,)) == 1


def test_memory_events_are_deleted_not_moved(aged):
    """Acceptance 4: the activity log is derived and may carry text; it goes."""
    _delete_via_route(aged.engine, aged.tmp_path, aged.monkeypatch, _X)
    assert _rows_for(aged.db, "memory_events", _X) == 0
    assert _rows_for(aged.db, "memory_events", "default") == 0


def test_the_profile_s_retention_rules_are_applied_before_its_facts_move(aged):
    """A 30-day rule of the deleted profile must not be escaped by moving to default."""
    _delete_via_route(aged.engine, aged.tmp_path, aged.monkeypatch, _X)
    expired, fresh = aged.facts[0], aged.facts[1]
    assert _count(aged.db, "SELECT COUNT(*) FROM atomic_facts WHERE fact_id = ? "
                           "AND lifecycle = 'archived'", (expired,)) == 1
    assert _count(aged.db, "SELECT COUNT(*) FROM atomic_facts WHERE fact_id = ? "
                           "AND lifecycle = 'archived'", (fresh,)) == 0
    assert _rows_for(aged.db, "retention_rules", "default") == 0, "default inherited the rule"


def test_an_unsettled_save_in_the_admission_journal_refuses_the_delete(aged):
    from fastapi import HTTPException

    from superlocalmemory.storage._journal_support import _JOURNAL_DDL

    journal = aged.db.parent / "admission_journal.db"
    with sqlite3.connect(str(journal)) as conn:
        conn.executescript(_JOURNAL_DDL)
        _insert_row(conn, "admission_journal", _X, state="prepared", idempotency_key="k1")
    before = _naming(aged.db, _X)
    with pytest.raises(HTTPException) as raised:
        _delete_via_route(aged.engine, aged.tmp_path, aged.monkeypatch, _X)
    assert raised.value.status_code == 409
    assert _naming(aged.db, _X) == before
    assert _rows_for(aged.learning, "workflow_patterns", _X) == 1, "a refused delete purged state"


def test_settled_journal_rows_and_cache_rows_of_the_profile_are_removed(aged):
    from superlocalmemory.storage._journal_support import _JOURNAL_DDL

    journal = aged.db.parent / "admission_journal.db"
    with sqlite3.connect(str(journal)) as conn:
        conn.executescript(_JOURNAL_DDL)
        _insert_row(conn, "admission_journal", _X, state="committed", idempotency_key="k1")
        _insert_row(conn, "admission_journal", "default", state="committed", idempotency_key="k1")
    _delete_via_route(aged.engine, aged.tmp_path, aged.monkeypatch, _X)
    assert _rows_for(journal, "admission_journal", _X) == 0
    assert _rows_for(journal, "admission_journal", "default") == 1


def test_the_active_profile_and_an_unknown_profile_are_still_refused(aged):
    """Acceptance 6: the unhappy paths keep their answers."""
    import asyncio
    from unittest.mock import MagicMock, patch

    from fastapi import HTTPException

    from superlocalmemory.server.routes import profiles

    request = MagicMock()
    known = [{"profile_id": "default"}, {"profile_id": _X}]

    def _attempt(name: str, active: str) -> int:
        runtime = SimpleNamespace(snapshot=SimpleNamespace(profile_id=active))
        with patch.object(profiles, "sync_profiles", return_value=known), \
                patch.object(profiles, "get_profile_runtime", return_value=runtime):
            with pytest.raises(HTTPException) as raised:
                asyncio.run(profiles.delete_profile(name, request))
        return raised.value.status_code

    assert _attempt(_X, active=_X) == 400, "the active profile was not refused"
    assert _attempt("no-such-profile", active="default") == 404
    assert _count(aged.db, "SELECT COUNT(*) FROM profiles WHERE profile_id = ?", (_X,)) == 1


def test_an_injected_failure_leaves_the_aged_store_unchanged(aged):
    from fastapi import HTTPException

    from superlocalmemory.storage import profile_fold

    def _boom(*_a, **_k):
        raise sqlite3.OperationalError("disk I/O error (injected)")

    aged.monkeypatch.setattr(profile_fold, "_move_vectors", _boom)
    before = _naming(aged.db, _X)
    with pytest.raises(HTTPException) as raised:
        _delete_via_route(aged.engine, aged.tmp_path, aged.monkeypatch, _X)
    assert raised.value.status_code == 500
    assert _naming(aged.db, _X) == before
    assert _count(aged.db, "SELECT COUNT(*) FROM profiles WHERE profile_id = ?", (_X,)) == 1


def test_the_profile_s_cache_entries_and_upload_links_go(aged):
    """llmcache.db and media/uploads.db name the profile too (acceptance 3)."""
    from superlocalmemory.media.upload_links import _DDL, DB_NAME
    from superlocalmemory.optimize.storage.db import CacheDB

    root = aged.db.parent
    CacheDB(root / "llmcache.db")
    with sqlite3.connect(str(root / "llmcache.db")) as conn:
        _insert_row(conn, "llmcache_entries", _X, cache_key="k-x", tenant_id=_X)
        _insert_row(conn, "llmcache_entries", "default", cache_key="k-d", tenant_id="default")
    uploads = root / "media" / DB_NAME
    uploads.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(str(uploads)) as conn:
        conn.execute(_DDL)
        _insert_row(conn, "upload_links", _X, upload_id="a" * 32, kind="image", state="open")
    from superlocalmemory.media.upload_links import UploadLinks

    part = UploadLinks(root).temp_path("a" * 32)
    part.parent.mkdir(parents=True, exist_ok=True)
    part.write_bytes(b"half a picture")
    _delete_via_route(aged.engine, aged.tmp_path, aged.monkeypatch, _X)
    assert _rows_for(root / "llmcache.db", "llmcache_entries", _X) == 0
    assert _rows_for(root / "llmcache.db", "llmcache_entries", "default") == 1
    assert _rows_for(uploads, "upload_links", _X) == 0
    assert not part.exists(), "the half-received upload file was left behind"
