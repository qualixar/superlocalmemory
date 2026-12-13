# Copyright (c) 2026 Varun Pratap Bhardwaj / Qualixar
# Licensed under AGPL-3.0-or-later - see LICENSE file
"""The cleanup of a store written at ``full``: only rows derivation reproduces are removed."""

from __future__ import annotations

from pathlib import Path

import pytest

from superlocalmemory.core import derivation_lineage as lineage
from superlocalmemory.core import lineage_cleanup as cleanup_module
from superlocalmemory.core.lineage_cleanup import cleanup
from tests.test_diagnostics._lineage_store import capture_all, kinds, open_store, seed

COMPARED = ("object_type", "object_id", "operation_id", "derivation_version", "source_status",
            "source_start", "source_end", "source_text_sha256", "source_fact_ids_json",
            "unresolved_reason")


@pytest.fixture()
def level(monkeypatch):
    def pick(name: str) -> None:
        monkeypatch.setenv("SLM_DIAGNOSTICS_LEVEL", name)
    return pick


@pytest.fixture()
def full_store(tmp_path: Path, level):
    """Written at ``full``, then moved to ``standard`` (what an upgraded store looks like)."""
    level("full")
    db = open_store(tmp_path / "full.db")
    seed(db)
    capture_all(db)
    level("standard")
    return db


def _stored(db) -> list[dict]:
    return [dict(row) for row in db.execute("SELECT * FROM derivation_lineage")]


def _exported(db) -> set[tuple]:
    rows = lineage.merge_derived_lineage(_stored(db), lineage.derive_lineage_rows(db, "default"))
    return {tuple(row[c] for c in COMPARED) for row in rows}


def _secondary(db) -> int:
    return sum(1 for row in _stored(db) if row["object_type"] != "fact")


def test_every_reproducible_row_is_removed_and_the_export_is_unchanged(full_store) -> None:
    before, rows_before = _exported(full_store), _secondary(full_store)
    facts_before = [r for r in _stored(full_store) if r["object_type"] == "fact"]
    assert rows_before > 0

    report = cleanup(full_store)

    assert report.done and report.deleted == rows_before == report.total_redundant
    assert report.kept == {}
    assert kinds(full_store) == {"fact"}
    assert [r for r in _stored(full_store) if r["object_type"] == "fact"] == facts_before
    assert _exported(full_store) == before


def test_a_row_derivation_would_not_produce_is_kept(full_store) -> None:
    edge = next(r for r in _stored(full_store) if r["object_type"] == "graph_edge")
    full_store.execute("UPDATE derivation_lineage SET unresolved_reason='written_by_an_older_rule' "
                       "WHERE lineage_id=?", (edge["lineage_id"],))
    scene = next(r for r in _stored(full_store) if r["object_type"] == "memory_scene")
    full_store.execute("DELETE FROM memory_scenes WHERE scene_id=?", (scene["object_id"],))

    report = cleanup(full_store)

    left = {r["lineage_id"] for r in _stored(full_store) if r["object_type"] != "fact"}
    assert left == {edge["lineage_id"], scene["lineage_id"]}
    assert report.kept == {"graph_edge": 1, "memory_scene": 1}


def test_dry_run_counts_and_deletes_nothing(full_store) -> None:
    rows = _secondary(full_store)
    report = cleanup(full_store, dry_run=True)
    assert report.total_redundant == rows and report.deleted == 0
    assert _secondary(full_store) == rows


def test_a_store_that_keeps_all_lineage_is_left_alone(full_store, level) -> None:
    level("full")
    rows = _secondary(full_store)
    report = cleanup(full_store)
    assert report.deleted == 0 and "diagnostics.level" in report.skipped_reason
    assert _secondary(full_store) == rows


def test_running_twice_removes_nothing_the_second_time(full_store) -> None:
    cleanup(full_store)
    assert cleanup(full_store).deleted == 0


def test_small_slices_resume_where_they_stopped(full_store) -> None:
    rows, before = _secondary(full_store), _exported(full_store)
    cursor: dict[str, int] = {}
    slices, deleted = 0, 0
    while True:
        calls = iter([False, True])  # one batch, then stop
        report = cleanup(full_store, batch=1, after=cursor, should_stop=lambda: next(calls))
        deleted += report.deleted
        slices += 1
        if report.done or slices > rows + 2:
            break
    assert report.done and deleted == rows and slices > 2
    assert _exported(full_store) == before


def test_backfill_writes_the_removed_rows_back(full_store) -> None:
    before = {tuple(r[c] for c in COMPARED) for r in _stored(full_store)}
    cleanup(full_store)
    lineage.backfill_derived_lineage(full_store)
    assert {tuple(r[c] for c in COMPARED) for r in _stored(full_store)} == before


def test_the_background_switch(monkeypatch) -> None:
    monkeypatch.delenv(cleanup_module.ENV_SWITCH, raising=False)
    assert cleanup_module.enabled()
    monkeypatch.setenv(cleanup_module.ENV_SWITCH, "0")
    assert not cleanup_module.enabled()


def test_objects_are_looked_up_by_their_id_not_by_scanning_the_profile(full_store) -> None:
    """With a few hundred ids SQLite preferred the profile index and read every edge for every chunk
    (243 s instead of 6 s on a real store). The plan of each lookup must search by the object's id."""
    seen: list[str] = []
    real = full_store.execute

    def record(sql, params=()):
        seen.append(sql)
        return real(sql, params)

    full_store.execute = record
    try:
        cleanup(full_store, dry_run=True)
    finally:
        full_store.execute = real
    lookups = {sql for sql in seen if " IN (" in sql}
    assert len(lookups) == 5  # the four kinds of object, and the batch's own fact lineage
    with full_store.raw_connection() as conn:
        for sql in lookups:
            head, tail = sql.split(" IN (", 1)
            many = f"{head} IN ({','.join('?' * 400)})"
            assert tail.startswith("?")
            plan = [row[3] for row in conn.execute(f"EXPLAIN QUERY PLAN {many}", ["a"] * 401)]
            column = head.rsplit(" ", 1)[1]
            assert any(f"{column}=?" in step for step in plan), (column, plan)
