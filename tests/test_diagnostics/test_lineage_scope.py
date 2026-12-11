# Copyright (c) 2026 Varun Pratap Bhardwaj / Qualixar
# Licensed under AGPL-3.0-or-later - see LICENSE file

"""Derivation lineage at ``standard`` and ``full``.

Recall reads lineage for facts only. An edge's, a lexical row's, a summary's and a
scene's lineage says "derived from these facts", which the evidence export and the
undo can work out from the graph and the fact lineage, so at ``standard`` it is not
written (it was 540 MB of one real store, growing 11 MB a day).
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from superlocalmemory.core import derivation_lineage as lineage
from superlocalmemory.core.evidence_bundle import (
    export_evidence_bundle,
    import_evidence_bundle,
    verify_evidence_bundle,
)
from superlocalmemory.portability import rollback_derived
from tests.test_diagnostics._lineage_store import (
    capture_all,
    kinds,
    lineage_rows,
    open_store,
    seed,
)

FACT_ONLY = {"fact"}
EVERY_KIND = {"fact", "profile", "graph_edge", "index_bm25", "entity_summary", "memory_scene"}


@pytest.fixture()
def level(monkeypatch):
    def pick(name: str) -> None:
        monkeypatch.setenv("SLM_DIAGNOSTICS_LEVEL", name)
    return pick


def _store(tmp_path: Path, level, name: str, which: str):
    level(which)
    db = open_store(tmp_path / f"{name}.db")
    seed(db)
    capture_all(db)
    return db


class TestWhatIsWritten:
    def test_standard_stores_lineage_for_facts_only(self, tmp_path, level) -> None:
        db = _store(tmp_path, level, "std", "standard")
        assert kinds(db) == FACT_ONLY

    def test_full_stores_every_kind_as_before(self, tmp_path, level) -> None:
        db = _store(tmp_path, level, "full", "full")
        assert kinds(db) == EVERY_KIND

    def test_the_fact_rows_are_the_same_at_both_levels(self, tmp_path, level) -> None:
        std = _store(tmp_path, level, "std", "standard")
        full = _store(tmp_path, level, "full", "full")
        only_facts = {row for row in lineage_rows(full) if row[0] == "fact"}
        assert lineage_rows(std) == only_facts
        assert len(only_facts) == 3

    def test_an_override_can_restore_one_item_on_standard(self, tmp_path, level,
                                                        monkeypatch) -> None:
        monkeypatch.setenv("SLM_DIAGNOSTICS_LINEAGE_SCOPE", "all")
        db = _store(tmp_path, level, "ovr", "standard")
        assert kinds(db) == EVERY_KIND


class TestDerivedAtExport:
    def _export(self, db, tmp_path: Path, name: str) -> tuple[dict, list[dict]]:
        manifest = export_evidence_bundle(db, "default", tmp_path / name)
        rows = [json.loads(line) for line in
                (tmp_path / name / "derivation_lineage.jsonl").read_text().splitlines()]
        return manifest, rows

    @staticmethod
    def _key(rows: list[dict]) -> set[tuple]:
        return {(r["object_type"], r["object_id"], r["operation_id"], r["derivation_version"],
                 r["source_status"], r["source_start"], r["source_end"],
                 r["source_text_sha256"], r["source_fact_ids_json"], r["unresolved_reason"])
                for r in rows}

    def test_the_export_of_a_standard_store_equals_the_export_of_a_full_one(
            self, tmp_path, level) -> None:
        std = _store(tmp_path, level, "std", "standard")
        std_manifest, std_rows = self._export(std, tmp_path, "b-std")
        full = _store(tmp_path, level, "full", "full")
        full_manifest, full_rows = self._export(full, tmp_path, "b-full")
        assert self._key(std_rows) == self._key(full_rows)
        assert std_manifest["lineage_coverage"] == full_manifest["lineage_coverage"]
        assert verify_evidence_bundle(tmp_path / "b-std").valid

    def test_export_order_is_by_lineage_id(self, tmp_path, level) -> None:
        std = _store(tmp_path, level, "std", "standard")
        _, rows = self._export(std, tmp_path, "b-std")
        ids = [r["lineage_id"] for r in rows]
        assert ids == sorted(ids)

    def test_a_full_store_exports_exactly_what_it_stored(self, tmp_path, level) -> None:
        """An edge added after the save has no lineage at ``full``, as before."""
        full = _store(tmp_path, level, "full", "full")
        full.execute("INSERT INTO graph_edges (edge_id,profile_id,source_id,target_id,edge_type,"
                     "weight) VALUES ('late','default','f3','e1','entity',1.0)")
        _, rows = self._export(full, tmp_path, "b-full")
        assert "late" not in {r["object_id"] for r in rows}
        assert len(rows) == len(lineage_rows(full))

    def test_importing_at_standard_does_not_store_derived_lineage(self, tmp_path,
                                                                  level) -> None:
        source = _store(tmp_path, level, "src", "full")
        export_evidence_bundle(source, "default", tmp_path / "bundle")
        level("standard")
        target = open_store(tmp_path / "target.db")
        import_evidence_bundle(target, tmp_path / "bundle", target_profile_id="default")
        assert kinds(target) == FACT_ONLY


class TestBackfill:
    def test_backfill_writes_the_rows_a_full_store_would_have(self, tmp_path, level) -> None:
        std = _store(tmp_path, level, "std", "standard")
        full = _store(tmp_path, level, "full", "full")
        report = lineage.backfill_derived_lineage(std)
        assert lineage_rows(std) == lineage_rows(full)
        assert sum(report.values()) == len(lineage_rows(full)) - 3

    def test_backfill_twice_adds_nothing(self, tmp_path, level) -> None:
        std = _store(tmp_path, level, "std", "standard")
        lineage.backfill_derived_lineage(std)
        before = lineage_rows(std)
        assert sum(lineage.backfill_derived_lineage(std).values()) == 0
        assert lineage_rows(std) == before

    def test_backfill_never_touches_a_fact_row(self, tmp_path, level) -> None:
        std = _store(tmp_path, level, "std", "standard")
        facts = {r for r in lineage_rows(std) if r[0] == "fact"}
        lineage.backfill_derived_lineage(std)
        assert {r for r in lineage_rows(std) if r[0] == "fact"} == facts


class TestUndoOfAnImportRun:
    """Rollback removes lineage by the operations the run made, whatever kinds exist."""

    def _undo(self, db) -> None:
        rollback_derived.at_the_end(db, "default", "run-1", {"f1", "f2", "f3"},
                                    "2000-01-01T00:00:00", ["opA", "opB"])

    @pytest.mark.parametrize("which", ["standard", "full"])
    def test_no_lineage_is_left_for_the_undone_operations(self, tmp_path, level,
                                                          which) -> None:
        db = _store(tmp_path, level, which, which)
        self._undo(db)
        assert lineage_rows(db) == set()

    def test_a_store_that_was_full_and_is_now_standard_is_cleaned_too(self, tmp_path,
                                                                      level) -> None:
        db = _store(tmp_path, level, "mixed", "full")
        level("standard")
        self._undo(db)
        assert lineage_rows(db) == set()
