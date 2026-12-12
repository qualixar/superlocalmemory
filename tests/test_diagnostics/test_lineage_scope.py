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
    VERSION,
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

    def test_same_time_snapshot_the_standard_export_equals_the_full_export(
            self, tmp_path, level) -> None:
        """Only when the whole graph exists before either capture (see ``TestOverTime``)."""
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


class TestMergeAtStandard:
    """``merge_evidence_bundle`` follows the same facts-only rule as ``import_evidence_bundle``."""

    def _bundle(self, tmp_path: Path, level) -> Path:
        source = _store(tmp_path, level, "src", "full")
        export_evidence_bundle(source, "default", tmp_path / "bundle")
        return tmp_path / "bundle"

    def test_merging_into_a_standard_store_keeps_fact_lineage_only(self, tmp_path, level) -> None:
        from superlocalmemory.core.evidence_merge import merge_evidence_bundle

        bundle = self._bundle(tmp_path, level)
        level("standard")
        target = open_store(tmp_path / "target.db")
        merge_evidence_bundle(target, bundle, target_profile_id="default",
                              execute=True, rollback_dir=tmp_path / "rollback")
        assert kinds(target) == FACT_ONLY
        assert len(lineage_rows(target)) == 3

    def test_the_preview_counts_what_the_merge_stores(self, tmp_path, level) -> None:
        from superlocalmemory.core.evidence_merge import merge_evidence_bundle

        bundle = self._bundle(tmp_path, level)
        level("standard")
        target = open_store(tmp_path / "target.db")
        preview = merge_evidence_bundle(target, bundle, target_profile_id="default")
        real = merge_evidence_bundle(target, bundle, target_profile_id="default",
                                     execute=True, rollback_dir=tmp_path / "rollback")
        assert preview.added["derivation_lineage"] == real.added["derivation_lineage"] == 3

    def test_merging_into_a_full_store_keeps_every_kind(self, tmp_path, level) -> None:
        from superlocalmemory.core.evidence_merge import merge_evidence_bundle

        bundle = self._bundle(tmp_path, level)
        target = open_store(tmp_path / "target.db")  # still at full
        merge_evidence_bundle(target, bundle, target_profile_id="default",
                              execute=True, rollback_dir=tmp_path / "rollback")
        assert kinds(target) == EVERY_KIND


class TestOverTime:
    """The honest claim about derived lineage: at export it is the objects that touch the
    operation's facts *now*. That is a superset of what ``full`` stored at save time, minus
    objects that have since been pruned (and ``lineage_retention`` drops those orphans)."""

    @staticmethod
    def _fact(db, fact_id: str, memory_id: str, content: str) -> None:
        db.execute("INSERT INTO atomic_facts (fact_id,memory_id,profile_id,content,fact_type) "
                   "VALUES (?,?,'default',?,'semantic')", (fact_id, memory_id, content))
        db.execute("INSERT INTO bm25_tokens (fact_id,profile_id,tokens) "
                   "VALUES (?, 'default', '[\"x\"]')", (fact_id,))

    @staticmethod
    def _operation(db, operation_id: str, raw: str, facts: tuple[str, ...]) -> None:
        ids = json.dumps(list(facts))
        db.execute(
            "INSERT INTO ingestion_operations (operation_id,profile_id,source_type,"
            "idempotency_key,source_hash,raw_content,state,queryable_fact_ids_json,"
            "final_fact_ids_json,derivation_version) VALUES (?, 'default','cli',?,'sha',?,"
            "'complete',?,?,?)", (operation_id, "k" + operation_id, raw, ids, ids, VERSION))

    @staticmethod
    def _edge(db, edge_id: str, source: str, target: str) -> None:
        db.execute("INSERT INTO graph_edges (edge_id,profile_id,source_id,target_id,edge_type,"
                   "weight) VALUES (?, 'default', ?, ?, 'entity', 1.0)",
                   (edge_id, source, target))

    @staticmethod
    def _capture(db, operation_id: str, raw: str, facts: tuple[str, ...]) -> None:
        lineage.capture_operation_lineage(
            db, operation_id=operation_id, profile_id="default", raw_content=raw,
            fact_ids=facts, derivation_version=VERSION)

    @staticmethod
    def _key(row) -> tuple:
        return (row["object_type"], row["object_id"], row["operation_id"],
                row["source_fact_ids_json"])

    def _history(self, tmp_path: Path, level):
        """Save A; save B whose edge links B's fact to A's fact; a later enrichment edge
        on A's fact; then pruning of A's first edge. Stored at ``full``, as it happened."""
        level("full")
        db = open_store(tmp_path / "time.db")
        raw_a, raw_b = "Alpha uses SQLite", "Gamma ships on Friday"
        for memory_id, raw in (("m1", raw_a), ("m2", raw_b)):
            db.execute("INSERT INTO memories (memory_id,profile_id,content) "
                       "VALUES (?, 'default', ?)", (memory_id, raw))
        self._fact(db, "f1", "m1", raw_a)
        self._operation(db, "opA", raw_a, ("f1",))
        db.execute("INSERT INTO canonical_entities (entity_id,profile_id,canonical_name,"
                   "entity_type) VALUES ('e1','default','Alpha','person')")
        self._edge(db, "edge1", "f1", "e1")
        self._capture(db, "opA", raw_a, ("f1",))
        self._fact(db, "f3", "m2", raw_b)
        self._operation(db, "opB", raw_b, ("f3",))
        self._edge(db, "edge2", "f1", "f3")
        self._capture(db, "opB", raw_b, ("f3",))
        self._edge(db, "edge9", "f1", "e1")
        db.execute("DELETE FROM graph_edges WHERE edge_id='edge1'")
        return db

    def test_derived_covers_everything_stored_that_still_exists_and_adds_later_objects(
            self, tmp_path, level) -> None:
        db = self._history(tmp_path, level)
        stored = {self._key(r) for r in db.execute(
            "SELECT * FROM derivation_lineage WHERE object_type != 'fact'")}
        derived = {self._key(r) for r in lineage.derive_lineage_rows(db, "default")}
        live_edges = {r["edge_id"] for r in db.execute("SELECT edge_id FROM graph_edges")}
        orphans = {k for k in stored if k[0] == "graph_edge" and k[1] not in live_edges}
        assert orphans == {("graph_edge", "edge1", "opA", '["f1"]')}  # pruned since the save
        assert stored - orphans <= derived
        later = derived - stored
        assert ("graph_edge", "edge9", "opA", '["f1"]') in later  # added after the save
        assert ("graph_edge", "edge2", "opA", '["f1"]') in later  # B's edge touches A's fact
        assert later, "a time-ordered store is NOT equal to its derived lineage"

    def test_the_standard_export_of_that_history_is_the_superset(self, tmp_path, level) -> None:
        db = self._history(tmp_path, level)
        stored = {self._key(r) for r in db.execute(
            "SELECT * FROM derivation_lineage WHERE object_type != 'fact'")}
        level("standard")
        export_evidence_bundle(db, "default", tmp_path / "bundle")
        rows = [json.loads(line) for line in
                (tmp_path / "bundle" / "derivation_lineage.jsonl").read_text().splitlines()]
        exported = {self._key(r) for r in rows if r["object_type"] != "fact"}
        assert {k for k in stored if k[1] != "edge1"} <= exported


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
