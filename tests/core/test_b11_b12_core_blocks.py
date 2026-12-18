# Copyright (c) 2026 Varun Pratap Bhardwaj / Qualixar
# Licensed under AGPL-3.0-or-later - see LICENSE file
"""4.2.42 gate maths B11 (project_context) and B12 (Mode A must not overwrite the LLM's blocks)."""

from __future__ import annotations

from unittest.mock import MagicMock

from superlocalmemory.core.config import ConsolidationConfig
from superlocalmemory.core.consolidation_engine import ConsolidationEngine
from superlocalmemory.storage.models import AtomicFact, FactType, MemoryRecord
from tests.helpers.agent_rule import agent_stores, firewall_on  # noqa: F401
from tests.test_core.test_coverage_backfill import _db

import pytest

pytestmark = pytest.mark.usefixtures("firewall_on")  # facts are saved as an agent saves them

PID = "default"


def _fact(db, text, fact_type=FactType.EPISODIC, project=None, kind=None, created="2026-12-01T10:00:00+00:00"):
    meta = {"project": project} if project else {}
    mid = db.store_memory(MemoryRecord(profile_id=PID, content=text, metadata=meta))
    f = AtomicFact(profile_id=PID, memory_id=mid, content=text, fact_type=fact_type,
                   importance=0.9, created_at=created)
    if kind:
        f.memory_kind, f.memory_kind_source = kind, "caller"
    return agent_stores(db, f)


def _block(db, kind):
    rows = db.execute("SELECT content, compiled_by FROM core_memory_blocks "
                      "WHERE profile_id=? AND block_type=?", (PID, kind))
    return dict(rows[0]) if rows else None


def test_project_context_excludes_run_logs(tmp_path):
    db = _db(tmp_path / "m.db")
    _fact(db, "Shipped the slm gate fix for retrieval today.", project="slm")
    _fact(db, "RUNLOG agent finished a batch of video renders.", project="slm", kind="run_log")
    ConsolidationEngine(db, ConsolidationConfig()).compile_core_blocks_mode_a(PID, project="slm")
    text = _block(db, "project_context")["content"]
    assert "slm gate fix" in text and "RUNLOG" not in text


def test_no_project_no_project_context_block(tmp_path):
    db = _db(tmp_path / "m.db")
    _fact(db, "Shipped the slm gate fix for retrieval today.", project="slm")
    out = ConsolidationEngine(db, ConsolidationConfig()).compile_core_blocks_mode_a(PID)
    assert _block(db, "project_context") is None
    assert out["blocks_compiled"] == 4


def test_project_context_is_only_that_projects_facts(tmp_path):
    db = _db(tmp_path / "m.db")
    _fact(db, "Slm fact about the retrieval gate.", project="slm")
    _fact(db, "Film fact about the render pipeline.", project="film")
    ConsolidationEngine(db, ConsolidationConfig()).compile_core_blocks_mode_a(PID, project="slm")
    text = _block(db, "project_context")["content"]
    assert "retrieval gate" in text and "render pipeline" not in text


def test_block_cut_at_sentence_end(tmp_path):
    db = _db(tmp_path / "m.db")
    sentences = [f"Sentence number {i} says something about the gate." for i in range(60)]
    _fact(db, " ".join(sentences), project="slm")
    ConsolidationEngine(db, ConsolidationConfig(block_char_limit=500)).compile_core_blocks_mode_a(
        PID, project="slm")
    text = _block(db, "project_context")["content"]
    assert len(text) <= 500 and text.endswith(".")


def test_llm_block_survives_mode_a(tmp_path):
    db = _db(tmp_path / "m.db")
    _fact(db, "Varun prefers prose over bullet lists in reports.", FactType.SEMANTIC)
    _fact(db, "Shipped the slm gate fix for retrieval today.", project="slm")
    summ = MagicMock()
    summ.summarize_cluster.return_value = "LLM SUMMARY of the facts."
    eng = ConsolidationEngine(db, ConsolidationConfig(), summarizer=summ)
    eng._compile_core_blocks_llm(PID)
    assert _block(db, "user_profile")["compiled_by"] == "llm"
    assert "LLM SUMMARY" in _block(db, "user_profile")["content"]


def test_blocks_compiled_counts_distinct(tmp_path):
    db = _db(tmp_path / "m.db")
    _fact(db, "Varun prefers prose over bullet lists in reports.", FactType.SEMANTIC)
    summ = MagicMock()
    summ.summarize_cluster.return_value = "LLM SUMMARY."
    eng = ConsolidationEngine(db, ConsolidationConfig(), summarizer=summ)
    out = eng._compile_core_blocks_llm(PID)
    stored = db.execute("SELECT COUNT(DISTINCT block_type) AS n FROM core_memory_blocks "
                        "WHERE profile_id=?", (PID,))[0]["n"]
    assert out["blocks_compiled"] == stored
