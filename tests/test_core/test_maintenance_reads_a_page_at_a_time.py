# Copyright (c) 2026 Varun Pratap Bhardwaj / Qualixar
# Licensed under AGPL-3.0-or-later - see LICENSE file
"""A maintenance pass never holds the whole store, and changes exactly what it did.

Every six hours the pass loaded up to 50,000 complete memories -- text and three
768-number vectors each -- as Python objects: 1.6 GB became 6 to 9 GB for about 20
seconds. It needs a handful of small fields, one memory at a time.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from superlocalmemory.core import maintenance, maintenance_facts
from superlocalmemory.core.config import SLMConfig
from superlocalmemory.storage.models import Mode
from tests.test_core.test_maintenance_batched_persist import N, _age_days, _store


def _everything(db) -> list[tuple]:
    return [tuple(r) for r in db.execute(
        "SELECT f.fact_id, f.langevin_position, f.lifecycle, f.fisher_variance, "
        "f.fisher_last_applied_access, r.lifecycle_zone FROM atomic_facts f "
        "LEFT JOIN fact_retention r ON r.fact_id = f.fact_id ORDER BY f.fact_id")]


def _run(path, monkeypatch, *, whole: bool, page: int = 500, **math):
    """One pass with the clock and noise pinned. ``whole``: the original read, every
    complete memory at once, through ``get_all_facts``."""
    real_rng = np.random.default_rng
    with monkeypatch.context() as m:
        m.setattr(np.random, "default_rng", lambda seed=None: real_rng(12345))
        m.setattr(maintenance, "_age_days", _age_days)
        m.setattr(maintenance_facts, "PAGE_FACTS", page)
        db = _store(path)
        if whole:
            m.setattr(maintenance_facts, "fact_pages", lambda d, p: iter([d.get_all_facts(p)]))
        config = SLMConfig.for_mode(Mode.A)
        config.math = replace(config.math, **math)
        counts = maintenance.run_maintenance(db, config, "default", embedder=None)
        return counts, _everything(db)


@pytest.mark.parametrize("math", [
    {}, {"ebbinghaus_langevin_coupling_enabled": True}, {"sheaf_at_encoding": True},
    {"langevin_persist_positions": False},
])
def test_pages_end_in_the_state_the_whole_read_did(tmp_path, monkeypatch, math) -> None:
    want = _run(tmp_path / "whole.db", monkeypatch, whole=True, **math)
    for page in (1, 97, 500, 10_000):
        assert _run(tmp_path / f"p{page}.db", monkeypatch, whole=False, page=page, **math) == want


def test_the_fixture_exercises_every_stage(tmp_path, monkeypatch) -> None:
    counts, _state = _run(tmp_path / "x.db", monkeypatch, whole=False)
    assert counts["langevin_backfilled"] == N // 10 and counts["langevin_updated"] == N
    assert counts["fisher_coupled"] > 0 and counts["fisher_posterior_updated"] > 0


def test_a_page_carries_what_the_stages_read_and_no_vectors_they_do_not(tmp_path) -> None:
    db = _store(tmp_path / "f.db")
    whole = {f.fact_id: f for f in db.get_all_facts("default")}
    paged = [f for page in maintenance_facts.fact_pages(db, "default") for f in page]
    assert [f.fact_id for f in paged] == list(whole), "same memories, same order"
    for f in paged:
        w = whole[f.fact_id]
        for name in ("canonical_entities", "access_count", "created_at", "importance", "evidence_count",
                     "langevin_position", "lifecycle", "content", "profile_id"):
            assert getattr(f, name) == getattr(w, name), name
        assert np.array_equal(np.asarray(f.fisher_variance), np.asarray(w.fisher_variance))
        assert f.embedding is None and f.fisher_mean is None


def test_the_pass_never_asks_for_every_memory_at_once(tmp_path, monkeypatch) -> None:
    db = _store(tmp_path / "n.db")
    monkeypatch.setattr(db, "get_all_facts", lambda *a, **k: pytest.fail("loaded the whole store"))
    monkeypatch.setattr(maintenance_facts, "PAGE_FACTS", 50)
    counts = maintenance.run_maintenance(db, SLMConfig.for_mode(Mode.A), "default", embedder=None)
    assert counts["langevin_updated"] == N


def test_the_same_ceiling_still_applies(tmp_path, monkeypatch) -> None:
    db = _store(tmp_path / "c.db")
    monkeypatch.setenv("SLM_MAX_FACTS_UNBOUNDED", "123")
    want = [f.fact_id for f in db.get_all_facts("default")]
    assert [f.fact_id for page in maintenance_facts.fact_pages(db, "default") for f in page] == want


def test_one_failing_stage_leaves_the_others_running(tmp_path, monkeypatch) -> None:
    from superlocalmemory.math.fisher import FisherRaoMetric

    monkeypatch.setattr(FisherRaoMetric, "bayesian_update",
                        lambda *a, **k: (_ for _ in ()).throw(RuntimeError("no")))
    monkeypatch.setattr(maintenance_facts, "PAGE_FACTS", 100)
    db = _store(tmp_path / "s.db")
    counts = maintenance.run_maintenance(db, SLMConfig.for_mode(Mode.A), "default", embedder=None)
    assert counts["fisher_posterior_updated"] == 0
    assert counts["langevin_updated"] == N and counts["fisher_coupled"] > 0
