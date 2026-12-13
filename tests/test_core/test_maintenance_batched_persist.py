# Copyright (c) 2026 Varun Pratap Bhardwaj / Qualixar
# Licensed under AGPL-3.0-or-later - see LICENSE file
"""Maintenance writes tiers and Langevin positions a chunk at a time and ends in the same state as fact by fact.

On a real 55k-fact store one maintenance pass issued about 150,000 single-row transactions (one connection each)
and spent 194 of its 288 seconds in them. The write is now batched; what must not change is the stored result.
"""

from __future__ import annotations

from dataclasses import replace
from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np
import pytest

from superlocalmemory.core import maintenance
from superlocalmemory.core.config import SLMConfig
from superlocalmemory.storage import schema as real_schema
from superlocalmemory.storage.database import DatabaseManager
from superlocalmemory.storage.models import AtomicFact, MemoryRecord, Mode

N = 700
NOW = datetime(2026, 12, 1, tzinfo=UTC)  # the one 'now' of every run, so two runs see the same ages


def _store(path: Path) -> DatabaseManager:
    db = DatabaseManager(path)
    db.initialize(real_schema)
    db.store_memory(MemoryRecord(memory_id="m", content="parent"))
    now = NOW
    for i in range(N):
        db.store_fact(AtomicFact(
            fact_id=f"f{i:04d}", memory_id="m", content=f"maintenance fixture fact number {i}",
            access_count=i % 7, importance=(i % 10) / 10.0,
            created_at=(now - timedelta(days=(i * 3) % 400)).isoformat(),
            fisher_mean=[0.1 * (i % 5)] * 8, fisher_variance=[0.05 + 0.4 * (i % 6)] * 8,
            langevin_position=None if i % 10 == 0 else [0.02 * ((i + k) % 9) for k in range(8)],
        ))
    return db


def _state(db: DatabaseManager) -> tuple:
    atoms = [tuple(r) for r in db.execute(
        "SELECT fact_id, langevin_position, lifecycle FROM atomic_facts ORDER BY fact_id")]
    zones = [tuple(r) for r in db.execute(
        "SELECT fact_id, lifecycle_zone FROM fact_retention ORDER BY fact_id")]
    return atoms, zones


def _age_days(stamp) -> float:
    when = datetime.fromisoformat(str(stamp))
    when = when if when.tzinfo else when.replace(tzinfo=UTC)
    return max((NOW - when).total_seconds() / 86400.0, 0.0)


def _original_persist_lifecycle(db, profile_id, updates):
    """The 4.2.36 function, verbatim: a transaction per position, one zone write per zone, whatever the size."""
    from superlocalmemory.core.lifecycle_state import set_fact_lifecycle_zone

    if not updates:
        return 0
    for fact_id, _lifecycle, position in updates:
        if position is not None:
            db.update_fact(fact_id, {"langevin_position": position})
    by_zone: dict[str, list[str]] = {}
    for fact_id, lifecycle, _position in updates:
        by_zone.setdefault(str(lifecycle), []).append(fact_id)
    written = 0
    for zone, fact_ids in by_zone.items():
        written += set_fact_lifecycle_zone(db, fact_ids, zone, profile_id=profile_id)
    return written


def _run(path: Path, monkeypatch, *, chunk: int, original: bool = False, elc: bool = False):
    """One maintenance pass on a fresh store, with the clock and the Langevin noise pinned.

    ``original`` swaps in the 4.2.36 persist function and one call per fact (chunk 1): an oracle that shares no
    code with the new write path, so removing a write from the new path cannot remove it from the oracle too.
    """
    real_rng = np.random.default_rng
    with monkeypatch.context() as m:
        m.setattr(np.random, "default_rng", lambda seed=None: real_rng(12345))
        m.setattr(maintenance, "_age_days", _age_days)
        m.setattr(maintenance, "_PERSIST_CHUNK", 1 if original else chunk)
        if original:
            m.setattr(maintenance, "_persist_lifecycle", _original_persist_lifecycle)
        db = _store(path)
        config = SLMConfig.for_mode(Mode.A)
        if elc:
            config.math = replace(config.math, ebbinghaus_langevin_coupling_enabled=True)
        counts = maintenance.run_maintenance(db, config, "default", embedder=None)
        return db, counts, _state(db)


def test_batched_maintenance_ends_in_exactly_the_state_the_per_fact_path_did(tmp_path, monkeypatch) -> None:
    _old_db, old_counts, old_state = _run(tmp_path / "old.db", monkeypatch, chunk=1, original=True)
    assert old_counts["langevin_updated"] > 0 and old_counts["fisher_coupled"] > 0, "fixture exercises nothing"
    assert old_counts["langevin_backfilled"] > 0
    _new_db, new_counts, new_state = _run(tmp_path / "new.db", monkeypatch, chunk=500)
    assert new_counts == old_counts
    assert new_state == old_state


def test_the_chunk_size_never_changes_the_result(tmp_path, monkeypatch) -> None:
    states = []
    for chunk in (1, 7, 500, 100_000):
        _db, counts, state = _run(tmp_path / f"c{chunk}.db", monkeypatch, chunk=chunk)
        states.append((counts, state))
    assert all(s == states[0] for s in states[1:])


def test_a_pass_makes_a_few_transactions_not_one_per_fact(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(maintenance, "_PERSIST_CHUNK", 500)
    db = _store(tmp_path / "t.db")
    opened = {"n": 0}
    real = db.transaction

    def counting(*a, **k):
        opened["n"] += 1
        return real(*a, **k)

    monkeypatch.setattr(db, "transaction", counting)
    maintenance.run_maintenance(db, SLMConfig.for_mode(Mode.A), "default", embedder=None)
    assert opened["n"] < N / 4, f"{opened['n']} transactions for {N} facts"


def test_a_failing_zone_write_is_logged_and_the_rest_of_the_chunk_still_lands(tmp_path, monkeypatch, caplog) -> None:
    db = _store(tmp_path / "f.db")
    real = maintenance.__dict__.get("_PERSIST_CHUNK")
    assert real == 500
    import superlocalmemory.core.lifecycle_state as ls

    calls = {"n": 0}
    original = ls.set_fact_lifecycle_zone

    def flaky(db_, ids, zone, **kw):
        calls["n"] += 1
        if calls["n"] == 1:
            raise RuntimeError("disk is full")
        return original(db_, ids, zone, **kw)

    monkeypatch.setattr(ls, "set_fact_lifecycle_zone", flaky)
    written = maintenance._persist_lifecycle(db, "default", [(f"f{i:04d}", "cold", None) for i in range(10)]
                                             + [(f"f{i:04d}", "warm", None) for i in range(10, 20)])
    assert written == 10 and "lifecycle persist failed" in caplog.text


def test_positions_are_written_with_the_same_encoding_update_fact_used(tmp_path) -> None:
    db = _store(tmp_path / "e.db")
    db.update_fact("f0001", {"langevin_position": [0.5] * 8})
    one = db.execute("SELECT langevin_position FROM atomic_facts WHERE fact_id = 'f0001'")[0][0]
    assert db.update_langevin_positions([("f0002", [0.5] * 8), ("f0003", [0.5] * 8)], chunk=1) == 2
    many = [r[0] for r in db.execute(
        "SELECT langevin_position FROM atomic_facts WHERE fact_id IN ('f0002', 'f0003')")]
    assert many == [one, one]


def test_a_store_without_the_batch_method_still_works(monkeypatch) -> None:
    seen = []

    class Fake:
        def update_fact(self, fact_id, updates):
            seen.append((fact_id, updates))

    maintenance._write_positions(Fake(), [("a", [1.0]), ("b", [2.0])])
    assert seen == [("a", {"langevin_position": [1.0]}), ("b", {"langevin_position": [2.0]})]


def test_the_ebbinghaus_coupling_loop_also_ends_in_the_per_fact_state(tmp_path, monkeypatch) -> None:
    _db, old_counts, old_state = _run(tmp_path / "old.db", monkeypatch, chunk=1, original=True, elc=True)
    assert old_counts["ebbinghaus_coupled"] > 0
    _db, new_counts, new_state = _run(tmp_path / "new.db", monkeypatch, chunk=500, elc=True)
    assert new_counts == old_counts and new_state == old_state
    _db, base_counts, base_state = _run(tmp_path / "base.db", monkeypatch, chunk=500, elc=False)
    assert base_state != new_state, "the coupling changed nothing, so this test proves nothing about its writes"


@pytest.mark.parametrize("count", [1, 499, 500, 501, 1000, 1301])
def test_every_fact_is_written_whatever_the_chunk_boundaries(tmp_path, count) -> None:
    """Called directly: whole-pass tests cannot see a dropped chunk (a later step rewrites the same facts)."""
    db = DatabaseManager(tmp_path / "b.db")
    db.initialize(real_schema)
    db.store_memory(MemoryRecord(memory_id="m", content="parent"))
    with db.transaction():
        for i in range(count):
            db.execute("INSERT INTO atomic_facts (fact_id, memory_id, profile_id, content) "
                       "VALUES (?, 'm', 'default', ?)", (f"b{i:05d}", f"fact {i}"))
    ids = [f"b{i:05d}" for i in range(count)]
    assert maintenance._persist_lifecycle(db, "default", [(f, "cold", [0.25] * 8) for f in ids]) == count
    rows = db.execute("SELECT fact_id, langevin_position FROM atomic_facts WHERE lifecycle = 'cold'")
    assert {r[0] for r in rows} == set(ids)
    assert all(r[1] == "[0.25, 0.25, 0.25, 0.25, 0.25, 0.25, 0.25, 0.25]" for r in rows)
    assert db.execute("SELECT COUNT(*) FROM fact_retention WHERE lifecycle_zone = 'cold'")[0][0] == count


def test_the_backfill_alone_persists_every_position_it_seeded(tmp_path, monkeypatch) -> None:
    """Later steps rewrite the same facts and would hide a lost backfill flush, so they are switched off here."""
    from superlocalmemory.dynamics.fisher_langevin_coupling import FisherLangevinCoupling

    base = SLMConfig.for_mode(Mode.A).math.langevin_temperature

    def only_backfill(path, **kw):
        with monkeypatch.context() as m:
            m.setattr(maintenance, "_langevin_pass", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("off")))
            m.setattr(FisherLangevinCoupling, "get_effective_temperature", lambda self, *a, **k: base)
            return _run(path, monkeypatch, **kw)

    _db, old_counts, old_state = only_backfill(tmp_path / "old.db", chunk=1, original=True)
    assert old_counts["langevin_backfilled"] == N // 10
    assert old_counts["langevin_updated"] == 0 and old_counts["fisher_coupled"] == 0, "a later step still writes"
    assert all(pos is not None for _fid, pos, _z in old_state[0])
    _db, new_counts, new_state = only_backfill(tmp_path / "new.db", chunk=500)
    assert new_counts == old_counts
    assert new_state == old_state


def test_what_was_computed_is_written_even_if_the_loop_stops_part_way(tmp_path, monkeypatch) -> None:
    """Positions are written a chunk at a time; an error in the middle must not drop the ones already made."""
    real = maintenance._seed_langevin_position
    made: list[str] = []

    def fails_on_the_third(*args, **kwargs):
        if len(made) == 2:
            raise RuntimeError("stopped part way")
        made.append(kwargs["fact_id"])
        return real(*args, **kwargs)

    monkeypatch.setattr(maintenance, "_seed_langevin_position", fails_on_the_third)
    path = tmp_path / "part.db"
    db = _store(path)
    missing = "SELECT count(*) FROM atomic_facts WHERE langevin_position IS NULL"
    before = db.execute(missing)[0][0]
    assert before >= 3, "the fixture must have something to seed"
    try:
        maintenance.run_maintenance(db, SLMConfig.for_mode(Mode.A))
    except RuntimeError:
        pass
    assert db.execute(missing)[0][0] <= before - 2


def test_positions_are_written_in_pieces_a_save_can_get_between(tmp_path, monkeypatch) -> None:
    """500 rows in one transaction held the writer lock 1.3 s on a real store."""
    db = _store(tmp_path / "g.db")
    sizes: list = []
    real = db._atomically

    def counting(write):
        before = len(statements)
        real(write)
        sizes.append(len(statements) - before)

    statements: list = []
    execute = db.execute
    monkeypatch.setattr(db, "execute", lambda sql, params=(): (statements.append(sql), execute(sql, params))[1])
    monkeypatch.setattr(db, "_atomically", counting)

    db.update_langevin_positions([(f"f{i:04d}", [0.5] * 8) for i in range(250)])

    assert sizes and max(sizes) <= 100
