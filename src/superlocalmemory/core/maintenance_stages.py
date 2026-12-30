# Copyright (c) 2026 Varun Pratap Bhardwaj / Qualixar
# Licensed under AGPL-3.0-or-later - see LICENSE file
# Part of SuperLocalMemory V3 | https://qualixar.com | https://varunpratap.com

"""The per-memory stages of a maintenance pass, run page by page.

Moved out of ``core/maintenance.run_maintenance``, arithmetic unchanged. Each stage
used to loop over every memory before the next began, which is why the whole store
had to be in memory. A stage reads one memory and writes that memory, and what a
later stage takes from an earlier one is that same memory's value, so running all
stages on one page and then the next page ends in the same state
(tests/test_core/test_maintenance_reads_a_page_at_a_time.py).

A stage that fails is logged and stays off for the rest of the pass, as one failure
ended its loop before; the other stages carry on.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from typing import Any

import numpy as np

# The clock, chunk size, writer and tier functions are read through this module at call
# time: it is where tests and older callers replace them.
from superlocalmemory.core import maintenance as _m
from superlocalmemory.core.langevin_tier import _LANGEVIN_DIM

logger = logging.getLogger("superlocalmemory.core.maintenance")

#: Alternate search keys written per pass (T3b), so it converges without churn.
_EXPANSIONS_PER_PASS = 500


class FactStages:
    """One pass over one workspace: feed it pages, read ``counts``."""

    def __init__(self, db: Any, config: Any, profile_id: str, counts: dict[str, int]) -> None:
        from superlocalmemory.math.ebbinghaus import EbbinghausCurve

        self._db, self._config, self._profile_id, self._counts = db, config, profile_id, counts
        # The person's forgetting settings, the ones the decay pass reads: every
        # Langevin tier below is decided by the same function with the same
        # settings (EbbinghausCurve.retention_and_zone), never by the defaults.
        self._curve = EbbinghausCurve(config.forgetting)
        self._off: set[str] = set()
        self._state: dict[str, Any] = {}

    def run_page(self, facts: list[Any]) -> None:
        """Every stage that applies, in order, for these memories."""
        math = self._config.math
        self._stage("expansion", self._expand, facts, "expansion backfill skipped", logging.DEBUG)
        if math.langevin_persist_positions:
            self._stage("backfill", self._backfill, facts, "Langevin backfill failed")
            self._stage("langevin", self._langevin, facts, "Langevin maintenance failed")
            if self._counts["langevin_updated"] > 0 and "langevin" not in self._off:
                self._stage("fisher", self._fisher_coupling, facts, "Fisher-Langevin coupling failed")
        if math.fisher_bayesian_update:
            self._stage("posterior", self._posterior, facts, "Fisher posterior update failed")
        if math.ebbinghaus_langevin_coupling_enabled:
            self._stage("elc", self._ebbinghaus, facts, "Ebbinghaus-Langevin coupling failed")
        if math.sheaf_at_encoding:
            self._stage("sheaf", self._sheaf, facts, "Sheaf maintenance failed")

    def finish(self) -> None:
        if self._counts["langevin_backfilled"]:
            logger.info("Langevin backfill: %d facts initialized", self._counts["langevin_backfilled"])

    def _stage(self, name: str, run: Callable[[list[Any]], None], facts: list[Any],
               message: str, level: int = logging.WARNING) -> None:
        if name in self._off:
            return
        try:
            run(facts)
        except Exception as exc:  # noqa: BLE001 -- one stage never takes the pass down
            self._off.add(name)
            logger.log(level, "%s: %s", message, exc)

    def _once(self, key: str, make: Callable[[], Any]) -> Any:
        if key not in self._state:
            self._state[key] = make()
        return self._state[key]

    def _persist(self, updates: list[tuple[str, str, object]]) -> None:
        _m._persist_lifecycle(self._db, self._profile_id, updates)

    # -- T3b: alternate search keys -------------------------------------------

    def _expand(self, facts: list[Any]) -> None:
        """Mode A, entity-alias keys for facts stored before expansion existed.

        Bounded per run, and skips already-populated and entity-less facts."""
        if self._counts["expansion_backfilled"] >= _EXPANSIONS_PER_PASS:
            return
        from superlocalmemory.core.key_expander import KeyExpander

        populated = self._once("populated", lambda: {
            dict(r)["fact_id"]
            for r in self._db.execute("SELECT DISTINCT fact_id FROM fact_expansion_fts")})
        expander = self._once("expander", lambda: KeyExpander(self._db))
        for f in facts:
            if self._counts["expansion_backfilled"] >= _EXPANSIONS_PER_PASS:
                break
            if f.fact_id in populated or not f.canonical_entities:
                continue
            alt = expander.expand(f, self._profile_id, mode="a")
            if alt:
                self._db.upsert_fact_expansion(f.fact_id, alt)
                self._counts["expansion_backfilled"] += 1

    # -- 1a: seed missing positions -------------------------------------------

    def _backfill(self, facts: list[Any]) -> None:
        """Seed uninitialized facts with metadata-aware positions (B+C)."""
        # A position stored as bytes that are not text reads as None. It is a
        # derived value, so it is re-seeded like a missing one, but the bytes are
        # kept in the change ledger first; if they cannot be kept the fact is
        # left as it is.
        from superlocalmemory.storage.damaged_values import damaged_ids, keep_bytes

        damaged = self._once("damaged", lambda: damaged_ids(
            self._db, "atomic_facts", "fact_id", self._profile_id, "langevin_position"))
        seeded: list[tuple[str, str, object]] = []
        try:
            for f in facts:
                if f.langevin_position is not None:
                    continue
                if f.fact_id in damaged and keep_bytes(
                        self._db, "atomic_facts", "fact_id", f.fact_id, self._profile_id,
                        ("langevin_position",)):
                    continue
                age_days = _m._age_days(f.created_at)
                # The seed is a measurement of this fact's retention, not a guess
                # to be annealed. The 50-step burn-in that used to follow added sd
                # 0.1225 of thermal noise against 0.1120 of total signal and moved
                # the mean radius from 0.6076 to 0.7515, i.e. it aged every memory
                # on creation. GitHub #136.
                position = _m._seed_langevin_position(
                    f.access_count, age_days, f.importance,
                    self._config.math.langevin_temperature, _LANGEVIN_DIM,
                    fact_id=f.fact_id, curve=self._curve,
                )
                lifecycle = _m.langevin_lifecycle(f.access_count, age_days, f.importance, self._curve)
                seeded.append((f.fact_id, lifecycle, position))
                if len(seeded) >= _m._PERSIST_CHUNK:
                    self._persist(seeded)
                    seeded = []
                f.langevin_position = position  # in memory, for the next stages
                self._counts["langevin_backfilled"] += 1
        finally:  # what was computed is written even if the loop stops part way
            self._persist(seeded)

    # -- 1b: one Langevin step ------------------------------------------------

    def _dynamics(self, temperature: float) -> Any:
        from superlocalmemory.math.langevin import LangevinDynamics

        return LangevinDynamics(
            dim=_LANGEVIN_DIM, dt=self._config.math.langevin_dt, temperature=temperature)

    @staticmethod
    def _as_input(f: Any) -> dict[str, Any]:
        return {"fact_id": f.fact_id, "position": f.langevin_position,
                "access_count": f.access_count, "age_days": _m._age_days(f.created_at),
                "importance": f.importance}

    def _langevin(self, facts: list[Any]) -> None:
        """Langevin batch step on all positioned facts."""
        positioned = [self._as_input(f) for f in facts if f.langevin_position is not None]
        if not positioned:
            return
        dynamics = self._once(
            "dynamics", lambda: self._dynamics(self._config.math.langevin_temperature))
        results = _m._langevin_pass(dynamics, positioned, self._curve)
        self._persist([(r["fact_id"], r["lifecycle"], r["position"]) for r in results])
        self._counts["langevin_updated"] += len(results)

    def _fisher_coupling(self, facts: list[Any]) -> None:
        """Fisher-Langevin coupling: modulate temperature per fact.

        High Fisher confidence (low variance) -> low temperature -> stabilizes.
        Low Fisher confidence (high variance) -> high temperature -> fades."""
        from superlocalmemory.dynamics.fisher_langevin_coupling import FisherLangevinCoupling

        base = self._config.math.langevin_temperature
        coupling = self._once("coupling", lambda: FisherLangevinCoupling(base_temperature=base))
        updates: list[tuple[str, str, object]] = []
        try:
            for f in facts:
                if f.langevin_position is None or f.fisher_variance is None:
                    continue
                temperature = coupling.get_effective_temperature(f.fisher_variance, f.access_count)
                # Re-run the step only if the temperature differs meaningfully.
                if abs(temperature - base) <= 0.01:
                    continue
                (coupled,) = _m._langevin_pass(
                    self._dynamics(temperature), [self._as_input(f)], self._curve)
                updates.append((f.fact_id, coupled["lifecycle"], coupled["position"]))
                if len(updates) >= _m._PERSIST_CHUNK:
                    self._persist(updates)
                    updates = []
                self._counts["fisher_coupled"] += 1
        finally:  # what was computed is written even if the loop stops part way
            self._persist(updates)

    # -- 1c: Fisher posterior ---------------------------------------------------

    def _add_watermark_column(self) -> bool:
        """Inline migration -- a harmless no-op if the column already exists."""
        try:
            self._db.execute("ALTER TABLE atomic_facts "
                             "ADD COLUMN fisher_last_applied_access INTEGER NOT NULL DEFAULT 0")
        except Exception:  # noqa: BLE001 -- already migrated on a previous run
            pass
        return True

    def _posterior(self, facts: list[Any]) -> None:
        """Fisher posterior update (P1-9): tighten variance per new access event.

        Access-delta semantics: one Bayesian update per net-new access since the
        last maintenance run. Zero new accesses -> variance unchanged, which
        prevents the idle-corpus drift tick-based updates would cause."""
        from superlocalmemory.math.fisher import FisherRaoMetric
        from superlocalmemory.storage.embedding_codec import encode_float_vector

        self._once("watermark", self._add_watermark_column)
        metric = self._once("metric", lambda: FisherRaoMetric(
            temperature=self._config.math.fisher_temperature))
        for f in facts:
            if f.fisher_variance is None:
                continue
            rows = self._db.execute(
                "SELECT access_count, fisher_last_applied_access "
                "FROM atomic_facts WHERE fact_id = ?", (f.fact_id,))
            if not rows:
                continue
            row = dict(rows[0])
            last_applied = row.get("fisher_last_applied_access") or 0
            delta = (row.get("access_count") or 0) - last_applied
            if delta <= 0:
                continue  # no new accesses -- variance unchanged this run
            # min(delta, 100) unit-information updates: 1/v_new = 1/v_old + 1.
            variance = list(f.fisher_variance)
            observed = [1.0] * len(variance)
            applied = min(delta, 100)
            for _ in range(applied):
                variance = metric.bayesian_update(variance, observed)
            # Single atomic write: variance + watermark together. The watermark
            # advances only by the updates ACTUALLY applied, so accesses beyond
            # the per-run cap are applied on later runs, not dropped. The stored
            # form is float32, like every other vector on a fact: writing JSON
            # text here undid that conversion one accessed fact per pass.
            self._db.execute(
                "UPDATE atomic_facts SET fisher_variance = ?, fisher_last_applied_access = ? "
                "WHERE fact_id = ?",
                (encode_float_vector(variance), last_applied + applied, f.fact_id))
            f.fisher_variance = variance  # so the next stage sees the update
            self._counts["fisher_posterior_updated"] += 1

    # -- 1d: Ebbinghaus-Langevin coupling ---------------------------------------

    def _ebbinghaus_coupling(self) -> Any:
        from superlocalmemory.dynamics.ebbinghaus_langevin_coupling import (
            EbbinghausLangevinCoupling,
        )
        from superlocalmemory.dynamics.fisher_langevin_coupling import FisherLangevinCoupling

        temperature = self._config.math.langevin_temperature
        return EbbinghausLangevinCoupling(
            self._curve, self._dynamics(temperature),
            FisherLangevinCoupling(base_temperature=temperature), self._config.forgetting)

    def _last_accessed(self, facts: list[Any]) -> dict[str, str | None]:
        """Real last-access times (not created_at), so hot facts are not
        mis-classified as forgotten due to old creation timestamps."""
        if not facts:
            return {}
        rows = self._db.execute(
            "SELECT fact_id, last_accessed_at FROM fact_retention "
            "WHERE fact_id IN ({})".format(",".join("?" * len(facts))),
            tuple(f.fact_id for f in facts))
        return {dict(r)["fact_id"]: dict(r)["last_accessed_at"] for r in rows}

    def _ebbinghaus(self, facts: list[Any]) -> None:
        """Combine forgetting drift with Fisher-Langevin dynamics (P1-ELC).

        Overwrites the Langevin-only lifecycle of stage 1b on purpose: the
        Ebbinghaus zone is authoritative when this coupling is on."""
        coupling = self._once("elc", self._ebbinghaus_coupling)
        last_accessed = self._last_accessed(facts)
        changes: list[tuple[str, str, object]] = []
        try:
            for f in facts:
                if f.fisher_variance is None or f.langevin_position is None:
                    continue
                state = coupling.compute_coupled_state(
                    fact_id=f.fact_id,
                    fisher_variance=np.asarray(f.fisher_variance, dtype=np.float64),
                    langevin_radius=float(np.linalg.norm(f.langevin_position)),
                    access_count=f.access_count,
                    importance=f.importance,
                    confirmation_count=f.evidence_count,
                    emotional_salience=0.0,
                    hours_since_last_access=_m._age_days(
                        last_accessed.get(f.fact_id) or f.created_at) * 24.0,
                )
                # EbbinghausCurve returns 'archive'/'forgotten'; the schema only
                # allows 'active|warm|cold|archived'.
                zone = _m._ELC_ZONE_REMAP.get(state.lifecycle_zone, state.lifecycle_zone)
                if zone not in _m._VALID_LIFECYCLE_ZONES:
                    logger.warning(
                        "ELC returned unknown lifecycle zone %r for fact %s — skipping",
                        state.lifecycle_zone, f.fact_id)
                    continue
                # Counted as processed whether or not there is anything to write.
                self._counts["ebbinghaus_coupled"] += 1
                current = f.lifecycle.value if hasattr(f.lifecycle, "value") else str(f.lifecycle)
                if zone == current:
                    continue
                changes.append((f.fact_id, zone, None))
                if len(changes) >= _m._PERSIST_CHUNK:
                    self._persist(changes)
                    changes = []
        finally:  # what was computed is written even if the loop stops part way
            self._persist(changes)

    # -- 2: sheaf consistency ---------------------------------------------------

    def _sheaf(self, facts: list[Any]) -> None:
        """Batch consistency check on the last 24 hours' facts.

        The only stage that needs a memory's embedding, and only for these few:
        a page does not carry it, so each is read whole here."""
        from superlocalmemory.math.sheaf import SheafConsistencyChecker

        checker = self._once("checker", lambda: SheafConsistencyChecker(
            self._db, self._config.math.sheaf_contradiction_threshold))
        cutoff = self._once(
            "cutoff", lambda: (datetime.now(UTC) - timedelta(hours=24)).isoformat())
        for f in facts:
            if not (f.created_at and f.created_at >= cutoff and f.canonical_entities):
                continue
            whole = f if f.embedding else self._db.get_fact(f.fact_id, self._profile_id)
            if whole is not None and whole.embedding:
                checker.check_consistency(whole, self._profile_id)
                self._counts["sheaf_checked"] += 1


__all__ = ["FactStages"]
