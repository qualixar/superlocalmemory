# Copyright (c) 2026 Varun Pratap Bhardwaj / Qualixar
# Licensed under AGPL-3.0-or-later - see LICENSE file
# Part of SuperLocalMemory V3 | https://qualixar.com | https://varunpratap.com

"""SuperLocalMemory V3 — Background Maintenance Scheduler.

V3.3.13: Periodically triggers Langevin/Ebbinghaus/Sheaf maintenance
so users don't need to call run_maintenance manually.

Configurable interval via ForgettingConfig.scheduler_interval_minutes.
Defaults to 30 min. Optional forgetting/math work follows
``config.forgetting.enabled``; tier evaluation and bounded housekeeping do not.

Part of Qualixar | Author: Varun Pratap Bhardwaj
License: AGPL-3.0-or-later
"""

from __future__ import annotations

import logging
import os
import threading
from collections.abc import Callable
from datetime import timedelta
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from superlocalmemory.core.config import SLMConfig
    from superlocalmemory.storage.database import DatabaseManager

logger = logging.getLogger(__name__)



# How much vector-store version history to keep. Every write to the vector
# store creates a version and nothing used to remove them: a 5,561-memory
# store reached 50,580 versions in 17 GB, and each vector operation then had
# to walk that history -- the daemon in GitHub #137 held a core at 90%+ with
# an empty queue. 4.2.4: an hour, not a week. A week still held one version
# per memory saved that week: 7,194 versions in 5,401 files (4.1 GB for 27k
# vectors) on a busy store after a model switch, and semantic search took
# 2.2 s instead of 50 ms. An hour is past any in-flight read; the GDPR erase
# path already cleans with no retention at all.
_VECTOR_HISTORY_DAYS = float(os.environ.get("SLM_VECTOR_HISTORY_DAYS", str(1 / 24)))


_NOT_APPLICABLE_REPORTED: set[str] = set()
_NOT_APPLICABLE_LOCK = threading.Lock()


def _not_applicable(why: str) -> dict:
    """Nothing to compact here. Not a failure: said once, at INFO, per reason.

    It used to be a WARNING on every run, counted as a failed maintenance step
    and escalated to an ERROR after three cycles -- on every store that keeps
    its vectors in SQLite, i.e. every store whose vector index is not in use.
    """
    reason = f"not applicable: {why}"
    with _NOT_APPLICABLE_LOCK:
        first = reason not in _NOT_APPLICABLE_REPORTED
        _NOT_APPLICABLE_REPORTED.add(reason)
    (logger.info if first else logger.debug)("vector store compaction %s", reason)
    return {"ok": True, "applicable": False, "reason": reason}


def compact_vector_store() -> dict:
    """Drop vector-store versions older than the retention window.

    Best-effort and never raises: a maintenance pass that cannot compact must
    not take the daemon down, and the next tick will try again.

    ``delete_unverified`` stays OFF here. It removes files no manifest
    references, which is exactly what an in-flight write is creating -- safe
    only with no writer attached, i.e. the offline repair path.
    """
    try:
        from superlocalmemory.core.backend_orchestrator import get_orchestrator

        orchestrator = get_orchestrator()
        if orchestrator is None:
            logger.warning("vector store compaction skipped: no orchestrator")
            return {"ok": False, "reason": "no orchestrator"}
        backend = orchestrator.get_vector_backend()
        if backend is None:
            return _not_applicable("this store's vectors are kept in its database")
        compact = getattr(backend, "compact", None)
        if not callable(compact):
            return _not_applicable("this vector store keeps no version history")
        return compact(retention=timedelta(days=_VECTOR_HISTORY_DAYS))
    except Exception as exc:  # noqa: BLE001 -- maintenance is best-effort
        logger.warning("vector store compaction skipped: %s", exc)
        return {"ok": False, "reason": str(exc)}


class MaintenanceScheduler:
    """Background scheduler for periodic math maintenance.

    Runs Langevin/Sheaf/Fisher maintenance at configurable intervals.
    Thread-safe. Auto-stops on garbage collection or explicit stop().
    """

    def __init__(
        self,
        db: DatabaseManager,
        config: SLMConfig,
        profile_id: str = "default",
        embedder: object | None = None,
        fact_writer: Callable[[Any], object] | None = None,
        judge_supplier: Callable[[], Any] | None = None,
    ) -> None:
        self._db = db
        # 4.2.30: the answer check's live judge, borrowed by the judge ladder.
        self._judge_supplier = judge_supplier
        # 4.2.5: stores one prebuilt fact with full enrichment; the coverage
        # backfill needs it (core/coverage_backfill.py).
        self._fact_writer = fact_writer
        self._config = config
        self._profile_id = profile_id
        # v3.8.2 self-heal: when provided, periodic maintenance backfills
        # NULL embeddings so a DB stays fully queryable over time even if
        # facts were stored while the embedder was unavailable. Runs
        # independently of forgetting.enabled (see _run).
        self._embedder = embedder
        self._timer: threading.Timer | None = None
        self._running = False
        self._interval = config.forgetting.scheduler_interval_minutes * 60.0

    def start(self) -> None:
        """Start the periodic scheduler. Idempotent."""
        if self._running:
            return
        self._running = True
        self._schedule_next()
        self._schedule_vector_tick()
        # v3.8.5: one-shot activation-cache GC ~90s after boot so an upgrade
        # backlog (observed 83k expired rows) clears promptly instead of waiting
        # a full interval — delayed past boot warmup so it never competes for
        # the write lock during the startup window.
        self._initial_gc_timer = threading.Timer(90.0, self._initial_cache_gc)
        self._initial_gc_timer.daemon = True
        self._initial_gc_timer.start()
        # An upgrade arrives with whatever backlog the previous version left.
        # Waiting a full interval for the first graph-metrics pass would mean
        # half an hour of ranking memories as though they had no position in the
        # graph, on exactly the store that just gained the fix. Staggered behind
        # the cache GC so the two never contend for the write lock.
        self._initial_metrics_timer = threading.Timer(
            150.0, self._initial_graph_metrics,
        )
        self._initial_metrics_timer.daemon = True
        self._initial_metrics_timer.start()
        # M048's re-read pass is idempotent and safe to replay (see its
        # verify() docstring), but the migration runner never replays a
        # completed migration and the cycle above only reaches it every
        # ``scheduler_interval_minutes`` (360 by default). A store that
        # drifted since the last cycle stays blocking — ready=false,
        # migrations=false — for up to that whole interval after every
        # restart, not because the fix is slow, but because nothing asks
        # for it sooner. Staggered behind the other two so none of the
        # three one-shots contend for the write lock.
        self._initial_reclassify_timer = threading.Timer(
            210.0, self._initial_reclassify_upcoming,
        )
        self._initial_reclassify_timer.daemon = True
        self._initial_reclassify_timer.start()
        # Vector-store version history is bounded on the maintenance tick,
        # but that tick is armed from boot and only re-armed at the end of
        # _run. A LaunchAgent that restarts inside scheduler_interval_minutes
        # (KeepAlive, MCP clients) never gets a first pass — measured: 3,517
        # scheduler-start lines and zero compact lines on a 37k-version /
        # 48 GB store. Same one-shot pattern as cache GC / graph metrics,
        # staggered so it does not contend for the write lock.
        self._initial_compact_timer = threading.Timer(
            270.0, self._initial_vector_compaction,
        )
        self._initial_compact_timer.daemon = True
        self._initial_compact_timer.start()
        # #150: session-end summaries get the project their text names. Same
        # one-shot pattern, staggered after the others for the write lock.
        self._initial_project_timer = threading.Timer(
            330.0, self._project_backfill,
        )
        self._initial_project_timer.daemon = True
        self._initial_project_timer.start()
        # 4.1.25: every stored memory's hub baseline (retrieval/hub_baseline.py),
        # so recall can tell a memory that is close to everything from one
        # that answers. Same one-shot pattern, after the others; the periodic
        # cycle then keeps it complete in bounded steps.
        self._initial_hub_timer = threading.Timer(390.0, self._hub_baseline_pass)
        self._initial_hub_timer.daemon = True
        self._initial_hub_timer.start()
        # 4.2.5: memories saved before coverage-at-save get a fact for every
        # sentence. Same one-shot pattern, after the others; the periodic
        # cycle then continues it in bounded steps.
        self._initial_coverage_timer = threading.Timer(450.0, self._coverage_pass)
        self._initial_coverage_timer.daemon = True
        self._initial_coverage_timer.start()
        # #296: a graph copy an older version let drift is rebuilt soon after an
        # upgrade instead of a full interval later. Same pattern, after the others.
        self._initial_graph_check_timer = threading.Timer(510.0, self._graph_projection_pass)
        self._initial_graph_check_timer.daemon = True
        self._initial_graph_check_timer.start()
        logger.info(
            "Maintenance scheduler started (interval=%dm)",
            self._config.forgetting.scheduler_interval_minutes,
        )

    def _initial_reclassify_upcoming(self) -> None:
        """Best-effort one-shot M048 re-read shortly after boot.

        Runs the same pass the periodic cycle already runs (see below) so a
        store that drifted before this restart converges within seconds
        instead of waiting up to a full maintenance interval with the
        daemon reporting itself not ready.
        """
        if not self._running:
            return
        try:
            from superlocalmemory.storage.migrations import (
                M048_upcoming_holds_only_what_is_upcoming as _reclassify,
            )
            _reclassify.apply(open_connection=self._db.raw_connection)
        except Exception as exc:
            logger.debug("Startup plan re-read skipped: %s", exc)

    def _hub_baseline_pass(self, max_batches: int | None = None) -> None:
        """Fill in missing hub baselines in bounded batches (resumable: each
        batch re-reads what is missing, so a stop loses nothing)."""
        if not self._running or self._embedder is None:
            return
        try:
            from superlocalmemory.retrieval.hub_baseline import Backfill

            self._hub_pass = Backfill(self._db, self._embedder)
            written = self._hub_pass.run_until_done(max_batches=max_batches)
            if written:
                logger.info("Hub baselines: %d facts measured", written)
            self._record_step("hub baseline", True)
        except Exception as exc:
            self._record_step("hub baseline", False, str(exc))

    def _coverage_pass(self, max_batches: int | None = 40) -> None:
        """Add the missing sentence facts of older memories, bounded and
        resumable (core/coverage_backfill.py)."""
        limit = self._config.encoding.coverage_backfill_per_memory
        if not self._running or self._fact_writer is None or limit <= 0:
            return  # 0 turns the pass off
        try:
            from superlocalmemory.core.coverage_backfill import CoverageBackfill
            from superlocalmemory.infra.data_root import state_path

            self._coverage_job = CoverageBackfill(
                self._db, self._fact_writer, state_dir=state_path("backfill"),
                max_batches=max_batches,
                limit=limit,
            )
            written = self._coverage_job.run_until_done()
            if written:
                logger.info("Coverage backfill: %d sentence facts added (%s)", written,
                            "done" if self._coverage_job.finished else "more next cycle")
            self._record_step("coverage backfill", True)
        except Exception as exc:  # noqa: BLE001
            self._record_step("coverage backfill", False, str(exc))

    def _cue_pass(self) -> None:
        """4.2.30 W3-8: bind cues given on saves, and file paths named in plans, to
        facts (core/cue_binding.py). It runs whatever ``delivery.cues`` says (bounded and
        resumable; the flag only decides whether cues are shown), but never while the kill
        switch is on: that stops every 4.2.30 pass (D-23), this one included."""
        if not self._running:
            return
        try:
            from superlocalmemory.core import cue_binding
            from superlocalmemory.core.feature_flags import kill_switch_on
            from superlocalmemory.infra.data_root import canonical_data_root, state_path

            if kill_switch_on(canonical_data_root()):
                return

            bound = cue_binding.run(self._db, state_path("backfill"))
            if bound:
                logger.info("Cue pass: %d cues bound", bound)
            self._record_step("cue pass", True)
        except Exception as exc:  # noqa: BLE001
            self._record_step("cue pass", False, str(exc))

    def _trust_pass(self) -> None:
        """4.2.30 WS-5: origin class and taint for facts that have none yet, in bounded
        batches (trust/fact_trust.py). Only while ``trust.taint`` is on or in shadow;
        reads never write, so this is the only place a class is computed after admission."""
        if not self._running:
            return
        try:
            from superlocalmemory.trust import fact_trust

            done = fact_trust.maintenance_step(self._db)
            if done:
                logger.info("Trust pass: %d facts classified", done)
            self._record_step("trust pass", True)
        except Exception as exc:  # noqa: BLE001
            self._record_step("trust pass", False, str(exc))

    def _signing_pass(self) -> None:
        """4.2.30 WS-5 (D-16): sign facts that have no signature, in bounded batches, and sign
        again for their new profile those a fold moved. Only while the daemon holds the key
        (read once at its start) and ``trust.signing`` is on or in shadow; otherwise a no-op
        that never touches the keychain (trust/signatures.py)."""
        if not self._running:
            return
        try:
            from superlocalmemory.trust import signatures

            done = signatures.maintenance_step(self._db)
            if done:
                logger.info("Signing pass: %d facts signed", done)
            self._record_step("signing pass", True)
        except Exception as exc:  # noqa: BLE001
            self._record_step("signing pass", False, str(exc))

    def _dream_pass(self) -> None:
        """4.2.30 WS-6: the dream cycle: lint the store and queue extractive pages and exact
        duplicate merges for review (compiler/dream.py). Behind ``compiler.dream`` (on by default);
        it asks no model, applies nothing, and writes only proposal tables in one short
        transaction, so it never holds the writer lock across anything slow."""
        if not self._running:
            return
        try:
            from superlocalmemory.compiler import dream

            for done in dream.maintenance_step(self._db, self._profile_ids()):
                if done.get("set_id"):
                    logger.info("Dream cycle: %s proposals queued for review",
                                done.get("proposals", 0))
            self._record_step("dream cycle", True)
        except Exception as exc:  # noqa: BLE001
            self._record_step("dream cycle", False, str(exc))

    def _slot_pass(self) -> None:
        """4.2.30 truth layer: bind facts to slots, oldest first, behind the
        ``truth.slots`` flag (on by default; truth/slot_pass.py)."""
        if not self._running:
            return
        try:
            from superlocalmemory.core.feature_flags import FeatureFlags
            from superlocalmemory.infra.data_root import canonical_data_root, state_path
            from superlocalmemory.truth.slot_pass import SlotPass

            flags = FeatureFlags(canonical_data_root())
            if not flags.observing("truth.slots"):
                return
            self._slot_job = SlotPass(self._db, flags, state_dir=state_path("backfill"))
            self._slot_job.run()
            self._record_step("slot pass", True)
            if flags.observing("judge.ladder"):
                from superlocalmemory.core import consent_store
                from superlocalmemory.core.judge_tiers import build_ladder
                from superlocalmemory.truth.dispute_pass import DisputePass

                home = canonical_data_root()
                # Hosted Jev only while judge.ladder is on (re-read at every ask);
                # in shadow the ladder is rules and Laya only (D-27, R-41).
                def _consent_ref() -> str | None:
                    # The consent names its provider: if the answer check moved to
                    # another provider since, nothing is sent until the person agrees again.
                    judge = self._judge_supplier() if self._judge_supplier else None
                    provider = getattr(judge, "_provider", None)
                    return consent_store.reference(
                        home, "judge_ladder_hosted",
                        provider=provider if isinstance(provider, str) else None)

                ladder = build_ladder(
                    self._judge_supplier,
                    scorer=self._relation_scorer(),
                    hosted_consent_ref=_consent_ref,
                    hosted_live=lambda: FeatureFlags(home).enabled("judge.ladder"))
                from superlocalmemory.core.receipt_key import load_or_create

                key = load_or_create(home)
                DisputePass(self._db, flags, ladder, hash_key=key).run()
                self._record_step("dispute pass", True)
                from superlocalmemory.truth.backlog_pass import BacklogPass

                BacklogPass(self._db, flags, ladder, hash_key=key).run()  # D-13
                self._record_step("backlog pass", True)
        except Exception as exc:  # noqa: BLE001
            self._record_step("slot pass", False, str(exc))

    def _relation_scorer(self):
        """Tier 0.5 fitted on this store's audit labels, or None (W2; shadow only)."""
        try:
            from superlocalmemory.core.relation_scorer import train

            with self._db.raw_connection() as conn:
                return train(conn)
        except Exception as exc:  # noqa: BLE001 - a scorer that cannot train is absent
            logger.info("Tier 0.5 scorer not trained (%s)", type(exc).__name__)
            return None

    def _project_backfill(self) -> None:
        """Tag a bounded batch of session-end summaries with their project
        (storage/project_backfill.py). Idempotent; a no-op once converged."""
        if not self._running:
            return
        try:
            from superlocalmemory.storage.project_backfill import (
                backfill_session_end_projects,
            )
            report = backfill_session_end_projects(self._db.raw_connection)
            if report.tagged:
                logger.info(
                    "Project backfill: %d session summaries tagged (%s)",
                    report.tagged, "done" if report.finished else "more next cycle",
                )
            self._record_step("project backfill", True)
        except Exception as exc:  # noqa: BLE001
            self._record_step("project backfill", False, str(exc))

    def _graph_projection_pass(self, profile_ids: tuple[str, ...] | None = None) -> None:
        """Rebuild any profile's graph copy that has drifted from the store (#296)."""
        if not self._running:
            return
        try:
            from superlocalmemory.core.backend_orchestrator import get_orchestrator
            from superlocalmemory.core.graph_projection_check import check_graph_projection

            orchestrator = get_orchestrator()
            ok = True
            for profile_id in profile_ids or self._profile_ids():
                report = check_graph_projection(self._db, orchestrator, profile_id, heal=True)
                ok = ok and not report.error
                if report.rebuilt:
                    logger.info("Graph copy check (%s): rebuilt, %s edges", profile_id,
                                report.after)
            self._record_step("graph copy check", ok)
        except Exception as exc:  # noqa: BLE001
            self._record_step("graph copy check", False, str(exc))

    def _initial_vector_compaction(self) -> None:
        """Drop stale vector-store versions without waiting a full interval."""
        if not self._running:
            return
        out = compact_vector_store()
        self._record_step(
            "vector compaction",
            bool(out.get("ok")),
            str(out.get("reason") or ""),
        )

    def _initial_cache_gc(self) -> None:
        """Best-effort one-shot activation-cache GC shortly after boot."""
        if not self._running:
            return
        try:
            deleted = self._db.cleanup_activation_cache()
            if deleted > 0:
                logger.info(
                    "Activation-cache GC (startup): %d expired rows removed",
                    deleted,
                )
        except Exception as exc:
            logger.debug("Startup activation-cache GC skipped: %s", exc)

    def _initial_graph_metrics(self) -> None:
        """One-shot catch-up so an upgrade does not rank on stale metrics."""
        if not self._running:
            return
        try:
            from superlocalmemory.core.graph_metrics import (
                compute_graph_metrics,
                metrics_are_stale,
            )
            for profile_id in self._profile_ids():
                stale, why = metrics_are_stale(self._db, profile_id)
                if not stale:
                    continue
                # In a separate process: on the daemon's interpreter this pass
                # stalled recalls for 5-9 s (core/graph_metrics_process.py).
                report = compute_graph_metrics(self._db, profile_id, isolate=True)
                if report.ok:
                    logger.info(
                        "Graph metrics at startup (%s): %s", why, report.summary(),
                    )
                else:
                    logger.warning("Graph metrics at startup: %s", report.summary())
        except Exception as exc:
            logger.debug("Startup graph metrics skipped: %s", exc)

    def stop(self) -> None:
        """Stop the scheduler. Idempotent."""
        self._running = False
        if self._timer is not None:
            self._timer.cancel()
            self._timer = None
        _vector_timer = getattr(self, "_vector_timer", None)
        if _vector_timer is not None:
            _vector_timer.cancel()
            self._vector_timer = None
        _gc_timer = getattr(self, "_initial_gc_timer", None)
        if _gc_timer is not None:
            _gc_timer.cancel()
            self._initial_gc_timer = None
        _metrics_timer = getattr(self, "_initial_metrics_timer", None)
        if _metrics_timer is not None:
            _metrics_timer.cancel()
            self._initial_metrics_timer = None
        _reclassify_timer = getattr(self, "_initial_reclassify_timer", None)
        if _reclassify_timer is not None:
            _reclassify_timer.cancel()
            self._initial_reclassify_timer = None
        _compact_timer = getattr(self, "_initial_compact_timer", None)
        if _compact_timer is not None:
            _compact_timer.cancel()
            self._initial_compact_timer = None
        _project_timer = getattr(self, "_initial_project_timer", None)
        if _project_timer is not None:
            _project_timer.cancel()
            self._initial_project_timer = None
        _hub_timer = getattr(self, "_initial_hub_timer", None)
        if _hub_timer is not None:
            _hub_timer.cancel()
            self._initial_hub_timer = None
        _coverage_timer = getattr(self, "_initial_coverage_timer", None)
        if _coverage_timer is not None:
            _coverage_timer.cancel()
            self._initial_coverage_timer = None
        _graph_check_timer = getattr(self, "_initial_graph_check_timer", None)
        if _graph_check_timer is not None:
            _graph_check_timer.cancel()
            self._initial_graph_check_timer = None
        _coverage_job = getattr(self, "_coverage_job", None)
        if _coverage_job is not None:  # stops after the memory in progress
            _coverage_job.stop()
        _hub_pass = getattr(self, "_hub_pass", None)
        if _hub_pass is not None:  # stops between batches
            _hub_pass.stop(timeout=0)
        _slot_job = getattr(self, "_slot_job", None)
        if _slot_job is not None:  # stops between batches
            _slot_job.stop()
        logger.info("Maintenance scheduler stopped")

    def _schedule_next(self) -> None:
        """Schedule the next maintenance run."""
        if not self._running:
            return
        self._timer = threading.Timer(self._interval, self._run)
        self._timer.daemon = True
        self._timer.start()

    #: Consecutive failures of one step before it stops being a hiccup.
    _ESCALATE_AFTER = 3

    def _record_step(self, step: str, ok: bool, detail: str = "") -> None:
        """Remember whether a maintenance step worked, and say so when it has
        stopped working."""
        counts = getattr(self, "_step_failures", None)
        if counts is None:
            counts = self._step_failures = {}
        if ok:
            if counts.pop(step, 0):
                logger.info("maintenance: %s is working again", step)
            return
        counts[step] = counts.get(step, 0) + 1
        if counts[step] >= self._ESCALATE_AFTER:
            logger.error(
                "maintenance: %s has failed %d cycles in a row (%s). This is "
                "not a transient failure; the work it does is not being done.",
                step, counts[step], detail or "no detail",
            )
        else:
            logger.warning("maintenance: %s failed (%s)", step, detail or "")

    def failing_steps(self) -> dict[str, int]:
        """Steps that have failed on consecutive cycles, and how many.

        Read by the status surfaces, so an operator can see a persistently
        broken maintenance step instead of having to find it in the log.
        """
        return dict(getattr(self, "_step_failures", {}) or {})

    def _note_step_outcomes(self) -> None:
        """Escalate anything still failing after this cycle's steps."""
        failing = self.failing_steps()
        if failing:
            logger.warning(
                "maintenance: %d step(s) still failing: %s",
                len(failing),
                ", ".join(f"{name} x{count}" for name, count in sorted(failing.items())),
            )

    #: Seconds of moving per maintenance cycle, and rows per chunk. A chunk is one short write
    #: transaction, and the lock is released between chunks, so a save waits for at most one.
    _VECTOR_MOVE_BUDGET_S = 20.0
    _VECTOR_MOVE_CHUNK = 50

    #: A save writes its vectors into ``atomic_facts`` (mirrored to ``fact_vectors``), so it holds them twice
    #: until the mover takes it. The maintenance cycle is hours apart; this tick is a minute apart and short.
    _VECTOR_TICK_S = 60.0
    _VECTOR_TICK_BUDGET_S = 2.0

    def _schedule_vector_tick(self) -> None:
        self._vector_timer = threading.Timer(self._VECTOR_TICK_S, self._vector_tick)
        self._vector_timer.daemon = True
        self._vector_timer.start()

    def _vector_tick(self) -> None:
        if not self._running:
            return
        try:
            self._vector_move_pass(self._VECTOR_TICK_BUDGET_S)
            self._incremental_vacuum_pass()
        finally:
            if self._running:
                self._schedule_vector_tick()

    def _vector_move_pass(self, budget_s: float | None = None) -> None:
        """Move the vectors out of ``atomic_facts`` into ``fact_vectors``, a few chunks per cycle (WP-8).

        Idempotent: with nothing left to move it is one cheap query. Stands down when the person has
        restored the vectors for a downgrade (the hold file), when ``storage.vector_move`` is false in
        config.json, or when ``SLM_FACT_VECTORS_MOVE=0``. A failure is recorded like any other step.
        """
        import os
        import time
        from contextlib import closing
        from pathlib import Path

        from superlocalmemory.core.config import config_flag
        from superlocalmemory.storage import fact_vectors_move as mv
        from superlocalmemory.storage.read_only import open_read_only

        try:
            if (os.environ.get("SLM_FACT_VECTORS_MOVE", "").strip() == "0"
                    or config_flag("storage", "vector_move", True) is False):
                return
            if mv.held(Path(self._db.db_path).parent):
                return
            # Looked at without the writer lock: most ticks find nothing to move, and a save must not wait
            # for that answer. Each chunk asks again inside its own transaction.
            with closing(open_read_only(self._db.db_path)) as reader:
                if not mv.ready(reader) or mv.is_complete(reader) or mv.reindex_active(reader):
                    self._record_step("vector move", True)
                    return
            with self._db.raw_connection() as conn:
                mv.ensure_guards(conn)
            deadline = time.monotonic() + (self._VECTOR_MOVE_BUDGET_S if budget_s is None else budget_s)
            cursor, moved = "", 0
            while time.monotonic() < deadline and self._running:
                with self._db.raw_connection() as conn:
                    if mv.reindex_active(conn):  # a model switch started: the vectors stay where they are
                        break
                    result = mv.move_chunk(conn, after=cursor, limit=self._VECTOR_MOVE_CHUNK)
                if result.cursor is None:
                    break
                moved, cursor = moved + result.facts, result.cursor
                time.sleep(0.01)
            if moved:
                logger.info("vector move: %d memories' vectors moved to fact_vectors this cycle", moved)
            self._record_step("vector move", True)
        except Exception as exc:  # noqa: BLE001
            self._record_step("vector move", False, str(exc))

    #: Seconds one cycle spends removing redundant lineage from a store written at ``full``.
    _LINEAGE_CLEANUP_BUDGET_S = 20.0

    def _lineage_cleanup_pass(self) -> None:
        """Remove lineage rows that are derived on demand, a slice per cycle (plan 4.2.37, 2.4).

        Only at ``diagnostics.level = standard``, only rows derivation reproduces exactly, never fact rows. One
        pass over the table per daemon life: nothing new of this kind is written at ``standard``.
        ``SLM_LINEAGE_CLEANUP=0`` turns it off.
        """
        try:
            from superlocalmemory.core import lineage_cleanup

            if not lineage_cleanup.enabled() or getattr(self, "_lineage_cleaned", False):
                return
            if not hasattr(self, "_lineage_cursor"):
                self._lineage_cursor: dict[str, int] = {}
            report = lineage_cleanup.cleanup(
                self._db, budget_s=self._LINEAGE_CLEANUP_BUDGET_S,
                after=self._lineage_cursor, should_stop=lambda: not self._running)
            self._lineage_cleaned = report.done and not report.skipped_reason
            self._record_step("lineage cleanup", True)
        except Exception as exc:  # noqa: BLE001
            self._record_step("lineage cleanup", False, str(exc))

    #: Free pages handed back to the disk per maintenance cycle once a store has had its one-time rewrite.
    _INCREMENTAL_VACUUM_PAGES = 512

    def _incremental_vacuum_pass(self) -> None:
        """Return free pages to the disk a few at a time (WP-7). Does nothing until ``slm db vacuum`` has put
        the store in incremental mode, and nothing while a model switch is building a new space."""
        try:
            from superlocalmemory.storage import compaction, vector_parity

            with self._db.raw_connection() as conn:
                if not vector_parity.reindex_in_progress(conn):
                    freed = compaction.incremental_vacuum(conn, self._INCREMENTAL_VACUUM_PAGES)
                    if freed:
                        logger.info("incremental vacuum: %d free pages returned to the disk", freed)
            self._record_step("incremental vacuum", True)
        except Exception as exc:  # noqa: BLE001
            self._record_step("incremental vacuum", False, str(exc))

    def _diagnostics_retention_pass(self) -> None:
        """Bookkeeping that ``diagnostics.level`` bounds: old tool-event text, old undo rows.

        Each step reads this store's own setting, so ``full`` leaves everything
        and a failure in one step never stops the next (it is recorded, and
        escalates like every other step when it keeps failing).
        """
        try:
            from superlocalmemory.storage.tool_events_slim import (
                slim_tool_events_for_db,
            )
            slim_tool_events_for_db(self._db)
            self._record_step("tool event slimming", True)
        except Exception as exc:  # noqa: BLE001
            self._record_step("tool event slimming", False, str(exc))
        # Repair undo rows older than diagnostics.undo_expiry_days (0 = never; full keeps
        # 90). One recorded step per store, each under the daemon's single-writer lock,
        # one run per transaction.
        from superlocalmemory.storage import entity_link_repair_apply, integrity_receipts

        for step, expire in (("entity undo expiry", entity_link_repair_apply.expire_undo),
                             ("integrity undo expiry", integrity_receipts.expire_undo)):
            try:
                from superlocalmemory.core.config import diagnostics_for_db

                days = diagnostics_for_db(self._db).undo_expiry_days
                if days > 0:
                    with self._db.raw_connection() as conn:
                        removed = expire(conn, days)
                    if removed:
                        logger.info("%s: deleted %d undo rows", step, removed)
                self._record_step(step, True)
            except Exception as exc:  # noqa: BLE001
                self._record_step(step, False, str(exc))

    def _run(self) -> None:
        """Execute maintenance + auto-backup check, then schedule next run."""
        if not self._running:
            return
        # v3.8.2 self-heal: bounded NULL-embedding backfill runs every cycle
        # INDEPENDENTLY of forgetting.enabled and across ALL profiles — a fact
        # stored while the embedder was down must become queryable again without
        # the user touching anything. Idempotent + bounded (200/pass) so it
        # converges quietly and is a no-op once coverage is complete.
        if self._embedder is not None:
            try:
                from superlocalmemory.storage.embedding_migrator import (
                    backfill_missing_embeddings,
                )
                r = backfill_missing_embeddings(
                    self._config, self._db, self._embedder,
                    limit=50, all_profiles=True,
                )
                if r.get("embedded"):
                    logger.info(
                        "Self-heal backfill: %d embedded, %d remaining",
                        r["embedded"], r["remaining_null"],
                    )
            except Exception as exc:
                logger.debug("Self-heal backfill skipped: %s", exc)
            # Bounded per cycle: a new embedding space or probe version
            # converges over a few cycles instead of holding the write lock.
            self._hub_baseline_pass(max_batches=20)

        # Once per cycle, not per profile: there is one embeddings table.
        # Also before the per-profile Langevin/Ollama work — on a real store
        # that work ran for 11+ minutes and compact never started.
        out = compact_vector_store()
        self._record_step(
            "vector compaction",
            bool(out.get("ok")),
            str(out.get("reason") or ""),
        )

        for profile_id in self._profile_ids():
            # Before pruning: pruning queues re-projections, and a check that
            # finds the queue busy waits for the next cycle.
            self._graph_projection_pass((profile_id,))
            if self._config.forgetting.enabled:
                try:
                    from superlocalmemory.core.maintenance import run_maintenance
                    counts = run_maintenance(self._db, self._config, profile_id)
                    logger.info(
                        "Scheduled maintenance complete for %s: %s",
                        profile_id,
                        counts,
                    )
                except Exception as exc:
                    logger.warning(
                        "Scheduled maintenance failed for %s: %s",
                        profile_id,
                        exc,
                    )

            # V3.4.11: Graph pruning (remove orphan edges)
            # v3.8.4-G: thread GraphPruningConfig params so dashboard changes
            # persist and take effect without a daemon restart.
            try:
                from superlocalmemory.core.graph_pruner import prune_graph
                gp = self._config.graph_pruning
                if not gp.enabled:
                    logger.debug(
                        "Graph pruning disabled by config for %s — skipping",
                        profile_id,
                    )
                else:
                    # Fix A: pass DatabaseManager directly → writes serialised through _lock
                    prune_stats = prune_graph(
                        self._db,
                        profile_id,
                        max_degree=gp.max_degree_per_node,
                        min_edge_weight=gp.min_edge_weight,
                    )
                    removed = prune_stats["total_before"] - prune_stats["total_after"]
                    if removed > 0:
                        logger.info(
                            "Graph pruning for %s: %d edges removed", profile_id, removed
                        )
            except AttributeError:
                # Older SLMConfig without graph_pruning field (upgrade safety)
                from superlocalmemory.core.graph_pruner import prune_graph
                prune_stats = prune_graph(self._db, profile_id)
                removed = prune_stats["total_before"] - prune_stats["total_after"]
                if removed > 0:
                    logger.info("Graph pruning for %s: %d edges removed", profile_id, removed)
            except Exception as exc:
                logger.debug("Graph pruning skipped for %s: %s", profile_id, exc)

            # Pruning the graph orphans the lineage of every edge it removed,
            # and nothing had ever deleted from that table — on a real store it
            # had grown to 39% rows describing edges that no longer existed.
            # This runs immediately after so the rows the pass just orphaned are
            # collected in the same pass.
            try:
                from superlocalmemory.storage.lineage_retention import (
                    prune_orphan_lineage,
                )
                report = prune_orphan_lineage(self._db, profile_id=profile_id)
                if report.total:
                    logger.info(
                        "Lineage retention for %s: %d row(s) removed (%s)",
                        profile_id, report.total, report.deleted,
                    )
            except Exception as exc:
                logger.debug("Lineage retention skipped for %s: %s", profile_id, exc)

            # Structural metrics. Recall multiplies a candidate's activation by
            # its PageRank at every hop and biases it toward its query seeds'
            # communities, and both numbers live in fact_importance -- so a
            # memory missing from that table is found by the walk and then
            # ranked as though it had no position in the graph.
            #
            # Nothing scheduled this. It ran only when a consolidation happened
            # to fire or someone called the HTTP endpoint by hand, and on the
            # author's store that meant one run in nine days: 1,036 of 4,034
            # visible memories had no score and no community, and the newest
            # four days of memories had none at all. This runs after pruning so
            # it describes the graph that pruning left behind.
            try:
                from superlocalmemory.core.graph_metrics import (
                    compute_graph_metrics,
                    metrics_are_stale,
                )
                stale, why = metrics_are_stale(self._db, profile_id)
                if stale:
                    backend = None
                    try:
                        from superlocalmemory.core.backend_orchestrator import (
                            get_orchestrator,
                        )
                        orchestrator = get_orchestrator()
                        if orchestrator is not None:
                            backend = orchestrator.get_graph_backend()
                    except Exception:  # noqa: BLE001 -- in-process is the default anyway
                        backend = None
                    report = compute_graph_metrics(
                        self._db, profile_id, backend=backend,
                        isolate=True,  # in a separate process unless a projection computes it
                    )
                    if report.ok:
                        logger.info("Graph metrics (%s): %s", why, report.summary())
                    else:
                        logger.warning("Graph metrics: %s", report.summary())
                else:
                    logger.debug("Graph metrics up to date for %s", profile_id)
                self._record_step("graph metrics", True)
            except Exception as exc:  # noqa: BLE001
                self._record_step("graph metrics", False, str(exc))

            # Lifecycle evaluation must cover every stored profile, not only
            # whichever profile was active when the engine started.
            try:
                from superlocalmemory.core.tier_manager import evaluate_tiers
                stats = evaluate_tiers(self._db, profile_id)
                demoted = stats["demoted_to_warm"] + stats["demoted_to_cold"] + stats["demoted_to_archive"]
                if demoted > 0:
                    logger.info("Tier evaluation for %s: %d facts demoted", profile_id, demoted)
            except Exception as exc:
                logger.debug("Tier evaluation skipped for %s: %s", profile_id, exc)

            # v3.6.6 F-5: Daily core-block recompile with hygiene.
            try:
                from superlocalmemory.core.block_hygiene import _recompile_core_blocks
                _recompile_core_blocks(self._db, self._config, profile_id)
            except Exception as exc:
                logger.debug("Core-block recompile skipped for %s: %s", profile_id, exc)

        # Re-read what is filed as a plan. The one-time pass runs as a
        # migration; the rule it uses keeps getting sharper, and a completed
        # migration is never replayed — so without this the store drifts
        # further from the rule with every release and nothing repairs it. The
        # pass is a pure function of the text and idempotent, so this is a no-op
        # once the store has converged.
        #
        # Once per cycle, not once per profile: it reads the whole table in one
        # sweep with no profile predicate, so running it per profile did the
        # identical global work N times over and took the write lock N times to
        # do it. It also takes and releases that lock per batch, so a memory
        # being saved waits for one batch rather than the whole sweep.
        #
        # An earlier version reached for `_conn` and then `.connection`, and the
        # database manager has neither, so the guard was always False and this
        # had never run once -- the store drifted further from the rule with
        # every release while a block that looks like it repairs that sat here
        # doing nothing.
        try:
            from superlocalmemory.storage.migrations import (
                M048_upcoming_holds_only_what_is_upcoming as _reclassify,
            )
            _reclassify.apply(open_connection=self._db.raw_connection)
            self._record_step("re-reading plans", True)
        except Exception as exc:  # noqa: BLE001
            self._record_step("re-reading plans", False, str(exc))

        # #150: once per cycle, all profiles in one sweep (each row stays in
        # its own profile); batched, so the write lock is held per batch.
        self._project_backfill()
        self._coverage_pass()
        self._trust_pass()  # classes first: the slot pass reads them (M-15)
        self._signing_pass()
        self._slot_pass()
        self._cue_pass()
        self._dream_pass()  # last: it reads what the passes above settled

        # Anything that has failed on several cycles running is not a blip.
        # Every step here logs and continues, which is right -- one broken step
        # must not stop the rest -- but it meant a step that had been failing
        # for a week looked exactly like one that had just hiccupped, and the
        # daemon still reported itself healthy throughout.
        self._note_step_outcomes()

        # Retention. Three tables had a pruner each, written and wired
        # separately; the fourth unbounded table was found by reading a
        # disk-usage report and the fifth by reading the fourth. The policy for
        # every append-shaped table now lives in one registry and this enforces
        # all of them, so a table added without a policy is something the test
        # suite can see rather than something a person has to remember.
        #
        # Once per cycle, not per profile: every rule is keyed either on a row's
        # own age or on whether its referent still exists, and neither is
        # profile-scoped. Placed after the per-profile work so it sweeps rows
        # that pass orphaned -- pruning the graph and demoting tiers is what
        # leaves a lineage or temporal row without a referent.
        # In pieces, each taking and releasing the write lock. Entering
        # ``raw_connection`` is what takes that lock, so entering it once for
        # the whole sweep held it for the whole sweep: measured at 1,480 ms and
        # 123,888 rows on a 1 GB store, which is most of the budget a save is
        # allowed, spent waiting.
        try:
            from superlocalmemory.core.bgworker.jobs import retention

            removed = retention.sweep(self._db)
            if removed:
                logger.info(
                    "Retention: %s",
                    ", ".join(
                        f"{table} -{count}" for table, count in sorted(removed.items())
                    ),
                )
            self._record_step("retention", True)
        except Exception as exc:  # noqa: BLE001
            self._record_step("retention", False, str(exc))

        self._diagnostics_retention_pass()
        self._vector_move_pass()
        self._lineage_cleanup_pass()
        self._incremental_vacuum_pass()

        # V3.4.10: Check if auto-backup is due
        try:
            from superlocalmemory.infra.backup import BackupManager
            manager = BackupManager(db_path=self._db.db_path)
            filename = manager.check_and_backup()
            if filename:
                logger.info("Auto-backup created: %s", filename)
                self._sync_cloud_destinations(manager)
        except Exception as exc:
            logger.debug("Auto-backup check skipped: %s", exc)

        try:
            from superlocalmemory.cli.pending_store import cleanup_stale
            stats = cleanup_stale()
            if stats["total"] > 0:
                logger.info("Pending cleanup: %s", stats)
        except Exception as exc:
            logger.debug("Pending cleanup skipped: %s", exc)

        # v3.8.5: GC the spreading-activation result cache. Neither cleanup path
        # was ever wired in, so activation_cache grew without bound (observed
        # 83k expired rows, oldest ~3.5 months). Batched + DB-wide (expiry is
        # not profile-scoped), so it runs once per cycle rather than per profile.
        try:
            deleted = self._db.cleanup_activation_cache()
            if deleted > 0:
                logger.info("Activation-cache GC: %d expired rows removed", deleted)
        except Exception as exc:
            logger.debug("Activation-cache GC skipped: %s", exc)

        self._schedule_next()

    def _profile_ids(self) -> tuple[str, ...]:
        """Return every persisted profile with a deterministic fallback."""
        try:
            rows = self._db.execute(
                "SELECT profile_id FROM profiles ORDER BY profile_id",
                (),
            )
            profiles = tuple(
                dict.fromkeys(str(row["profile_id"]) for row in rows if row["profile_id"])
            )
            if profiles:
                return profiles
        except Exception as exc:
            logger.debug("Profile enumeration failed: %s", exc)
        return (self._profile_id,)

    def _sync_cloud_destinations(self, manager: object) -> None:
        """Push latest backup to configured cloud destinations."""
        try:
            from superlocalmemory.infra.cloud_backup import sync_all_destinations
            sync_all_destinations(self._db.db_path)
        except ImportError:
            pass  # cloud_backup module not available yet
        except Exception as exc:
            logger.warning("Cloud sync failed (non-critical): %s", exc)

    def __del__(self) -> None:
        try:
            self.stop()
        except Exception:
            pass
