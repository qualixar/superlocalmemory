# Copyright (c) 2026 Varun Pratap Bhardwaj / Qualixar
# Licensed under AGPL-3.0-or-later - see LICENSE file
# Part of SuperLocalMemory V3 | https://qualixar.com | https://varunpratap.com

"""SuperLocalMemory V3 — Background Math Maintenance.

Periodic batch processing for mathematical layers:
1. Langevin batch_step on all active facts (self-organization)
   1a. Backfill: seed uninitialized facts with metadata-aware positions (B+C)
2. Sheaf batch consistency check on recent facts
3. Fisher adaptive temperature recalculation

Frequency: every 6-24h or after 100 stores.
~100 Langevin steps to stationarity.

Part of Qualixar | Author: Varun Pratap Bhardwaj
License: AGPL-3.0-or-later
"""
from __future__ import annotations

import logging
from datetime import UTC, datetime, timedelta
from typing import TYPE_CHECKING

from superlocalmemory.core.langevin_tier import (  # noqa: F401 - re-exported
    _LANGEVIN_DIM,
    _MAX_NORM,
    _age_days,
    _anchor_to_retention,
    _compute_equilibrium_radius,
    _direction_seed,
    _langevin_pass,
    _retention_radius,
    _seed_langevin_position,
    langevin_lifecycle,
)
from superlocalmemory.storage import fact_vectors as _fv

if TYPE_CHECKING:
    from superlocalmemory.core.config import SLMConfig
    from superlocalmemory.storage.database import DatabaseManager

logger = logging.getLogger(__name__)


class _ConsolidationDisabled(Exception):
    """Internal signal: consolidation is switched off, so skip its block.

    A private exception rather than restructuring the surrounding try/except:
    the block's job is to keep one optional maintenance step from taking the
    whole pass down with it, and that guarantee should not be weakened to
    express "deliberately skipped". Caught immediately below, never propagated.
    """

# Backfill constants
_BACKFILL_BURN_IN_STEPS = 50  # retained for compatibility; no longer applied
                              # at seed time -- see _seed_langevin_position

# ELC zone vocabulary: EbbinghausCurve returns 'archive'/'forgotten' but
# atomic_facts.lifecycle CHECK only allows 'active|warm|cold|archived'.
# Remap at write boundary so ELC never triggers IntegrityError.
_VALID_LIFECYCLE_ZONES: frozenset[str] = frozenset({"active", "warm", "cold", "archived"})
_ELC_ZONE_REMAP: dict[str, str] = {"archive": "archived", "forgotten": "archived"}


def _persist_lifecycle(
    db: object,
    profile_id: str,
    updates: "list[tuple[str, str, object]]",
) -> int:
    """Write a computed tier to the authority AND the mirror, together.

    WHY THIS EXISTS. Every lifecycle write in this module used to be
    ``db.update_fact(fact_id, {"lifecycle": ...})`` -- the mirror only.
    ``fact_retention.lifecycle_zone`` is the authority, and
    ``reconcile_profile_lifecycle`` runs later in the SAME maintenance tick and
    syncs authority -> mirror. So the pass computed a tier, wrote it to the
    losing column, and reconcile faithfully threw it away. Observed on a real
    store: the backfill moved ``active`` from 111 to 2,631, and one tick later
    it was 111 again.

    ``set_fact_lifecycle_zone`` writes both in one transaction and handles the
    spelling difference -- ``atomic_facts`` says ``archived``,
    ``fact_retention`` says ``archive``.

    ``updates`` is ``(fact_id, lifecycle, position_or_None)``. The position has
    no mirror, so it still goes through ``update_fact``; without it the backfill
    would recompute the same facts on every pass and never converge.

    Returns the number of facts whose tier was written.
    """
    if not updates:
        return 0
    from superlocalmemory.core.lifecycle_state import set_fact_lifecycle_zone

    # A chunk at a time, each one short transaction. The callers hand this tens of thousands of facts per
    # pass: one transaction and one connection per fact took 194 s of a 288 s pass on a 55k-fact store, and a
    # single IN-list of every fact of a zone fails where SQLite allows few variables (the pass logs a
    # warning and the tiers are silently not written).
    written = 0
    for start in range(0, len(updates), _PERSIST_CHUNK):
        chunk = updates[start:start + _PERSIST_CHUNK]
        positions = [(fact_id, position) for fact_id, _lifecycle, position in chunk if position is not None]
        if positions:
            _write_positions(db, positions)
        by_zone: dict[str, list[str]] = {}
        for fact_id, lifecycle, _position in chunk:
            by_zone.setdefault(str(lifecycle), []).append(fact_id)
        for zone, fact_ids in by_zone.items():
            try:
                written += set_fact_lifecycle_zone(
                    db, fact_ids, zone, profile_id=profile_id,
                )
            except Exception as exc:  # noqa: BLE001 -- maintenance is best-effort
                logger.warning("lifecycle persist failed for %s: %s", zone, exc)
    return written


#: Facts written per transaction by ``_persist_lifecycle``.
_PERSIST_CHUNK = 500


def _write_positions(db: object, positions: "list[tuple[str, object]]") -> None:
    """Many Langevin positions in a few transactions; one ``update_fact`` each on a store without the batch
    method (the small test doubles)."""
    batch = getattr(db, "update_langevin_positions", None)
    if callable(batch):
        batch(positions)
        return
    for fact_id, position in positions:
        db.update_fact(fact_id, {"langevin_position": position})


def close_stale_sessions(
    db: DatabaseManager,
    profile_id: str = "default",
    *,
    idle_hours: float = 24.0,
    max_per_pass: int = 50,
) -> int:
    """Close application sessions idle longer than ``idle_hours``.

    Nothing auto-calls ``close_session`` except the MCP tool — un-closed
    sessions never get temporal summaries. This maintenance pass finds
    sessions whose newest fact is older than the idle window and closes
    them via ``run_close_session``.

    Properties:
      - Idempotent: already-summarised sessions are skipped (no double write).
      - Bounded: at most ``max_per_pass`` sessions closed per call.
      - Only sessions with entity-linked facts (summarisable) are selected.

    Returns:
        Number of sessions successfully summarised in this pass.
    """
    if idle_hours <= 0 or max_per_pass <= 0:
        return 0

    from superlocalmemory.core.store_pipeline import run_close_session

    cutoff = (datetime.now(UTC) - timedelta(hours=float(idle_hours))).isoformat()
    # Over-fetch slightly so already-closed rows in the window do not starve
    # the bounded close budget.
    fetch_limit = max(int(max_per_pass) * 3, int(max_per_pass))
    try:
        rows = db.execute(
            """
            SELECT session_id, MAX(created_at) AS last_at
              FROM atomic_facts
             WHERE profile_id = ?
               AND session_id IS NOT NULL
               AND session_id != ''
               AND canonical_entities_json IS NOT NULL
               AND canonical_entities_json != '[]'
             GROUP BY session_id
            HAVING MAX(created_at) < ?
             ORDER BY last_at ASC
             LIMIT ?
            """,
            (profile_id, cutoff, fetch_limit),
        )
    except Exception as exc:  # pragma: no cover — defensive
        logger.debug("stale session query failed: %s", exc)
        return 0

    closed = 0
    for row in rows:
        if closed >= int(max_per_pass):
            break
        d = dict(row)
        sid = str(d.get("session_id") or "")
        if not sid:
            continue
        try:  # an already summarised session returns 0 and is not counted
            n = run_close_session(sid, profile_id, db=db)
        except Exception as exc:
            logger.warning("stale session close failed for %s: %s", sid, exc)
            continue
        if n > 0:
            closed += 1
    if closed:
        logger.info(
            "Closed %d stale session(s) (idle > %.1fh, profile=%s)",
            closed, idle_hours, profile_id,
        )
    return closed


def run_maintenance(
    db: DatabaseManager,
    config: SLMConfig,
    profile_id: str = "default",
    embedder: object | None = None,
) -> dict[str, int]:
    """Run background maintenance on mathematical layers.

    Args:
        db: Database manager.
        config: Full SLM configuration.
        profile_id: Scope to this profile.
        embedder: Optional embedder for self-healing NULL-embedding backfill.
            When provided and NULL embeddings exist, up to 100 facts are
            embedded per maintenance pass so the DB converges over time.
            Pass ``None`` (default) to skip the backfill — existing callers
            are unaffected.

    Returns:
        Dict of counts: langevin_updated, sheaf_checked, etc.
    """
    counts: dict[str, int] = {
        "langevin_backfilled": 0,
        "langevin_updated": 0,
        "fisher_coupled": 0,
        "fisher_posterior_updated": 0,       # P1-9: Fisher bayesian_update on access
        "ebbinghaus_coupled": 0,             # Phase 5: Ebbinghaus-Langevin coupling
        "sheaf_checked": 0,
        "entity_summaries_consolidated": 0,  # V3.4.40
        "orphan_metadata_gc": 0,             # v3.6.4 (P1-3)
        "expansion_backfilled": 0,           # T3b
        "embeddings_backfilled": 0,          # v3.8.x NULL-embedding self-heal
        "stale_sessions_closed": 0,          # v4: orphaned application sessions
    }

    # Close idle application sessions so temporal summaries exist even when
    # clients never call close_session. Bounded + idempotent; fail-soft.
    try:
        idle_hours = float(getattr(config, "session_idle_close_hours", 24.0) or 24.0)
        max_close = int(getattr(config, "session_idle_close_max_per_pass", 50) or 50)
        counts["stale_sessions_closed"] = close_stale_sessions(
            db,
            profile_id,
            idle_hours=idle_hours,
            max_per_pass=max_close,
        )
    except Exception as exc:  # pragma: no cover — defensive
        logger.debug("stale session close skipped: %s", exc)

    # P1-3 (embeddings-vector-02): sweep orphaned embedding_metadata left by
    # any FK-off delete path, so the semantic channel never maps to dead facts.
    # Runs before the early-return so it sweeps even for empty profiles.
    try:
        counts["orphan_metadata_gc"] = db.gc_orphaned_embedding_metadata()
    except Exception as exc:  # pragma: no cover - defensive
        logger.debug("orphan metadata GC skipped: %s", exc)
    # 4.1.22: ...and the vectors that sweep (and every fact delete) leaves with
    # no reference. They cannot be results but still take nearest-neighbour slots.
    from superlocalmemory.storage.vector_residue import sweep_unreferenced_vectors
    counts["unreferenced_vectors_gc"] = sweep_unreferenced_vectors(db.db_path)
    try:  # deleted words leave the keyword index at once from now on
        from superlocalmemory.storage.fts_residue import ensure_secure_delete
        ensure_secure_delete(db)
    except Exception as exc:  # pragma: no cover - defensive
        logger.debug("keyword index secure delete skipped: %s", exc)

    # v3.8.x: self-healing NULL-embedding backfill.  Facts stored while the
    # embedder was unavailable end up with NULL embedding and are invisible to
    # semantic recall.  When an embedder is available, embed up to 100 facts
    # per maintenance pass so the DB converges without blocking the caller.
    if embedder is not None:
        try:
            from superlocalmemory.storage.embedding_migrator import (
                backfill_missing_embeddings,
            )

            # Guard: skip entirely when nothing needs backfilling.
            null_rows = db.execute(
                "SELECT count(*) AS c FROM atomic_facts "
                f"WHERE {_fv.col_expr(db, 'embedding')} IS NULL AND profile_id = ?",
                (profile_id,),
            )
            null_count = int(null_rows[0]["c"]) if null_rows else 0
            if null_count > 0:
                result = backfill_missing_embeddings(
                    config,
                    db,
                    embedder,
                    batch_size=50,
                    limit=100,
                )
                counts["embeddings_backfilled"] = result["embedded"]
                if result["embedded"] > 0:
                    logger.info(
                        "Maintenance embedding backfill: %d facts embedded, "
                        "%d remaining.",
                        result["embedded"],
                        result["remaining_null"],
                    )
        except Exception as exc:
            logger.debug("embedding backfill skipped during maintenance: %s", exc)

    # The per-memory stages (core/maintenance_stages), a page of memories at a time:
    # loading every memory for them took the daemon from 1.6 GB to 6-9 GB.
    from superlocalmemory.core import maintenance_facts
    from superlocalmemory.core.maintenance_stages import FactStages

    stages = None
    for facts in maintenance_facts.fact_pages(db, profile_id):
        if not facts:
            continue
        stages = stages or FactStages(db, config, profile_id, counts)
        stages.run_page(facts)
    if stages is None:
        return counts  # no visible memory: nothing below has work either
    stages.finish()

    # 3. V3.4.40: Entity summary consolidation
    # Re-bound any entity_profiles whose knowledge_summary exceeded the cap
    # (e.g. created before V3.4.40, or via a code path that bypassed the
    # bounded _build_summary). Truncates in-place — keeps entity identity,
    # drops bloat. Future writes go through ObservationBuilder.SUMMARY_*
    # bounds and stay clean.
    try:
        from superlocalmemory.compiler import versions

        with versions.atomic(db):
            # The full text is kept as a version before it is cut (WS-6).
            versions.keep_previous(
                db, "entity_profile", {"profile_id": profile_id},
                where="LENGTH(knowledge_summary) > 2048")
            db.execute(
                """
                UPDATE entity_profiles
                   SET knowledge_summary = SUBSTR(knowledge_summary, 1, 2047) || '…',
                       last_updated = datetime('now')
                 WHERE LENGTH(knowledge_summary) > 2048
                   AND profile_id = ?
                """,
                (profile_id,),
            )
        # SQLite doesn't return rowcount via execute() wrapper consistently.
        # Re-count instead — fast on the small subset.
        rows = db.execute(
            "SELECT COUNT(*) AS c FROM entity_profiles "
            "WHERE LENGTH(knowledge_summary) > 2048 AND profile_id = ?",
            (profile_id,),
        )
        # If any remain >2048 after the UPDATE, log it. Otherwise count
        # how many were truncated by diffing against the prior pass.
        # (Best-effort; non-fatal.)
        if rows:
            remaining = dict(rows[0]).get("c", 0)
            counts["entity_summaries_consolidated"] = max(
                0, counts.get("entity_summaries_consolidated", 0)
            ) - remaining
    except Exception as exc:
        logger.warning("Entity summary consolidation failed: %s", exc)

    # 4. Fact consolidation (v3.8.4 concurrency-safe path via DatabaseManager).
    # Groups warm/cold atomic facts that share an entity and writes ONE
    # DISPLAY summary per cluster into consolidated_summaries, with provenance
    # in fact_consolidations. It does not write to atomic_facts and does not
    # archive the source facts — until 4.0.10 it did both, which put 1,195
    # model-written rows into the retrieval corpus and left 528 genuine
    # memories archived out of normal recall.
    #
    # Uses the DatabaseManager path so LLM calls happen OUTSIDE the write lock:
    #   - Discover clusters in a short memory_read() (no write lock held).
    #   - Generate summary OUTSIDE any lock (Ollama/Cloud may take 30s).
    #   - Write per-cluster inside a short memory_write() (lock held for SQL only).
    #
    # NOT on the recall/store hot path.  Runs as part of background maintenance.
    counts["facts_consolidated"] = 0
    try:
        from superlocalmemory.core.fact_consolidator import consolidate_facts

        # The documented off-switch has to actually switch something off.
        # ConsolidationConfig.enabled has existed since Phase 5 and this call
        # site never read it, so a user who ran `slm config` to turn
        # consolidation off got consolidation anyway — for four months, on
        # every maintenance pass. -2 is a third distinguishable value, kept
        # apart from 0 (nothing to merge) and -1 (the step failed), so a
        # deliberately disabled step is never mistaken for either.
        _consolidation = getattr(config, "consolidation", None)
        if _consolidation is not None and not getattr(_consolidation, "enabled", True):
            counts["facts_consolidated"] = -2
            logger.debug("Fact consolidation disabled by configuration")
            raise _ConsolidationDisabled

        fc_stats = consolidate_facts(
            db,
            profile_id=profile_id,
            # Read from ConsolidationConfig, with the old SLMConfig-level name
            # as the fallback. `getattr(config, "max_consolidation_clusters")`
            # alone never resolved — SLMConfig has no such attribute — so the
            # default was the only value this had ever used.
            max_clusters=int(
                getattr(_consolidation, "max_consolidation_clusters", None)
                or getattr(config, "max_consolidation_clusters", None)
                or 20
            ),
            dry_run=False,
            config=config,
        )
        counts["facts_consolidated"] = fc_stats.get("consolidated", 0)
        if fc_stats.get("consolidated", 0) > 0:
            logger.info(
                "Fact consolidation: %d display summaries over %d facts "
                "(%d clusters refused)",
                fc_stats.get("consolidated", 0),
                fc_stats.get("facts_summarized", 0),
                fc_stats.get("rejected", 0),
            )
    except _ConsolidationDisabled:
        pass
    except Exception as exc:
        # WARNING, not debug, and a distinguishable count. Leaving this at debug
        # with facts_consolidated=0 made a failing consolidation report exactly
        # the same numbers as a healthy run with nothing to merge, so a step that
        # never worked would look like a step with no work to do — and nobody
        # would ever see it in normal logs.
        counts["facts_consolidated"] = -1
        logger.warning(
            "Fact consolidation FAILED during maintenance (reported as -1, "
            "which is distinct from 0 = nothing to merge): %s", exc,
        )

    # 5. Code↔memory bridge (4.0.7).
    # Resolves code entity mentions in new facts against the code graph and
    # stores the links, plus derived enrichment text, in code_graph.db.
    #
    # RUNS HERE, NOT ON THE WRITE PATH. The bridge was authored to fire from
    # BridgeEventListeners.on_memory_stored, and EventBus._notify_listeners
    # dispatches synchronously on the emitting thread — which would have put
    # entity resolution and enrichment inside every remember. The owner's
    # constraint for 4.0.7 is that remember/recall timing must not move, so the
    # memory-stored subscription is gone and the work happens in this pass.
    # tests/test_code_graph/test_bridge_off_write_path.py fails if it comes back.
    #
    # Writes only code_graph.db, which no recall path opens, so this step cannot
    # affect recall latency or results. Hebbian edges are the one exception and
    # are NOT run here — they land in association_edges, which spreading
    # activation reads; they are generated on explicit request instead.
    counts["bridge_links"] = 0
    counts["bridge_enriched"] = 0
    try:
        from superlocalmemory.code_graph.config import CodeGraphConfig

        cg_cfg = CodeGraphConfig.load()
        if cg_cfg.enabled and cg_cfg.bridge_enabled:
            from superlocalmemory.code_graph.bridge.maintenance import run_bridge_pass
            from superlocalmemory.code_graph.database import CodeGraphDatabase

            cg_path = cg_cfg.get_db_path()
            if cg_path.exists():
                bridge_stats = run_bridge_pass(
                    db, CodeGraphDatabase(cg_path), profile_id,
                )
                counts["bridge_links"] = bridge_stats.get("links_created", 0)
                counts["bridge_enriched"] = bridge_stats.get("enriched", 0)
    except Exception as exc:
            # -1 rather than 0, for the same reason fact consolidation uses it:
            # a step that never worked must not report the same numbers as a
            # healthy step with no work to do.
            counts["bridge_links"] = -1
            logger.warning(
                "Code bridge pass FAILED during maintenance (reported as -1, "
                "which is distinct from 0 = nothing to link): %s", exc,
            )

    logger.info(
        "Maintenance complete: %d backfilled, %d Langevin, %d Fisher-coupled, "
        "%d Sheaf, %d entity-summaries, %d facts-consolidated, %d code-links",
        counts["langevin_backfilled"], counts["langevin_updated"],
        counts["fisher_coupled"], counts["sheaf_checked"],
        counts["entity_summaries_consolidated"],
        counts["facts_consolidated"],
        counts["bridge_links"],
    )
    return counts


# The bridge gate reads code_graph_config.json via CodeGraphConfig.load(), not
# SLMConfig: SLMConfig has no code_graph block, so there is nothing to read
# there. cli/setup_wizard.py writes that file; before 4.0.7 no loader existed
# and every call site hardcoded CodeGraphConfig(enabled=True) instead.
