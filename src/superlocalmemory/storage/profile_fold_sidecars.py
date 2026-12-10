# Copyright (c) 2026 Varun Pratap Bhardwaj / Qualixar
# Licensed under AGPL-3.0-or-later - see LICENSE file
# Part of SuperLocalMemory V3 | https://qualixar.com | https://varunpratap.com

"""A deleted profile's rows outside memory.db (see storage/profile_fold.py).

learning.db holds what SLM learned from the deleted profile's use: its ranker,
bandit, signals, evolution settings. Folding that into 'default' would retrain
default on another workspace's queries, so it is DELETED. Receipts, answer-check
history and saved views are purged by their own stores (server/routes/helpers.py
calls them first); their closure and erasure markers are KEPT on purpose so a
late write for the deleted profile is refused.

pending.db holds memories accepted but not yet stored: they are memories, so
they MOVE with the rest. The context cache is a cache: DELETED.

Every learning.db table with a ``profile_id`` column must have a decision here;
an unclassified one stops the delete before memory.db is touched.
"""

from __future__ import annotations

import sqlite3
from contextlib import closing
from pathlib import Path

DELETE, PURGED, KEEP = "delete", "purged-by-its-store", "keep"

LEARNING_DECISIONS: dict[str, str] = {
    "learning_signals": DELETE, "learning_features": DELETE, "learning_feedback": DELETE,
    "engagement_metrics": DELETE, "learning_model_state": DELETE, "bandit_arms": DELETE,
    "bandit_plays": DELETE, "evolution_config": DELETE, "evolution_llm_cost_log": DELETE,
    "shadow_observations": DELETE, "shadow_assignments": DELETE,
    # Written by ordinary recall (learning/signals.py): which channels earned credit for a
    # person's queries and which memories were retrieved together.
    "channel_credits": DELETE, "co_retrieval_edges": DELETE,
    "agent_experiences": PURGED, "cognitive_turn_receipts": PURGED,
    "external_evidence_receipts": PURGED, "execution_learning_receipts": PURGED,
    "execution_learning_events": PURGED, "answer_check_events": PURGED, "saved_views": PURGED,
    "agent_receipt_profile_closures": KEEP,  # refuses a late receipt for the deleted profile
    "answer_check_erasures": KEEP,           # the erasure marker of its answer-check history
    # Made lazily by the feature that uses them, so only a store in use for a while has
    # them (#356). All are learned or derived from the deleted profile's use; folding them
    # into 'default' would teach default another workspace's habits.
    "_store_patterns": DELETE,               # learning/behavioral.py: learned store patterns
    "workflow_patterns": DELETE,             # learning/workflows.py: mined workflows
    "workflow_actions": DELETE,              # learning/workflows.py: the actions they were mined from
    "engagement_events": DELETE,             # learning/engagement.py: usage signals
    "source_quality": DELETE,                # learning/source_quality.py: learned source scores
    "source_quality_observations": DELETE,   # ... and the observations behind them
    "source_quality_repair_state": DELETE,   # ... and its repair cursor
    "transferable_patterns": DELETE,         # learning/cross_project.py: learned patterns
    # learning.db's own ``memories`` is a derived copy the bootstrap and cross-project
    # learners read (learning/bootstrap.py, learning/cross_project.py); nothing points at
    # its ids. The memories themselves live in memory.db and MOVE there.
    "memories": DELETE,
    # A migration's staging table; it exists only if that migration stopped part way.
    "learning_model_state_new": DELETE,
}

#: Sidecar stores beside memory.db and learning.db: what deleting a profile does to
#: each of their profile-scoped tables. The completeness test reads the source, so
#: every table the package can create with a ``profile_id`` column is listed somewhere.
MOVE, SETTLE, HANDLED = "move", "delete-once-settled", "handled-by-its-store"
SIDECAR_ACTIONS = (MOVE, DELETE, KEEP, SETTLE, HANDLED)
SIDECAR_DECISIONS: dict[str, str] = {
    # pending.db: accepted saves not stored yet are memories (move_pending).
    "pending_memories": MOVE,
    # admission_journal.db: a settled entry is the receipt of a save whose memory moves
    # with memory.db; an unsettled one is refused (check_admission_journal) because its
    # replay would write into a profile that no longer exists.
    "admission_journal": SETTLE,
    # llmcache.db: cached values and compression originals of the profile (purge_llmcache).
    "llmcache_entries": DELETE, "llmcache_ccr_originals": DELETE,
    "llmcache_semantic_vectors": DELETE,
    # active_brain_cache.db: a cache (purge_context_cache).
    "context_entries": DELETE,
    # Tamper-evident audit chain: never rewritten; it keeps naming the deleted profile.
    "audit_chain": KEEP,
    # backup_obligations.db: who was erased, and which snapshots still hold them, so a
    # restored backup is erased again. Erasure evidence: kept.
    "erased_subjects": KEEP, "backup_obligations": KEEP,
    # media/uploads.db: one-time upload links. An open link would deliver a picture into
    # a profile that no longer exists, so the profile's links go (purge_upload_links).
    "upload_links": DELETE,
    # media.db and mesh.db: moved and erased by their own stores (move_media, erase_mesh).
    "media_items": HANDLED, "media_vector_rows": HANDLED, "media_regions": HANDLED,
    "documents": HANDLED, "jobs": HANDLED, "sources": HANDLED, "media_schema": HANDLED,
    # An embedding migration's stage file; the fold refuses while a re-index runs.
    "staged_embeddings": DELETE,
}


class SidecarFoldError(RuntimeError):
    """A sidecar store cannot be handled; the profile was not deleted."""


def _scoped(conn: sqlite3.Connection) -> list[str]:
    out = []
    for (name,) in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall():
        try:
            if "profile_id" in {r[1] for r in conn.execute(f'PRAGMA table_info("{name}")')}:
                out.append(name)
        except sqlite3.OperationalError:
            continue
    return out


def check_learning(learning_db: Path) -> None:
    """Raise before anything is deleted when learning.db has an unclassified table."""
    if not Path(learning_db).exists():
        return
    with closing(sqlite3.connect(str(learning_db))) as conn:
        unknown = [t for t in _scoped(conn) if t not in LEARNING_DECISIONS]
    if unknown:
        raise SidecarFoldError(f"no recorded decision for learning.db {', '.join(unknown)}; "
                               "the profile was not deleted")


def purge_learned_state(learning_db: Path, profile_id: str) -> int:
    """Delete what was learned from the deleted profile, in one transaction."""
    if not Path(learning_db).exists():
        return 0
    removed = 0
    with closing(sqlite3.connect(str(learning_db))) as conn, conn:
        for table in _scoped(conn):
            if LEARNING_DECISIONS.get(table) == DELETE:
                removed += conn.execute(f'DELETE FROM "{table}" WHERE profile_id = ?',
                                        (profile_id,)).rowcount
    return removed


def move_pending(pending_db: Path, profile_id: str, target: str = "default") -> int:
    """Memories accepted for the deleted profile but not stored yet go to target."""
    if not Path(pending_db).exists():
        return 0
    with closing(sqlite3.connect(str(pending_db))) as conn, conn:
        if "pending_memories" not in _scoped(conn):
            return 0
        return conn.execute("UPDATE pending_memories SET profile_id = ? WHERE profile_id = ?",
                            (target, profile_id)).rowcount


_UNSETTLED = ("prepared", "dispatched")


def check_admission_journal(data_root: Path, profile_id: str) -> None:
    """Refuse while a save for the profile is still being written (#356).

    Its replay would write the memory into a profile that no longer exists, after
    the fold has run. Read-only, so a refusal changes nothing.
    """
    path = Path(data_root) / "admission_journal.db"
    if not path.exists():
        return
    with closing(sqlite3.connect(f"file:{path}?mode=ro", uri=True, timeout=30)) as conn:
        if "admission_journal" not in _scoped(conn):
            return
        marks = ",".join("?" for _ in _UNSETTLED)
        if conn.execute(f"SELECT 1 FROM admission_journal WHERE profile_id = ? "
                        f"AND state IN ({marks}) LIMIT 1", (profile_id, *_UNSETTLED)).fetchone():
            raise SidecarFoldError("a memory for this profile is still being saved; delete the "
                                   "profile when it has finished")


def settle_admission_journal(data_root: Path, profile_id: str) -> int:
    """Delete the profile's settled journal entries; their memories move with memory.db."""
    path = Path(data_root) / "admission_journal.db"
    if not path.exists():
        return 0
    with closing(sqlite3.connect(str(path), timeout=30)) as conn, conn:
        if "admission_journal" not in _scoped(conn):
            return 0
        marks = ",".join("?" for _ in _UNSETTLED)
        return conn.execute(f"DELETE FROM admission_journal WHERE profile_id = ? "
                            f"AND state NOT IN ({marks})", (profile_id, *_UNSETTLED)).rowcount


def purge_llmcache(data_root: Path, profile_id: str) -> int:
    """The optimize cache is a cache: the profile's entries go (the GDPR path's eraser)."""
    path = Path(data_root) / "llmcache.db"
    if not path.exists():
        return 0
    from superlocalmemory.optimize.storage import erasure as cache_erasure
    from superlocalmemory.optimize.storage.db import CacheDB

    result = cache_erasure.erase_profile(CacheDB(path), profile_id)
    if result.failed:
        raise SidecarFoldError("the optimize cache could not be cleared for this profile; "
                               "the profile was not deleted")
    return sum(v for v in result.as_counts().values() if isinstance(v, int))


def purge_upload_links(data_root: Path, profile_id: str) -> int:
    """Close the profile's upload links and drop their half-received files."""
    from superlocalmemory.media.upload_links import DB_NAME

    path = Path(data_root) / "media" / DB_NAME
    if not path.exists():
        return 0
    with closing(sqlite3.connect(str(path), timeout=30)) as conn, conn:
        if "upload_links" not in _scoped(conn):
            return 0
        ids = [r[0] for r in conn.execute("SELECT upload_id FROM upload_links WHERE profile_id = ?",
                                          (profile_id,))]
        conn.execute("DELETE FROM upload_links WHERE profile_id = ?", (profile_id,))
    from superlocalmemory.media.upload_links import UploadLinks

    links = UploadLinks(data_root)
    for upload_id in ids:
        try:
            links.temp_path(upload_id).unlink(missing_ok=True)
        except (ValueError, OSError):
            continue
    return len(ids)


def purge_context_cache(data_root: Path, profile_id: str) -> int:
    """The context cache is per profile; the GDPR erasure's purge, same files."""
    from superlocalmemory.core.context_cache import purge_profile_from_cache_db

    root = Path(data_root)
    candidates = [root / "active_brain_cache.db"]
    try:
        candidates += [child / "active_brain_cache.db" for child in root.iterdir() if child.is_dir()]
    except OSError:
        pass
    return sum(purge_profile_from_cache_db(c, profile_id) for c in candidates if c.exists())


_MEDIA_REFUSAL = ("the images and documents database can't be updated safely right now; "
                  "the profile was not deleted")


def _open_media(data_root: Path):
    """The media store, or None when there is none; SidecarFoldError when it can't be used."""
    try:
        from superlocalmemory.media import open_media_store

        store = open_media_store(data_root=data_root)
    except (sqlite3.Error, ImportError, OSError) as exc:
        raise SidecarFoldError(_MEDIA_REFUSAL) from exc
    if store is not None and store.read_only:
        store.close()
        raise SidecarFoldError(_MEDIA_REFUSAL + " (it was written by a newer version)")
    return store


def check_media(data_root: Path) -> None:
    """Raise before anything is deleted when media.db exists but can't take the move."""
    store = _open_media(Path(data_root))
    if store is not None:
        store.close()


def move_media(data_root: Path, profile_id: str, target: str = "default") -> int:
    """Images and documents of the deleted profile go to target; nothing is made if absent."""
    store = _open_media(Path(data_root))
    if store is None:
        return 0
    try:
        return store.move_profile_rows(profile_id, target)
    except (sqlite3.Error, ImportError, OSError) as exc:
        raise SidecarFoldError(_MEDIA_REFUSAL) from exc
    finally:
        store.close()


__all__ = ["LEARNING_DECISIONS", "SIDECAR_ACTIONS", "SIDECAR_DECISIONS", "SidecarFoldError",
           "check_admission_journal", "check_learning", "check_media", "move_media",
           "move_pending", "purge_context_cache", "purge_learned_state", "purge_llmcache",
           "purge_upload_links",
           "settle_admission_journal"]
