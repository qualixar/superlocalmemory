# Copyright (c) 2026 Varun Pratap Bhardwaj / Qualixar
# Licensed under AGPL-3.0-or-later - see LICENSE file
# Part of SuperLocalMemory V3 | https://qualixar.com | https://varunpratap.com
"""SuperLocalMemory V3 - Route Helpers
 - AGPL-3.0-or-later

Shared utilities for all route modules: DB connection, dict factory,
profile helper, validation, Pydantic models, config paths, and the
shared lazy engine accessor used by every engine-dependent route.
"""

import json
import logging
import re
import sqlite3
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

from fastapi import HTTPException, Request
from pydantic import BaseModel, Field

from superlocalmemory.infra.data_root import DynamicStatePath, canonical_data_root
from superlocalmemory.storage.memory_write import memory_read, memory_write

_engine_logger = logging.getLogger("superlocalmemory.engine")
_log = logging.getLogger("superlocalmemory.routes.helpers")


# ---------------------------------------------------------------------------
# Version detection (shared — avoids circular import between ui.py ↔ v3_api.py)
# ---------------------------------------------------------------------------


def _get_version() -> str:
    """Read version from package.json / pyproject.toml / importlib.

    Walks up from this file to find the project root. In the src layout
    (running from source tree), package.json is 5 parents up; for an
    installed package it won't exist, so we fall through to importlib.
    """
    here = Path(__file__).resolve()
    for depth in (5, 4):
        try:
            import json as _json

            root = here
            for _ in range(depth):
                root = root.parent
            pkg_json = root / "package.json"
            if pkg_json.exists():
                with open(pkg_json, encoding="utf-8") as f:
                    v = _json.load(f).get("version", "")
                    if v:
                        return v
            toml_path = root / "pyproject.toml"
            if toml_path.exists():
                import tomllib

                with open(toml_path, "rb") as f:
                    return tomllib.load(f)["project"]["version"]
        except Exception:
            continue
    try:
        from importlib.metadata import version

        return version("superlocalmemory")
    except Exception:
        pass
    return "unknown"


SLM_VERSION = _get_version()


def _resolve_slm_home() -> Path:
    """Resolve the SLM data dir the SAME way the CLI does.

    The CLI honours ``SLM_DATA_DIR`` → ``SL_MEMORY_PATH`` → ``SLM_HOME``
    → ``~/.superlocalmemory`` (see ``cli/_lazy_init.py:slm_home``). The
    dashboard previously hardcoded ``Path.home() / ".superlocalmemory"``,
    so when a user pointed the CLI at a custom data dir (or set a
    different ``base_dir`` in ``config.json``), profiles created in the
    dashboard landed in the default dir while ``slm profile list`` read a
    different ``memory.db`` and reported the profile missing.

    This function mirrors ``slm_home()`` so both surfaces agree. It is
    evaluated lazily (at call time inside the properties below) rather
    than at import, so a process that sets the env var after import —
    e.g. tests, or a launcher that exports it late — still sees the
    right path.
    """
    return canonical_data_root()


# V3 paths (migrated from ~/.claude-memory to ~/.superlocalmemory).
# Exposed as dynamic module-level path-like objects for backward compatibility
# with route modules that import them. They never cache an earlier namespace.
MEMORY_DIR = DynamicStatePath()
DB_PATH = DynamicStatePath("memory.db")
UI_DIR = Path(__file__).parent.parent / "ui"
PROFILES_DIR = DynamicStatePath("profiles")


# ---------------------------------------------------------------------------
# Engine lifecycle — lazy, thread-safe, recoverable after mode changes.
# ---------------------------------------------------------------------------

_engine_init_lock = threading.Lock()
_last_engine_failure: float = 0.0
_ENGINE_FAILURE_COOLDOWN_S: float = 5.0


def get_engine_lazy(app_state):
    """Return ``app_state.engine``, initialising it if None.

    Why this exists
    ---------------
    Mode-change endpoints (``PUT`` / ``POST /api/v3/mode[/set]``) set
    ``app.state.engine = None`` so the next request picks up the new config.
    Before this helper, no code path re-created the engine until the daemon
    restarted, breaking every engine-backed route (entity, ingest, tiers,
    recall, remember, list, status).

    Contract
    --------
    * Returns the cached engine if already initialised.
    * Otherwise acquires a process-wide lock and builds a fresh
      ``MemoryEngine`` from the latest ``SLMConfig.load()``.
    * Returns ``None`` if init fails. A brief cooldown prevents hammering
      init when the underlying cause (e.g., corrupt DB) is persistent.
    * Never uses a sticky "already attempted" flag — recovery must be
      automatic after a transient failure.
    """
    global _last_engine_failure

    engine = getattr(app_state, "engine", None)
    if engine is not None:
        return engine

    now = time.monotonic()
    if _last_engine_failure and (now - _last_engine_failure) < _ENGINE_FAILURE_COOLDOWN_S:
        return None

    with _engine_init_lock:
        # Double-checked: another thread may have initialised while we waited.
        engine = getattr(app_state, "engine", None)
        if engine is not None:
            return engine
        try:
            from superlocalmemory.core.config import SLMConfig
            from superlocalmemory.core.engine import MemoryEngine

            config = SLMConfig.load()
            new_engine = MemoryEngine(config)
            new_engine.initialize()
            app_state.engine = new_engine
            app_state.config = config
            _engine_logger.info(
                "Engine lazy-initialised (mode=%s, profile=%s)",
                getattr(getattr(config, "mode", None), "value", "?"),
                getattr(config, "active_profile", "?"),
            )
            _last_engine_failure = 0.0
            return new_engine
        except Exception as exc:
            _engine_logger.warning("Engine lazy init failed: %s", exc)
            _last_engine_failure = time.monotonic()
            return None


def require_engine(request: Request):
    """Return the engine or raise ``HTTPException(503)``.

    Use this in every route that touches ``app.state.engine``. Replaces the
    old ``engine = request.app.state.engine; if engine is None: raise ...``
    pattern with a single call that also lazily re-initialises after a mode
    change.
    """
    engine = get_engine_lazy(request.app.state)
    if engine is None:
        raise HTTPException(
            status_code=503,
            detail="Engine not initialized. Retry in a few seconds — it's warming up.",
        )
    return engine


def log_mode_change(
    old_mode: str,
    new_mode: str,
    *,
    provider: str = "",
    model: str = "",
    source: str = "api",
) -> None:
    """Append an audit entry for every mode change.

    Lets us trace phantom writes (e.g., a stray dashboard-card button click
    silently flipping the system to Mode C with ``anthropic/claude-sonnet-4``
    as the auto-defaulted model).

    Audit file: ``<base_dir>/logs/mode-audit.log`` (tab-separated).
    """
    audit_path = MEMORY_DIR / "logs" / "mode-audit.log"
    try:
        audit_path.parent.mkdir(parents=True, exist_ok=True)
        ts = datetime.now(timezone.utc).isoformat(timespec="seconds")
        line = (
            f"{ts}\told={old_mode}\tnew={new_mode}"
            f"\tprovider={provider}\tmodel={model}\tsource={source}\n"
        )
        with open(audit_path, "a", encoding="utf-8") as handle:
            handle.write(line)
    except Exception as exc:  # Logging must never break the mode-change path.
        _engine_logger.warning("mode audit write failed: %s", exc)

    _engine_logger.info(
        "Mode change: %s→%s provider=%s model=%s (%s)",
        old_mode,
        new_mode,
        provider,
        model,
        source,
    )


class _RouteReadConnection:
    """Compatibility wrapper for legacy route callers that close manually.

    New routes should prefer ``with memory_read(path)``.  A few shared route
    callers still expect ``get_db_connection()`` to return a connection they
    can close themselves, so this wrapper preserves that contract without
    reopening canonical ``memory.db`` in writable mode.
    """

    def __init__(self, db_path: Path) -> None:
        object.__setattr__(self, "_snapshot", memory_read(db_path))
        object.__setattr__(self, "_connection", self._snapshot.__enter__())
        object.__setattr__(self, "_closed", False)

    def __getattr__(self, name: str):
        return getattr(self._connection, name)

    def __setattr__(self, name: str, value) -> None:
        if name.startswith("_"):
            object.__setattr__(self, name, value)
        else:
            setattr(self._connection, name, value)

    def close(self) -> None:
        if not self._closed:
            self._snapshot.__exit__(None, None, None)
            object.__setattr__(self, "_closed", True)


def get_read_connection(db_path: Path = DB_PATH) -> _RouteReadConnection:
    """Return a legacy-compatible, physically read-only canonical connection."""
    if not db_path.exists():
        raise HTTPException(
            status_code=500,
            detail="Memory database not found. Run 'slm init' to initialize.",
        )
    return _RouteReadConnection(db_path)


def get_db_connection() -> _RouteReadConnection:
    """Return the shared dashboard read connection for canonical ``memory.db``."""
    return get_read_connection(DB_PATH)


def dict_factory(cursor: sqlite3.Cursor, row: tuple) -> dict:
    """Convert SQLite row to dictionary."""
    fields = [column[0] for column in cursor.description]
    return dict(zip(fields, row))


def get_active_profile() -> str:
    """Read request runtime truth, falling back to the compatibility cache."""
    from superlocalmemory.server.profile_runtime import current_request_profile

    runtime_profile = current_request_profile()
    if runtime_profile:
        return runtime_profile
    config_file = MEMORY_DIR / "profiles.json"
    if config_file.exists():
        try:
            with open(config_file, "r", encoding="utf-8") as f:
                pconfig = json.load(f)
            return pconfig.get("active_profile", "default")
        except (json.JSONDecodeError, IOError):
            pass
    return "default"


def validate_profile_name(name: str) -> bool:
    """Validate profile name (alphanumeric, underscore, hyphen only)."""
    return bool(re.match(r"^[a-zA-Z0-9_-]+$", name))


# ============================================================================
# Profile Sync — SQLite as single source of truth
# ============================================================================


def ensure_profile_in_db(name: str, description: str = "") -> None:
    """Ensure a profile row exists in SQLite (idempotent).

    Hot path: called on every authenticated request.  Uses ``memory_write()``
    so in-process writers serialise through the write lock and cross-process
    writers (hooks / CLI) wait via PRAGMA busy_timeout instead of getting
    SQLITE_BUSY.
    """
    if not DB_PATH.exists():
        return
    with memory_write(DB_PATH) as conn:
        conn.execute("PRAGMA foreign_keys=ON")
        conn.execute(
            "INSERT OR IGNORE INTO profiles (profile_id, name, description) VALUES (?, ?, ?)",
            (name, name, description or f"Memory profile: {name}"),
        )


def ensure_profile_in_json(name: str, description: str = "") -> None:
    """Ensure a profile entry exists in profiles.json (idempotent)."""
    from datetime import datetime

    from superlocalmemory.core import profile_tombstones

    profile_tombstones.clear(MEMORY_DIR, name)  # an explicit creation lifts an erasure
    config = _load_profiles_json()
    profiles = config.get("profiles", {})
    if name not in profiles:
        profiles[name] = {
            "name": name,
            "description": description or f"Memory profile: {name}",
            "created_at": datetime.now(timezone.utc).isoformat(),
            "last_used": None,
        }
        config["profiles"] = profiles
        _save_profiles_json(config)


def sync_profiles() -> list[dict]:
    """Reconcile SQLite and profiles.json. Returns merged profile list.

    SQLite is the source of truth. Uses ``profile_id`` (not ``name``)
    as the canonical key because profile_id is the PK referenced by
    every FK in the database.
    """
    db_profiles = _get_db_profiles()
    json_config = _load_profiles_json()
    json_profiles = json_config.get("profiles", {})

    # profile_id is the canonical key (PK in SQLite, FK target everywhere)
    db_ids = {p["profile_id"] for p in db_profiles}
    json_keys = set(json_profiles.keys())

    changed = False

    # JSON-only → add to SQLite (fixes Dashboard-created profiles). An erased
    # workspace's leftover entry is dropped instead: it must not come back.
    from superlocalmemory.core import profile_tombstones

    erased = profile_tombstones.erased_digests(MEMORY_DIR)
    for key in json_keys - db_ids:
        if profile_tombstones.digest(key) in erased:
            json_profiles.pop(key, None)
            changed = True
            continue
        ensure_profile_in_db(key, json_profiles[key].get("description", ""))

    # SQLite-only → add to profiles.json (fixes CLI-created profiles)
    for pid in db_ids - json_keys:
        db_entry = next(p for p in db_profiles if p["profile_id"] == pid)
        json_profiles[pid] = {
            "name": pid,
            "description": db_entry.get("description", ""),
            "created_at": db_entry.get("created_at", ""),
            "last_used": db_entry.get("last_used"),
        }
        changed = True

    if changed:
        json_config["profiles"] = json_profiles
        _save_profiles_json(json_config)

    # Return merged list from SQLite (now authoritative)
    return _get_db_profiles()


def set_active_profile_everywhere(name: str) -> None:
    """Persist active profile through the crash-safe compatibility writer."""
    from superlocalmemory.server.profile_runtime import persist_active_profile

    persist_active_profile(name)


PICTURES_PENDING = "pictures_pending"


def delete_profile_from_db(name: str, *, move_to: str = "default") -> dict:
    """Move a profile's memories to ``move_to``, then delete the profile.

    Every profile-scoped row is moved, merged or deleted by the decision table
    in storage/profile_fold.py -- in ONE memory.db transaction with the profile
    row's own DELETE, so a failure leaves the profile and all of its data as
    they were. Foreign keys stay off for that DELETE: with them on, every
    ON DELETE CASCADE table dropped the moved memories' indexes (the 4.1.21
    defect), and anything a future table left behind must stay visible, never
    be deleted silently.

    Pictures and documents (media.db) move last, after that transaction has
    committed: if the memory move fails, nothing in media.db has moved. If the
    picture move itself fails the delete still stands: the move is recorded
    (storage/pending_media_moves.py), the counts carry ``pictures_pending``,
    and it is finished at daemon start or before the next profile is created.

    Sidecar stores first, as before: if one fails the profile row must survive
    for a retry rather than leave profile-scoped evidence orphaned. Raises
    ``ProfileFoldError`` / ``SidecarFoldError`` (nothing changed) when the
    delete cannot run safely. Returns the fold's per-table counts.
    """
    if not DB_PATH.exists():
        return {}
    from superlocalmemory.storage import profile_fold_sidecars as sidecars

    root = Path(DB_PATH).parent
    sidecars.check_learning(root / "learning.db")
    sidecars.check_media(root)
    sidecars.check_admission_journal(root, name)
    _refuse_unfoldable(name, move_to)
    # Receipt evidence lives in learning.db, not recall's memory.db.
    from superlocalmemory.storage.agent_experience import purge_profile_receipts

    purge_profile_receipts(root / "learning.db", name)
    from superlocalmemory.core.answer_check_history_store import erase_profile_everywhere

    erase_profile_everywhere(root / "learning.db", name)
    # A workspace made later under the same name must not inherit these views.
    from superlocalmemory.views import ViewStore

    ViewStore(root / "learning.db").erase_profile(name)
    sidecars.purge_learned_state(root / "learning.db", name)
    sidecars.purge_context_cache(root, name)
    sidecars.purge_llmcache(root, name)
    sidecars.purge_upload_links(root, name)
    sidecars.settle_admission_journal(root, name)
    # Live mesh coordination of the deleted profile (mesh.db since 4.2.8; the
    # fold below would have deleted it when it sat in memory.db).
    from superlocalmemory.mesh.mesh_erasure import erase_profile as erase_mesh

    erase_mesh(root / "mesh.db", name)
    sidecars.move_pending(root / "pending.db", name, move_to)
    from superlocalmemory.storage.profile_fold import fold_profile

    with memory_write(DB_PATH) as conn:
        _load_vectors(conn)
        conn.execute("BEGIN IMMEDIATE")
        counts = fold_profile(conn, name, move_to)
        conn.execute("DELETE FROM profiles WHERE profile_id = ?", (name,))
    # Pictures and documents follow only once the memories have moved for good.
    # The delete is done by now, so a failure here is recorded and finished
    # later instead of being reported as a failed delete.
    try:
        sidecars.move_media(root, name, move_to)
    except Exception as exc:  # noqa: BLE001 -- the memories already moved; finish this later
        from superlocalmemory.storage import pending_media_moves

        _log.warning("pictures of '%s' did not move yet: %s", name, exc)
        pending_media_moves.record(root, name, move_to)
        counts = {**counts, PICTURES_PENDING: True}
    _unproject_entities(counts.get("merged_entities") or [])
    return counts


def _refuse_unfoldable(name: str, move_to: str) -> None:
    """Read-only pre-check, so a refusal never leaves the sidecars purged."""
    from superlocalmemory.storage.profile_fold import ProfileFoldError, _check, profile_scoped_tables

    if not name or name == move_to:
        raise ProfileFoldError("a profile cannot be folded into itself")
    with memory_read(DB_PATH) as conn:
        _load_vectors(conn)
        _check(conn, profile_scoped_tables(conn))


def _load_vectors(conn) -> None:
    """sqlite-vec, so vectors partitioned by profile can move (fold refuses without it)."""
    try:
        import sqlite_vec

        conn.enable_load_extension(True)
        sqlite_vec.load(conn)
        conn.enable_load_extension(False)
    except Exception as exc:  # noqa: BLE001 -- the fold's own check reports what it needs
        _log.debug("sqlite-vec not loaded for the profile fold: %s", exc)


def _unproject_entities(entity_ids: list) -> None:
    """Merged-away entity nodes leave the external graph projection, best effort."""
    if not entity_ids:
        return
    try:
        from superlocalmemory.encoding.entity_resolver import _unproject_entity
    except Exception:  # noqa: BLE001
        return
    for entity_id in entity_ids:
        try:
            _unproject_entity(entity_id)
        except Exception as exc:  # noqa: BLE001 -- the store itself is already right
            _log.warning("graph projection kept merged entity %s: %s", entity_id, exc)


def _get_db_profiles() -> list[dict]:
    """Read all profiles from SQLite."""
    if not DB_PATH.exists():
        return []
    try:
        with memory_read(DB_PATH) as conn:
            rows = conn.execute(
                "SELECT profile_id, name, description, created_at, last_used "
                "FROM profiles ORDER BY name"
            ).fetchall()
            return [dict(r) for r in rows]
    except sqlite3.OperationalError:
        return []


def _load_profiles_json() -> dict:
    """Load profiles.json config (Dashboard dict format)."""
    config_file = MEMORY_DIR / "profiles.json"
    if config_file.exists():
        try:
            with open(config_file, "r", encoding="utf-8") as f:
                data = json.load(f)
            # Handle ProfileManager array format → convert to dict format
            if isinstance(data.get("profiles"), list):
                converted = {}
                for p in data["profiles"]:
                    n = p.get("name", "")
                    if n:
                        converted[n] = p
                data["profiles"] = converted
                if "active" in data and "active_profile" not in data:
                    data["active_profile"] = data.pop("active")
            return data
        except (json.JSONDecodeError, IOError):
            pass
    return {
        "profiles": {"default": {"name": "default", "description": "Default memory profile"}},
        "active_profile": "default",
    }


def _save_profiles_json(config: dict) -> None:
    """Save profiles.json config."""
    MEMORY_DIR.mkdir(parents=True, exist_ok=True)
    config_file = MEMORY_DIR / "profiles.json"
    with open(config_file, "w", encoding="utf-8") as f:
        json.dump(config, f, indent=2)


# ============================================================================
# Pydantic Models (shared across routes)
# ============================================================================


class SearchRequest(BaseModel):
    """Advanced search request model."""

    query: str = Field(..., min_length=1, max_length=1000)
    limit: int = Field(default=10, ge=1, le=100)
    min_score: float = Field(default=0.3, ge=0.0, le=1.0)
    category: Optional[str] = None
    project_name: Optional[str] = None
    cluster_id: Optional[int] = None
    date_from: Optional[str] = None
    date_to: Optional[str] = None
    # T-window: relative span ("7d", "30d", "1y") or explicit range
    # ("2026-07-01..2026-07-31"). When empty, date_from/date_to (if both set)
    # are used as the range. Empty + no dates = no time filter.
    window: Optional[str] = None
    # L3-20 (4.1.19 WP8): the same nine-value kind filter list/search already
    # take on MCP and the CLI. Validated with core.kind_query.resolve_kind —
    # empty means "no filter"; an unknown value is refused (422) before any
    # retrieval, never silently ignored.
    kind: str = ""
    # 4.1.25: the "show closest matches" toggle -- every weak match of a recall
    # that abstains, labelled. Off by default; close memories of a real
    # question (tier related) are shown either way, since a person is looking.
    show_weak: bool = False


class ProfileSwitch(BaseModel):
    """Profile switching request."""

    profile_name: str = Field(..., min_length=1, max_length=50)


class BackupConfigRequest(BaseModel):
    """Backup configuration update request."""

    interval_hours: Optional[int] = Field(None, ge=1, le=8760)
    max_backups: Optional[int] = Field(None, ge=1, le=100)
    enabled: Optional[bool] = None
