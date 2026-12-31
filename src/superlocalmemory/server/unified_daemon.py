# Copyright (c) 2026 Varun Pratap Bhardwaj / Qualixar
# Licensed under AGPL-3.0-or-later - see LICENSE file
# Part of SuperLocalMemory V3 | https://qualixar.com | https://varunpratap.com

"""SLM Unified Daemon — single FastAPI process for ALL routes.

Replaces the dual-process architecture (stdlib daemon + FastAPI dashboard).
One MemoryEngine singleton shared by CLI, MCP, Dashboard, and Mesh routes.

Architecture:
  slm serve       → starts unified daemon (uvicorn on port 8765)
  slm remember X  → HTTP POST to daemon → instant
  slm recall X    → HTTP GET from daemon → instant
  slm dashboard   → opens browser to http://localhost:8765
  slm serve stop  → POST /stop → graceful uvicorn shutdown

Port 8765: primary (dashboard + API + daemon routes)
Port 8767: TCP redirect for backward compat (deprecated)

24/7 by default. Opt-in auto-kill: --idle-timeout=1800

Part of Qualixar | Author: Varun Pratap Bhardwaj
License: AGPL-3.0-or-later
"""

from __future__ import annotations

import asyncio
import concurrent.futures
import functools
import hashlib
import logging
import os
import signal
import sqlite3
import sys
import threading
import time
import uuid
from contextlib import AsyncExitStack, asynccontextmanager
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING, Any, Optional

if TYPE_CHECKING:  # annotation only: the guardian is imported lazily at start
    from superlocalmemory.daemon.record_guardian import RecordGuardian

# v3.6.7: Tell mcp/server.py it is being imported inside the daemon process.
# This suppresses the three side-effect threads (mcp-warmup, parent-watchdog,
# stdin-eof-monitor) that are harmful when the MCP server runs embedded.
# Must be set BEFORE any import of superlocalmemory.mcp.server.
os.environ.setdefault("SLM_MCP_EMBEDDED", "1")

from fastapi import Body, FastAPI, HTTPException, Query, Request
from fastapi.middleware.gzip import GZipMiddleware
from pydantic import BaseModel, field_validator

from superlocalmemory.core.config import CANONICAL_RECALL_LIMIT
from superlocalmemory.core.kill_switch import current as _kill_switch_now
from superlocalmemory.core.process_role import clear_daemon_process, mark_daemon_process
from superlocalmemory.daemon.materializer import (
    PassHooks,
    PendingMaterializer,
)
from superlocalmemory.daemon.materializer import (
    PendingProfileMismatchError as _PendingProfileMismatchError,  # noqa: F401 - re-exported
)
from superlocalmemory.daemon.materializer import (
    ingestion_pass as _ingestion_pass,
)
from superlocalmemory.daemon.materializer import (
    legacy_item as _legacy_item,
)
from superlocalmemory.daemon.materializer import (
    run_operation as _run_operation,
)
from superlocalmemory.daemon.materializer import (
    should_idle as _materializer_idle_rule,
)
from superlocalmemory.daemon.services import ServiceRegistry
from superlocalmemory.infra.daemon_identity import (
    DaemonDescriptor,
    build_descriptor,
    clear_descriptor_if_owner,
    publish_if_owner,
)
from superlocalmemory.infra.data_root import (
    assert_no_durable_root_conflict,
    canonical_data_root,
    state_path,
)
from superlocalmemory.infra.instance_lock import (
    acquire_with_backoff,
    get_instance_lock,
)


def _notify_migration_applied(
    applied: list,
    elapsed: float,
    backup_dir: "Path | None" = None,
) -> None:
    """Print a one-line confirmation after migrations complete successfully.

    Written to stdout so it is visible in daemon.log and in interactive runs.
    """
    count = len(applied)
    if count == 0:
        return
    parts = [f"[SLM] {count} migration(s) applied in {elapsed:.1f}s."]
    if backup_dir is not None:
        parts.append(f"Backup: {backup_dir}")
    print(" ".join(parts), flush=True)


def _write_migration_error_log(
    failed: list,
    backup_dir: "Path | None",
    slm_home: "Path | None" = None,
    applied: "list | None" = None,
) -> "Path":
    """Write a migration-error-{timestamp}.log to the SLM home directory.

    Returns the Path of the written log file.
    """
    import datetime

    if slm_home is None:
        slm_home = canonical_data_root()

    slm_home.mkdir(parents=True, exist_ok=True)
    ts = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
    log_path = slm_home / f"migration-error-{ts}.log"

    lines = [
        f"Migration error — {ts}",
        f"Failed: {', '.join(str(f) for f in failed)}",
    ]
    # An upgrade is applied step by step and is deliberately non-fatal: some
    # steps can succeed while a later one fails. Saying "your data was not
    # modified" whenever a snapshot exists was therefore untrue in exactly the
    # case that matters — and a user who believes nothing changed may delete the
    # snapshot to reclaim space.
    if applied:
        lines.append(f"Applied before the failure: {', '.join(str(a) for a in applied)}")
        lines.append(
            "YOUR DATABASE WAS PARTIALLY CHANGED. The steps listed above "
            "completed; the ones under 'Failed' did not."
        )
    elif applied is not None:
        lines.append("No steps completed, so your database was not changed.")
    if backup_dir is not None:
        lines.append(f"Snapshot of the state before the upgrade: {backup_dir}")
        lines.append(
            "That snapshot is intact and can be restored. Keep it until you are "
            "satisfied your data is correct."
        )
    else:
        lines.append(
            "NO SNAPSHOT WAS TAKEN for this attempt — do not assume a recovery "
            "copy exists. Check for earlier snapshots before changing anything."
        )
    lines.append("")
    lines.append("To diagnose, run: slm doctor")

    log_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return log_path


def _notify_windows_user(message: str) -> None:
    """Best-effort notification on Windows.  Silent no-op on other platforms."""
    import sys

    if sys.platform != "win32":
        return

    # Attempt 1 — Windows MessageBox via PowerShell
    try:
        import subprocess

        safe_msg = message.replace("'", "").replace('"', "")
        subprocess.run(
            [
                "powershell",
                "-Command",
                "[System.Reflection.Assembly]::LoadWithPartialName"
                "('System.Windows.Forms') | Out-Null; "
                f"[System.Windows.Forms.MessageBox]::Show('{safe_msg}', "
                "'SuperLocalMemory')",
            ],
            check=False,
            timeout=5,
        )
        return
    except Exception:
        pass

    # Attempt 2 — Windows Application EventLog
    try:
        import subprocess

        subprocess.run(
            [
                "eventcreate",
                "/T", "INFORMATION",
                "/ID", "1001",
                "/L", "APPLICATION",
                "/SO", "SuperLocalMemory",
                "/D", message[:512],
            ],
            check=False,
            timeout=5,
        )
    except Exception:
        pass  # best-effort only


def _learning_db_for_config(config) -> Path:
    """Single learning.db path for daemon migration + engine (F-05).

    Always resolves through ``canonical_data_root(configured_base_dir=...)`` so
    a custom ``SLMConfig.base_dir`` without env aliases cannot diverge from the
    engine's ``config.base_dir / "learning.db"``.
    """
    base = getattr(config, "base_dir", None)
    root = canonical_data_root(configured_base_dir=base)
    return root / "learning.db"


def _memory_db_for_config(config) -> Path:
    """Memory DB path aligned with :func:`_learning_db_for_config`."""
    base = getattr(config, "base_dir", None)
    root = canonical_data_root(configured_base_dir=base)
    return root / "memory.db"
from superlocalmemory.learning.source_quality import (  # noqa: E402 - late import, order kept
    SourceQualityRepairUnavailable,
    enumerate_source_quality_repair_profiles,
    repair_historical_source_quality,
)

# D-02 fix: import at module load so the reference survives interpreter teardown.
# A lazy import inside the shutdown path races the namespace-cleanup phase on
# CPython and can raise ImportError: "cannot import name 'trigram_index'".
try:
    from superlocalmemory.learning import trigram_index as _trigram_index_mod
except ImportError:  # pragma: no cover — defensive for stripped installs
    _trigram_index_mod = None  # type: ignore[assignment]

# D-03 fix: move this import to module top so the already-compiled .pyc object
# is used at shutdown time. A lazy import of a source .py during interpreter
# shutdown on macOS triggers TCC xattr checks and can raise PermissionError.
try:
    from superlocalmemory.hooks._outcome_common import _perf_log_flush as _perf_log_flush_fn
except ImportError:  # pragma: no cover — defensive for stripped installs
    _perf_log_flush_fn = None  # type: ignore[assignment]

logger = logging.getLogger("superlocalmemory.unified_daemon")
#: ``sys.modules`` under a name no local ``import sys`` can shadow (lifespan imports sys
#: further down, which makes a bare ``sys`` there a local, unbound at shutdown).
_SYS_MODULES = sys.modules

_DEFAULT_PORT = 8765
_LEGACY_PORT = 8767
_ACTIVE_DAEMON_DESCRIPTOR: DaemonDescriptor | None = None
# Q10 (2026-10-06): daemon-control paths, never data writes. A burst of real
# memory writes must never make the daemon's own stop/health plumbing look
# like "no daemon" to an already-authenticated caller -- see the
# rate_limit_middleware comment at the call site for the reproduced bug.
_RATE_LIMIT_EXEMPT_PATHS = frozenset({"/stop"})
_SOURCE_QUALITY_MAX_BATCH_SIZE = 250
_SOURCE_QUALITY_PROFILE_REFRESH_SECONDS = 60.0
_FACT_ENTITY_REPAIR_MIN_RETRY_SECONDS = 0.05
_FACT_ENTITY_REPAIR_MAX_RETRY_SECONDS = 30.0
# How long a write may spend making itself findable by meaning before the
# receipt goes out. Storing a memory has a 1.5 s ceiling, and this is a ceiling
# rather than a target: the cost of coming in under it is a memory that can only
# be found by quoting its own wording, which is not how anyone asks. So the
# window is most of the budget, not a token amount of it. ``wait=true`` is still
# never permission to hold the event loop open indefinitely — past this the
# background pass finishes the job.
# The ceiling for a whole store request, shared by the durable write and the
# window that makes the memory findable by meaning. Both are sequential, so the
# second gets what the first left rather than a fresh grant.
_REMEMBER_TOTAL_CEILING_SECONDS = 1.5
_REMEMBER_ENRICHMENT_WAIT_SECONDS = 1.2
#: Executor hand-off around the inline enrichment wait; inside the ceiling.
_ENRICHMENT_HANDOFF_GRACE_SECONDS = 0.25
# How long a remember waits for the canonical commit before answering
# "accepted" instead: inside the 1.5 s ceiling with room for the response.
# Past the old single 2.0 s deadline the answer was a 503 for a memory the
# journal already held.
_REMEMBER_ADMISSION_DEADLINE_MS = 1_200
# The journal prepare is the point of durability; nothing can be accepted
# before it, so it keeps its full 2.0 s budget (unchanged) rather than being
# squeezed into the commit wait and refused sooner.
_REMEMBER_JOURNAL_DEADLINE_MS = 2_000


def _remember_writer_failure_detail(exc: BaseException) -> str:
    """Say what failed, and mention the disk only when the disk said so."""
    disk = False
    seen: set[int] = set()
    current: BaseException | None = exc
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        text = str(current).casefold()
        if isinstance(current, OSError) or "disk" in text or "i/o" in text:
            disk = True
        current = current.__cause__ or current.__context__
    reason = type(exc.__cause__ or exc).__name__
    hint = (
        "the database reported a storage error; check free disk space"
        if disk else "see the daemon log for the cause"
    )
    return (
        f"the memory writer could not finish this save ({reason}); {hint}. "
        "Resending with the same idempotency_key is safe and never stores it twice."
    )


def _accepted_remember_response(payload: dict, profile: str, *, replaces=None):
    """HTTP 202 for a remember that is durable but not yet committed."""
    from starlette.responses import JSONResponse

    body = {
        "ok": True,
        "profile": profile,
        "fact_ids": [],
        "count": 0,
        "status": "accepted",
        "materialization_state": "accepted",
        "durable": True,
        "queryable": False,
        "searchable_by": "not_yet",
        "enriched_now": 0,
        "admission_id": payload.get("admission_id"),
        "idempotency_key": payload.get("idempotency_key"),
        "operation_id": None,
        "pending_id": None,
        "commit_sequence": None,
        "note": (
            "saved durably; the memory writer is busy, so it is being indexed "
            "now and will be searchable within seconds. Resend with the same "
            "idempotency_key to get its final receipt."
        ),
        "wait_ignored": True,
    }
    if replaces is not None:
        body["replaced"] = {
            "ok": False,
            "pending": True,
            "replaces": replaces,
            "reason": (
                "the new memory is saved durably and what it replaces will be "
                "retired as soon as it is indexed (within seconds); resend "
                "with the same idempotency_key to see the result"
            ),
        }
    return JSONResponse(body, status_code=202)

# Enrichment runs off the event loop, but NOT on the loop's default executor.
# `asyncio.to_thread` uses that default pool, so N simultaneous writers really did
# create N threads — and every other handler that borrows the same pool queued
# behind them. One shared, small pool bounds the cost of a burst: past its width
# the extra callers miss their deadline and defer, which is the intended
# degradation, instead of multiplying threads.
_ENRICHMENT_WORKERS = 2
_enrichment_pool: "concurrent.futures.ThreadPoolExecutor | None" = None
_enrichment_pool_lock = threading.Lock()

# Bounds how much enrichment may be in flight at once. A ThreadPoolExecutor
# queues without limit, so bounding the pool's WIDTH does not bound what can be
# handed to it: a burst of writers all submit, the first two run, and the rest sit
# in a queue nobody is waiting for any more — then wake up and write to the
# database after their callers have already been answered. A permit is taken
# before submitting and released by the worker when it has really finished, so at
# most `_ENRICHMENT_WORKERS` pieces of work exist at once and a caller that
# cannot get one is told immediately instead of being queued.
_enrichment_semaphore = threading.Semaphore(_ENRICHMENT_WORKERS)

# Set once the pool has been shut down, and never cleared. Without it, a caller
# that passed the unlocked check below arrives after shutdown, finds None, and
# builds a replacement pool that the completed shutdown will never reach.
_enrichment_pool_closed = False


class _EnrichmentAtCapacity(Exception):
    """No permit was free, so nothing was submitted.

    Its own type, so that "we chose not to start" is never reported through the
    same path as "it started and then failed" — those are different events and
    only one of them is worth a warning about degradation.
    """


def _enrichment_executor():
    """The one pool inline enrichment may use. Created on first need.

    Raises ``RuntimeError`` once the pool has been shut down. It deliberately
    does not return ``None`` on that path: ``run_in_executor(None, ...)`` means
    *the event loop's default executor*, which is the unbounded-thread behaviour
    this pool exists to replace, so a None here would silently reintroduce it at
    exactly the moment the process is trying to stop.
    """
    global _enrichment_pool
    # Everything happens under the lock, including the read that is returned. An
    # earlier version checked the closed flag only on the create branch and then
    # returned the global, so a caller that found a live pool, lost the CPU, and
    # resumed after shutdown returned None — and None means the event loop's own
    # default executor, unbounded and shared with every other handler. That is
    # the precise failure this function exists to prevent, reintroduced at the
    # one moment it matters.
    with _enrichment_pool_lock:
        if _enrichment_pool_closed:
            raise RuntimeError("enrichment pool is shut down")
        if _enrichment_pool is None:
            _enrichment_pool = concurrent.futures.ThreadPoolExecutor(
                max_workers=_ENRICHMENT_WORKERS,
                thread_name_prefix="slm-enrich",
            )
        pool = _enrichment_pool
    if pool is None:  # pragma: no cover — belt and braces around the invariant
        raise RuntimeError("enrichment pool is unavailable")
    return pool


def _open_enrichment_pool() -> None:
    """Allow the pool to be created again, for a fresh run in this process.

    The closed flag has to survive shutdown — that is its whole purpose — so
    something has to clear it when a new run legitimately begins. Without this a
    second startup in one process (a restart, or a test that builds the app more
    than once) would find enrichment permanently refused and every write would
    come back findable by wording only, with nothing in the logs to explain it.
    """
    global _enrichment_pool_closed, _enrichment_semaphore
    with _enrichment_pool_lock:
        _enrichment_pool_closed = False
        # A fresh run starts with its full capacity. Shutdown cancels work that
        # was queued and never started, and a task that never starts never runs
        # the release in its finally — so permits taken by cancelled work are
        # gone. Without this reset the next run in the same process would run at
        # reduced capacity, or none at all, and the only symptom would be every
        # write coming back findable by wording with nothing in the log.
        _enrichment_semaphore = threading.Semaphore(_ENRICHMENT_WORKERS)


def _enrich_and_release(
    engine, fact_ids: list[str], budget: float, profile_id: str | None = None,
) -> int:
    """Run inline enrichment, releasing the permit only when it is really done.

    The permit has to be released here rather than by the caller. A caller that
    stops waiting at its own deadline has not finished the work — the worker is
    still holding a pool thread — so releasing on the caller's timeout would let
    the next request submit into a pool that is still fully occupied, which is
    the unbounded queueing this permit exists to prevent.

    ``profile_id`` is the write-target of the request these facts came from: a
    per-request routed write names a profile the engine's active pointer does
    not point at, and the enrichment lookups are tenant-scoped — without the
    routed profile the facts resolve to None and every routed write reports
    "findable by wording" no matter what. ``None`` (legacy path) enriches the
    active profile.
    """
    try:
        return engine.enrich_new_facts_now(
            fact_ids, timeout_s=budget, profile_id=profile_id,
        )
    finally:
        _enrichment_semaphore.release()


def _shutdown_enrichment_pool_if_created() -> None:
    """Shut down the enrichment pool if it was ever created.

    Safe to call when the pool was never created (no-op) and safe to call
    twice (second call is a no-op because the pool is set to None under the
    lock before shutdown is called).

    cancel_futures=True drops any work that is still queued but has not yet
    started.  Workers already inside embed() will finish their current call
    and then stop; they do not block the caller because wait=False.
    """
    global _enrichment_pool, _enrichment_pool_closed
    with _enrichment_pool_lock:
        # Marked closed under the same lock that guards creation, so a caller
        # already past the unlocked check cannot build a replacement pool that
        # this shutdown has already walked past.
        _enrichment_pool_closed = True
        pool = _enrichment_pool
        _enrichment_pool = None
    if pool is not None:
        pool.shutdown(wait=False, cancel_futures=True)
# Moved to server/read_gates.py in 4.1.20; the old private names stay importable.
from superlocalmemory.server.read_gates import (  # noqa: E402  # noqa: E402
    _SENSITIVE_READ_EXACT_PATHS,  # noqa: F401
    _SENSITIVE_READ_PREFIXES,  # noqa: F401
    _capability_ok,
    is_cli_status_read,
)
from superlocalmemory.server.read_gates import (  # noqa: E402
    is_sensitive_dashboard_read as _is_sensitive_dashboard_read,
)
from superlocalmemory.server.read_gates import (  # noqa: E402
    mesh_read_gate as _mesh_read_gate,
)
from superlocalmemory.server.read_gates import (  # noqa: E402
    rbac_read_gate as _rbac_read_gate,
)

# Adapter process-control routes that change running state (start/stop) or
# persistence state (enable/disable). These require WRITE permission.
_ADAPTER_CONTROL_PREFIXES = (
    "/api/adapters/enable",
    "/api/adapters/disable",
    "/api/adapters/start",
    "/api/adapters/stop",
)


def _is_adapter_control_mutation(method: str, path: str) -> bool:
    return (
        method in ("POST", "PUT", "PATCH", "DELETE")
        and path.startswith(_ADAPTER_CONTROL_PREFIXES)
    )


def _rbac_write_gate(request, app_state):
    """RBAC gate for state-changing dashboard mutations. Returns a JSONResponse
    to reject, or None to allow. No-op unless RBAC is active (>=1 user).

    Mirror of _rbac_read_gate but checks WRITE instead of READ permission.
    Fails closed on RBAC errors (503), consistent with _rbac_read_gate.
    """
    from fastapi.responses import JSONResponse
    rbac = getattr(app_state, "rbac", None)
    if rbac is None:
        return None
    try:
        active = rbac.user_count() > 0
    except Exception:
        return JSONResponse(status_code=503,
                            content={"error": "authorization temporarily unavailable"})
    if not active:
        return None  # single-operator install — mutations are open
    token = (request.headers.get("x-slm-user-session", "")
             or (request.cookies.get("slm_session", "") if request.cookies else ""))
    from superlocalmemory.server.rbac_enforce import (
        INVALID_SESSION_MESSAGE,
        presented_session_user,
    )

    user, refused = presented_session_user(rbac, token)
    if refused:
        return JSONResponse(status_code=401, content={"error": INVALID_SESSION_MESSAGE})
    if user is None:
        if rbac.require_login():
            return JSONResponse(status_code=401,
                                content={"error": "Login required to perform this action."})
        return None  # owner/operator, personal mode
    from superlocalmemory.access.rbac import Permission
    from superlocalmemory.server.routes.helpers import get_active_profile
    if rbac.has_permission(user["user_id"], get_active_profile(), Permission.WRITE):
        return None
    return JSONResponse(status_code=403,
                        content={"error": "Your role cannot modify this workspace."})


def _configured_daemon_port() -> int:
    """Return the configured bind port, falling back safely to the default."""
    try:
        return int(os.environ.get("SLM_DAEMON_PORT", "") or _DEFAULT_PORT)
    except ValueError:
        return _DEFAULT_PORT


# Paths that must remain reachable when required schema migrations have failed.
# All other paths are feature routes subject to the readiness gate.
_MIGRATION_EXEMPT_PATH_PREFIXES: tuple[str, ...] = (
    "/health",
    "/status",
    "/api/v3/health",
    "/api/health",
    "/api/status",
    "/api/v3/components",    # component status/heal endpoints
    "/api/v3/repair",
    "/api/repair",
    "/api/version",          # version probe (non-schema-dependent)
    "/static",               # UI assets (served regardless of schema state)
)


def _serving_blocked_by(migration_result: dict) -> list[str]:
    """Failed migrations that should stop this daemon serving. Fail-closed.

    A failed migration used to 503 every route without asking what had failed.
    For a missing table that is right. For a data invariant that ordinary use can
    re-violate it is not: one drifted row made the whole store unreachable until
    somebody restarted it by hand, and the restart fixed nothing that a
    background repair would not have fixed on its own.

    A migration may answer for itself by exposing ``blocks_serving(conn)``.
    Anything that does not is treated as blocking, so this cannot quietly open a
    door for a migration nobody has thought about.
    """
    failed = list(migration_result.get("failed") or [])
    if not failed:
        return []
    try:
        import sqlite3

        from superlocalmemory.infra.data_root import state_path
        from superlocalmemory.storage._migration_internals import _MODULES
    except Exception:  # noqa: BLE001 — never let this decide by crashing
        return failed

    blocking: list[str] = []
    for name in failed:
        decide = getattr(_MODULES.get(name), "blocks_serving", None)
        if not callable(decide):
            blocking.append(name)
            continue
        try:
            db = state_path("memory.db")
            conn = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
            try:
                if decide(conn):
                    blocking.append(name)
            finally:
                conn.close()
        except Exception:  # noqa: BLE001 — unknown means blocking
            blocking.append(name)
    return blocking


def _is_migration_exempt_path(path: str) -> bool:
    """Return True for health, status, and repair paths that must stay reachable
    even when the daemon reports a schema migration failure.

    All other paths are considered feature routes whose correctness depends on
    the schema being fully applied.
    """
    return any(
        path == prefix or path.startswith(prefix + "/") or path.startswith(prefix + "?")
        for prefix in _MIGRATION_EXEMPT_PATH_PREFIXES
    )


def _process_descriptor(port: int, version: str, state: str) -> DaemonDescriptor:
    """Return this process's stable namespace/instance identity."""
    global _ACTIVE_DAEMON_DESCRIPTOR
    if _ACTIVE_DAEMON_DESCRIPTOR is None:
        descriptor = build_descriptor(
            port=port,
            version=version,
            pid=os.getpid(),
            instance_id=os.environ.get("SLM_DAEMON_INSTANCE_ID") or None,
            capability=os.environ.get("SLM_DAEMON_CAPABILITY") or None,
            state=state,
        )
        os.environ["SLM_DAEMON_INSTANCE_ID"] = descriptor.instance_id
        os.environ["SLM_DAEMON_CAPABILITY"] = descriptor.capability
        _ACTIVE_DAEMON_DESCRIPTOR = descriptor
    elif _ACTIVE_DAEMON_DESCRIPTOR.state != state:
        _ACTIVE_DAEMON_DESCRIPTOR = replace(
            _ACTIVE_DAEMON_DESCRIPTOR,
            state=state,
            port=port,
            version=version,
        )
    return _ACTIVE_DAEMON_DESCRIPTOR


def _publish_process_descriptor(
    port: int, version: str, state: str,
) -> DaemonDescriptor:
    """Publish identity plus PID/port mirrors, only as the instance-lock owner."""
    descriptor = _process_descriptor(port, version, state)
    publish_if_owner(descriptor, get_instance_lock())
    return descriptor


# Background services that run inside this process. Services are started and
# stopped one by one at the points the lifecycle already chose; nothing here
# calls start_all.
_SERVICES = ServiceRegistry()
_PENDING_MATERIALIZER: "PendingMaterializer | None" = None
_RECORD_GUARDIAN: "RecordGuardian | None" = None


def _start_record_guardian() -> None:
    """Keep the record true while this process owns the data folder."""
    global _RECORD_GUARDIAN
    from superlocalmemory.daemon.record_guardian import RecordGuardian

    _stop_record_guardian()
    _RECORD_GUARDIAN = RecordGuardian(
        descriptor_provider=lambda: _ACTIVE_DAEMON_DESCRIPTOR,
        lock=get_instance_lock(),
    )
    _SERVICES.register(_RECORD_GUARDIAN)
    _SERVICES.start(_RECORD_GUARDIAN.name)


def _stop_record_guardian() -> None:
    global _RECORD_GUARDIAN
    guardian, _RECORD_GUARDIAN = _RECORD_GUARDIAN, None
    if guardian is not None:
        _SERVICES.stop(guardian.name, 2.0)
        _SERVICES.unregister(guardian.name)


def _cleanup_process_descriptor(descriptor: DaemonDescriptor | None) -> None:
    """Remove lifecycle state only when this process still owns the instance.

    The guardian stops first so it cannot republish a record this call clears.
    Safe to call twice (lifespan shutdown, then the start_server finally).
    """
    _stop_record_guardian()
    if descriptor is not None:
        clear_descriptor_if_owner(descriptor.instance_id, get_instance_lock())


# ---------------------------------------------------------------------------
# Request models
# ---------------------------------------------------------------------------

class RememberRequest(BaseModel):
    content: str
    tags: str = ""
    #: Who "I" is in this memory (#265). Empty: the calling agent for a tool
    #: call, the user otherwise. "user" names the human explicitly.
    speaker: str = ""
    metadata: dict | None = None  # v3.4.26: pass-through from MCP pool_store
    idempotency_key: str | None = None
    session_id: str = ""
    # Per-request profile routing (spec section 3/5): a non-empty profile_id
    # routes THIS ONE write to that profile — pure routing, the ProfileRuntime
    # active pointer never moves, and an unknown id is a 404 (never an
    # implicit creation). Empty/absent keeps the legacy path: the active
    # profile. The old 409 stale-client guard remains in place only for that
    # empty legacy shape and is unreachable for routed requests (routing
    # replaced the guard for them).
    profile_id: str = ""
    #: WHEN this memory is about, as distinct from when it was written.
    #:
    #: The internal admission record has carried this field all along and this
    #: model never had it, so every memory arriving over HTTP — which is every
    #: memory, from the CLI, the tool interface and the dashboard alike — was
    #: stamped with its ingestion date. Measured on the author's store: 200 of
    #: the 200 most recent facts have an observation_date, and 196 of them are
    #: the day they were written. A store that cannot be told "this happened in
    #: March" cannot answer a question about March.
    #:
    #: Empty means "today", the previous behaviour. Format is YYYY-MM-DD or a
    #: full ISO 8601 timestamp.
    session_date: str = ""
    #: What sort of memory this is (rule, decision, status, ...). Declared by
    #: the caller, so it is confirmed on every fact of the memory. Empty = none.
    kind: str = ""
    #: The id of an earlier memory this one replaces (core/remember_replaces.py).
    #: Absent = none. Present but empty or malformed is refused with 422.
    replaces: str | None = None
    #: The slot this memory states a value of, ``subject/relation[/qualifier]``,
    #: and the value it states (D-36, ``truth/slot_claims.py``). Absent = none;
    #: malformed is refused with 422 before anything is saved.
    slot: str | None = None
    slot_value: str | None = None
    #: The absolute path of the local file this memory was learned from (D-38,
    #: ``truth/leases.py``): fingerprinted here, before the file can change.
    source_file: str | None = None
    #: Cues that bring this memory back: ``kind:pattern`` strings (path, tool,
    #: error, repo, date; ``core/cue_triggers.py``). A bad one is refused with
    #: 422 before anything is saved.
    cues: list[str] | None = None

    @field_validator("session_date")
    @classmethod
    def _session_date_is_a_date(cls, value: str) -> str:
        """Reject a malformed date rather than ignore it.

        Dropping it silently would leave the caller believing the date was
        recorded while the memory quietly filed itself under today — which is
        the exact failure this field exists to fix, reintroduced one layer up.
        Rejecting is recoverable: the caller sees the error and resends.

        ISO ONLY, DELIBERATELY, even though this system ships a parser that is
        far more permissive. ``encoding/temporal_parser.parse_session_date``
        accepts "May 8, 2026", "1:56 pm on 8 May, 2026", "14/03/2026", and also
        "last tuesday" and "March 2026" — and those last two are why it is not
        used here. Asked on 2026-08-21 it resolves "last tuesday" to
        **2026-08-25**, four days into the future, and "March 2026" to the 21st,
        a day it invents. Accepting either at this boundary would file a memory
        under a confidently wrong date, silently, which is precisely the class
        of defect this field was added to remove.

        The caller here is a program — the command line, the tool interface, the
        dashboard — not a person typing. ISO is the right contract for a
        program, and a caller holding a human-typed date can run it through the
        parser itself and send the result.
        """
        if not value:
            return value
        from datetime import datetime as _dt

        text = value.strip()
        try:
            _dt.fromisoformat(text.replace("Z", "+00:00"))
        except ValueError:
            raise ValueError(
                "session_date must be YYYY-MM-DD or a full ISO 8601 timestamp; "
                f"got {value!r}. To accept looser human phrasing, parse it "
                "first with TemporalParser.parse_session_date and send the ISO "
                "result — but check what it returns, because it resolves "
                "relative phrases against today and can answer with a future "
                "date."
            ) from None
        return text
    # v3.6.15 multi-scope: visibility of the new memory. ``None`` scope means
    # "use the configured default_scope" (personal). shared_with is the list of
    # profile_ids for scope='shared'.
    scope: str | None = None
    shared_with: list[str] | None = None


def _require_remember_profile(requested: str, active: str) -> None:
    """Reject a stale profile-bound write before any durable mutation."""
    if requested and requested != active:
        raise HTTPException(
            status_code=409,
            detail=(
                f"profile mismatch: request is bound to '{requested}' but "
                f"the daemon currently serves '{active}'"
            ),
        )


def _daemon_profile_exists(engine, profile_id: str) -> bool:
    """Whether ``profile_id`` names a profile row the daemon already serves."""
    rows = engine._db.execute(
        "SELECT 1 AS one FROM profiles WHERE profile_id = ?", (profile_id,),
    )
    return bool(rows)


def _unknown_profile_body(profile_id: str) -> dict:
    """Error body for a per-request route to a profile that does not exist.

    Spec section 3/5. Shared with the correction routes, which route the same
    way (``server/routed_profile.py``).
    """
    from superlocalmemory.server.routed_profile import unknown_profile_body

    return unknown_profile_body(profile_id)


class SessionOpenRequest(BaseModel):
    # #49: local session-open warm (no model roundtrip needed)
    project_path: str = ""
    query: str = ""
    max_results: int = 10


class SessionCloseRequest(BaseModel):
    # #49: local session-close (e.g. a Claude /quit hook). Empty session_id
    # closes the most recent real session.
    session_id: str = ""


class ObserveRequest(BaseModel):
    content: str


# ---------------------------------------------------------------------------
# V3.4.37: Engine recall adapter — routes QueueConsumer through the daemon's
# in-process MemoryEngine instead of spawning a recall_worker subprocess.
# Saves ~800 MB by eliminating the duplicate engine.
# ---------------------------------------------------------------------------

class EngineRecallAdapter:
    """Adapts MemoryEngine.recall() to RecallPoolProtocol for QueueConsumer.

    The daemon already has a full MemoryEngine in-process. The QueueConsumer
    previously routed through WorkerPool → recall_worker subprocess, which
    loaded a SECOND MemoryEngine. This adapter eliminates that duplication.
    """

    def __init__(self, engine, profile_runtime=None) -> None:
        self._engine = engine
        self._profile_runtime = profile_runtime
        self._gate = None
        self._gate_paths: tuple[str, str] | None = None

    def need_gate(self):
        """(need gate, profile id) for the current engine, or None without a
        real store (W3-7d, M-16). One gate per store, so its cache survives."""
        from superlocalmemory.core.need_gate import Gate
        from superlocalmemory.outcomes import receipts

        home, db_path = receipts.engine_paths(self._engine)
        if home is None or db_path is None:
            return None
        paths = (str(home), str(db_path))
        if self._gate is None or self._gate_paths != paths:
            self._gate, self._gate_paths = Gate(home, db_path), paths
        return self._gate, str(getattr(self._engine, "profile_id", "") or "default")

    def set_engine(self, engine) -> None:
        """Replace the engine while the profile runtime is exclusive."""
        self._engine = engine

    def recall(self, query: str, limit: int = 10, session_id: str = "") -> dict:
        from contextlib import nullcontext

        lease = (
            self._profile_runtime.operation()
            if self._profile_runtime is not None
            else nullcontext()
        )
        with lease:
            out = self._recall(query, limit=limit, session_id=session_id)
        from superlocalmemory.core import recall_deadline

        if recall_deadline.expired():
            # The hook stopped waiting before this finished: the agent got nothing, so no
            # receipt (it would say "delivered") and no swap (A-14, D-47).
            logger.info("hook recall finished after its client's deadline: nothing recorded")
            return {"ok": False, "error": "deadline_passed", "results": []}
        out = self._not_yet_shown(out, session_id)
        swap = self._swap(out)
        if swap is not None and swap.at is not None:
            from superlocalmemory.outcomes import swaps

            out = {**out, "results": swaps.apply(out.get("results") or [], swap)}
        self._receipt(query, session_id, out, swap)
        return out

    def _not_yet_shown(self, out: dict, session_id: str) -> dict:
        """WS-4: a hook never re-injects a memory this conversation already got
        (from any delivery: session start, an earlier prompt, an explicit
        recall). Read from the delivery receipts; on any failure nothing is
        dropped. The receipt then records only what is still delivered."""
        results = out.get("results") or []
        if not results or not session_id:
            return out
        try:
            from superlocalmemory.core.need_gate import shown_in_session
            from superlocalmemory.outcomes import receipts

            _home, db_path = receipts.engine_paths(self._engine)
            if db_path is None:
                return out
            shown = shown_in_session(
                db_path, str(getattr(self._engine, "profile_id", "") or ""), session_id)
        except Exception as exc:  # noqa: BLE001 - fail open: show, never hide
            logger.info("already-shown check skipped: %s", exc)
            return out
        if not shown:
            return out
        kept = [r for r in results if str(r.get("fact_id") or "") not in shown]
        return {**out, "results": kept, "result_count": len(kept),
                "already_shown": len(results) - len(kept)}

    def _swap(self, out: dict):
        """D-46: this hook answer's logged adjacent swap, or None."""
        try:
            import uuid

            from superlocalmemory.outcomes import receipts, swaps

            return swaps.decide(receipts.engine_paths(self._engine)[0],
                                f"dlv_{uuid.uuid4().hex}", len(out.get("results") or []))
        except Exception as exc:
            logger.info("hook recall swap skipped: %s", exc)
            return None

    def _receipt(self, query: str, session_id: str, out: dict, swap=None) -> None:
        """W3-1: the queue serves hooks only, so its answers are ``hook_recall``
        deliveries. Queued for the background writer; never raises."""
        try:
            from superlocalmemory.outcomes import receipts

            pull = receipts.pull_from_results(
                self._engine, path="hook_recall",
                profile_id=str(getattr(self._engine, "profile_id", "") or ""),
                session_id=session_id, query=query, results=out.get("results"),
                client="hook", recall_query_id=out.get("query_id"), swap=swap)
            if pull is not None:
                receipts.submit_pull(pull)
        except Exception as exc:
            logger.info("hook recall receipt skipped: %s", exc)

    def _recall(self, query: str, limit: int = 10, session_id: str = "") -> dict:
        response = self._engine.recall(
            query, limit=limit, session_id=session_id or None,
        )
        memory_ids = list({
            r.fact.memory_id for r in response.results[:limit]
            if r.fact.memory_id
        })
        memory_map = (
            self._engine._db.get_memory_content_batch(
                memory_ids, self._engine.profile_id,
                include_global=True, include_shared=True,
            )
            if memory_ids else {}
        )
        # v3.6.6: same shared chokepoint as the HTTP route — identical output.
        from superlocalmemory.core.kind_query import engine_display_min_confidence
        from superlocalmemory.retrieval.media_channel import memory_sources
        from superlocalmemory.server.recall_serializer import (
            recall_response_metadata,
            serialize_recall_response,
        )
        _rc = getattr(self._engine._config, "retrieval", None)
        results, no_confident_match = serialize_recall_response(
            response,
            limit=limit,
            memory_map={k: _sanitize_json_text(v) for k, v in memory_map.items()},
            source_map=memory_sources(self._engine._db, memory_ids),
            per_fact_max=getattr(_rc, "recall_per_fact_max_chars", 2400),
            total_max=getattr(_rc, "recall_total_max_chars", 12000),
            # Option B: markers only on session-bearing recalls. A marker can
            # only buy a learning signal when a pending_outcomes row exists
            # to settle, and those exist only when session_id is present.
            include_marker=bool(session_id),
            display_min_confidence=engine_display_min_confidence(self._engine),
        )
        for _r in results:
            _r["content"] = _sanitize_json_text(_r.get("content", ""))
        from superlocalmemory.server.answer_receipt import with_why

        results = with_why(results)
        return {
            "ok": True,
            "query": query,
            "query_type": response.query_type,
            "result_count": len(results),
            "retrieval_time_ms": round(response.retrieval_time_ms, 1),
            "channel_weights": {
                k: round(v, 3)
                for k, v in (response.channel_weights or {}).items()
            },
            "total_candidates": getattr(response, "total_candidates", 0),
            "results": results,
            "no_confident_match": no_confident_match,
            **recall_response_metadata(response),
        }


def _bind_unbound_remote_keys(active_profile: str) -> None:
    """Bind remote keys made before 4.1.20 to the profile active at this start.

    Those keys have been reaching whatever profile was active; binding them to
    it keeps them working there and nowhere else. A key that cannot be bound
    (an untrusted or unwritable key store) stays refused - never unbounded.
    """
    try:
        from superlocalmemory.server.remote_keys import default_store

        default_store().bind_unbound(active_profile)
    except Exception as exc:  # noqa: BLE001 — remote keys stay refused, daemon starts
        logger.warning("Could not bind older remote keys to a profile (%s); they are "
                       "refused until 'slm remote keys list' binds them.", exc)


def _configure_scale_backends(engine, config) -> None:
    """Attach optional graph/vector backends to one initialized engine."""
    try:
        from superlocalmemory.core.backend_orchestrator import (
            BackendOrchestrator,
            set_orchestrator,
        )

        orchestrator = BackendOrchestrator(config=config, db=engine._db)
        orchestrator.on_daemon_start()
        set_orchestrator(orchestrator)
        cozo_backend = orchestrator.get_graph_backend()
        lancedb_backend = orchestrator.get_vector_backend()
        retrieval = getattr(engine, "_retrieval_engine", None)
        if retrieval is not None:
            entity_graph = getattr(retrieval, "_entity", None)
            if (
                entity_graph is not None
                and cozo_backend is not None
                and orchestrator.graph_retrieval_ready()
            ):
                entity_graph._cozo = cozo_backend
            semantic = getattr(retrieval, "_semantic", None)
            if semantic is not None and lancedb_backend is not None:
                semantic.set_scale_vector_backend(lancedb_backend)
            elif semantic is not None:  # attached once its missing vectors are in (#368)
                orchestrator.when_vectors_ready(semantic.set_scale_vector_backend)
        logger.info(
            "BackendOrchestrator: ready (cozo=%s, lancedb=%s)",
            "active" if cozo_backend else "off",
            "active" if lancedb_backend else "off",
        )
    except Exception as exc:
        logger.warning("BackendOrchestrator init failed (non-fatal): %s", exc)


def _hot_reconfigure_engine(application, new_config, *, mode_change: bool) -> None:
    """Build and publish one coherent daemon engine for a saved config."""
    from superlocalmemory.core.engine import MemoryEngine

    old_engine = getattr(application.state, "engine", None)
    new_engine = MemoryEngine(new_config)
    try:
        if mode_change:
            # A mode switch may change the embedding dimension.  VectorStore
            # detects the mismatch on init and rebuilds the vec0 table at the
            # new dimension automatically (see VectorStore._ensure_vec0_table).
            logger.info(
                "Mode change detected: vector index will be rebuilt at new "
                "embedding dimension if dimension changed."
            )
        new_engine.initialize()
        new_config.save(mode_change=mode_change)
    except BaseException:
        new_engine.close()
        raise

    canonical_remember = getattr(
        application.state,
        "canonical_remember_runtime",
        None,
    )
    if canonical_remember is not None:
        try:
            canonical_remember.rebind_engine(new_engine)
        except BaseException:
            new_engine.close()
            raise

    # The profile transition barrier is exclusive here. Publish every
    # long-lived reference before closing the former engine.
    application.state.engine = new_engine
    application.state.config = new_config
    global _engine
    _engine = new_engine
    _observe_buffer.set_engine(new_engine)
    adapter = getattr(application.state, "engine_recall_adapter", None)
    if adapter is not None:
        adapter.set_engine(new_engine)
    _configure_scale_backends(new_engine, new_config)

    old_health_stop = getattr(application.state, "recall_health_stop", None)
    if old_health_stop is not None:
        old_health_stop.set()
    try:
        from superlocalmemory.server.recall_health import start_recall_health_monitor

        runtime = getattr(application.state, "profile_runtime", None)
        _thread, health_stop, _state = start_recall_health_monitor(
            new_engine, runtime=runtime,
        )
        application.state.recall_health_stop = health_stop
    except Exception as exc:
        application.state.recall_health_stop = None
        logger.warning("recall-health restart failed (non-fatal): %s", exc)

    if old_engine is not None and old_engine is not new_engine:
        old_engine.close()


# ---------------------------------------------------------------------------
# v3.4.32: Recall-priority gate for the pending materializer.
# All /remember writes go to pending.db and return fast; a background
# thread drains pending while yielding to any in-flight /search.
# See ``superlocalmemory.core.recall_gate``.
# ---------------------------------------------------------------------------

from superlocalmemory.core.recall_gate import (  # noqa: E402 - late import, order kept
    in_flight as _recalls_in_flight,
)
from superlocalmemory.core.recall_gate import (  # noqa: E402 - late import, order kept
    recalls_needing_embedder as _recalls_needing_embedder,
)

# v3.4.38: Module-level engine reference for the pending materializer.
# Set by the FastAPI lifespan after engine.initialize(). Was missing before,
# causing "name '_engine' is not defined" errors that blocked materialization
# of pending memories — they accumulated forever, only being processed at
# daemon startup via engine._process_pending_memories().
_engine = None
_profile_runtime = None


def _emit_event(
    event_type: str,
    payload: dict | None = None,
    *,
    source_agent: str = "http_client",
) -> None:
    """Emit a best-effort EventBus event from an HTTP write path.

    Mirrors mcp.shared.emit_event but tags source_protocol="http" so the
    dashboard can distinguish HTTP traffic from MCP tool calls. Never raises
    — a bus failure must not affect the caller's response.
    """
    try:
        from superlocalmemory.infra.event_bus import EventBus
        from superlocalmemory.server.routes.helpers import DB_PATH
        bus = EventBus.get_instance(DB_PATH)
        bus.emit(
            event_type,
            payload=payload,
            source_agent=source_agent,
            source_protocol="http",
        )
    except Exception as exc:
        logger.debug("EventBus emit failed (%s): %s", event_type, exc)


# v3.4.53: Limit concurrent full (non-fast) recalls. Without this, N parallel
# /recall calls spawn N × full-recall threads → Ollama serialises, reranker
# lock queues, and total wall time is N × single-recall-time. 3 concurrent
# full recalls gives parallelism benefit without resource oversaturation.
# The semaphore, budget and sanitiser live in server/recall_core.py (4.1.21),
# shared by /recall and saved views; the old names stay importable.
from superlocalmemory.server.recall_core import (  # noqa: E402
    RECALL_SEMAPHORE as _recall_semaphore,  # noqa: F401 — kept importable
)
from superlocalmemory.server.recall_core import (  # noqa: E402
    recall_budget_s as _recall_budget_s,  # noqa: F401 — kept importable
)
from superlocalmemory.server.recall_core import (  # noqa: E402
    sanitize_json_text as _sanitize_json_text,
)


def _recall_tags_param(tags: list[str] | None) -> str | list[str] | None:
    """``?tags=`` as FastAPI hands it back, resolved to what ``Facets.of``
    expects to parse.

    A single ``?tags=a,b`` arrives as a ONE-element list (``["a,b"]``) —
    indistinguishable, in HTTP, from a caller who meant exactly one label
    that happens to contain a comma via the repeated-param form. The common
    case wins: one element is treated as the comma-separated STRING form (so
    it splits into two labels), and two-or-more elements are treated as the
    real LIST form (so a repeated ``?tags=a,b&tags=c`` keeps "a,b" as one
    label — the documented way to carry a comma-bearing label over HTTP).
    """
    if not tags:
        return None
    return tags[0] if len(tags) == 1 else list(tags)


def _facet_kwargs(project: str, saved_by: str, about: str, kind: str | None = None,
                  prefer_project: str = "", tags: object = None,
                  tags_match: str = "all", project_strict: bool = False) -> dict:
    """{"facets": ...} when any recall facet was given, else {} (stand-ins
    of the engine need not know about facets).

    ``kind`` (4.1.19 WP8) is already validated/normalized by the caller
    (``core.kind_query.resolve_kind``) — a defect found in 6722466b: kind was
    originally applied AFTER retrieval (in serialize_recall_response), which
    let the answer check judge a different, unfiltered top-3 than what the
    caller was shown. As a facet it is matched inside retrieval, after
    fusion, before the answer check — exactly where project/saved_by/about
    already run — so the judge and the caller always see the same memories.

    ``tags`` (4.1.22): a list (repeated ``?tags=``) or a single
    comma-separated string; ``Facets.of`` parses either the same way.
    """
    from superlocalmemory.retrieval.facets import Facets

    facets = Facets.of(project=project, agent=saved_by, about=about, kind=kind,
                       prefer_project=prefer_project, tags=tags, tags_match=tags_match,
                       project_strict=project_strict)
    return {} if facets.empty else {"facets": facets}


# The over-budget keyword answer lives in server/recall_fallback.py; the old
# name stays importable for callers and tests.
from superlocalmemory.server.recall_fallback import (  # noqa: E402
    recall_keyword_fallback as _recall_keyword_fallback,  # noqa: F401 — kept importable
)

# v3.4.52: Embedding model warm state. Set to True by the async pre-warm
# thread once Ollama has loaded the embedding model. /health reports this
# so MCP clients can wait for warm state before issuing recall calls.
_embedding_warm: bool = False
# 4.1.22: the reason the LAST warmup attempt failed (e.g. a first-run Mode A
# embedder with no cached model and no network), so a daemon permanently
# stuck warming says why instead of looking identical to one still loading
# normally. Cleared on a successful warm; sanitized by warmup_error's
# sanitized_warmup_error() -- this reaches /health, which an
# unauthenticated remote caller can also see loopback-adjacent fields of.
_embedding_warmup_error: str | None = None


def upgrade_banner(previous: str, current: str) -> str:
    """The log line for the first start after an upgrade.

    It used to promise every user a fixed fact count ("18 thousand plus") --
    a number from one developer's store, printed to a user with twelve. It now
    states only what is true for every store: memories are kept, and a store
    change is preceded by a restore point.
    """
    return (f"[slm] upgraded {previous} → {current}. Data migrations run in a moment; "
            "your memories are kept, and a restore point is taken before any change "
            "to the store. Changelog: "
            "https://github.com/qualixar/superlocalmemory/blob/main/CHANGELOG.md")


# ---------------------------------------------------------------------------
# Observation debounce buffer (migrated from daemon.py)
# ---------------------------------------------------------------------------

class ObserveBuffer:
    """Durable observation admission with a short duplicate window.

    An accepted observation is submitted to M018 before ``enqueue`` returns.
    The timer clears only the in-memory duplicate set; it never owns evidence
    or delays persistence.
    """

    def __init__(self, debounce_sec: float = 3.0):
        self._debounce_sec = debounce_sec
        self._seen: set[str] = set()
        self._lock = threading.Lock()
        self._timer: threading.Timer | None = None
        self._engine = None

    def set_engine(self, engine) -> None:
        self._engine = engine

    def enqueue(
        self, content: str, *, trusted_actor_id: str = "", profile_id: str = "",
    ) -> dict:
        # The hash is only a duplicate-window and idempotency key; the text
        # that is previewed, evented and stored is the prepared one. A routed
        # workspace is part of it, so the same words observed in two
        # workspaces are two observations.
        content_hash = hashlib.sha256(
            (f"{profile_id}\x00{content}" if profile_id else content).encode("utf-8")
        ).hexdigest()
        from superlocalmemory.memory_core import prepare_user_text

        content = prepare_user_text(
            getattr(self._engine, "_config", None), content,
        ).text
        with self._lock:
            if content_hash in self._seen:
                return {"captured": False, "reason": "duplicate within debounce window"}
            self._seen.add(content_hash)
            window_size = len(self._seen)
            if self._timer is not None:
                self._timer.cancel()
            self._timer = threading.Timer(self._debounce_sec, self._clear_seen)
            self._timer.daemon = True
            self._timer.start()
        _emit_event(
            "memory.observed",
            payload={
                "content_hash": content_hash,
                "content_preview": content[:120],
                "buffer_size": window_size,
            },
        )
        if self._engine is None:
            with self._lock:
                self._seen.discard(content_hash)
            return {
                "captured": False,
                "durable": False,
                "reason": "memory engine unavailable",
            }

        try:
            from superlocalmemory.core.engine_ingestion import (
                build_engine_ingestion_command,
            )
            from superlocalmemory.core.ingestion_command import IngestionRequest
            from superlocalmemory.hooks import rules_engine
            from superlocalmemory.hooks.auto_capture import AutoCapture

            # The person's own switches: until 4.2.47 this path read none of them.
            decision = AutoCapture(config=rules_engine.load().get_capture_config()).evaluate(content)
            if not decision.capture:
                _emit_event(
                    "memory.dropped",
                    payload={
                        "reason": decision.reason,
                        "content_preview": content[:120],
                    },
                )
                return {
                    "captured": False,
                    "durable": False,
                    "reason": decision.reason,
                    "category": decision.category,
                    "confidence": round(decision.confidence, 3),
                }

            # Only what was decided, fixed or preferred is kept of a long message.
            kept = prepare_user_text(
                getattr(self._engine, "_config", None), decision.text or content,
            ).text
            scope_config = getattr(self._engine._config, "scope", None)
            scope = getattr(scope_config, "default_scope", "personal")
            command = build_engine_ingestion_command(self._engine)
            receipt = command.submit(IngestionRequest(
                content=kept,
                profile_id=profile_id or self._engine._profile_id,
                source_type="http-observe",
                idempotency_key=f"observe:v1:{content_hash}",
                metadata={
                    "source": "auto-capture",
                    "category": decision.category,
                    "confidence": decision.confidence,
                },
                scope=scope,
                trusted_actor_id=trusted_actor_id or _materializer_actor_id(),
            ))
            _emit_event(
                "memory.captured",
                payload={
                    "operation_id": receipt.operation_id,
                    "category": decision.category,
                    "confidence": decision.confidence,
                    "content_preview": content[:120],
                },
            )
            return {
                "captured": True,
                "durable": True,
                "queued": receipt.state.value != "complete",
                "operation_id": receipt.operation_id,
                "fact_ids": list(receipt.fact_ids),
                "materialization_state": receipt.state.value,
                "category": decision.category,
                "confidence": round(decision.confidence, 3),
            }
        except Exception as exc:
            with self._lock:
                self._seen.discard(content_hash)
            logger.warning(
                "ObserveBuffer: durable admission failed for content %.40r: %s",
                content,
                exc,
            )
            _emit_event(
                "memory.dropped",
                payload={
                    "reason": "durable admission failed",
                    "content_preview": content[:120],
                },
            )
            return {
                "captured": False,
                "durable": False,
                "reason": "durable admission failed",
                "error": "internal error",
            }

    def _clear_seen(self) -> None:
        with self._lock:
            self._seen.clear()
            self._timer = None

    def _flush(self) -> None:
        """Compatibility alias: no evidence is buffered in V3.7."""
        self._clear_seen()

    def flush_sync(self) -> None:
        """Clear duplicate-window state for shutdown."""
        if self._timer is not None:
            self._timer.cancel()
        self._clear_seen()


_observe_buffer = ObserveBuffer(
    debounce_sec=float(os.environ.get("SLM_OBSERVE_DEBOUNCE_SEC", "3.0"))
)


# ---------------------------------------------------------------------------
# Idle watchdog (opt-in)
# ---------------------------------------------------------------------------

_last_activity = time.monotonic()


def _request_graceful_shutdown() -> None:
    """Ask this process's server to shut down the way Ctrl+C would.

    ``os.kill(os.getpid(), SIGTERM)`` is that request on POSIX, but on Windows
    it is ``TerminateProcess``: the process dies on the spot, the lifespan
    shutdown never runs, nothing is flushed, and the daemon's descriptor, PID
    and port files are left behind for the next start to trip over.
    ``signal.raise_signal`` delivers SIGTERM inside this process on every
    platform, to the handler the server installed for it.
    """
    signal.raise_signal(signal.SIGTERM)


def _start_idle_watchdog(timeout_sec: int) -> None:
    """Auto-shutdown after idle. Only if timeout > 0."""
    if timeout_sec <= 0:
        return

    def _watch():
        while True:
            time.sleep(30)
            idle = time.monotonic() - _last_activity
            if idle > timeout_sec:
                logger.info("Daemon idle for %ds, shutting down", int(idle))
                _request_graceful_shutdown()
                break

    t = threading.Thread(target=_watch, daemon=True, name="idle-watchdog")
    t.start()


# ---------------------------------------------------------------------------
# Periodic full consolidation (4.0.8)
# ---------------------------------------------------------------------------
#
# Steps 8-11 of ConsolidationEngine — behavioural assertions, soft prompts,
# skill performance, skill evolution — had no automatic trigger at all. The
# session-end hook is the fast path; this timer is the guarantee, because a hook
# that does not fire is indistinguishable from a feature that does not exist.
#
# Two constraints shape the schedule:
#
#   1. Remember and recall latency must not move. So the pass only starts when
#      the daemon has served nothing for _CONSOLIDATION_IDLE_SEC. Consolidation
#      is catch-up work; there is never a reason for it to compete with a live
#      request. If the machine is busy every time we look, we simply skip and
#      check again next tick.
#   2. It must not pile up. run_full_consolidation() holds a lock and skips
#      rather than queues, so a slow pass cannot be overlapped by the next tick
#      or by the session-end hook.

#: How often to consider running. Not how often it runs.
_CONSOLIDATION_CHECK_SEC = int(os.environ.get("SLM_CONSOLIDATION_CHECK_SEC", 900))

#: Minimum quiet period before a scheduled pass may start.
_CONSOLIDATION_IDLE_SEC = int(os.environ.get("SLM_CONSOLIDATION_IDLE_SEC", 300))

#: Minimum gap between two scheduled passes.
_CONSOLIDATION_MIN_GAP_SEC = int(
    os.environ.get("SLM_CONSOLIDATION_MIN_GAP_SEC", 6 * 3600)
)

#: Delay before the first check, so daemon startup is never slowed by it.
_CONSOLIDATION_FIRST_DELAY_SEC = int(
    os.environ.get("SLM_CONSOLIDATION_FIRST_DELAY_SEC", 120)
)


async def _consolidation_timer_loop(application: FastAPI) -> None:
    """Run full consolidation on a schedule, but only while the daemon is idle."""
    from superlocalmemory.server.consolidation_runner import run_full_consolidation

    await asyncio.sleep(_CONSOLIDATION_FIRST_DELAY_SEC)
    last_run = 0.0

    while True:
        try:
            await asyncio.sleep(_CONSOLIDATION_CHECK_SEC)

            now = time.monotonic()
            if last_run and (now - last_run) < _CONSOLIDATION_MIN_GAP_SEC:
                continue
            if (now - _last_activity) < _CONSOLIDATION_IDLE_SEC:
                continue  # busy — try again next tick

            # get_engine_lazy, not state.engine directly: a mode switch nulls
            # state.engine, and reading it raw would silently disable scheduled
            # consolidation until the next daemon restart.
            from superlocalmemory.server.routes.helpers import get_engine_lazy

            engine = get_engine_lazy(application.state)
            profile_id = getattr(engine, "profile_id", None) if engine else None
            if not profile_id:
                continue

            result = await run_full_consolidation(
                application.state, profile_id, trigger="timer",
            )
            # Only a pass that actually ran resets the clock; a skip must not
            # buy another six hours of silence.
            if not result.get("skipped"):
                last_run = time.monotonic()
        except asyncio.CancelledError:
            raise
        except Exception:
            # Never let a bad pass kill the loop — that would silently disable
            # consolidation for the life of the daemon, which is the failure
            # mode this timer exists to end. Log loudly and try again.
            logger.exception("scheduled consolidation failed; will retry")


# ---------------------------------------------------------------------------
# Legacy port TCP redirect (backward compat for port 8767): server/legacy_port
# ---------------------------------------------------------------------------

from superlocalmemory.server.legacy_port import (  # noqa: E402 - re-exported
    maybe_start_legacy_redirect as _maybe_start_legacy_redirect,
)
from superlocalmemory.server.legacy_port import (  # noqa: E402 - late import, order kept
    start_legacy_redirect as _start_legacy_redirect,  # noqa: F401 - re-exported
)

# ---------------------------------------------------------------------------
# Lifespan
# ---------------------------------------------------------------------------

def _warm_spreading_activation(engine, runtime) -> bool:
    """Pre-warm the spreading-activation channel for the active profile.

    The ``--fast`` warmup recalls deliberately skip spreading activation (and the
    Mode-C remote agentic verification), which left the first FULL user recall
    paying the cold graph-load cost: the ``graph_edges`` + ``association_edges``
    page cache and the ``fact_importance`` PageRank/community cache. This warms
    that channel directly — pure local graph work, never a remote/LLM call — so
    the first full recall is warm. Fail-soft; returns True only when it ran.
    """
    try:
        retr = getattr(engine, "_retrieval_engine", None)
        sa = getattr(retr, "_spreading_activation", None) if retr else None
        embedder = getattr(retr, "_embedder", None) if retr else None
        if sa is None or embedder is None or not hasattr(embedder, "embed"):
            return False
        query_embedding = embedder.embed("memory recall performance")
        if query_embedding is None:
            return False
        active_pid = getattr(engine, "profile_id", "default") or "default"
        lease = runtime.operation_nowait() if runtime is not None else None
        if lease is not None:
            with lease as snap:
                if snap is None:
                    return False
                sa.search(query_embedding, profile_id=active_pid, top_k=7)
        else:
            sa.search(query_embedding, profile_id=active_pid, top_k=7)
        # v3.8.5: pre-load the per-profile graph-metrics cache (PageRank +
        # community for every fact) here in the background, so the FIRST real
        # recall does not pay the ~12k-row load on its hot path.  Observed as a
        # large chunk of the 8-13s "cold first query" spike: the metrics cache
        # was loading lazily during the user's first recall instead of at boot.
        try:
            sa._load_graph_metrics_cache(active_pid)
        except Exception:
            pass
        # v3.8.5: warm the EntityGraphChannel's in-memory adjacency cache (ALL
        # ~208K edges + entity maps + graph metrics, ~18 MB) at boot.  This was
        # the dominant cause of the "cold first query" spike (8-13s): the cache
        # loaded lazily on the FIRST real recall that routed to the entity
        # channel, not during warmup.  Force it here via the channel's own
        # search entry so it is warm before any user query.
        try:
            entity_channel = getattr(retr, "_entity", None)
            if entity_channel is not None:
                entity_channel.search(
                    "memory graph adjacency warmup", active_pid, top_k=5,
                )
        except Exception:
            pass
        logger.info(
            "Spreading-activation graph pre-warmed for profile %s", active_pid,
        )
        return True
    except Exception as exc:
        logger.warning("Spreading-activation warmup failed (non-fatal): %s", exc)
        return False


def _set_source_quality_repair_status(application, **updates) -> dict:
    current = getattr(
        application.state, "source_quality_repair_status", {},
    )
    status = {**current, **updates}
    application.state.source_quality_repair_status = status
    return status


def _schedule_fact_entity_association_repair(
    application,
    memory_db_path: Path,
    *,
    batch_size: int = 250,
    tick_seconds: float = 1.0,
) -> asyncio.Task:
    """Schedule bounded M028 backfill only after readiness is published."""
    from superlocalmemory.storage.migrations.M028_fact_entity_associations import (
        get_repair_status,
    )

    durable = get_repair_status(Path(memory_db_path))
    application.state.fact_entity_association_repair_status = {
        **durable,
        "source": "startup_background_repair",
        "batch_size": batch_size,
    }
    task = asyncio.create_task(
        _fact_entity_association_repair_loop(
            application,
            Path(memory_db_path),
            batch_size=batch_size,
            tick_seconds=tick_seconds,
        ),
        name="fact-entity-association-upgrade-repair",
    )
    application.state.fact_entity_association_repair_task = task
    return task


async def _fact_entity_association_repair_loop(
    application,
    memory_db_path: Path,
    *,
    batch_size: int,
    tick_seconds: float,
) -> None:
    from superlocalmemory.storage.migrations.M028_fact_entity_associations import (
        get_repair_status,
        repair_fact_entity_associations,
    )

    consecutive_failures = 0
    try:
        while True:
            try:
                await asyncio.to_thread(
                    repair_fact_entity_associations,
                    memory_db_path,
                    batch_size=batch_size,
                    max_batches=1,
                )
                durable = await asyncio.to_thread(
                    get_repair_status, memory_db_path,
                )
            except sqlite3.Error as exc:
                consecutive_failures += 1
                retry_delay = min(
                    _FACT_ENTITY_REPAIR_MAX_RETRY_SECONDS,
                    max(
                        _FACT_ENTITY_REPAIR_MIN_RETRY_SECONDS,
                        float(tick_seconds),
                    ) * (2 ** min(consecutive_failures - 1, 10)),
                )
                try:
                    durable = await asyncio.to_thread(
                        get_repair_status, memory_db_path,
                    )
                except sqlite3.Error:
                    durable = getattr(
                        application.state,
                        "fact_entity_association_repair_status",
                        {},
                    )
                application.state.fact_entity_association_repair_status = {
                    **durable,
                    "state": "retrying",
                    "source": "startup_background_repair",
                    "batch_size": batch_size,
                    "last_error": (
                        durable.get("last_error") or type(exc).__name__
                    ),
                    "retry_attempt": consecutive_failures,
                    "retry_delay_seconds": retry_delay,
                }
                await asyncio.sleep(retry_delay)
                continue

            consecutive_failures = 0
            application.state.fact_entity_association_repair_status = {
                **durable,
                "source": "startup_background_repair",
                "batch_size": batch_size,
                "retry_attempt": 0,
                "retry_delay_seconds": 0.0,
            }
            if durable["state"] == "complete":
                break
            await asyncio.sleep(max(0.0, float(tick_seconds)))
        # Then index every fact M028 never reached (storage/entity_index.py).
        from superlocalmemory.server.entity_index_repair import (
            run_entity_index_backfill,
            run_entity_index_gap_sweep,
        )

        await run_entity_index_backfill(
            application, memory_db_path,
            batch_size=batch_size, tick_seconds=tick_seconds,
        )
        # Q7: the one-time backfill above only ever covers facts up to the
        # rowid snapshot it took when it first ran. The gap sweep runs for the
        # rest of the process's life, in bounded batches, so a fact written by
        # a path that bypasses the real-time indexing hook (an older version
        # reached by a downgrade, a restore, a direct import) is found and
        # repaired whenever it was introduced. It is its OWN task: this repair
        # task still finishes, as its callers and the shutdown path expect.
        sweep = asyncio.create_task(
            run_entity_index_gap_sweep(
                application, memory_db_path,
                batch_size=batch_size, tick_seconds=tick_seconds,
            ),
            name="entity-index-gap-sweep",
        )
        sweep.add_done_callback(_log_gap_sweep_end)
        application.state.entity_index_gap_sweep_task = sweep
    except asyncio.CancelledError:
        raise
    except Exception as exc:
        durable = await asyncio.to_thread(get_repair_status, memory_db_path)
        application.state.fact_entity_association_repair_status = {
            **durable,
            "source": "startup_background_repair",
            "batch_size": batch_size,
            "last_error": durable.get("last_error") or type(exc).__name__,
        }


def _log_gap_sweep_end(task: asyncio.Task) -> None:
    if not task.cancelled() and task.exception() is not None:
        logger.warning("Entity index gap sweep stopped: %r", task.exception())


async def _cancel_fact_entity_association_repair(application) -> None:
    for name in ("fact_entity_association_repair_task", "entity_index_gap_sweep_task"):
        task = getattr(application.state, name, None)
        if task is None:
            continue
        if not task.done():
            task.cancel()
        try:
            await task
        except asyncio.CancelledError:
            pass
        except Exception:  # noqa: BLE001 — already logged by its done-callback
            pass


def _schedule_source_quality_repair(
    application,
    memory_db_path: Path,
    learning_db_path: Path,
    *,
    batch_size: int = 25,
    tick_seconds: float = 1.0,
) -> asyncio.Task:
    """Schedule post-readiness repair without awaiting historical DB work."""
    _set_source_quality_repair_status(
        application,
        state="scheduled",
        source="startup_background_repair",
        batch_size=batch_size,
        profiles=[],
        completed_profiles=[],
        profile_results={},
        batches_completed=0,
        scanned=0,
        observations=0,
        last_error=None,
    )
    task = asyncio.create_task(
        _source_quality_repair_loop(
            application,
            Path(memory_db_path),
            Path(learning_db_path),
            batch_size=batch_size,
            tick_seconds=tick_seconds,
        ),
        name="source-quality-upgrade-repair",
    )
    application.state.source_quality_repair_task = task
    return task


async def _repair_one_source_quality_profile(
    memory_db_path: Path,
    learning_db_path: Path,
    profile_id: str,
    batch_size: int,
) -> dict[str, int | bool]:
    worker = asyncio.create_task(
        asyncio.to_thread(
            repair_historical_source_quality,
            memory_db_path,
            learning_db_path,
            profile_id,
            batch_size=batch_size,
            max_batches=1,
        ),
        name=f"source-quality-repair-batch-{profile_id}",
    )
    try:
        return await asyncio.shield(worker)
    except asyncio.CancelledError:
        # Cancellation cannot stop a running worker thread. Await the bounded
        # batch so SQLite writes finish before daemon teardown closes storage.
        await worker
        raise


def _record_source_quality_repair_result(
    application,
    profile_id: str,
    result: dict[str, int | bool],
) -> bool:
    current = getattr(
        application.state, "source_quality_repair_status", {},
    )
    completed = set(current.get("completed_profiles", []))
    if result["complete"]:
        completed.add(profile_id)
    results = {
        **current.get("profile_results", {}),
        profile_id: result,
    }
    _set_source_quality_repair_status(
        application,
        profile_results=results,
        completed_profiles=sorted(completed),
        batches_completed=int(current.get("batches_completed", 0)) + 1,
        scanned=int(current.get("scanned", 0)) + int(result["scanned"]),
        observations=int(current.get("observations", 0))
        + int(result["observations"]),
    )
    return not bool(result["complete"])


async def _source_quality_repair_tick(
    application,
    memory_db_path: Path,
    learning_db_path: Path,
    profiles: list[str],
    *,
    batch_size: int,
) -> list[str]:
    _set_source_quality_repair_status(
        application,
        state="running",
        profiles=profiles,
        current_batch_size=batch_size,
        last_error=None,
    )
    pending = []
    for profile_id in profiles:
        result = await _repair_one_source_quality_profile(
            memory_db_path, learning_db_path, profile_id, batch_size,
        )
        if _record_source_quality_repair_result(
            application, profile_id, result,
        ):
            pending.append(profile_id)
        await asyncio.sleep(0)
    return pending


async def _discover_source_quality_profiles(
    memory_db_path: Path,
    pending: list[str] | None,
    completed: list[str],
) -> list[str]:
    discovered = await asyncio.to_thread(
        enumerate_source_quality_repair_profiles,
        memory_db_path,
    )
    return sorted(
        (set(pending or []) | set(discovered)) - set(completed),
    )


async def _source_quality_repair_loop(
    application,
    memory_db_path: Path,
    learning_db_path: Path,
    *,
    batch_size: int,
    tick_seconds: float,
) -> None:
    """Run one resumable repair batch per discovered profile and tick."""
    pending: list[str] | None = None
    next_refresh = 0.0
    successful_ticks = 0
    try:
        while True:
            try:
                now = time.monotonic()
                if pending is None or now >= next_refresh:
                    status = getattr(
                        application.state,
                        "source_quality_repair_status",
                        {},
                    )
                    pending = await _discover_source_quality_profiles(
                        memory_db_path,
                        pending,
                        status.get("completed_profiles", []),
                    )
                    next_refresh = (
                        now + _SOURCE_QUALITY_PROFILE_REFRESH_SECONDS
                    )
                adaptive_batch = min(
                    _SOURCE_QUALITY_MAX_BATCH_SIZE,
                    batch_size * (2 ** min(successful_ticks, 4)),
                )
                pending = await _source_quality_repair_tick(
                    application,
                    memory_db_path,
                    learning_db_path,
                    pending,
                    batch_size=adaptive_batch,
                )
            except (SourceQualityRepairUnavailable, sqlite3.Error):
                _set_source_quality_repair_status(
                    application,
                    state="retrying",
                    last_error="storage_temporarily_unavailable",
                )
            except Exception as exc:  # F6 fix: broad catch keeps loop alive
                # Any unexpected exception in a single tick (e.g. malformed JSON
                # blob, AttributeError from a half-migrated schema) must not kill
                # the entire repair loop.  Log and continue to next iteration.
                logger.warning(
                    "source-quality repair tick failed unexpectedly: %s — "
                    "loop continues",
                    exc,
                    exc_info=True,
                )
                _set_source_quality_repair_status(
                    application,
                    state="retrying",
                    last_error=type(exc).__name__,
                )
            else:
                successful_ticks += 1
            if pending == []:
                _set_source_quality_repair_status(application, state="complete")
                return
            await asyncio.sleep(max(0.0, float(tick_seconds)))
    except asyncio.CancelledError:
        _set_source_quality_repair_status(application, state="cancelled")
        raise
    except Exception as exc:
        logger.warning("source-quality startup repair failed: %s", exc)
        _set_source_quality_repair_status(
            application, state="failed", last_error=type(exc).__name__,
        )


async def _cancel_source_quality_repair(application) -> None:
    task = getattr(application.state, "source_quality_repair_task", None)
    if task is None:
        return
    if not task.done():
        task.cancel()
    try:
        await task
    except asyncio.CancelledError:
        pass


def _release_canonical_remember_runtime(application, runtime=None) -> bool:
    """Release the writer lease without discarding a still-running runtime."""
    runtime = (
        runtime
        if runtime is not None
        else getattr(application.state, "canonical_remember_runtime", None)
    )
    if runtime is None:
        return True
    try:
        runtime.stop()
    except Exception as exc:  # pragma: no cover - cleanup must continue
        logger.warning("canonical remember writer shutdown failed: %s", exc)
        return False
    if getattr(application.state, "canonical_remember_runtime", None) is runtime:
        application.state.canonical_remember_runtime = None
    return True


def _apply_readiness_gate(runtime, application) -> None:
    """Abort startup when the writer lease is held but the runtime is not serving.

    A swallowed exception in a critical startup step can leave the coordinator
    worker dead while the file lock remains held. Continuing to yield in that
    state keeps the lease on an unusable runtime, blocking any recovery process.
    This gate detects the broken state, releases the lease, and raises so the
    daemon exits cleanly and ownership transfers to the next start attempt.

    Calling this with a ready or absent runtime is a no-op.
    """
    if runtime is None or runtime.ready:
        return
    _release_canonical_remember_runtime(application, runtime)
    raise RuntimeError(
        "daemon writer runtime is not ready after startup — "
        "releasing writer lease so a recovery process can start"
    )


def _apply_deployment_runtime(config, deployment) -> None:
    """Upgrade engine policy from deployment config without downgrading it."""
    if deployment.pii_redaction and not getattr(config, "pii_redaction", False):
        config.pii_redaction = True


def _start_deployment_retention(application, config, deployment) -> None:
    """Start the named-rule retention scheduler when explicitly enabled."""
    application.state.retention_scheduler = None
    application.state.retention_connection = None
    if not deployment.retention_enabled:
        return

    from superlocalmemory.compliance.scheduler import RetentionScheduler

    scheduler = RetentionScheduler(db_path=config.db_path)
    scheduler.start()
    application.state.retention_scheduler = scheduler


def _stop_deployment_retention(application) -> bool:
    """Stop retention and report whether its writer thread fully terminated."""
    scheduler = getattr(application.state, "retention_scheduler", None)
    if scheduler is None:
        return True
    try:
        stopped = scheduler.stop()
    except Exception as exc:  # pragma: no cover - defensive shutdown
        logger.error("retention scheduler stop failed: %s", exc)
        return False
    if stopped is False:
        logger.error("retention scheduler did not stop within its shutdown budget")
        return False
    return True


_NO_MODEL_WARNING = (
    "Embedding model not loaded (warm-up returned no vector); recall is "
    "keyword-only until a model is available. Run 'slm warmup' or 'slm doctor'."
)
_NO_VECTOR_REASON = "the embedding model did not load (no vector returned)"


def _is_real_vector(vector: object) -> bool:
    """True when an embed call produced a non-empty vector (list or array)."""
    if vector is None:
        return False
    try:
        return len(vector) > 0  # type: ignore[arg-type]
    except TypeError:
        return False


def _warm_embedder_once(engine: object, retrieval_eng: object) -> tuple[bool, str]:
    """One warm-up attempt for the lifespan retry loop.

    ``(True, "")`` the model produced a vector. ``(False, "")`` there is no
    embedder object yet, so the caller should retry. ``(False, reason)`` the
    embedder exists but returned no vector; retrying would only respawn
    workers, so the caller stops and recall-health owns later attempts.
    Exceptions from ``embed`` propagate to the caller's handler.
    """
    re_ = retrieval_eng or getattr(engine, "_retrieval_engine", None)
    embedder = getattr(re_, "_embedder", None) if re_ else None
    if embedder is None or not hasattr(embedder, "embed"):
        return False, ""
    if not _is_real_vector(embedder.embed("warmup")):
        return False, _NO_VECTOR_REASON
    return True, ""


def _start_embedder_warmup(engine: object) -> "threading.Thread | None":
    """Load the embedding model in the background. Never blocks startup.

    Returns the thread so a test can join it; ``None`` when there is nothing to
    warm. Every failure is "not warmed", never a failed startup: a daemon that
    cannot embed still serves keyword recall and still stores memories, and the
    materializer fills the vectors in afterwards either way.
    """
    embedder = getattr(engine, "_embedder", None)
    if embedder is None or not hasattr(embedder, "embed"):
        return None

    from superlocalmemory.core.engine import _is_remote_embedder

    if _is_remote_embedder(embedder):
        # A hosted embedder has no model to load and warming it would spend a
        # request, and money, on a sentence nobody asked about.
        return None

    def _warm() -> None:
        started = time.time()
        try:
            vector = embedder.embed("slm embedder warm-up")
        except Exception as exc:  # pragma: no cover — warming is best effort
            logger.debug("embedder warm-up failed (%s) — writes will defer", exc)
            return
        if not _is_real_vector(vector):
            logger.warning(_NO_MODEL_WARNING)
            return
        logger.info(
            "Embedding model warm and ready (%.1fs)", time.time() - started,
        )

    thread = threading.Thread(target=_warm, daemon=True, name="slm-embed-warmup")
    thread.start()
    return thread


#: Worker threads the web server may use for plain ``def`` routes at once. The
#: default (40) is shared with every other thread hand-off in the process, and a
#: burst of slow panes plus background work could use them all up, leaving the
#: next request waiting for a thread no matter how cheap it is.
REQUEST_THREADS = 256


def _keep_request_threads_available() -> None:
    """Raise the worker-thread budget for routes so a busy daemon still answers a new request."""
    try:
        import anyio.to_thread

        limiter = anyio.to_thread.current_default_thread_limiter()
        if limiter.total_tokens < REQUEST_THREADS:
            limiter.total_tokens = REQUEST_THREADS
    except Exception as exc:  # pragma: no cover - the default budget still works
        logger.debug("request thread budget not raised: %s", exc)


def _warm_dashboard_summaries() -> None:
    """Prepare slow summaries in the background so the first visit to a pane is instant."""
    def work() -> None:
        try:
            from superlocalmemory.server.routes.compliance import warm_audit_integrity

            warm_audit_integrity()
        except Exception as exc:  # pragma: no cover - warming is best effort
            logger.debug("dashboard summaries not warmed: %s", exc)

    threading.Thread(target=work, name="slm-dashboard-warm", daemon=True).start()


async def _start_mesh_broker(config: Any) -> Any:
    """The mesh broker on mesh.db next to the configured memory.db, or None.

    Opening it can migrate mesh.db out of memory.db, wait for another process's
    migration lock or wait out a busy file, so it runs in a worker thread: the
    event loop keeps serving while it does. Failure is logged, never fatal.
    """
    if not (getattr(config, "mesh_enabled", True) if config else True):
        return None
    try:
        from superlocalmemory.mesh.broker import MeshBroker

        db_path = config.db_path if config else state_path("memory.db")
        # mesh.db next to memory.db: migrated from memory.db on first open.
        mesh_broker = await asyncio.to_thread(
            functools.partial(MeshBroker.for_store,
                db_path, retention_days=getattr(config, "mesh_retention_days", 7)))
        mesh_broker.start_cleanup()
        logger.info("Mesh broker started")
        return mesh_broker
    except Exception as exc:
        logger.warning("Mesh broker init failed: %s", exc)
        return None


def _tidy_store_at_start(memory_db: Path) -> None:
    """Rewrite memory.db once so it can give space back, while nothing has it open yet. Never raises."""
    from superlocalmemory.storage import compaction

    report = compaction.auto_full_vacuum(memory_db)
    if report["ran"]:
        logger.info("memory.db rewritten at start: %s -> %s bytes in %s s",
                    report["bytes_before"], report["bytes_after"], report["seconds"])
    elif report["reason"] not in ("not needed", "no store", "switched off"):
        logger.info("memory.db not rewritten at start: %s (`slm db vacuum` does it by hand)", report["reason"])


def _start_bgworker(application: Any, engine: Any, config: Any) -> None:
    """Start the background worker (4.2.37). A failure is logged and leaves the daemon up without it."""
    application.state.bgworker = None
    db = getattr(engine, "_db", None)
    if db is None:
        return
    try:
        from superlocalmemory.core import bgworker

        application.state.bgworker = bgworker.start(db, config)
    except Exception as exc:  # the daemon must come up without the background worker
        logger.warning("background worker not started: %s", exc)
        application.state.bgworker = None


def _stop_bgworker(application: Any) -> None:
    """Drain and stop the background worker before the store closes. Never raises."""
    if getattr(application.state, "bgworker", None) is None:
        return
    try:
        from superlocalmemory.core import bgworker

        bgworker.stop()
    except Exception as exc:  # pragma: no cover - defensive
        logger.warning("background worker stop failed: %s", exc)
    application.state.bgworker = None


def _root_log_level() -> int:
    """The daemon's root logger level from ``diagnostics.level`` (WARNING at standard, INFO at full)."""
    try:
        from superlocalmemory.core.config import load_diagnostics_config
        from superlocalmemory.infra import log_policy

        return log_policy.root_level(load_diagnostics_config())
    except Exception:  # an unreadable setting keeps the 4.2.36 level
        return logging.INFO


@asynccontextmanager
async def lifespan(application: FastAPI):
    """Initialize engine, workers, and optional services on startup."""
    global _last_activity

    # A previous run in this process left the enrichment pool closed so that a
    # write racing its shutdown could not resurrect it. This run is entitled to
    # one.
    _open_enrichment_pool()
    _keep_request_threads_available()
    _warm_dashboard_summaries()

    engine = None
    config = None
    deployment = None
    canonical_remember_runtime = None
    profile_runtime = None

    # The local dashboard obtains its short-lived browser credential from
    # ``/internal/token`` before its first write or token-gated read.  A
    # completely fresh Mode A install may not ingest or recall anything during
    # startup, so neither of those paths has created the install token yet.
    # Create it as part of the daemon's durable identity bootstrap instead.
    # This keeps the token endpoint read-only (and therefore fail-closed when a
    # token is unexpectedly missing after startup) while making every normal
    # daemon-backed dashboard usable from its first page load.
    try:
        from superlocalmemory.core.security_primitives import ensure_install_token

        ensure_install_token()
    except Exception as exc:  # pragma: no cover - startup remains fail-soft
        logger.warning("install-token bootstrap failed: %s", exc)

    # WS-5 (D-16): the fact-signing key is read from the OS keychain once, here, with a
    # timeout, and held in memory. Never from a hook, never on the recall path. Only while
    # `trust.signing` is on or in shadow; no keychain means no signing, never a key file.
    try:
        from superlocalmemory.trust import signing_key as _signing_key

        await asyncio.to_thread(_signing_key.start_for_daemon)
    except Exception as exc:  # pragma: no cover - startup remains fail-soft
        logger.warning("signing key not loaded: %s", exc)

    # Pictures of a profile deleted in an earlier run that did not finish moving.
    try:
        from superlocalmemory.server.routes.helpers import DB_PATH as _memory_db
        from superlocalmemory.storage.pending_media_moves import retry as _retry_picture_moves

        await asyncio.to_thread(_retry_picture_moves, Path(_memory_db).parent)
    except Exception as exc:  # pragma: no cover - startup remains fail-soft
        logger.warning("pending picture moves not retried: %s", exc)

    # Scratch files of upload links that never finished before the last stop.
    try:
        from superlocalmemory.media.upload_links import default_links

        await asyncio.to_thread(default_links().cleanup)
    except Exception as exc:  # pragma: no cover - startup remains fail-soft
        logger.warning("upload scratch files not cleaned: %s", exc)

    # Register the SSE bridge inside the application lifespan.  FastAPI's
    # legacy ``on_event`` hook is deprecated and, more importantly, made a
    # second startup mechanism compete with the daemon's existing lifespan.
    from superlocalmemory.server.routes.events import register_event_listener
    register_event_listener()

    # H-21 (Stage 8) — first-boot-after-upgrade notice. Compare the cached
    # version marker against the current package version; if they differ
    # (fresh install or upgrade), log a one-time banner with a link to the
    # CHANGELOG. Non-fatal; any filesystem error is swallowed.
    try:
        try:
            from importlib.metadata import version as _pkg_version
            _slm_version = _pkg_version("superlocalmemory")
        except Exception:
            _slm_version = "unknown"
        _version_marker = state_path(".last_version")
        _prev = None
        if _version_marker.exists():
            try:
                _prev = _version_marker.read_text(encoding="utf-8").strip()
            except OSError:
                _prev = None
        # S9-SKEP-15: the version marker is written AFTER the migration
        # block succeeds (see below). A failed migration must NOT cause
        # the next successful start to skip the upgrade banner — the
        # banner is the operator's cue that a new version just landed.
        _want_write_marker = _prev != _slm_version
        if _want_write_marker:
            if _prev is None:
                logger.info(
                    "[slm] first boot on v%s — run `slm status` to see your "
                    "memory overview. Changelog: "
                    "https://github.com/qualixar/superlocalmemory/blob/main/CHANGELOG.md",
                    _slm_version,
                )
            else:
                logger.info("%s", upgrade_banner(_prev, _slm_version))
    except Exception as _exc:  # pragma: no cover — never block startup
        logger.debug("version-banner skipped: %s", _exc)
        _want_write_marker = False
        _version_marker = None
        _slm_version = None

    # LLD-06 §7.3 / LLD-07 §4.1 — run additive schema migrations BEFORE
    # engine init so later queries see the expected columns/tables.
    # Non-fatal: any failure here is logged and the daemon still starts.
    #
    # F-05: resolve learning.db / memory.db from the same configured base
    # the engine will use (config.base_dir). Bare canonical_data_root() skips
    # configured_base_dir and can migrate ~/.superlocalmemory while the
    # engine writes a custom root.
    _path_config = None
    try:
        from superlocalmemory.core.config import SLMConfig as _SLMConfigForPaths

        try:
            _SLMConfigForPaths.migrate_to_3mode()
        except Exception as _m3_exc:  # pragma: no cover — non-fatal path prep
            logger.debug("migrate_to_3mode before path resolve: %s", _m3_exc)
        _path_config = _SLMConfigForPaths.load()
    except Exception as _cfg_exc:  # pragma: no cover — fall back below
        logger.debug("early config load for migration paths failed: %s", _cfg_exc)
        _path_config = None

    # A dashboard restore holds the store (writer lease) from stop to restart.
    # A daemon started meanwhile (a hook, a CLI call) must not run migrations
    # or open the store under it; it exits and the next start proceeds.
    if _path_config is not None:
        from superlocalmemory.server.backup_restore_txn import restore_in_progress

        _restore_busy = restore_in_progress(
            Path(_memory_db_for_config(_path_config)).parent)
        if _restore_busy:
            logger.error("Not starting: %s", _restore_busy)
            raise SystemExit(_restore_busy)
        try:  # copies an interrupted restore left behind (never one it kept)
            from superlocalmemory.server.backup_rollback import sweep_stale

            sweep_stale(Path(_memory_db_for_config(_path_config)).parent)
        except Exception as _sweep_exc:  # never block start-up on clean-up
            logger.warning("could not remove stale restore copies: %s", _sweep_exc)
    try:
        from superlocalmemory.storage.backup import InsufficientDiskSpaceError
        from superlocalmemory.storage.migration_runner import apply_all
        if _path_config is None:
            # Catastrophic early-load failure: still one root via Mode-A default
            # (runtime canonical root), never a bare second resolver branch.
            from superlocalmemory.core.config import SLMConfig as _SLMFallback
            from superlocalmemory.storage.models import Mode as _ModeFallback

            _path_config = _SLMFallback.for_mode(_ModeFallback.A)
        _learning_db = _learning_db_for_config(_path_config)
        _memory_db = _memory_db_for_config(_path_config)
        _data_root = Path(_memory_db).parent
        application.state.upgrade_data_root = _data_root
        # 4.1.19 step 0: a restore the user asked for runs before migrations
        # (their clean-up could otherwise delete the restore point) and
        # before anything opens the store.
        try:
            from superlocalmemory.storage._restore_boot import perform_pending_restore

            _restored = perform_pending_restore(
                _data_root, Path(_memory_db), Path(_learning_db), config=_path_config,
            )
            if _restored is not None:
                logger.info("restore point applied at start-up: %s", _restored)
        except Exception as _restore_exc:  # never block start-up; the request stays pending
            logger.error("requested restore did not run: %s", _restore_exc)
        # 4.1.21: restore points, backups and remote secrets an older release
        # wrote readable by other accounts are made owner-only (idempotent).
        try:
            from superlocalmemory.infra.data_root import canonical_data_root
            from superlocalmemory.infra.private_files import tighten_private_files

            # The stores' folder, and the state root the remote keys live in
            # (the same folder unless config.json moves the stores).
            for _private_root in dict.fromkeys((Path(_data_root), canonical_data_root())):
                tighten_private_files(_private_root)
        except Exception as _tighten_exc:  # never block start-up
            logger.error("could not check backup file permissions: %s", _tighten_exc)
        import time as _time_mod
        _t0 = _time_mod.monotonic()
        _result = apply_all(_learning_db, _memory_db)
        _elapsed = _time_mod.monotonic() - _t0
        # 4.1.19: one-time repair of damage from earlier builds. Runs only after
        # a verified pre-upgrade copy exists and M052 completed; records itself.
        try:
            from superlocalmemory.storage.upgrade_repair import run_store_repair_once

            _repair = run_store_repair_once(_data_root, Path(_memory_db))
            if _repair:
                logger.info("one-time store repair: %s", _repair)
        except Exception as _repair_exc:  # never block start-up
            logger.error("one-time store repair skipped: %s", _repair_exc)
        _tidy_store_at_start(Path(_memory_db))
        _applied = _result.get("applied", [])
        _failed = _result.get("failed", [])
        _backup_dir = _result.get("details", {}).get("_backup")
        _backup_path = Path(_backup_dir) if _backup_dir else None
        if _applied:
            logger.info("migrations applied: %s", _applied)
            _notify_migration_applied(_applied, _elapsed, _backup_path)
            _notify_windows_user(
                f"SuperLocalMemory: {len(_applied)} database migration(s) applied."
            )
        if _failed:
            logger.warning("migrations failed (non-fatal): %s", _failed)
            try:
                _err_log = _write_migration_error_log(
                    _failed, _backup_path,
                    slm_home=_memory_db.parent if _memory_db else None,
                    applied=_applied,
                )
                import sys as _sys
                # "Data is safe" is only true when NOTHING was applied. Migrations
                # are non-fatal and applied in order, so a later failure can leave
                # earlier ones committed — a partially changed store. Saying the
                # data is untouched then tells the user to ignore the one copy
                # that still holds the original.
                if _applied:
                    _headline = (
                        f"[SLM] Migration incomplete. YOUR DATABASE WAS PARTIALLY "
                        f"CHANGED — {len(_applied)} step(s) applied, "
                        f"{len(_failed)} failed. The pre-change copy is at "
                        f"{_backup_path} — keep it until this is resolved."
                    )
                else:
                    _headline = (
                        f"[SLM] Migration failed before any change was made. Your "
                        f"data is as it was; a copy is also at {_backup_path}."
                    )
                print(
                    f"{_headline} See {_err_log}. Run: slm doctor",
                    file=_sys.stderr,
                    flush=True,
                )
                _notify_windows_user(
                    f"SuperLocalMemory migration failed. Run slm doctor. Log: {_err_log}"
                )
            except Exception:
                pass  # notification failures are non-fatal
        application.state.migration_result = _result
        # S9-SKEP-15: only commit the new `.last_version` AFTER migrations
        # complete with zero failures. A partial upgrade (schema didn't
        # land) must retain the old marker so the next successful start
        # still fires the upgrade banner — otherwise the operator loses
        # the one signal that tells them a version just changed.
        if (
            _want_write_marker
            and _version_marker is not None
            and _slm_version is not None
            and not _failed
        ):
            try:
                _version_marker.parent.mkdir(parents=True, exist_ok=True)
                _version_marker.write_text(_slm_version, encoding="utf-8")
            except OSError:
                pass  # non-fatal
    except InsufficientDiskSpaceError as _disk_exc:
        # This is not a crash and it must not be reported as "non-fatal". The
        # migration deliberately refused to start because there was not enough
        # room to keep a recoverable copy first. The store is intact and
        # unmigrated; the generic handler below would have logged a warning and
        # left the daemon serving as though nothing had happened.
        logger.error(
            "MIGRATION NOT RUN — not enough free disk to keep a recoverable "
            "copy first. Your data has NOT been modified. Need %s bytes, have "
            "%s free. Free some space and restart; run `slm doctor` for details.",
            f"{_disk_exc.needed_bytes:,}", f"{_disk_exc.free_bytes:,}",
        )
        try:
            _log_path = _write_migration_error_log(
                ["_insufficient_disk_space"], None,
                slm_home=locals().get("_memory_db").parent if locals().get("_memory_db") else None,
                applied=[],
            )
            logger.error("Details written to %s", _log_path)
        except OSError:
            pass
        application.state.migration_result = {
            "applied": [], "skipped": [], "failed": ["_insufficient_disk_space"],
            "details": {
                "_needed_bytes": _disk_exc.needed_bytes,
                "_free_bytes": _disk_exc.free_bytes,
                "_store_modified": False,
            },
        }
    except Exception as _exc:
        logger.warning("migration runner crashed (non-fatal): %s", _exc)
        application.state.migration_result = {
            "applied": [], "skipped": [], "failed": ["_runner_crash"],
            "details": {"_crash": str(_exc)},
        }

    # H1 — boot self-heal: remove provably-dead SLM lock/PID artifacts BEFORE
    # claiming the writer. The writer claim uses a portalocker OS advisory lock
    # that auto-releases on holder death, so stale artifacts are metadata-only
    # leftovers. Fail-soft — a crash here is logged but never blocks startup.
    try:
        from superlocalmemory.infra.self_heal import reap_stale_artifacts

        # NOTE: canonical_data_root is imported at module scope (top of file).
        # Do NOT re-import it locally here — a local import would shadow the
        # module name for this whole startup function and make the earlier
        # migration-runner reference raise UnboundLocalError.
        _sh_report = reap_stale_artifacts(canonical_data_root())
        if _sh_report["removed"]:
            logger.info(
                "boot self-heal: removed %d stale artifact(s)",
                len(_sh_report["removed"]),
            )
        if _sh_report["errors"]:
            logger.debug(
                "boot self-heal: %d removal error(s) (non-fatal)",
                len(_sh_report["errors"]),
            )
    except Exception as _sh_exc:
        logger.debug("boot self-heal failed (non-fatal): %s", _sh_exc)

    # H4 — mesh lock TTL expiry: delete expired mesh_locks rows on boot so
    # dead-node leases are cleared before any actor reads the lock table.
    # mesh_locks lives in mesh.db next to memory.db (4.2.8); a store that has
    # no mesh.db yet is skipped. Fail-soft — never blocks startup.
    try:
        from superlocalmemory.infra.self_heal import expire_stale_mesh_locks
        from superlocalmemory.mesh.mesh_store import mesh_db_path

        # The store resolved from config for the migration step above, not
        # the default location: a configured store keeps its own leases.
        _mesh_db = mesh_db_path(
            locals().get("_memory_db") or canonical_data_root() / "memory.db")
        _mesh_expired = expire_stale_mesh_locks(_mesh_db)
        if _mesh_expired:
            logger.info("boot mesh expiry: cleared %d stale mesh_lock row(s)", _mesh_expired)
    except Exception as _mesh_exc:
        logger.debug("boot mesh expiry failed (non-fatal): %s", _mesh_exc)

    # H3 — process reaper: kill orphaned SLM child processes whose parent is
    # dead. Wires the existing infra/process_reaper.py at daemon start.
    # Fail-soft — never blocks the startup path.
    try:
        from superlocalmemory.infra.data_root import canonical_data_root as _cdr
        from superlocalmemory.infra.pid_manager import PidManager
        from superlocalmemory.infra.process_reaper import ReaperConfig, reap_stale_on_startup

        _rpr_cfg = ReaperConfig(orphan_age_threshold_hours=0.0)
        _rpr_mgr = PidManager(_cdr() / "slm.pids")
        reap_stale_on_startup(_rpr_cfg, _rpr_mgr)
    except Exception as _rpr_exc:
        logger.debug("boot process reaper failed (non-fatal): %s", _rpr_exc)

    try:
        from superlocalmemory.core.config import SLMConfig
        from superlocalmemory.core.engine import MemoryEngine

        # v3.4.54: one-time migration config.json → 3-mode system
        # (also attempted earlier for F-05 path resolution; idempotent)
        SLMConfig.migrate_to_3mode()

        config = _path_config if _path_config is not None else SLMConfig.load()
        from superlocalmemory.core.config import load_deployment_config
        deployment = load_deployment_config()
        _apply_deployment_runtime(config, deployment)
        application.state.deployment = deployment
        from superlocalmemory.core import embedding_reindex_daemon as _reindex
        config = _reindex.prepare_daemon_config(config)  # finishes an interrupted switch
        engine = MemoryEngine(config)
        engine.initialize()

        # Load the embedding model now, off the request path, the way the
        # cross-encoder is already warmed at startup.
        #
        # A write embeds inline so the memory it stores can be found by asking a
        # question rather than only by quoting its own words, and it gives that
        # one second before deferring to the materializer. Loading the model
        # takes 9.9-11.0 s here; once loaded an embed is 42 ms. So on a daemon
        # that had not embedded yet, the first writes each waited the full second
        # and stored no vector regardless -- and the model only ever loaded
        # because some *recall* eventually paid for it. Whoever recalled first
        # wore the cold start.
        #
        # This belongs to the daemon and not to engine wiring: the worker is a
        # subprocess per engine, so warming from wiring would have every `slm
        # status` spawn one and load a model it will never use.
        _start_embedder_warmup(engine)

        # 4.1.19: memories saved after the restored copy are re-added now that
        # the engine can admit them (no-op when no restore happened).
        try:
            from superlocalmemory.storage._restore_reimport import run_pending_reimport

            _reimport = run_pending_reimport(
                engine, getattr(application.state, "upgrade_data_root", None)
                or Path(_memory_db_for_config(config)).parent,
            )
            if _reimport is not None:
                logger.info("re-imported after restore: %s", _reimport)
        except Exception as _reimport_exc:  # never block start-up
            logger.error("re-import after restore did not run: %s", _reimport_exc)

        # Tell the hook subprocesses that skill evolution is on. The hook reads
        # this env var as its fast-path signal and nothing ever set it, so the
        # feature was off for everyone who had switched it on in config: the
        # hook checked, found nothing, and returned False. Hooks are launched as
        # children of this process and inherit its environment, which is the
        # only channel between the two.
        try:
            if getattr(getattr(config, "evolution", None), "enabled", False):
                os.environ["SLM_EVOLUTION_ENABLED"] = "1"
            else:
                # Cleared as well as set: a daemon restarted with the setting
                # turned off must not leave the previous run's answer behind in
                # an environment the next hook inherits.
                os.environ.pop("SLM_EVOLUTION_ENABLED", None)
        except Exception as _evo_exc:  # pragma: no cover — never block startup
            logger.debug("evolution flag not exported: %s", _evo_exc)

        # Refresh migration state now that the engine is initialised.  Any
        # schema work the engine's own bootstrap may have applied (e.g.
        # runtime-table creation) is captured here so the dashboard and
        # health endpoints see a current, consistent picture.  Non-fatal:
        # a runner crash here is logged but must not block the startup path.
        try:
            _result = apply_all(_learning_db, _memory_db)
            application.state.migration_result = _result
        except Exception as _ref_exc:  # pragma: no cover — defensive
            logger.debug("migration state refresh failed (non-fatal): %s", _ref_exc)

        # 3.8.6 canonical remember boundary. Migrations have already created
        # the immutable receipt ledger and engine init has created the runtime
        # tables. Claim the daemon's writer lease, install the typed admission
        # handler, and replay crash-surviving journal entries *before* any
        # background writer or ready descriptor is published.
        from superlocalmemory.core.remember_runtime import (
            CanonicalRememberRuntime,
            CanonicalRememberUnavailable,
            DaemonAlreadyServing,
        )

        canonical_remember_runtime = CanonicalRememberRuntime.for_engine(engine)
        try:
            canonical_remember_runtime.start()
        except (DaemonAlreadyServing, CanonicalRememberUnavailable):
            # H2 — graceful single-instance: a health-verified daemon is already
            # serving (DaemonAlreadyServing), OR the bounded retry loop exhausted
            # (CanonicalRememberUnavailable).  Belt-and-suspenders: a lost writer
            # race must NEVER be a traceback for a non-technical user.
            # With the instance lock this is reached only against a daemon of an
            # older release (no lock) running on another port.
            logger.info(
                "another SLM daemon holds the writer; this instance exits cleanly"
            )
            import sys
            sys.exit(0)
        application.state.canonical_remember_runtime = canonical_remember_runtime

        # WAL is already established at DB creation (DatabaseManager._enable_wal
        # / schema init). Re-asserting PRAGMA journal_mode=WAL here is a
        # schema-level write on the shared connection that raced in-flight
        # startup requests for the writer lock — removed (H-CONC-3).

        from superlocalmemory.server.profile_runtime import bind_profile_runtime

        profile_runtime = bind_profile_runtime(application.state, engine, config)
        _bind_unbound_remote_keys(profile_runtime.snapshot.profile_id)
        application.state.reconfigure_engine = (
            lambda new_config, mode_change=False: _hot_reconfigure_engine(
                application, new_config, mode_change=mode_change,
            )
        )
        logger.info("Unified daemon: MemoryEngine initialized (mode=%s)", config.mode.value)
        _reindex.start_for_daemon(application.state, config)  # resumes a model switch

        # v3.5.0: Backend Orchestrator — CozoDB (graph) + LanceDB (vector) backends.
        # Initialise AFTER engine so the retrieval channels exist to receive backends.
        # Migrates edges/embeddings automatically; fail-soft (non-blocking).
        _configure_scale_backends(engine, config)

        # LLD-07 §4 — deferred migrations (e.g. M006 reward column) need to
        # run AFTER MemoryEngine.initialize() has bootstrapped runtime tables
        # like action_outcomes. Non-fatal by contract.
        try:
            from superlocalmemory.storage.migration_runner import apply_deferred
            _deferred = apply_deferred(_learning_db, _memory_db)
            _d_applied = _deferred.get("applied", [])
            _d_failed = _deferred.get("failed", [])
            if _d_applied:
                logger.info("deferred migrations applied: %s", _d_applied)
            if _d_failed:
                logger.warning(
                    "deferred migrations failed (non-fatal, trainer falls "
                    "back to position proxy): %s", _d_failed,
                )
            # Merge into the migration result already on app state so the
            # dashboard sees one consolidated picture.
            _mr = getattr(application.state, "migration_result", None) or {
                "applied": [], "skipped": [], "failed": [], "details": {},
            }
            _mr.setdefault("applied", []).extend(_d_applied)
            _mr.setdefault("skipped", []).extend(_deferred.get("skipped", []))
            _mr.setdefault("failed", []).extend(_d_failed)
            _mr.setdefault("details", {}).update(_deferred.get("details", {}))
            application.state.migration_result = _mr
        except Exception as _dexc:  # pragma: no cover — defensive
            logger.warning(
                "deferred migration runner crashed (non-fatal): %s", _dexc,
            )

        # Move an existing store onto the graph and vector backends on the
        # first start after an upgrade. They have shipped as required
        # dependencies since 3.7 and sat unused, because building the
        # projections was three manual commands almost nobody ran. Runs after
        # the deferred migrations so it projects the converted store, and never
        # fatal: if the libraries will not import or the projection does not
        # match, the daemon serves from SQLite and says so.
        try:
            from superlocalmemory.core.scale_autopromote import (
                auto_promote_scale_backends,
            )
            _promotion = auto_promote_scale_backends(config)
            application.state.scale_autopromotion = _promotion.as_dict()
            if _promotion.promoted and _promotion.restart_required:
                logger.info(
                    "graph and vector backends are promoted and serve after the "
                    "next restart",
                )
        except Exception as _pexc:  # pragma: no cover — defensive
            logger.warning("automatic backend promotion crashed (non-fatal): %s", _pexc)
            application.state.scale_autopromotion = {
                "attempted": True, "promoted": False, "reason": str(_pexc),
            }

        # S9-DASH-02: start the outcome-queue worker so recall →
        # pending_outcomes is actually produced. Before v3.4.22 this
        # producer had zero callers and the closed-loop pipeline was
        # dark. Worker drains at 250 ms cadence; one SQLite INSERT per
        # event via EngagementRewardModel.record_recall.
        try:
            from superlocalmemory.learning.outcome_queue import start_worker
            start_worker(_memory_db)
        except Exception as _oqexc:  # pragma: no cover — defensive
            logger.debug("outcome_queue start failed (non-fatal): %s", _oqexc)
        # 4.2.8: the single writer of hook events (tool_events + reward
        # signals). Hooks hand events to /internal/hook-events or spool them;
        # this thread drains the spool now (whatever waited while the daemon
        # was down) and on every wake.
        try:
            from superlocalmemory.server.hook_event_writer import start_writer
            start_writer(_memory_db)
        except Exception as _hewexc:  # pragma: no cover — defensive
            logger.warning("hook event writer start failed; hook events stay "
                           "spooled until the next start: %s", _hewexc)
        # 4.1.20: the Answer Check history writer — the only writer of its table.
        try:
            _rc = engine._config.retrieval
            if getattr(_rc, "answer_check_history", True) is not False:
                from superlocalmemory.core.answer_check_history_store import start_writer
                start_writer(_learning_db_for_config(engine._config),
                             retention_days=_rc.answer_check_history_days,
                             max_rows=_rc.answer_check_history_max_rows,
                             memory_db=_memory_db_for_config(engine._config))
        except Exception as _acexc:  # pragma: no cover — defensive
            logger.debug("answer-check history start failed (non-fatal): %s", _acexc)

        # Set up observe buffer
        _observe_buffer.set_engine(engine)

        # v3.4.52: Ensure covering indexes for SpreadingActivation queries.
        # SQLite 3.45+ streaming merge (UNION ALL + ORDER BY + LIMIT) uses
        # these to seek directly to top-K rows per subquery, avoiding a
        # full sort.  Without them full recall takes 7-10s on
        # >1M edges (the SpreadingActivation 4-UNION query disk-sorts every
        # node's neighbor list on each call).  With them: sub-second.
        #
        # Concurrency fix (v3.8.4): wrapped in memory_write() so the process
        # write lock is acquired before the connection is opened.  Previously
        # the raw sqlite3.connect() bypassed get_write_lock() and had no
        # busy_timeout, which risked SQLITE_BUSY at daemon startup when other
        # writers (hook / CLI) were already active.
        try:
            from superlocalmemory.storage.memory_write import memory_write as _mw
            with _mw(_memory_db) as _idx_conn:
                _idx_conn.execute(
                    "CREATE INDEX IF NOT EXISTS idx_edges_source_weight "
                    "ON graph_edges(profile_id, source_id, weight DESC)"
                )
                _idx_conn.execute(
                    "CREATE INDEX IF NOT EXISTS idx_edges_target_weight "
                    "ON graph_edges(profile_id, target_id, weight DESC)"
                )
                _idx_conn.execute(
                    "CREATE INDEX IF NOT EXISTS idx_assoc_source_weight "
                    "ON association_edges(profile_id, source_fact_id, weight DESC)"
                )
                _idx_conn.execute(
                    "CREATE INDEX IF NOT EXISTS idx_assoc_target_weight "
                    "ON association_edges(profile_id, target_fact_id, weight DESC)"
                )
        except Exception as _idx_exc:
            logger.debug("SpreadingActivation covering indexes skipped: %s", _idx_exc)

        # V3.4.37: Removed WorkerPool.warmup() — the recall_worker subprocess
        # duplicated the daemon's MemoryEngine (800+ MB). QueueConsumer now
        # uses the daemon's engine directly via EngineRecallAdapter.
        # WorkerPool is still available as fallback for dashboard/chat routes.

        # The reranker constructor has already started its background warmup.
        # Never block daemon publication here: a first-time model download or
        # ONNX compilation previously held every CLI/MCP request for 120s.
        # Until it is ready, retrieval uses its deterministic fallback scorer;
        # the worker upgrades subsequent recalls without changing their API.
        retrieval_eng = getattr(engine, '_retrieval_engine', None)

        # V3.4.11: Pre-warm embedding worker (load ONNX model on startup)
        # Without this, first recall takes 60-90s for model load.
        # Same pattern as reranker warmup above.
        # v3.4.52: Sets module-level _embedding_warm flag so /health can
        # report readiness. Combined with keep_alive=-1 in ollama_embedder.py
        # this keeps the embedding model resident forever after first warm-up.
        import threading
        global _embedding_warm, _embedding_warmup_error
        _embedding_warm = False
        _embedding_warmup_error = None
        def _warmup_embedder():
            global _embedding_warm, _embedding_warmup_error
            import time as _t
            # RETRY: the retrieval engine / embedder can be created lazily a
            # moment AFTER this thread starts.  The old one-shot attempt often
            # captured a None embedder and left _embedding_warm stuck False
            # forever — so /health reported not-ready even though on-demand
            # embeds worked.  A stuck not-ready can make an auto-start hook
            # believe the daemon is down and spawn a DUPLICATE daemon (two
            # processes writing memory.db → cross-process SQLITE_BUSY).  Poll
            # until the real embedder (retrieval_eng._embedder, the same one
            # recall uses) is available, warm it, and flip the flag.
            last_error = ""
            for _attempt in range(240):  # ~120s max at 0.5s steps
                try:
                    warmed, reason = _warm_embedder_once(engine, retrieval_eng)
                    if reason:
                        _embedding_warm = False
                        _embedding_warmup_error = reason
                        logger.warning(_NO_MODEL_WARNING)
                        return
                    if warmed:
                        _embedding_warm = True
                        _embedding_warmup_error = None
                        logger.info(
                            "Embedding worker pre-warmed (model resident, "
                            "keep_alive=-1)"
                        )
                        return
                except Exception as exc:
                    from superlocalmemory.server.warmup_error import (
                        sanitized_warmup_error,
                    )
                    last_error = sanitized_warmup_error(exc)
                    logger.debug("Embedding warmup attempt %d failed: %s",
                                 _attempt, exc)
                _t.sleep(0.5)
            # 4.1.22: a first run with no cached embedding model and no
            # network (HF_HUB_OFFLINE) never gets past this point -- record
            # WHY, not just that it is still "warming", so status/readiness
            # and the ingestion-operation state can say the true reason
            # instead of looking like a model that is merely slow to load.
            _embedding_warmup_error = last_error or (
                "the embedding model never became available (no error captured)"
            )
            logger.warning(
                "Embedding warmup did not complete after retries (%s); /health "
                "may report not-ready even though on-demand embeds work",
                _embedding_warmup_error,
            )

        def _warmup_recall():
            """v3.4.62: Fire a full recall after embedding warms up.

            Loads the graph_edges table (347K rows, ~100 MB) into the SQLite
            page cache. Without this, the first user query takes 15-24s because
            it reads graph_edges from disk. After this warmup completes, all
            subsequent queries hit the warm page cache at <2s.

            Runs after embedding warm (embed first so recall can use it); the
            entity graph starts at once (recall_warmup.begin). Thread 'recall-warmup'.

            v3.x: each warmup query holds its own operation_nowait() lease
            (previously one lease across both queries held for up to 20s,
            blocking any profile switch issued at daemon start).  A pending
            transition preempts remaining queries; they complete on next boot.
            """
            import time as _t

            from superlocalmemory.server.recall_warmup import begin, run_warmup_recalls
            begin(engine)
            for _ in range(60):
                if _embedding_warm:
                    break
                _t.sleep(0.5)
            try:
                t0 = _t.monotonic()
                # 4.1.18: the system's own recalls — never asked of the answer
                # check, so a daemon start sends and bills nothing. See
                # server/recall_warmup.py for what each recall warms.
                run_warmup_recalls(
                    engine, profile_runtime,
                    warm_spreading_activation=_warm_spreading_activation,
                )
                elapsed = round((_t.monotonic() - t0) * 1000)
                logger.info(
                    "Recall engine pre-warmed in %dms", elapsed,
                )
            except Exception as exc:
                logger.warning("Recall warmup failed (non-fatal): %s", exc)

        def _backfill_vector_store():
            """v3.5.0: index facts whose embeddings exist in atomic_facts but
            are missing from the sqlite-vec store. Facts stored before dual-write
            was complete were never indexed, so semantic + hopfield only saw a
            fraction of the corpus (observed: 5.8k indexed of 17.2k embedded).
            Idempotent (skips when the store is already complete), non-blocking,
            fail-soft. Runs once after a 3.5.0 upgrade, then no-ops every restart.
            """
            import time as _t
            from pathlib import Path as _P
            if os.environ.get("SLM_DISABLE_VS_BACKFILL") == "1":
                logger.info(
                    "VS backfill disabled via SLM_DISABLE_VS_BACKFILL=1"
                )
                return
            for _ in range(120):
                if _embedding_warm:
                    break
                _t.sleep(0.5)
            try:
                from superlocalmemory.retrieval.vector_store import (
                    VectorStore,
                    VectorStoreConfig,
                )
                db = engine._db
                db_path = getattr(db, "db_path", None) or getattr(db, "_db_path", None)
                if db_path is None:
                    return
                dim = getattr(getattr(config, "embedding", None), "dimension", 768) or 768
                vs = VectorStore(_P(db_path), VectorStoreConfig(dimension=dim))
                if not vs.available:
                    return
                from superlocalmemory.server.vector_backfill import missing_vectors, profile_ids
                profiles = profile_ids(db)  # every profile (the store has no list_profiles)
                for pid in profiles:
                    # Ids first, embeddings only for the gap (server/vector_backfill).
                    missing = missing_vectors(db, vs, pid, dim)
                    if not missing:
                        continue  # every metadata pointer has a vec0 payload
                    # Fix: route each upsert through db._lock with cooperative
                    # yield between facts.  Previously called
                    # vs.rebuild_from_facts() which opens its own sqlite3
                    # connection (bypassing db._lock), causing concurrent
                    # backfill_missing_embeddings writes to hit SQLITE_BUSY
                    # while holding db._lock — starving user writes for ~50 s.
                    import os as _selfheal_os
                    # Stage 2 (write-queue plan): batch upserts so the write lock
                    # is acquired a FEW times with a clear release window (pause)
                    # between batches — instead of thousands of rapid
                    # re-acquisitions.  threading.RLock is NOT fair, so on a
                    # fresh boot a waiting user /remember could be starved for
                    # ~50 s behind the per-fact churn.  A real pause between
                    # bounded batches guarantees the waiting user write wins the
                    # lock promptly.  One-time backfill; steady state no-ops.
                    _batch = max(1, int(
                        _selfheal_os.environ.get("SLM_SELFHEAL_BATCH", "50")))
                    _pause = max(0.0, float(
                        _selfheal_os.environ.get("SLM_SELFHEAL_BATCH_PAUSE_S", "0.05")))
                    # Each batch also waits while a recall runs (vector_backfill).
                    from superlocalmemory.server.vector_backfill import upsert_missing
                    n = upsert_missing(db, vs, pid, missing, batch=_batch, pause=_pause)
                    logger.info(
                        "VS backfill[%s]: repaired %d of %d missing vectors",
                        pid, n, len(missing),
                    )
            except Exception as exc:
                logger.warning("Vector store backfill failed (non-fatal): %s", exc)

        def _self_heal():
            """v3.8.2 zero-pain self-heal.

            On daemon start (especially right after a pip/npm upgrade of a
            months-old database), silently restore full retrieval capability
            with ZERO user action:
              1. embed facts that were never embedded (NULL embedding column),
              2. backfill key-expansion alt-keys (BM25 recall aid) via one
                 bounded maintenance pass per profile,
              3. index everything (including the just-embedded facts) into the
                 sqlite-vec store.
            Fully non-blocking (daemon thread) — recall keeps serving throughout.
            Every step is bounded + idempotent, so on an already-complete DB the
            whole pass is a fast no-op. Progress is exposed at /status.self_heal
            so the dashboard can show a plain-language "Optimizing memory…" line.
            """
            import time as _t
            global _SELF_HEAL_STATUS
            _SELF_HEAL_STATUS = {
                "state": "checking_components", "embeddings_backfilled": 0,
                "expansion_backfilled": 0, "null_remaining": None,
                "components": None,
                # Declared here so /status carries the same keys whatever
                # happens; a field that only appears on failure is a field
                # nobody's dashboard renders.
                "incomplete_reason": None,
                "started_at": _t.time(), "finished_at": None,
            }
            # Step 0 (v3.8.2 "whole self-healer"): repair components that
            # silently failed to install from the internet — BEFORE waiting on
            # the embedder, since a missing embedding model would make that wait
            # pointless. Downloads missing HF models (embedder/reranker, only
            # when torch is present) and pip-installs sqlite-vec when the
            # interpreter is user-writable. Bounded, fail-open, never sudo,
            # never auto-pulls Ollama. Manual-only items are recorded for the
            # dashboard "what's missing" report (GET /api/v3/components), not
            # acted on here.
            try:
                from superlocalmemory.core import component_healer
                heal_res = component_healer.heal_missing(
                    config,
                    on_progress=lambda k, m: logger.info(
                        "Self-heal component[%s]: %s", k, m,
                    ),
                )
                _SELF_HEAL_STATUS["components"] = heal_res
                if heal_res["attempted"]:
                    logger.info("Self-heal components: %s", heal_res)
            except Exception as exc:
                logger.warning(
                    "Self-heal component check failed (non-fatal): %s", exc,
                )
            _SELF_HEAL_STATUS["state"] = "waiting_embedder"
            for _ in range(120):  # up to ~60s for the embedder to warm
                if _embedding_warm:
                    break
                _t.sleep(0.5)
            try:
                embedder = getattr(retrieval_eng, "_embedder", None) if retrieval_eng else None
                db = engine._db
                if embedder is None or db is None:
                    _SELF_HEAL_STATUS["state"] = "skipped_no_embedder"
                    return
                # 1) Embed never-embedded facts (all profiles, the upgrade
                #    headline). Looped: backfill is idempotent + bounded, and the
                #    shared embedding worker can transiently return None under
                #    startup contention (concurrent recall-warmup). Retrying until
                #    the NULL count stops shrinking makes the heal converge
                #    robustly rather than abandoning on one transient miss.
                #    Facts that never embed (e.g. a document far over the model's
                #    token limit) are left as-is after a bounded number of no-progress
                #    attempts. No-op when there are no NULLs.
                _SELF_HEAL_STATUS["state"] = "backfilling_embeddings"
                try:
                    # RECALL-PRIORITY THROTTLE: the embedding worker is a single
                    # serialized subprocess shared with foreground recall. A
                    # continuous backfill starves interactive query-embedding and
                    # recalls time out. So: (a) tiny batches (short worker holds),
                    # and (b) before each batch, defer while ANY user recall is in
                    # flight — reusing the same recall_gate the pending materializer
                    # uses. This keeps recall responsive throughout the heal (the
                    # zero-pain requirement); the heal just takes a little longer.
                    from superlocalmemory.core import recall_gate
                    from superlocalmemory.storage.embedding_migrator import (
                        backfill_missing_embeddings,
                    )
                    total_embedded = 0
                    no_progress = 0
                    for _attempt in range(500):
                        # Absolute priority to user recalls: pause the heal while
                        # a recall is active (bounded wait so we never wedge).
                        _waited = 0.0
                        while recall_gate.in_flight() > 0 and _waited < 30.0:
                            _t.sleep(0.5)
                            _waited += 0.5
                        r = backfill_missing_embeddings(
                            config, db, embedder, limit=5, all_profiles=True,
                        )
                        got = r.get("embedded", 0)
                        total_embedded += got
                        _SELF_HEAL_STATUS["embeddings_backfilled"] = total_embedded
                        _SELF_HEAL_STATUS["null_remaining"] = r.get("remaining_null", 0)
                        if r.get("remaining_null", 0) == 0:
                            break
                        if got == 0:
                            no_progress += 1
                            if no_progress >= 5:  # transient recovery exhausted
                                break
                            _t.sleep(3)  # let the worker settle, then retry
                        else:
                            no_progress = 0
                            _t.sleep(0.5)  # brief pause between bursts
                    if total_embedded:
                        logger.info(
                            "Self-heal: embedded %d previously-unembedded facts "
                            "(%d remaining)", total_embedded,
                            _SELF_HEAL_STATUS["null_remaining"],
                        )
                except Exception as exc:
                    logger.warning("Self-heal embedding backfill failed (non-fatal): %s", exc)
                # 2) Math/key-expansion maintenance is intentionally NOT run here:
                #    run_maintenance triggers a full Langevin backfill over every
                #    fact, which on a large legacy DB takes minutes and its CPU
                #    burst inflates foreground recall latency during the heal
                #    window. The startup heal stays lean (embeddings + vector
                #    index — what makes facts findable again). Langevin/Sheaf/
                #    key-expansion continue to converge on the periodic
                #    MaintenanceScheduler exactly as before — unchanged behavior.
                # 3) Index everything (incl. newly-embedded) into the vector store.
                _SELF_HEAL_STATUS["state"] = "indexing_vectors"
                try:
                    _backfill_vector_store()
                except Exception as exc:
                    logger.warning("Self-heal vector index failed (non-fatal): %s", exc)

                # "complete" has to mean complete.
                #
                # This line used to set "complete" unconditionally, so a
                # backfill that gave up after five no-progress attempts, or ran
                # out its 500-iteration budget, reported success with facts
                # still unembedded — and an unembedded fact cannot be found by
                # meaning at all. That is how a machine sat at 56.3% of its
                # memory reachable while its own status endpoint said the heal
                # had finished. Nobody was going to look past a green light.
                #
                # Now the state is derived from the remaining count, and the
                # gap is named in plain language for the dashboard, so an
                # incomplete heal is visible and gets retried on next start
                # instead of being declared done forever.
                _remaining = _SELF_HEAL_STATUS.get("null_remaining")
                _SELF_HEAL_STATUS["finished_at"] = _t.time()
                if _remaining is None:
                    _SELF_HEAL_STATUS["state"] = "complete"
                elif int(_remaining) > 0:
                    _SELF_HEAL_STATUS["state"] = "incomplete"
                    _SELF_HEAL_STATUS["incomplete_reason"] = (
                        f"{int(_remaining)} memories still have no meaning "
                        f"vector, so they cannot be found by asking a question. "
                        f"This retries automatically next time the service "
                        f"starts. It usually means the embedding model was "
                        f"unavailable."
                    )
                    logger.warning(
                        "Self-heal INCOMPLETE: %d facts still unembedded and "
                        "therefore unreachable by meaning; will retry on next "
                        "start. %s", int(_remaining), _SELF_HEAL_STATUS,
                    )
                else:
                    _SELF_HEAL_STATUS["state"] = "complete"
                    logger.info("Self-heal complete: %s", _SELF_HEAL_STATUS)
            except Exception as exc:
                _SELF_HEAL_STATUS["state"] = "error"
                logger.warning("Self-heal failed (non-fatal): %s", exc)

        def _component_recheck_loop():
            """Periodic component re-check (v3.8.2 "whole self-healer").

            The startup heal (_self_heal Step 0) runs once. This keeps the
            self-healer promise for a long-running daemon: it re-probes
            components on a slow cadence and auto-repairs any that regress
            (a cache eviction, a half-finished install). No-op on a healthy
            machine — nothing is auto-fixable-missing, so it is just a cheap
            probe. Disable with SLM_COMPONENT_RECHECK_SEC=0.
            """
            import os as _os
            import time as _t
            try:
                cadence = int(_os.environ.get("SLM_COMPONENT_RECHECK_SEC", "1800"))
            except ValueError:
                cadence = 1800
            if cadence <= 0:
                return
            # Let the startup heal + warmup settle before the first re-check.
            _t.sleep(max(cadence, 300))
            while True:
                try:
                    from superlocalmemory.core import component_healer
                    res = component_healer.heal_missing(
                        config,
                        on_progress=lambda k, m: logger.info(
                            "Component re-check[%s]: %s", k, m,
                        ),
                    )
                    if res["attempted"]:
                        logger.info("Component re-check repaired: %s", res)
                except Exception as exc:
                    logger.debug("Component re-check failed (non-fatal): %s", exc)
                _t.sleep(cadence)

        # 4.1.22: the first recalls read rows scattered across a cold store
        # file (seconds on a 2 GB store); one ordered read takes well under one.
        from superlocalmemory.storage import store_cache_warm
        store_cache_warm.start(engine)
        # 4.1.23: the first start after an upgrade checks the store, read-only, a few
        # minutes in; the dashboard's Health page offers the repair.
        try:
            from superlocalmemory import __version__ as _slm_version
            from superlocalmemory.infra.data_root import canonical_data_root
            from superlocalmemory.storage import store_check
            store_check.check_after_upgrade(
                Path(engine._db.db_path), canonical_data_root(), _slm_version)
        except Exception as exc:  # a check never stops SLM from starting
            logger.debug("store check after upgrade not scheduled: %s", exc)
        threading.Thread(target=_warmup_embedder, daemon=True, name="embed-warmup").start()
        threading.Thread(target=_warmup_recall, daemon=True, name="recall-warmup").start()
        # v3.8.2: self-heal supersedes the bare vector-store backfill (it calls
        # _backfill_vector_store itself, after embedding + expansion heal).
        threading.Thread(target=_self_heal, daemon=True, name="self-heal").start()
        threading.Thread(
            target=_component_recheck_loop, daemon=True, name="component-recheck",
        ).start()

        # v3.6.8: Runtime recall-health monitor. The three warmups above run
        # ONCE at boot; on a long-running daemon the graph page cache gets
        # evicted and the embedder can start returning None while _embedding_warm
        # still claims True — both silently degrade recall to keyword-only BM25
        # (observed: session_init "pool.recall timed out → DEGRADED MODE", 7×/2d).
        # This monitor re-warms + actively probes the semantic channel + self-heals
        # a dead embedder for the daemon's whole life. See server/recall_health.py.
        try:
            from superlocalmemory.server.recall_health import (
                start_recall_health_monitor,
            )
            _rh_thread, _rh_stop, _ = start_recall_health_monitor(
                engine, runtime=profile_runtime,
            )
            application.state.recall_health_stop = _rh_stop
        except Exception as _rh_exc:
            logger.warning(
                "recall-health monitor start failed (non-fatal): %s", _rh_exc,
            )
            application.state.recall_health_stop = None

        # v3.4.37: QueueConsumer uses daemon's engine directly via adapter.
        # Previously routed through WorkerPool → recall_worker subprocess,
        # which loaded a duplicate MemoryEngine (~800 MB waste).
        try:
            from superlocalmemory.core.queue_consumer import QueueConsumer
            from superlocalmemory.core.recall_queue import RecallQueue
            _queue_db = state_path("recall_queue.db")
            _recall_queue = RecallQueue(_queue_db)
            _engine_recall_adapter = EngineRecallAdapter(engine, profile_runtime)
            from superlocalmemory.core.queue_consumer import configured_workers
            _queue_consumer = QueueConsumer(
                queue=_recall_queue,
                pool=_engine_recall_adapter,
                workers=configured_workers(),  # WS-7: sessions are not served one at a time
            )
            _queue_consumer.start()
            application.state.queue_consumer = _queue_consumer
            application.state.engine_recall_adapter = _engine_recall_adapter
            application.state.recall_queue = _recall_queue
            logger.info("QueueConsumer started (recall_queue.db)")

            # v3.4.36: Start persistent hook daemon (Unix socket server).
            # Eliminates Python subprocess startup for each recall hook call.
            try:
                from superlocalmemory.hooks.hook_daemon import HookDaemon
                _hook_daemon = HookDaemon(queue_db_path=_queue_db,
                                          recall_adapter=_engine_recall_adapter)
                _hook_daemon.start()
                application.state.hook_daemon = _hook_daemon
            except Exception as _hd_exc:
                logger.warning("HookDaemon start failed (non-fatal): %s", _hd_exc)
                application.state.hook_daemon = None
        except Exception as _qc_exc:
            logger.warning("QueueConsumer start failed (non-fatal): %s", _qc_exc)
            application.state.queue_consumer = None
            application.state.engine_recall_adapter = None
            application.state.recall_queue = None

    except Exception:
        logger.exception("Engine init failed")  # auto-includes traceback
        writer_released = _release_canonical_remember_runtime(
            application, canonical_remember_runtime,
        )
        application.state.engine = None
        application.state.config = None
        if engine is not None and writer_released:
            try:
                engine.close()
            except Exception:
                logger.debug("partially initialized engine cleanup failed", exc_info=True)
        raise

    application.state.observe_buffer = _observe_buffer

    # Readiness gate: if the writer lease was claimed but the coordinator is not
    # serving (e.g., a swallowed exception in a critical startup step killed the
    # worker thread), release the lease and abort startup.  A living process that
    # holds an unusable lease blocks any recovery daemon from starting.
    _apply_readiness_gate(canonical_remember_runtime, application)

    # Phase B: Start health monitor
    try:
        from superlocalmemory.core.health_monitor import HealthMonitor
        health_config = getattr(config, 'health', None)
        # v3.6.9 BUG-A: env override + RAM-scaled default (HealthMonitor computes
        # 40% of physical RAM when budget=0). SLM_RSS_BUDGET_MB takes priority.
        _env_budget = int(os.environ.get("SLM_RSS_BUDGET_MB", "0") or 0)
        _cfg_budget = getattr(health_config, 'global_rss_budget_mb', 0) if health_config else 0
        monitor = HealthMonitor(
            global_rss_budget_mb=_env_budget or _cfg_budget or 0,
            heartbeat_timeout_sec=getattr(health_config, 'heartbeat_timeout_sec', 60) if health_config else 60,
            check_interval_sec=getattr(health_config, 'health_check_interval_sec', 15) if health_config else 15,
            enable_structured_logging=(
                getattr(health_config, 'enable_structured_logging', True) if health_config else True
            ),
        )
        monitor.start()
        application.state.health_monitor = monitor
    except Exception as exc:
        logger.debug("Health monitor init: %s", exc)
        application.state.health_monitor = None
    _start_bgworker(application, engine, config)

    # Phase C: Start mesh broker (off the event loop; C-2 below needs it settled)
    application.state.mesh_broker = await _start_mesh_broker(config)

    # Phase C-2: opt-in mDNS advertiser (default OFF — backward-compatible).
    # Enabled only when SLM_MESH_ADVERTISE=1|on|true|yes is set explicitly.
    # Gating on the env var BEFORE importing discovery keeps the default-off
    # path byte-for-byte identical to pre-3b (no discovery import, no thread
    # hop, no object alloc). See mesh.discovery.MeshAdvertiser for full docs.
    application.state.mesh_advertiser = None
    _advertise_requested = (
        os.environ.get("SLM_MESH_ADVERTISE", "").strip().lower()
        in ("1", "on", "true", "yes")
    )
    if _advertise_requested and application.state.mesh_broker is None:
        # Operator asked for advertising but the broker isn't up — make the
        # skip diagnosable rather than silent (audit P2).
        logger.warning(
            "mDNS advertise requested (SLM_MESH_ADVERTISE) but mesh broker is "
            "not running — advertising skipped"
        )
    elif _advertise_requested and application.state.mesh_broker is not None:
        try:
            import socket as _adv_sock

            from superlocalmemory.mesh.discovery import MeshAdvertiser as _MeshAdvertiser
            _adv_node_id = _adv_sock.gethostname()
            _advertiser = _MeshAdvertiser(
                service_port=_configured_daemon_port(),
                node_id=_adv_node_id,
            )
            # register_service blocks ~750 ms (mDNS probe phase) — run off the
            # event loop to avoid stalling the async startup path (CRIT fix #2).
            await asyncio.to_thread(_advertiser.start)
            application.state.mesh_advertiser = _advertiser
        except Exception as exc:
            logger.warning("mDNS advertiser init failed (non-fatal): %s", exc)
            application.state.mesh_advertiser = None

    # RBAC / teams (C3): user identity + role enforcement over memory.db.
    # Additive — with zero users the daemon stays single-operator (owner).
    try:
        from superlocalmemory.access.rbac import RbacEngine
        rbac_db = config.db_path if config else state_path("memory.db")
        rbac_engine = RbacEngine(str(rbac_db))
        rbac_engine.purge_expired_sessions()
        application.state.rbac = rbac_engine
        logger.info("RBAC engine ready (users=%d)", rbac_engine.user_count())
    except Exception as exc:
        logger.warning("RBAC engine init failed: %s", exc)
        application.state.rbac = None

    # Deployment config (v3.8.0) — read [deployment] from config.toml and wire.
    # Additive / fail-open: personal defaults are a no-op so existing installs
    # with no [deployment] section behave EXACTLY as before.
    # ENFORCE rule: only UPGRADE a setting, NEVER downgrade an already-stronger
    # runtime setting (e.g. RBAC require_login already True → leave it alone).
    try:
        if deployment is None:
            from superlocalmemory.core.config import load_deployment_config
            deployment = load_deployment_config()
        application.state.deployment = deployment
        if deployment.require_login:
            _dep_rbac = getattr(application.state, "rbac", None)
            if _dep_rbac is not None and not _dep_rbac.require_login():
                _dep_rbac.set_require_login(True)
                logger.info(
                    "Deployment: require_login enforced via enterprise deployment config"
                )
        _start_deployment_retention(application, config, deployment)
        logger.info(
            "Deployment config loaded: mode=%s require_login=%s "
            "pii=%s retention=%s audit=%s",
            deployment.mode, deployment.require_login,
            deployment.pii_redaction, deployment.retention_enabled, deployment.audit,
        )
    except Exception as _dep_exc:
        logger.warning("Deployment config wire failed (non-fatal): %s", _dep_exc)
        application.state.deployment = None

    # Phase 1: Admission gateway coverage self-check.
    # Uses _resolve_deployment() (fail-closed) rather than application.state.deployment
    # (which may be None if the load failed) so an enterprise box with a broken
    # config never silently skips a hard coverage check.
    # G-tranche: pass the real MCP server so dynamic tool enumeration catches
    # any newly-added tool that lacks both @admits and readOnlyHint=True.
    try:
        from superlocalmemory.core.admission import (
            _resolve_deployment as _adm_resolve,
        )
        from superlocalmemory.core.admission import (
            coverage_self_check,
        )
        from superlocalmemory.mcp import server as _mcp_server_mod
        _cov_deployment = _adm_resolve()
        _mcp_server = getattr(_mcp_server_mod, "server", None)
        coverage_self_check(_cov_deployment, server=_mcp_server)
    except RuntimeError as _cov_exc:
        raise
    except Exception as _cov_exc:
        logger.warning("admission coverage self-check failed (non-fatal): %s", _cov_exc)

    # Start idle watchdog if configured
    idle_timeout = int(os.environ.get("SLM_DAEMON_IDLE_TIMEOUT", "0"))
    if config and hasattr(config, 'daemon_idle_timeout'):
        idle_timeout = idle_timeout or config.daemon_idle_timeout
    _start_idle_watchdog(idle_timeout)

    # Legacy port redirect: only a daemon on the default data root may take
    # 8767, or a second root could capture old clients. The status dict
    # is the truth for /status's legacy_port field below -- not every daemon
    # that is *entitled* to the port actually binds it (an older daemon can
    # already hold it), so this is updated once the real bind resolves.
    application.state.legacy_port_status = {"bound": False, "port": None, "reason": "not started"}
    _maybe_start_legacy_redirect(
        application.state.daemon_descriptor.port,
        _LEGACY_PORT,
        status=application.state.legacy_port_status,
    )

    # V3.4.22 LLD-02: signal-worker background drainer (S8-SK-01 fix).
    # Without this, ``signals.enqueue`` fills a bounded queue and drops
    # silently after ~250 recalls — learning_signals never populates,
    # Phase 3 never activates, the whole Living Brain stays cold.
    if os.environ.get("SLM_SIGNALS_ENABLED", "1") != "0":
        try:
            from superlocalmemory.learning import signal_worker as _sw
            _learning_db = state_path("learning.db")
            _sw.start(_learning_db)
            application.state.signal_worker_started = True
            logger.info("signal_worker started on %s", _learning_db)
        except Exception as exc:  # pragma: no cover — defensive
            logger.warning("signal_worker failed to start: %s", exc)
            application.state.signal_worker_started = False

    # V3.4.22 LLD-05: cross-platform adapter sync loop
    if os.environ.get("SLM_CROSS_PLATFORM_SYNC_DISABLED", "").lower() not in ("1", "true"):
        try:
            from superlocalmemory.cli.context_commands import build_default_adapters
            from superlocalmemory.hooks.sync_loop import schedule as _schedule_sync
            # Keep the task handle so it can be cancelled at shutdown (H-CONC-2)
            # — otherwise adapter file I/O outlives the daemon.
            application.state._sync_task = _schedule_sync(
                build_default_adapters(include_project_scope=False))
        except Exception as exc:  # pragma: no cover — defensive
            logger.warning("cross-platform sync loop failed to start: %s", exc)

    # V3.4.22 LLD-03: bandit reward proxy settler + retention sweep loops
    if os.environ.get("SLM_BANDIT_DISABLED", "0") != "1":
        try:
            from superlocalmemory.server.bandit_loops import (
                schedule_bandit_loops,
            )
            schedule_bandit_loops(application, config)
        except Exception as exc:  # pragma: no cover — defensive
            logger.warning("bandit loops failed to start: %s", exc)

    global _start_time
    _start_time = time.monotonic()
    _last_activity = time.monotonic()
    # v3.4.23: pre-format the ready message. Previous code passed a ternary as
    # the log format string with a fixed 2-arg tuple; when idle_timeout<=0 the
    # chosen branch had only one %d, triggering a TypeError on every startup.
    # Python's logging module then wrote the full stack to stderr. Because the
    # call runs inside FastAPI's stacked merged_lifespan, each dump was ~30 KB
    # and the error log grew to tens of MB within a day.
    _display_port = _configured_daemon_port()
    if idle_timeout <= 0:
        _ready_msg = f"Unified daemon ready on port {_display_port} (24/7 mode)"
    else:
        _ready_msg = (
            f"Unified daemon ready on port {_display_port} "
            f"(idle timeout: {idle_timeout}s)"
        )
    logger.info(_ready_msg)

    # Start optimize proxy httpx client if mounted
    try:
        _opt_proxy = getattr(application.state, "optimize_proxy", None)
        if _opt_proxy is not None:
            await _opt_proxy.startup()
    except Exception as _exc:  # pragma: no cover — defensive
        logger.warning("optimize_proxy startup failed (non-fatal): %s", _exc)

    # V3.6: Mount optimize API routes + restore persisted metrics + start flush loop
    try:
        from superlocalmemory.optimize.metrics.counters import MetricsCollector
        from superlocalmemory.optimize.metrics.persistence import MetricsPersistence
        from superlocalmemory.optimize.storage.db import CacheDB
        from superlocalmemory.server.routes.optimize import router as optimize_router
        application.include_router(optimize_router)

        # Restore persisted metrics counters on startup.
        # #48 fix: build ONE CacheDB + MetricsPersistence and reuse them for the
        # life of the daemon. The old code constructed a new CacheDB() on every
        # 60s flush, which re-ran schema init ("Schema initialized" log spam),
        # the corruption check, and AES-key derivation on every tick.
        _metrics_db = CacheDB()
        _metrics_persistence = MetricsPersistence()
        _metrics_persistence.load(MetricsCollector.get_instance(), _metrics_db)

        # Periodic flush — every 60s (OPT-005: guard + task ref for shutdown)
        _metrics_flush_task = getattr(application.state, "_optimize_flush_task", None)
        if _metrics_flush_task is None or _metrics_flush_task.done():
            async def _metrics_flush_loop():
                while True:
                    await asyncio.sleep(60)
                    try:
                        _metrics_persistence.flush(
                            MetricsCollector.get_instance(), _metrics_db
                        )
                    except Exception as e:
                        logger.warning("metrics flush error: %s", e)
            application.state._optimize_flush_task = asyncio.create_task(
                _metrics_flush_loop()
            )
    except Exception as e:
        logger.warning("optimize module not available: %s", e)

    # 4.0.8: periodic full consolidation. Idle-gated and lock-guarded — see
    # _consolidation_timer_loop. Started here rather than at import so a daemon
    # that never completes startup never schedules work.
    _consol_task = getattr(application.state, "_consolidation_task", None)
    if _consol_task is None or _consol_task.done():
        application.state._consolidation_task = asyncio.create_task(
            _consolidation_timer_loop(application)
        )

    # Abandoned half-uploads from one-time upload links are removed at least hourly.
    _upload_task = getattr(application.state, "_upload_housekeeping_task", None)
    if _upload_task is None or _upload_task.done():
        from superlocalmemory.server import upload_housekeeping

        application.state._upload_housekeeping_task = asyncio.create_task(
            upload_housekeeping.run(), name="upload-housekeeping"
        )

    # Pictures saved while their memory was queued are linked to it once it commits.
    _media_hk_task = getattr(application.state, "_media_housekeeping_task", None)
    if _media_hk_task is None or _media_hk_task.done():
        from superlocalmemory.server import media_housekeeping

        application.state._media_housekeeping_task = asyncio.create_task(
            media_housekeeping.run(), name="media-housekeeping"
        )

    # Pictures, documents and both model packs set themselves up on a computer with 16 GB or more
    # (Varun, 19 Nov 2026): a few minutes after start-up has settled, one download at a time. Only here,
    # in the real daemon: never a hook, a recall or a one-off command. Idle on a smaller computer.
    _auto_task = getattr(application.state, "_media_auto_task", None)
    if _auto_task is None or _auto_task.done():
        from superlocalmemory.runtimes import media_auto

        application.state._media_auto_task = asyncio.create_task(
            media_auto.run(idle=lambda: time.monotonic() - _last_activity >= media_auto.IDLE_S),
            name="media-auto-setup",
        )

    # SLM's own hook entries in the host files (Claude Code settings.json, the Codex user
    # hooks.json) are brought to this version once per version: replace and add SLM entries only,
    # never another entry, never a file that holds no SLM hook (4.2.30). Only here, in the real
    # daemon: never a hook or a recall. ``SLM_NO_HOOK_UPGRADE=1`` turns it off.
    _hook_up_task = getattr(application.state, "_host_hook_upgrade_task", None)
    if _hook_up_task is None or _hook_up_task.done():
        from superlocalmemory.hooks import host_hook_upgrade

        application.state._host_hook_upgrade_task = asyncio.create_task(
            host_hook_upgrade.run(), name="host-hook-upgrade"
        )

    # v3.6.7: Start MCP Streamable-HTTP session manager (GOTCHA #1).
    # streamable_http_app() carries its own Starlette lifespan that initialises
    # an anyio task group inside the session manager. Without entering that
    # lifespan every POST /mcp 500s with "Task group is not initialized."
    # AsyncExitStack enters the context only when _mcp_app was mounted; if the
    # mount failed (non-fatal) the daemon starts normally without HTTP MCP.
    # v3.6.9 (#34): wrap the MCP lifespan in shield so an unhandled exception
    # or tool-level cancellation inside a session manager task group cannot
    # propagate out and trigger uvicorn's graceful-shutdown handler.
    async with AsyncExitStack() as _mcp_stack:
        # Belt-and-suspenders: if an unexpected error occurs between here and
        # yield, the stack's __aexit__ ensures the lease is released even when
        # the normal teardown path (after yield) is bypassed.  The explicit
        # _release_canonical_remember_runtime call in teardown is idempotent.
        if canonical_remember_runtime is not None:
            _mcp_stack.callback(
                _release_canonical_remember_runtime, application, canonical_remember_runtime
            )

        if _mcp_app is not None:
            try:
                await _mcp_stack.enter_async_context(
                    _mcp_app.router.lifespan_context(_mcp_app)
                )
                logger.info("MCP HTTP session manager started (Streamable-HTTP on /mcp)")
            except Exception as _mcp_lifespan_exc:
                logger.warning(
                    "MCP HTTP session manager failed to start (non-fatal, stdio still works): %s",
                    _mcp_lifespan_exc,
                )

        # Publish the resident engine to the pending materializer only after
        # every synchronous startup writer has finished. Publishing it beside
        # engine.initialize() allowed a stranded ingestion operation to race
        # BackendOrchestrator status writes while the daemon was still inside
        # lifespan, so /health could never become reachable.
        global _engine, _profile_runtime
        _profile_runtime = profile_runtime
        _engine = engine
        # "Classify my memories" runs (user-started; a run left running resumes).
        try:
            from superlocalmemory.server.routes.memory_kinds import start_backfill
            start_backfill(application)
        except Exception as exc:  # pragma: no cover — optional feature
            logger.warning("memory kind runner not started: %s", type(exc).__name__)

        # A request the installer recorded for images and documents is acted on
        # here, so the install runs in the daemon (never in npm). Never raises.
        from superlocalmemory.runtimes import features as _features
        _features.apply_requested(source="npm")
        _features.note_started()
        # "Upgrade memory engine" recorded by the installer: queued once the media
        # environment is ready, otherwise left for the next start. Never raises.
        from superlocalmemory.core import engine_upgrade as _engine_upgrade
        _engine_upgrade.apply_on_start(application.state, config)
        # Saved PDFs are read page by page in the background; idle while images and documents are off.
        try:
            from superlocalmemory.documents import start_document_jobs
            start_document_jobs(application, _SERVICES)
        except Exception as exc:  # pragma: no cover — optional feature
            logger.warning("document job service not started: %s", type(exc).__name__)

        # Connected folders are scanned in the background; idle (no thread) until a folder is confirmed.
        try:
            from superlocalmemory.server.sources_wiring import start_source_scanner
            start_source_scanner(application, _SERVICES)
        except Exception as exc:  # pragma: no cover — optional feature
            logger.warning("folder source service not started: %s", type(exc).__name__)

        # Default-on, idle metadata improvements and safe repair batches.
        try:
            from superlocalmemory.server.memory_health_service import start_memory_health
            start_memory_health(
                application, _SERVICES,
                idle=lambda: time.monotonic() - _last_activity >= 30.0,
            )
        except Exception as exc:
            logger.warning("Memory health service not started (%s)", type(exc).__name__)

        # Boot sweep for wedged enrichment leases (#131): a killed daemon
        # leaves rows stuck in enriching; the materializer loop reclaims
        # them only once it cycles, and its reap used to sit behind the
        # embedder-warmth gate. Run the pure-SQL reap deterministically
        # here so recovery never depends on worker warmth. Fail-soft by
        # construction (the helper never raises).
        try:
            _swept = _reap_stuck_ingestion(getattr(engine, "_db", None))
            if _swept:
                logger.warning(
                    "Boot sweep terminalized %d stuck ingestion operation(s)",
                    len(_swept),
                )
        except Exception as exc:  # pragma: no cover — defensive
            logger.warning("ingestion boot sweep failed: %s", exc)

        # Uvicorn enters this lifespan only after it has bound the listener.
        # Publishing ``ready`` here prevents a failed competing process from
        # overwriting the live daemon descriptor before it owns the port.
        from superlocalmemory.server.routes.helpers import SLM_VERSION
        application.state.daemon_descriptor = _publish_process_descriptor(
            _configured_daemon_port(), SLM_VERSION, "ready",
        )
        _schedule_source_quality_repair(
            application,
            state_path("memory.db"),
            state_path("learning.db"),
        )
        _schedule_fact_entity_association_repair(
            application,
            state_path("memory.db"),
        )
        remote_runtime = getattr(application.state, "remote_connection_runtime", None)
        if remote_runtime is not None:
            try:
                remote_runtime.schedule_restore()
            except Exception:
                logger.warning("remote_connections_restore_unavailable")
        try:
            yield
        finally:
            from superlocalmemory.server.manual_heal import join_manual_heals
            if not await asyncio.to_thread(join_manual_heals, application.state):
                logger.warning("Manual component repair still running at shutdown")
            from superlocalmemory.retrieval.fallback_fidelity import join_fallback_checks
            if not await asyncio.to_thread(join_fallback_checks):
                logger.warning("Fallback source admission still running at shutdown")
            remote_runtime = getattr(application.state, "remote_connection_runtime", None)
            if remote_runtime is not None:
                try:
                    await remote_runtime.stop()
                except Exception:
                    logger.warning("remote_connections_shutdown_unavailable")
            await _cancel_fact_entity_association_repair(application)
            await _cancel_source_quality_repair(application)

    # Stop the projection drain. Its queue is durable, so an interrupted pass
    # costs a repeat of idempotent work and nothing else — but a live worker
    # writing into RocksDB and Lance while the process tears down around it has
    # no upside.
    try:
        from superlocalmemory.core.backend_orchestrator import get_orchestrator
        _orch = get_orchestrator()
        if _orch is not None:
            _orch.stop()
    except Exception as exc:  # pragma: no cover — defensive
        logger.warning("projection drain shutdown failed: %s", exc)

    # Cancel the cross-platform sync loop (H-CONC-2) so adapter file I/O does
    # not outlive the daemon.
    try:
        _sync_task = getattr(application.state, "_sync_task", None)
        if _sync_task is not None and not _sync_task.done():
            _sync_task.cancel()
            try:
                await _sync_task
            except asyncio.CancelledError:
                pass
    except Exception:  # pragma: no cover — defensive
        pass

    # Cancel the periodic consolidation loop. Not awaited to completion — a pass
    # can take minutes and shutdown must not block on it; the lock and the
    # engine's own transaction boundaries make an interrupted pass safe to redo.
    try:
        _consol = getattr(application.state, "_consolidation_task", None)
        if _consol is not None and not _consol.done():
            _consol.cancel()
    except Exception:  # pragma: no cover — defensive
        pass

    try:
        _upload_hk = getattr(application.state, "_upload_housekeeping_task", None)
        if _upload_hk is not None and not _upload_hk.done():
            _upload_hk.cancel()
    except Exception:  # pragma: no cover — defensive
        pass

    try:
        _hook_up = getattr(application.state, "_host_hook_upgrade_task", None)
        if _hook_up is not None and not _hook_up.done():
            _hook_up.cancel()
    except Exception:  # pragma: no cover — defensive
        pass

    try:
        _media_auto = getattr(application.state, "_media_auto_task", None)
        if _media_auto is not None and not _media_auto.done():
            _media_auto.cancel()
    except Exception:  # pragma: no cover — defensive
        pass

    try:
        _media_hk = getattr(application.state, "_media_housekeeping_task", None)
        if _media_hk is not None and not _media_hk.done():
            _media_hk.cancel()
    except Exception:  # pragma: no cover — defensive
        pass

    # Cancel optimize metrics flush loop + run final flush before shutdown
    try:
        _flush_task = getattr(application.state, "_optimize_flush_task", None)
        if _flush_task is not None and not _flush_task.done():
            _flush_task.cancel()
            try:
                await _flush_task
            except asyncio.CancelledError:
                pass
        # Final flush to persist the last window (H-04: use singleton)
        try:
            from superlocalmemory.optimize.metrics.counters import MetricsCollector
            from superlocalmemory.optimize.metrics.persistence import MetricsPersistence
            from superlocalmemory.optimize.storage.db import CacheDB as _FinalCacheDB
            MetricsPersistence().flush(
                MetricsCollector.get_instance(),
                _FinalCacheDB.get_default(),
            )
        except Exception:
            pass
    except Exception:  # pragma: no cover — defensive
        pass

    # Shutdown optimize proxy httpx client (symmetric with startup)
    try:
        _opt_proxy = getattr(application.state, "optimize_proxy", None)
        if _opt_proxy is not None:
            await _opt_proxy.shutdown()
    except Exception as _exc:  # pragma: no cover — defensive
        logger.warning("optimize_proxy shutdown failed (non-fatal): %s", _exc)

    # S9-W4 C2: symmetric shutdown. Prior version only flushed the
    # observe-buffer + signal_worker + engine. The following long-lived
    # subsystems lived on ``application.state`` but were never
    # explicitly cancelled / joined, so uvicorn's
    # ``timeout_graceful_shutdown=10`` silently killed live threads
    # mid-commit: HealthMonitor probes, MeshBroker cleanup thread,
    # bandit settler asyncio tasks, and the process-wide cost-log
    # connection cache. A WAL commit interrupted mid-flight could
    # leave ``evolution_llm_cost_log`` with torn rows.
    #
    # New policy: every subsystem that stored a handle on
    # ``application.state`` MUST be stopped here, in reverse start
    # order. Each stop is wrapped in try/except so one failure does
    # not skip the rest.
    _observe_buffer.flush_sync()

    _retention_stopped = _stop_deployment_retention(application)

    # S9-DASH-02: stop outcome-queue worker (final drain on graceful
    # shutdown). Any events left unpersisted are logged but not
    # replayed — signal capture is not load-bearing on correctness.
    try:
        from superlocalmemory.learning.outcome_queue import stop_worker
        _oq_remaining = stop_worker(timeout_s=2.0)
        if _oq_remaining:
            logger.info(
                "outcome_queue shutdown: %d events dropped on flush",
                _oq_remaining,
            )
    except Exception as exc:  # pragma: no cover — defensive
        logger.warning("outcome_queue stop failed: %s", exc)
    try:
        from superlocalmemory.server.hook_event_writer import (
            stop_writer as _stop_hook_event_writer,
        )
        if not _stop_hook_event_writer(timeout_s=5.0):
            logger.warning("hook event writer did not stop in time; anything "
                           "left stays spooled for the next start")
    except Exception as exc:  # pragma: no cover — defensive
        logger.warning("hook event writer stop failed: %s", exc)
    try:
        from superlocalmemory.core.answer_check_history_store import stop_writer
        _ac_left = stop_writer(timeout_s=2.0)
        if _ac_left:
            logger.info("answer-check history shutdown: %d checks not saved", _ac_left)
    except Exception as exc:  # pragma: no cover — defensive
        logger.warning("answer-check history stop failed: %s", exc)

    # Cancel bandit asyncio tasks (LLD-03). ``bandit_loops`` stashes
    # them at ``application.state.bandit_tasks``; if the attr is
    # missing we skip.
    _bandit_tasks = getattr(application.state, "bandit_tasks", None)
    if _bandit_tasks:
        try:
            for _t in _bandit_tasks:
                try:
                    _t.cancel()
                except Exception:  # pragma: no cover
                    pass
        except Exception as exc:  # pragma: no cover — defensive
            logger.warning("bandit_tasks cancel failed: %s", exc)

    # v3.4.36: Stop HookDaemon (Unix socket server).
    _hd = getattr(application.state, "hook_daemon", None)
    if _hd is not None:
        try:
            _hd.stop()
        except Exception as exc:  # pragma: no cover — defensive
            logger.warning("hook_daemon stop failed: %s", exc)

    # v3.4.26: Stop QueueConsumer (recall_queue.db drainer).
    _qc = getattr(application.state, "queue_consumer", None)
    if _qc is not None:
        try:
            _qc.stop()
        except Exception as exc:  # pragma: no cover — defensive
            logger.warning("queue_consumer stop failed: %s", exc)
    _rq = getattr(application.state, "recall_queue", None)
    if _rq is not None:
        try:
            _rq.close()
        except Exception as exc:  # pragma: no cover — defensive
            logger.warning("recall_queue close failed: %s", exc)

    # v3.6.8: Stop recall-health monitor (owns a daemon thread).
    _rh_stop = getattr(application.state, "recall_health_stop", None)
    if _rh_stop is not None:
        try:
            _rh_stop.set()
        except Exception as exc:  # pragma: no cover — defensive
            logger.warning("recall_health monitor stop failed: %s", exc)

    # Stop the background worker first (reverse start order): it drains, then the store may close.
    _stop_bgworker(application)

    # Stop HealthMonitor (health_monitor.py owns a daemon thread).
    _health = getattr(application.state, "health_monitor", None)
    if _health is not None:
        try:
            stop_fn = getattr(_health, "stop", None)
            if callable(stop_fn):
                stop_fn()
        except Exception as exc:  # pragma: no cover — defensive
            logger.warning("health_monitor stop failed: %s", exc)

    # Stop MeshBroker cleanup thread.
    _mesh = getattr(application.state, "mesh_broker", None)
    if _mesh is not None:
        try:
            stop_fn = getattr(_mesh, "stop_cleanup", None)
            if callable(stop_fn):
                stop_fn()
            else:  # pragma: no cover — older broker versions
                stop_fn = getattr(_mesh, "stop", None)
                if callable(stop_fn):
                    stop_fn()
        except Exception as exc:  # pragma: no cover — defensive
            logger.warning("mesh_broker stop failed: %s", exc)

    # Stop mDNS advertiser (symmetric with Phase C-2 startup). stop() joins
    # Zeroconf background threads (blocking) — run it OFF the event loop so
    # shutdown of other async resources isn't stalled (audit P1).
    _adv = getattr(application.state, "mesh_advertiser", None)
    if _adv is not None:
        try:
            await asyncio.to_thread(_adv.stop)
        except Exception as exc:  # pragma: no cover — defensive
            logger.warning("mDNS advertiser stop failed (non-fatal): %s", exc)

    # LLD-02 SW3: flush pending signals to DB before closing. Bounded 3 s
    # to keep daemon shutdown snappy; drops + counts anything unwritten.
    if getattr(application.state, "signal_worker_started", False):
        try:
            from superlocalmemory.learning import signal_worker as _sw
            _sw.stop(timeout=3.0)
        except Exception as exc:  # pragma: no cover — defensive
            logger.warning("signal_worker shutdown flush failed: %s", exc)

    # Close the process-wide evolution cost-log connection cache
    # BEFORE engine.close so fsyncs land under our own control, not
    # under uvicorn's SIGTERM timeout. ``_close_cost_conns`` is
    # idempotent — the atexit hook is still registered but won't
    # re-close since the cache is cleared.
    try:
        from superlocalmemory.evolution import llm_dispatch as _ld
        _ld._close_cost_conns()
    except Exception as exc:  # pragma: no cover — defensive
        logger.warning("evolution cost-conn cache close failed: %s", exc)

    # Drop the trigram cache conn symmetrically.
    # D-02: use module-level reference (_trigram_index_mod) to avoid re-importing
    # during interpreter teardown when the learning namespace may be gone.
    try:
        if _trigram_index_mod is not None:
            _trigram_index_mod._reset_cache_conn()
    except Exception as exc:  # pragma: no cover — defensive
        logger.warning("trigram cache conn close failed: %s", exc)

    # Flush the perf-log fd explicitly (the atexit hook still fires
    # but explicit close here is cheap insurance against uvicorn
    # killing the process before atexit runs).
    # D-03: use module-level reference (_perf_log_flush_fn) — a lazy import here
    # triggers macOS TCC xattr checks on the source .py at shutdown time, causing
    # PermissionError: "Operation not permitted: .../hooks/_outcome_common.py".
    try:
        if _perf_log_flush_fn is not None:
            _perf_log_flush_fn()
    except Exception as exc:  # pragma: no cover — defensive
        logger.warning("perf_log flush failed: %s", exc)

    # Shut down the enrichment pool before engine.close() so that any worker
    # still inside embed() receives cancellation before the embed pool is torn
    # down.  shutdown(wait=False, cancel_futures=True) is non-blocking: queued
    # futures are dropped and running futures complete their current call on
    # their own.  This prevents Python's atexit handler from calling
    # shutdown(wait=True) on a live embed worker, which would push the daemon
    # past the graceful-shutdown budget and cause the service manager to
    # SIGKILL the process.
    try:
        _shutdown_enrichment_pool_if_created()
    except Exception as exc:  # pragma: no cover — defensive
        logger.warning("enrichment pool shutdown failed (non-fatal): %s", exc)

    # WS-9: stop running import jobs before the engine closes (they save through it).
    # Only if the import pack was ever loaded: no lazy import on the shutdown path. A run
    # cut short here is closed with a plain note on the next read; undo still works.
    _import_jobs = _SYS_MODULES.get("superlocalmemory.portability.jobs")
    if _import_jobs is not None:
        try:
            _import_jobs.JOBS.stop_all(timeout=3.0)
        except Exception as exc:  # pragma: no cover — defensive
            logger.warning("import jobs shutdown failed (non-fatal): %s", exc)

    try:
        from superlocalmemory.server.routes.memory_kinds import stop_backfill
        kind_runner_stopped = stop_backfill(application)
    except Exception:  # pragma: no cover — defensive
        kind_runner_stopped = True
    try:
        from superlocalmemory.documents import stop_document_jobs
        kind_runner_stopped = stop_document_jobs(_SERVICES) and kind_runner_stopped
    except Exception:  # pragma: no cover — defensive
        pass
    try:
        from superlocalmemory.server.sources_wiring import stop_source_scanner
        kind_runner_stopped = stop_source_scanner(_SERVICES) and kind_runner_stopped
    except Exception:  # pragma: no cover — defensive
        pass
    materializer_stopped = _stop_pending_materializer() and kind_runner_stopped
    canonical_writer_stopped = _release_canonical_remember_runtime(application)
    _profile_runtime = None
    _engine = None
    from superlocalmemory.server.live_engine import engine_to_close
    engine = engine_to_close(application.state, engine)  # the live one, not the first
    if engine is not None and materializer_stopped and canonical_writer_stopped:
        try:
            engine.close()
        except Exception:
            pass
    elif engine is not None:
        # The process is already shutting down. Do not close a database/model
        # object still owned by an admitted background operation; OS process
        # teardown is safer than racing that writer with engine.close().
        logger.warning(
            "Engine close deferred because a write-capable background component "
            "is still active"
        )
    _cleanup_process_descriptor(
        getattr(application.state, "daemon_descriptor", None),
    )
    logger.info("Unified daemon shutdown complete")
    if not _retention_stopped:
        raise RuntimeError(
            "retention scheduler remained active during daemon shutdown"
        )


# ---------------------------------------------------------------------------
# App factory
# ---------------------------------------------------------------------------

def _configure_mcp_transport_settings() -> dict:
    """Return kwargs for ``MCPServer.streamable_http_app(...)`` (mcp 2.0.0).

    FastMCP's mutable ``settings.stateless_http`` / ``.json_response`` /
    ``.streamable_http_path`` / ``.transport_security`` are gone in mcp 2.0.0.
    Those values are now keyword arguments to ``streamable_http_app()``.

    Fully-stateless is the default (``remote_mode.mcp_stateless()``). Under
    ``stateless_http=True`` we never pass ``session_idle_timeout`` or an
    event store — both are illegal/unused for transport sessions that do not
    exist. Callers pass the returned dict through as
    ``server.streamable_http_app(**kwargs)``.
    """

    from superlocalmemory.core.remote_mode import mcp_stateless

    stateless = bool(mcp_stateless())
    kwargs: dict[str, Any] = {
        "streamable_http_path": "/",
        "stateless_http": stateless,
        # json_response pairs with stateless so tool results complete as a
        # single HTTP body (no long-lived SSE). Required for reliable
        # gateway/hub forwarding and TestClient e2e.
        "json_response": True if stateless else False,
        "event_store": None,
        "host": "127.0.0.1",
    }

    # DNS-rebinding protection from env. Default: SDK localhost auto-protect
    # (host=127.0.0.1). Set SLM_MCP_ALLOWED_HOSTS=... to open to a LAN, or
    # "*" to disable protection entirely (trusted private network only).
    _mcp_allowed = os.environ.get("SLM_MCP_ALLOWED_HOSTS", "").strip()
    # The remote listener answers to the names on its own certificate.
    from superlocalmemory.server.remote_listener import mcp_allowed_hosts, try_load_config

    _remote_cfg, _ = try_load_config()
    if _remote_cfg is not None and _mcp_allowed != "*":
        from mcp.server.transport_security import TransportSecuritySettings

        _hosts = ["127.0.0.1:*", "localhost:*", "[::1]:*"]
        _hosts += [h.strip() for h in _mcp_allowed.split(",") if h.strip()]
        _hosts += mcp_allowed_hosts(_remote_cfg)
        kwargs["transport_security"] = TransportSecuritySettings(
            enable_dns_rebinding_protection=True,
            allowed_hosts=_hosts,
            allowed_origins=([f"http://{h}" for h in _hosts]
                             + [f"https://{h}" for h in _hosts]),
        )
        logger.info("MCP transport security: allowed_hosts=%r", _hosts)
        return kwargs
    if _mcp_allowed:
        from mcp.server.transport_security import TransportSecuritySettings

        if _mcp_allowed == "*":
            logger.warning(
                "SLM_MCP_ALLOWED_HOSTS=* disables MCP DNS-rebinding "
                "protection entirely. Prefer an explicit host list; only "
                "use '*' on a trusted private network."
            )
            kwargs["transport_security"] = TransportSecuritySettings(
                enable_dns_rebinding_protection=False,
            )
        else:
            _hosts = [h.strip() for h in _mcp_allowed.split(",") if h.strip()]
            kwargs["transport_security"] = TransportSecuritySettings(
                enable_dns_rebinding_protection=True,
                allowed_hosts=_hosts,
                allowed_origins=[f"http://{h}" for h in _hosts],
            )
        logger.info("MCP transport security: allowed_hosts=%r", _mcp_allowed)

    return kwargs


def create_app() -> FastAPI:
    """Create the unified FastAPI application."""
    from superlocalmemory.server.routes.helpers import SLM_VERSION

    application = FastAPI(
        title="SuperLocalMemory V4 — Unified Daemon",
        description="Memory + Dashboard + Mesh — one process, one engine.",
        version=SLM_VERSION,
        lifespan=lifespan,
    )
    identity_port = _configured_daemon_port()
    application.state.daemon_descriptor = _process_descriptor(
        identity_port, SLM_VERSION, "starting",
    )
    application.state.reconfigure_engine = (
        lambda new_config, mode_change=False: _hot_reconfigure_engine(
            application, new_config, mode_change=mode_change,
        )
    )
    # A refused body (422) is described, never quoted: it may be a key.
    from superlocalmemory.server import validation_errors
    validation_errors.install(application)

    # -- Middleware --
    from superlocalmemory.server.daemon_cors import DaemonCORSMiddleware
    from superlocalmemory.server.origin import daemon_browser_origins
    from superlocalmemory.server.profile_runtime import ProfileRuntimeMiddleware
    from superlocalmemory.server.security_middleware import SecurityHeadersMiddleware
    application.add_middleware(
        ProfileRuntimeMiddleware,
        app_state=application.state,
    )
    application.add_middleware(SecurityHeadersMiddleware)
    application.add_middleware(GZipMiddleware, minimum_size=1000)
    application.add_middleware(
        DaemonCORSMiddleware,
        # start_server resolves getsockname() before constructing the app.
        allow_origins=daemon_browser_origins(identity_port),
        allow_credentials=True,
        allow_methods=["GET", "POST", "PUT", "DELETE", "PATCH", "OPTIONS"],
        allow_headers=[
            "Content-Type", "Authorization", "X-SLM-API-Key",
            "X-SLM-Daemon-Capability", "X-SLM-Target-Instance",
        ],
    )

    # -- Register all dashboard routes (from existing api.py) --
    _register_dashboard_routes(application)

    # -- Mesh 3c protocol routes: state-delta (LWW) + lock-delta (fencing) --
    # Mounted BEFORE the general mesh router: Starlette serves the first match,
    # and that router's GET /mesh/state/{key} matches "delta" as a key. With it
    # first, fleet state sync got 404 "key not found" and never received a row.
    try:
        from superlocalmemory.server.routes.mesh_state import router as mesh_state_router
        application.include_router(mesh_state_router)
    except ImportError:
        pass
    try:
        from superlocalmemory.server.routes.mesh_lock import router as mesh_lock_router
        application.include_router(mesh_lock_router)
    except ImportError:
        pass

    # -- Mesh routes (Phase C) --
    try:
        from superlocalmemory.server.routes.mesh import router as mesh_router
        application.include_router(mesh_router)
    except ImportError:
        pass
    try:
        from superlocalmemory.server.routes.mesh_owner import router as mesh_owner_router
        application.include_router(mesh_owner_router)
    except ImportError:
        pass

    # -- Entity routes (Phase D) --
    try:
        from superlocalmemory.server.routes.entity import router as entity_router
        application.include_router(entity_router)
    except ImportError:
        pass

    # -- Ingestion route (Phase E) --
    try:
        from superlocalmemory.server.routes.ingest import router as ingest_router
        application.include_router(ingest_router)
    except ImportError:
        pass

    # -- Image routes (local only) --
    try:
        from superlocalmemory.server.routes.media import router as media_router
        application.include_router(media_router)
        from superlocalmemory.server.routes.media_upload import router as media_upload_router
        application.include_router(media_upload_router)
        from superlocalmemory.server.routes.media_dashboard_upload import router as media_dash_upload_router
        application.include_router(media_dash_upload_router)
    except ImportError:
        pass

    # -- Folder source routes (local only) --
    try:
        from superlocalmemory.server.routes.sources import router as sources_router
        application.include_router(sources_router)
    except ImportError:
        pass

    # -- Brain route (LLD-04 v2: /api/v3/brain + deprecated shims) --
    try:
        from superlocalmemory.server.middleware.security_headers import (
            SecurityHeadersMiddleware as StrictSecurityHeadersMiddleware,
        )
        from superlocalmemory.server.routes.brain import (
            router as brain_router,
        )
        application.include_router(brain_router)
        # Strict CSP / XFO / XCTO / Referrer-Policy — applies to every
        # response including the Brain route. Added as the outermost
        # middleware so it overrides the legacy security_middleware's
        # looser CSP on requests that pass through this strict wall.
        application.add_middleware(StrictSecurityHeadersMiddleware)
    except ImportError as exc:  # pragma: no cover — defensive wiring
        logger.warning("brain router not wired: %s", exc)

    # -- Prewarm route (LLD-01 §4.4 — S8-SK-02 fix) --
    # POST /internal/prewarm populates active_brain_cache after every
    # tool_use. Without this handler, the async hook POSTs to a 404 and
    # the cache never gets populated, which made every UserPromptSubmit
    # a structural miss. All 4 auth gates applied inside the route.
    try:
        from superlocalmemory.server.routes.prewarm import (
            router as prewarm_router,
        )
        application.include_router(prewarm_router)
    except ImportError as exc:  # pragma: no cover — defensive wiring
        logger.warning("prewarm router not wired: %s", exc)

    # -- Hook events route (4.2.8) --
    # POST /internal/hook-events: hooks hand tool events and reward signals to
    # the daemon's single writer instead of writing memory.db themselves.
    try:
        from superlocalmemory.server.routes.hook_events import (
            router as hook_events_router,
        )
        application.include_router(hook_events_router)
    except ImportError as exc:  # pragma: no cover — defensive wiring
        logger.warning("hook events router not wired: %s", exc)

    # -- Token route — auto-inject install token into the local dashboard --
    # GET /internal/token returns the install token to loopback+origin-
    # scoped browser callers so brain.js (and any future token-gated
    # dashboard fetch) can include X-Install-Token without ever asking
    # the non-technical user to paste it. Non-browser clients (MCP, CLI,
    # IDE adapters) keep reading ~/.superlocalmemory/.install_token
    # directly and sending the header themselves.
    try:
        from superlocalmemory.server.routes.token import (
            router as token_router,
        )
        application.include_router(token_router)
    except ImportError as exc:  # pragma: no cover — defensive wiring
        logger.warning("token router not wired: %s", exc)

    # ── Optimize proxy (optional, fail-open) ──────────────────────────────
    # Mounts on the existing daemon port 8765. Proxy routes carry provider
    # API keys (x-api-key, Authorization), NOT the SLM API key. Auth-exempt
    # path prefixes are configured below in the auth_middleware block.
    try:
        from superlocalmemory.optimize.config import _set_config_store, get_shared_store
        from superlocalmemory.optimize.proxy.server import ProxyApp, build_proxy_router

        # ONE shared ConfigStore for daemon + routes + watchdog + proxy reload
        # (fixes W-05 fresh-store-per-request; powers runtime hot-reload).
        _opt_store = get_shared_store()
        _set_config_store(_opt_store)
        _opt_cfg = _opt_store.get()
        # W-03 fix: the proxy path is gated by proxy_enabled ALONE. The master
        # `enabled` gates only the SDK adapter, never the proxy mount.
        if _opt_cfg.proxy_enabled:
            _proxy = ProxyApp(config=_opt_cfg)
            application.state.optimize_proxy = _proxy
            _proxy_router = build_proxy_router(_proxy)
            # prefix="" — proxy claims /v1/*, /v1beta/* directly.
            application.include_router(_proxy_router, prefix="")
            # v3.6.10: runtime hot-reload — rebuild the proxy HookChain whenever
            # optimize.json changes so cache_enabled / compress_enabled can be
            # toggled INDEPENDENTLY from the UI with no restart. UI save fires the
            # callback immediately; external edits are caught by the 2s watchdog.
            _opt_store.register_change_callback(_proxy.reload_from_config)
            logger.info(
                "optimize.proxy mounted on /v1/*, /v1beta/*  port=8765 "
                "(runtime cache/compress hot-reload enabled)"
            )
        else:
            application.state.optimize_proxy = None
        # H1 fix: the config watchdog must run REGARDLESS of proxy state so
        # optimize.json edits (cache/compress toggles, and a future
        # proxy_enabled flip) are picked up at runtime. Previously it only
        # started when the proxy was already on, so a daemon that booted with
        # the proxy off never saw any optimize.json change. start_watchdog()
        # is idempotent.
        _opt_store.start_watchdog()
    except ImportError:
        application.state.optimize_proxy = None
        logger.debug("optimize.proxy not installed — skipping")
    except Exception as _exc:  # pragma: no cover — defensive
        application.state.optimize_proxy = None
        logger.warning("optimize.proxy mount failed (non-fatal): %s", _exc)

    # -- Daemon-specific routes --
    _register_daemon_routes(application)

    # -- MCP Streamable-HTTP transport at /mcp (mcp 2.0.0 fully-stateless) --
    # Mount the MCPServer as a Starlette ASGI sub-app so ALL clients
    # (Claude Code sessions, subagents, desktop, hermes) share ONE daemon
    # process instead of spawning an `slm mcp` subprocess per connection.
    # The session manager lifespan is started in lifespan() via AsyncExitStack.
    # Fail-open: if import or mount fails, stdio transport keeps working.
    #
    # streamable_http_path="/" so that when mounted at "/mcp" the effective
    # user-facing endpoint is exactly http://127.0.0.1:8765/mcp.
    # (FastAPI strips the mount prefix before the sub-app sees the request.)
    try:
        from superlocalmemory.core.remote_mode import is_remote_mode
        from superlocalmemory.mcp.server import server as _mcp_server

        # mcp 2.0.0: transport knobs are kwargs to streamable_http_app(), not
        # mutable settings.stateless_http / .json_response / .transport_security.
        _mcp_kwargs = _configure_mcp_transport_settings()
        if _mcp_kwargs.get("stateless_http"):
            if is_remote_mode():
                logger.info(
                    "MCP transport: STATELESS (default; SLM_REMOTE) — gateways/hubs "
                    "may forward tool calls without a transport session id. "
                    "App-level session_init remains available."
                )
            else:
                logger.info(
                    "MCP transport: STATELESS (default) — no Mcp-Session-Id "
                    "required; json_response=True. Opt out with SLM_MCP_STATEFUL=1."
                )
        else:
            logger.warning(
                "MCP transport: STATEFUL (SLM_MCP_STATEFUL or SLM_MCP_STATELESS=0) "
                "— clients must replay Mcp-Session-Id after initialize."
            )

        global _mcp_app
        _mcp_app = _mcp_server.streamable_http_app(**_mcp_kwargs)

        # v3.6.10: per-agent-ID routing — /mcp/{agent_id} extracts the agent
        # identity from the URL path and places it in a ContextVar so all MCP
        # tools (remember, recall, etc.) automatically use the correct namespace.
        # AgentIDExtractorASGI lives in mcp/agent_context so it is unit-testable
        # (tests/test_mcp/test_agent_context.py) rather than buried inline here.
        from superlocalmemory.core.caller_session import CallerSessionASGI
        from superlocalmemory.mcp.agent_context import AgentIDExtractorASGI
        from superlocalmemory.server.remote_tool_policy import RemoteToolScopeASGI

        # Remote callers: only the tools their key allows (default deny).
        # CallerSessionASGI hands the caller's sign-in to the tools, so a
        # session REST accepts is the same identity over HTTP MCP (OPS-16).
        application.mount("/mcp", RemoteToolScopeASGI(
            CallerSessionASGI(AgentIDExtractorASGI(_mcp_app))))
        logger.info(
            "MCP HTTP transport mounted at /mcp (Streamable HTTP, mcp 2.0.0, "
            "stateless=%s, port %d; per-agent routing enabled)",
            bool(_mcp_kwargs.get("stateless_http")),
            _configured_daemon_port(),
        )
    except Exception as _mcp_exc:  # pragma: no cover — defensive
        logger.warning("MCP HTTP mount failed (non-fatal, stdio still works): %s", _mcp_exc)

    # Outermost three, innermost first: another computer needs credentials
    # (access_gate); a proxied request loses loopback trust (forwarded_guard);
    # a request not addressed to this machine (DNS rebinding) is refused first.
    from superlocalmemory.server.access_gate import NonLocalAccessGate
    from superlocalmemory.server.forwarded_guard import ForwardedLoopbackDemotion
    from superlocalmemory.server.host_guard import HostGuardMiddleware
    application.add_middleware(NonLocalAccessGate)
    application.add_middleware(ForwardedLoopbackDemotion)
    application.add_middleware(HostGuardMiddleware)

    return application


def _register_dashboard_routes(application: FastAPI) -> None:
    """Mount all existing dashboard routes from server/routes/*.

    Extracted from api.py's create_app() to avoid duplicate MemoryEngine.
    """
    # D-04: Copy UI assets to the data dir at daemon startup to avoid macOS
    # xattr/TCC PermissionError on source-tree files in editable installs.
    # The data dir has no quarantine attributes; the copy is idempotent (same
    # content from the same package) so concurrent daemon starts are safe.
    # Falls back to the source path with a WARNING — never crashes the daemon.
    import shutil as _shutil

    from superlocalmemory.server.api import UI_DIR as _source_ui_dir
    _data_ui_dir = state_path("ui")
    try:
        _data_ui_dir.mkdir(parents=True, exist_ok=True)
        if _source_ui_dir.is_dir():
            _shutil.copytree(
                str(_source_ui_dir),
                str(_data_ui_dir),
                dirs_exist_ok=True,  # idempotent; safe under concurrent starts
            )
        UI_DIR = _data_ui_dir
    except Exception as _ui_copy_exc:
        # D-04 fallback: source path. Logged as WARNING (not DEBUG) so operators
        # can diagnose PermissionError on editable installs. Never silently hidden.
        logger.warning(
            "D-04: UI copy to data dir failed; serving from source path %s: %s",
            _source_ui_dir,
            _ui_copy_exc,
        )
        UI_DIR = _source_ui_dir

    # Rate limiting (graceful)
    try:
        from superlocalmemory.core.remote_mode import (
            is_rate_limit_exempt,
            rate_limit_config,
        )
        from superlocalmemory.infra.rate_limiter import RateLimiter
        # v3.6.12 (issue #40): thresholds are env-tunable (SLM_RATE_LIMIT_WRITE/
        # READ/WINDOW) so distributed/LAN operators can raise them. Defaults
        # unchanged (30 writes / 120 reads per 60s) for the local case.
        _rl_write, _rl_read, _rl_window = rate_limit_config()
        _write_limiter = RateLimiter(max_requests=_rl_write, window_seconds=_rl_window)
        _read_limiter = RateLimiter(max_requests=_rl_read, window_seconds=_rl_window)

        # S9-DASH-09: loopback (127.0.0.1 / ::1) is the local dashboard and
        # makes many rapid reads (Brain + tabs + polling). L-03 (3.7.9): rather
        # than exempt loopback entirely, give it a *generous* limit — far above
        # normal UI polling — so a runaway local agent's write flood is still
        # eventually throttled. A LAN browser allowlisted in SLM_REMOTE mode
        # (is_rate_limit_exempt, non-loopback) stays fully exempt.
        _lb_write = max(300, _rl_write * 10)
        _lb_read = max(2000, _rl_read * 20)
        _lb_write_limiter = RateLimiter(max_requests=_lb_write, window_seconds=_rl_window)
        _lb_read_limiter = RateLimiter(max_requests=_lb_read, window_seconds=_rl_window)

        # Task #47: register the live limiters so the dashboard PUT
        # /api/v3/ratelimit reconfigures them at runtime (no restart), then
        # apply any persisted override from config.json.
        try:
            from superlocalmemory.infra.rate_limiter import (
                register_managed as _reg_rl,
            )
            from superlocalmemory.infra.rate_limiter import (
                reset_managed as _reset_rl,
            )
            _reset_rl()
            _reg_rl("write", _write_limiter)
            _reg_rl("read", _read_limiter)
            _reg_rl("lb_write", _lb_write_limiter)
            _reg_rl("lb_read", _lb_read_limiter)
            from superlocalmemory.server.routes.ratelimit import (
                load_persisted_limits as _load_rl,
            )
            _load_rl()
        except Exception as _reg_exc:  # pragma: no cover - defensive
            logger.debug("rate-limit runtime registration skipped: %s", _reg_exc)

        @application.middleware("http")
        async def rate_limit_middleware(request, call_next):
            # Q10 (2026-10-06): a daemon-control call, not a data write, must
            # never be rejected by the same budget a burst of memory writes
            # can exhaust. Reproduced live: a seeding burst drained the
            # loopback write budget (300/60s); the very next POST /stop was
            # counted as just another write and got HTTP 429 too, which the
            # CLI's daemon_request() cannot distinguish from "no daemon"
            # (its HTTPError handling special-cases 401/403/409/404/422, not
            # 429) -- so `slm serve stop` reported "Daemon was not running"
            # while the process was still alive and listening. /stop is
            # already authenticated by a private per-instance capability
            # header (_require_daemon_actor), not by request volume, so
            # exempting it from the limiter loses no security guarantee.
            if request.url.path in _RATE_LIMIT_EXEMPT_PATHS:
                return await call_next(request)
            client_ip = request.client.host if request.client else "unknown"
            # Remote-listener callers all carry the same placeholder peer;
            # count each real peer address separately.
            client_ip = str(request.scope.get("slm_remote_peer") or client_ip)
            is_write = request.method in ("POST", "PUT", "DELETE", "PATCH")
            from superlocalmemory.server.loopback import is_loopback as _is_lb_rl
            loopback = _is_lb_rl(client_ip)
            if not loopback and is_rate_limit_exempt(client_ip):
                return await call_next(request)
            if loopback:
                limiter = _lb_write_limiter if is_write else _lb_read_limiter
            else:
                limiter = _write_limiter if is_write else _read_limiter
            allowed, remaining = limiter.is_allowed(client_ip)
            if not allowed:
                from fastapi.responses import JSONResponse
                return JSONResponse(
                    status_code=429,
                    content={"error": "Too many requests."},
                    headers={"Retry-After": str(getattr(limiter, 'window', 60))},
                )
            response = await call_next(request)
            response.headers["X-RateLimit-Remaining"] = str(remaining)
            return response
    except Exception as _rl_exc:
        # v3.6.12 (failopen-4): don't silently swallow — a missing rate limiter
        # is anti-abuse degradation worth a log line (unlike auth, this may
        # fail-open: rate limiting is not a security boundary).
        logger.warning("Rate-limit middleware not installed (%s)", _rl_exc)

    # Auth middleware (graceful)
    try:
        from superlocalmemory.infra.auth_middleware import (
            check_api_key,
            loopback_strict_mode_enabled,
        )
        from superlocalmemory.server.remote_access import (
            PRINCIPAL_SCOPE_KEY as REMOTE_PRINCIPAL_KEY,
        )
        from superlocalmemory.server.remote_access import (
            gate_remote_mcp,
            is_trusted_local_peer,
        )
        from superlocalmemory.server.write_identity import (
            require_http_mutation_actor,
        )

        # Auth-exempt path prefixes — proxy routes carry provider API keys
        # (x-api-key for Anthropic, Authorization: Bearer for OpenAI, x-goog-api-key
        # for Gemini), never X-SLM-API-Key. Verified: auth_middleware.py:50-82
        # returns False for POST when api_key file exists and X-SLM-API-Key
        # is absent.
        _AUTH_EXEMPT_PREFIXES = ("/v1/", "/v1beta/")

        @application.middleware("http")
        async def auth_middleware(request, call_next):
            # Exempt proxy paths — LLM clients carry provider keys, not SLM keys.
            if request.url.path.startswith(_AUTH_EXEMPT_PREFIXES):
                return await call_next(request)
            is_write = request.method in ("POST", "PUT", "DELETE", "PATCH")
            records_recall_telemetry = request.url.path.startswith("/recall")
            requires_mutation_actor = is_write or records_recall_telemetry
            headers = dict(request.headers)
            # MCP from another computer (or through the remote listener): HTTPS,
            # a named remote key or the API key, never company mode. The tool
            # policy then runs per tool (server/remote_access, remote_tool_policy).
            if request.url.path.startswith("/mcp") and not is_trusted_local_peer(
                request.scope,
            ):
                from fastapi.responses import JSONResponse
                _decision = gate_remote_mcp(request.scope, headers, application.state)
                if not _decision.allowed:
                    return JSONResponse(status_code=_decision.status,
                                        content=_decision.body)
                request.scope[REMOTE_PRINCIPAL_KEY] = _decision.principal
                if request.scope.get("path") == "/mcp":
                    # Serve /mcp as /mcp/: a remote caller never gets a redirect.
                    request.scope["path"] = "/mcp/"
                    request.scope["raw_path"] = b"/mcp/"
                request.state.authenticated_actor = _decision.principal.actor_id
                return await call_next(request)
            # Defense-in-depth CSRF/DNS-rebinding guard. A loopback hostname is
            # not, by itself, a trusted web origin: a different local process can
            # serve a page on another port. Credentialless browser writes must
            # therefore originate from this daemon's exact port. A local
            # integration on another port may still write when it presents a
            # valid credential; require_http_mutation_actor below validates it.
            # LAN origins remain opt-in through remote mode. Non-browser clients
            # (CLI/MCP/curl) send no Origin and are unaffected.
            if requires_mutation_actor:
                _origin = headers.get("origin", "") or headers.get("Origin", "")
                if _origin:
                    from superlocalmemory.server.origin import (
                        origin_is_daemon,
                        origin_is_loopback,
                    )

                    _daemon = getattr(application.state, "daemon_descriptor", None)
                    _daemon_port = getattr(_daemon, "port", None) or _configured_daemon_port()
                    _ok_origin = origin_is_daemon(_origin, port=int(_daemon_port))
                    _has_browser_credential = any(
                        headers.get(_header)
                        for _header in (
                            "x-slm-daemon-capability",
                            "x-install-token",
                            "x-slm-api-key",
                        )
                    )
                    if not _ok_origin and origin_is_loopback(_origin) and _has_browser_credential:
                        _ok_origin = True
                    if not _ok_origin:
                        from superlocalmemory.core.remote_mode import is_remote_origin_allowed
                        _ok_origin = is_remote_origin_allowed(_origin)
                    if not _ok_origin:
                        from fastapi.responses import JSONResponse
                        return JSONResponse(
                            status_code=403,
                            content={"error": "cross-origin request rejected"},
                        )
                _mesh_secret = None
                if request.url.path.startswith("/mesh"):
                    _mesh_broker = getattr(application.state, "mesh_broker", None)
                    _mesh_secret = getattr(_mesh_broker, "_shared_secret", None)
                try:
                    request.state.authenticated_actor = require_http_mutation_actor(
                        request,
                        getattr(application.state, "daemon_descriptor", None),
                        actor_kind="http-route",
                        mesh_secret=_mesh_secret,
                    )
                except Exception as _identity_exc:
                    from fastapi import HTTPException as _HTTPException
                    from fastapi.responses import JSONResponse
                    if isinstance(_identity_exc, _HTTPException):
                        return JSONResponse(
                            status_code=_identity_exc.status_code,
                            content={"error": str(_identity_exc.detail)},
                        )
                    raise
                # v3.7.6 (#71/#73/#74): require_http_mutation_actor above is
                # the authoritative write-auth boundary — it accepts the
                # daemon capability, the dashboard install token, a matching
                # X-SLM-API-Key, or an uncredentialed loopback caller, and
                # fails closed for everyone else. Running check_api_key as an
                # unconditional second gate used to 401 write paths stage 1
                # had already authorized: capability-authenticated daemon
                # write-throughs (MCP `remember`, #71) and install-token
                # dashboard writes / config tests (#73/#74) whenever an
                # api_key file existed.
                #
                # v3.7.8 (F1/F2): that fix silently narrowed the api_key
                # feature — a configured api_key file used to force even
                # loopback writes to present a credential; after #71/#73/#74
                # loopback writes need none, with no opt-back-in. This is the
                # single enforcement point for the opt-in strict posture
                # (SLM_REQUIRE_API_KEY_LOOPBACK): re-run check_api_key, but
                # ONLY for the uncredentialed-loopback case — a caller who
                # presented none of the three credential headers above and
                # was authorized purely by being loopback. Credentialed
                # callers (capability / install token / api key) were already
                # validated by require_http_mutation_actor and are never
                # re-gated here, so #71/#73/#74 stay fixed.
                if loopback_strict_mode_enabled():
                    _has_credential = any(
                        headers.get(_h)
                        for _h in (
                            "x-slm-daemon-capability",
                            "x-install-token",
                            "x-slm-api-key",
                        )
                    )
                    if not _has_credential and not check_api_key(
                        headers, is_write=True
                    ):
                        from fastapi.responses import JSONResponse
                        return JSONResponse(
                            status_code=401,
                            content={
                                "error": (
                                    "SLM_REQUIRE_API_KEY_LOOPBACK is set: "
                                    "loopback writes must present a matching "
                                    "X-SLM-API-Key."
                                )
                            },
                        )
            # RBAC mutation gate: every
            # state-changing route needs a role once team accounts are on, so a
            # route without a check of its own is still refused to a viewer
            # and to a caller with no session in company mode.
            if is_write:
                from superlocalmemory.server.mutation_gate import mutation_gate

                _resp = mutation_gate(request, application.state)
                if _resp is not None:
                    return _resp
            # RBAC read gate (C3/audit SEC-C-01): sensitive content reads must
            # also respect roles. Engages ONLY when RBAC is active (>=1 user) —
            # single-operator installs are unaffected. Owner (no session) reads
            # freely unless company mode (require_login) is on; a logged-in user
            # must hold READ on the active workspace.
            # Config, learning, and behavioral reads expose installation,
            # preference, workflow, source-reputation, or outcome data.
            if _is_sensitive_dashboard_read(
                request.method, request.url.path,
            ):
                _resp = _rbac_read_gate(
                    request, application.state,
                    machine_principal=(
                        is_cli_status_read(request.method, request.url.path)
                        and _capability_ok(request, application.state)
                    ),
                )
                if _resp is not None:
                    return _resp
            # Every other GET a signed-in user makes needs READ on the
            # workspace it names (OPS-25): a route that honours ?profile= no
            # longer reads a workspace the check never looked at.
            from superlocalmemory.server.read_gates import user_read_gate

            _resp = user_read_gate(request, application.state)
            if _resp is not None:
                return _resp
            _resp = _mesh_read_gate(request, application.state)
            if _resp is not None:
                return _resp
            # RBAC write gate: adapter process-control and similar
            # state-changing dashboard routes require WRITE permission.
            # Checked after the mutation-actor boundary above, which already
            # validated the machine-level credential; this layer checks the
            # user-level role within the workspace.
            if _is_adapter_control_mutation(
                request.method, request.url.path,
            ):
                _resp = _rbac_write_gate(request, application.state)
                if _resp is not None:
                    return _resp
            return await call_next(request)
    except Exception as _auth_exc:
        # v3.6.12 (failopen-1): security middleware must NEVER fail open silently.
        # The old `except (ImportError, Exception): pass` meant any failure to
        # install the auth gate left ALL write endpoints unauthenticated. Instead
        # log critically and install a fail-CLOSED fallback: writes from
        # non-loopback clients are rejected (loopback dashboard keeps working).
        logger.critical(
            "Auth middleware failed to install (%s) — installing fail-CLOSED "
            "fallback; non-loopback writes will be rejected.", _auth_exc,
        )
        try:
            from superlocalmemory.server.loopback import is_loopback as _is_lb
        except Exception:
            import ipaddress as _ipa_fb

            def _is_lb(h: str) -> bool:  # type: ignore[misc]
                if not h or h.lower() == "localhost":
                    return bool(h)
                try:
                    return _ipa_fb.ip_address(h).is_loopback
                except ValueError:
                    return False

        @application.middleware("http")
        async def _failclosed_auth(request, call_next):
            if request.url.path.startswith(("/v1/", "/v1beta/")):
                return await call_next(request)
            is_write = request.method in ("POST", "PUT", "DELETE", "PATCH")
            client_host = request.client.host if request.client else ""
            if is_write and not _is_lb(client_host):
                from fastapi.responses import JSONResponse
                return JSONResponse(
                    status_code=503,
                    content={"error": "Auth subsystem unavailable; writes disabled."},
                )
            return await call_next(request)

    # The caller's workspace, resolved once and pinned before any gate runs:
    # a signed-in person has their own active workspace, and the gates and the
    # handler read the same value (PR 248 review, finding 2).
    from superlocalmemory.server.caller_workspace import CallerWorkspaceMiddleware
    application.add_middleware(CallerWorkspaceMiddleware, app_state=application.state)

    # Migration-readiness gate — outermost middleware; runs before auth and
    # rate-limiting.  When required schema migrations are in a failed state every
    # feature route receives a 503 so callers see one consistent "not ready"
    # signal instead of route-specific errors that vary by which schema element
    # is missing.  Health, status, and repair paths are always reachable so that
    # operators can monitor and recover the daemon without waiting for migrations.
    @application.middleware("http")
    async def _migration_readiness_gate(request, call_next):
        migration_result = getattr(application.state, "migration_result", None)
        if migration_result and _serving_blocked_by(migration_result):
            if not _is_migration_exempt_path(request.url.path):
                from fastapi.responses import JSONResponse
                return JSONResponse(
                    status_code=503,
                    content={
                        "error": (
                            "Service unavailable: required schema migrations have "
                            "not completed. Check /health for details."
                        )
                    },
                )
        return await call_next(request)

    # Static files — UI_DIR is already the effective path (data-dir or source
    # fallback) set by the D-04 copy block above; mkdir is a no-op for
    # the data-dir path (already created) and guarded in the source-fallback case.
    from fastapi.staticfiles import StaticFiles
    try:
        UI_DIR.mkdir(parents=True, exist_ok=True)
    except Exception:
        pass  # source path may not be writable; StaticFiles reads, not writes
    application.mount("/static", StaticFiles(directory=str(UI_DIR)), name="static")

    # Route modules
    from superlocalmemory.server.routes.adapters import router as adapters_router
    from superlocalmemory.server.routes.agents import router as agents_router
    from superlocalmemory.server.routes.backup import router as backup_router
    from superlocalmemory.server.routes.data_io import router as data_io_router
    from superlocalmemory.server.routes.events import router as events_router
    from superlocalmemory.server.routes.memories import router as memories_router
    from superlocalmemory.server.routes.memory_health import router as memory_health_router
    from superlocalmemory.server.routes.profiles import router as profiles_router
    from superlocalmemory.server.routes.stats import router as stats_router
    from superlocalmemory.server.routes.v3_api import router as v3_router
    from superlocalmemory.server.routes.ws import manager as ws_manager
    from superlocalmemory.server.routes.ws import router as ws_router

    application.include_router(memory_health_router)
    application.include_router(memories_router)
    application.include_router(stats_router)
    application.include_router(profiles_router)
    application.include_router(backup_router)
    from superlocalmemory.server.routes.backup_encryption import router as backup_encryption_router
    application.include_router(backup_encryption_router)
    application.include_router(data_io_router)

    # Optional routers — ImportError-safe so missing modules don't crash startup
    try:
        from superlocalmemory.server.routes.tiers import router as tiers_router
        application.include_router(tiers_router)
    except ImportError:
        logger.debug("tiers_router not available")

    try:
        from superlocalmemory.server.routes.evolution import router as evolution_router
        application.include_router(evolution_router)
    except ImportError:
        logger.debug("evolution_router not available")
    application.include_router(events_router)
    application.include_router(agents_router)
    application.include_router(ws_router)
    application.include_router(v3_router)
    application.include_router(adapters_router)

    # RBAC / teams (C3) — user & role administration + login.
    try:
        from superlocalmemory.server.routes.rbac import router as rbac_router
        application.include_router(rbac_router)
    except ImportError:
        logger.debug("rbac_router not available")

    # Config endpoints (storage, daemon, mesh, trust, forgetting)
    from superlocalmemory.server.routes.config_api import router as config_api_router
    application.include_router(config_api_router)

    from superlocalmemory.server.routes.local_apps import router as local_apps_router
    application.include_router(local_apps_router)

    # Optional hosted connections must never become a local startup requirement.
    try:
        from superlocalmemory.server.routes.connections import router as connections_router
        application.include_router(connections_router)
        from superlocalmemory.remote_connections.runtime import install_runtime
        install_runtime(application)
    except Exception:
        logger.warning("remote_connections_router unavailable; local services remain enabled",
                       exc_info=True)

    # Answer-check settings (4.1.18): on-device Laya, hosted Jev, or off.
    from superlocalmemory.server.routes.answer_check import router as answer_check_router
    application.include_router(answer_check_router)
    from superlocalmemory.server.routes.answer_check_actions import (
        router as answer_check_actions_router,
    )
    application.include_router(answer_check_actions_router)
    from superlocalmemory.server.routes.answer_check_history import (
        router as answer_check_history_router,
    )
    application.include_router(answer_check_history_router)
    from superlocalmemory.server.routes.facets import router as facets_router
    application.include_router(facets_router)
    # Readable summaries and saved views (4.1.21, issue #113).
    from superlocalmemory.server.routes.summaries import router as summaries_router
    application.include_router(summaries_router)
    from superlocalmemory.server.routes.views import router as views_router
    application.include_router(views_router)
    from superlocalmemory.server.routes.embedding_reindex import router as _reindex_router
    application.include_router(_reindex_router)
    from superlocalmemory.server.routes.upgrade_restore import register as register_upgrade
    register_upgrade(application)

    # Memory kinds (4.1.19): status, settings, review, classification runs.
    from superlocalmemory.server.routes import memory_kinds as _memory_kinds_routes
    _memory_kinds_routes.register(application)

    # Lessons (4.2.46): what a person taught an agent about one action.
    from superlocalmemory.server.routes import lessons as _lessons_routes
    _lessons_routes.register(application)

    # Images and documents: the feature switch (GET/POST /api/v3/features).
    from superlocalmemory.server.routes import features as _features_routes
    _features_routes.register(application)

    # Task #47: dashboard-editable rate limits (GET/PUT /api/v3/ratelimit)
    from superlocalmemory.server.routes.ratelimit import router as ratelimit_router
    application.include_router(ratelimit_router)

    # v3.4.1 chat SSE
    for _mod_name in ("chat",):
        try:
            _mod = __import__(
                f"superlocalmemory.server.routes.{_mod_name}", fromlist=["router"],
            )
            application.include_router(_mod.router)
        except (ImportError, Exception):
            pass

    # Optional routers
    for _mod_name in (
        "learning", "learning_readiness", "lifecycle", "behavioral", "compliance",
        "insights", "timeline", "abstraction", "integrity", "overtaken", "truth", "outcomes",
        "proposals", "trust", "trust_why", "delivered", "trust_overview", "whatsnew", "wiki",
        "decisions", "portability", "kill_switch", "background",
    ):
        try:
            _mod = __import__(
                f"superlocalmemory.server.routes.{_mod_name}", fromlist=["router"],
            )
            application.include_router(_mod.router)
        except (ImportError, Exception):
            pass

    # Wire WebSocket manager
    import superlocalmemory.server.routes.data_io as _data_io_mod
    import superlocalmemory.server.routes.profiles as _profiles_mod
    _profiles_mod.ws_manager = ws_manager
    _data_io_mod.ws_manager = ws_manager

    # Root page
    from fastapi.responses import HTMLResponse, JSONResponse, RedirectResponse

    # v3.4.23: /api/version — dashboard polls this to detect daemon upgrades
    # and auto-reload stale tabs (see ui/js/core.js::checkVersionFingerprint).
    try:
        from superlocalmemory import __version__ as _SLM_VERSION
    except Exception:  # pragma: no cover — defensive
        _SLM_VERSION = "unknown"

    @application.get("/api/version")
    async def api_version():
        return JSONResponse({"version": _SLM_VERSION})

    # v3.4.55: Mode switching & config API for the dashboard UI.
    # The auto-settings.js expects /api/v3/* endpoints. These routes
    # bridge the 3-mode config system to the existing settings page.

    @application.get("/api/v3/auto")
    def v3_auto_detect():
        """Auto-detect available providers from environment."""
        import os as _os
        providers = []
        if _os.environ.get("OPENROUTER_API_KEY"):
            providers.append({"id": "openrouter", "name": "OpenRouter", "has_key": True})
        if _os.environ.get("OPENAI_API_KEY"):
            providers.append({"id": "openai", "name": "OpenAI", "has_key": True})
        if _os.environ.get("ANTHROPIC_API_KEY"):
            providers.append({"id": "anthropic", "name": "Anthropic", "has_key": True})
        # Ollama is always available as a local option if the server is reachable
        try:
            import httpx as _hx
            _r = _hx.get("http://localhost:11434/api/tags", timeout=2.0)
            ollama_models = []
            if _r.status_code == 200:
                ollama_models = [m["name"] for m in _r.json().get("models", [])]
            providers.append({
                "id": "ollama", "name": "Ollama (local)",
                "has_key": False, "running": True,
                "models": ollama_models,
            })
        except Exception:
            providers.append({
                "id": "ollama", "name": "Ollama (local)",
                "has_key": False, "running": False, "models": [],
            })
        return {"providers": providers}

    @application.get("/", response_class=HTMLResponse)
    def root():
        index_path = UI_DIR / "index.html"
        if not index_path.exists():
            return (
                "<html><head><title>SuperLocalMemory V4</title></head>"
                "<body style='font-family:Arial;padding:40px'>"
                "<h1>SuperLocalMemory V4 — Unified Daemon</h1>"
                "<p><a href='/docs'>API Documentation</a></p>"
                "</body></html>"
            )
        # v3.4.23: substitute version placeholder so the dashboard can detect
        # upgrades and auto-reload. Read fresh each request (daemon uptime is
        # days, but we want zero caching surprises during development).
        #
        # 4.0.10: asset ?v= strings are now derived from file content instead of
        # being hand-written literals that tracked nothing. See
        # server/asset_versions.py — including what that does and does not fix.
        # Asset versioning is cosmetic. It must never be why this page 500s.
        #
        # The import is deferred (house style, keeps startup lean), which means
        # it resolves at REQUEST time — so when `pip install -e .` replaced the
        # installed package underneath a running daemon, this route began
        # answering "Internal Server Error" on the dashboard while every other
        # endpoint was fine. A stale hand-written version string is a trifle; a
        # blank page is not. Fall back to the file as written.
        try:
            from superlocalmemory.server.asset_versions import render_index

            return render_index(
                index_path, UI_DIR, substitutions={"__SLM_VERSION__": _SLM_VERSION},
            )
        except Exception as exc:  # noqa: BLE001 — serve the page regardless
            logger.warning(
                "asset version rewrite unavailable, serving index.html as "
                "written: %s: %s", type(exc).__name__, exc,
            )
            return index_path.read_text(encoding="utf-8").replace("__SLM_VERSION__", _SLM_VERSION)

    @application.get("/favicon.ico", include_in_schema=False)
    def favicon():
        """Serve the packaged SVG icon for browsers that request favicon.ico."""
        return RedirectResponse(url="/static/favicon.svg", status_code=307)

def _register_daemon_routes(application: FastAPI) -> None:
    """Add daemon-specific routes for CLI integration."""
    global _last_activity

    from superlocalmemory.server.routes.helpers import get_engine_lazy

    def _get_engine_or_503():
        """Lazy-init engine; raise 503 if init fails.

        Shared by every daemon route so a mode switch that nulled
        ``application.state.engine`` never leaves the daemon stuck in
        503 until restart.
        """
        engine = get_engine_lazy(application.state)
        if engine is None:
            raise HTTPException(503, detail="Engine not initialized")
        return engine

    def _require_daemon_actor(request: Request) -> str:
        """Authenticate the private capability for this exact process."""
        from superlocalmemory.server.write_identity import require_daemon_actor

        return require_daemon_actor(
            request,
            getattr(application.state, "daemon_descriptor", None),
        )

    def _trusted_connection_agent(request: Request, trusted_actor_id: str) -> str:
        """The connection's agent name, believed only from a capability holder."""
        from superlocalmemory.core.agent_attribution import CONNECTION_HEADER
        from superlocalmemory.mcp.agent_context import sanitize_agent_id

        if not str(trusted_actor_id or "").startswith("daemon-capability:"):
            return ""
        name = (request.headers.get(CONNECTION_HEADER, "") or "").strip()
        return sanitize_agent_id(name) if name else ""

    def _require_write_actor(request: Request) -> str:
        """Authenticate a local write and return its trusted actor.

        Caller-provided agent labels are audit metadata only.  A mutating
        daemon client may borrow the process actor only after proving the
        private capability for this exact instance.  Same-origin dashboard
        writers instead present the install token, which is never the daemon
        process capability.
        """
        from superlocalmemory.server.loopback import is_loopback
        from superlocalmemory.server.write_identity import (
            authenticated_request_actor,
            require_write_actor,
        )

        if (request.client and is_loopback(request.client.host)
                and not any(request.headers.get(key) for key in (
                    "X-SLM-Daemon-Capability", "X-Install-Token", "X-SLM-API-Key"))):
            return authenticated_request_actor(
                request, getattr(application.state, "daemon_descriptor", None),
                actor_kind="dashboard")

        return require_write_actor(
            request,
            getattr(application.state, "daemon_descriptor", None),
            actor_kind="dashboard",
        )

    @application.get("/health")
    async def health(request: Request = None):
        _update_activity()
        try:
            from superlocalmemory.server.recall_health import get_recall_health

            recall_health = get_recall_health()
        except Exception:
            recall_health = {"recall_healthy": None}
        # Non-blocking peek: report status without forcing a re-init.
        engine = getattr(application.state, "engine", None)
        embedding_ready = bool(_embedding_warm)
        if engine is not None:
            embedder = getattr(engine, "_embedder", None)
            if embedder is None:
                retrieval_engine = getattr(engine, "_retrieval_engine", None)
                embedder = (
                    getattr(retrieval_engine, "_embedder", None)
                    if retrieval_engine is not None
                    else None
                )
            if embedder is not None and hasattr(embedder, "is_warm"):
                try:
                    embedding_ready = bool(embedder.is_warm)
                except Exception:
                    embedding_ready = False
        migration_result = getattr(application.state, "migration_result", None)
        migration_failures = list(
            (migration_result or {}).get("failed", []) or []
        )
        migration_details = (migration_result or {}).get("details", {}) or {}
        # Ready means "can serve", so it keys off the failures that actually
        # stop this daemon serving -- not off every failure. A data invariant
        # that ordinary use re-violated leaves every route working; reporting
        # not-ready for it told operators to restart, which fixed nothing a
        # background repair would not have fixed. Everything still shows up in
        # migration_failures and migration_failure_reasons below, named.
        migration_blocking = _serving_blocked_by(migration_result or {})
        migrations_ready = bool(migration_result) and not migration_blocking
        if migration_details.get("_crash"):
            migrations_ready = False
        writer_runtime = getattr(
            application.state,
            "canonical_remember_runtime",
            None,
        )
        from superlocalmemory.server.recall_warmup import warmup_status as _recall_warmup_status
        readiness = {
            "engine": engine is not None,
            "migrations": migrations_ready,
            "writer": bool(
                writer_runtime is not None
                and getattr(writer_runtime, "ready", False)
            ),
            "embedding": embedding_ready,
            # 4.1.22: why the embedding model is not warm when its warmup failed (None
            # while warming or warm); what the recall warm-up is still building.
            "embedding_warmup_error": _embedding_warmup_error,
            "recall_warmup": _recall_warmup_status(),
            "recall_health": recall_health.get("recall_healthy") is True,
            "migration_failures": migration_failures,
            # Which of those are the reason this daemon will not serve, as
            # opposed to the ones it is reporting while serving normally.
            "migration_blocking": migration_blocking,
            # WHY each one failed, not just which. The runner already produces
            # a precise sentence per migration -- "safe repair did not restore
            # M043_...", "schema verification failed ... : <sqlite error>" --
            # and this endpoint computed it and then dropped it on the floor.
            # A migration recorded ``complete`` in migration_log can still be
            # reported failed here, because a completed migration is re-checked
            # by its own verify() on every start; with only a name to go on,
            # that reads as the health check contradicting the database. It is
            # not: they are answering different questions, and this is the
            # sentence that says which. Reported as #125.
            "migration_failure_reasons": {
                name: str(migration_details.get(name, "(no detail recorded)"))
                for name in migration_failures
            },
        }
        readiness["retrieval"] = bool(
            readiness["embedding"] and readiness["recall_health"]
        )
        base_ready = all((
            readiness["engine"],
            readiness["migrations"],
            readiness["writer"],
        ))
        fully_ready = base_ready and readiness["retrieval"]
        if fully_ready:
            runtime_state = "serving_full"
        elif base_ready and readiness["embedding"]:
            runtime_state = "serving_degraded"
        elif base_ready:
            runtime_state = "warming"
        else:
            runtime_state = "not_ready"
        lifecycle_state = "ready" if base_ready else "starting"
        identity = getattr(application.state, "daemon_descriptor", None)
        from superlocalmemory.core.embedding_reindex_daemon import health_payload as _reindex_health
        from superlocalmemory.server.profile_runtime import get_profile_runtime
        profile_snapshot = get_profile_runtime(application.state).snapshot
        # H-05 (3.7.9): operational metadata (pid, daemon identity including
        # capability_fingerprint/instance_id, active profile, readiness detail)
        # is returned only to loopback callers. A remote or unauthenticated
        # probe receives liveness fields only, so it cannot harvest targeting
        # intel (version stays, since clients legitimately gate on it).
        public = {
            "status": "ok",
            "ready": fully_ready,
            # Runtime readiness is more precise than descriptor lifecycle.
            # A process can be alive and identity-valid while retrieval warms.
            "state": lifecycle_state,
            "runtime_state": runtime_state,
            "version": getattr(application, 'version', 'unknown'),
        }
        # request is None only for direct internal/test calls (no HTTP client),
        # which are trusted; over HTTP FastAPI always injects the real Request.
        from superlocalmemory.server.loopback import is_loopback as _is_loopback_host
        from superlocalmemory.server.write_identity import _TEST_ISOLATION_ALLOWED

        client_host = request.client.host if (request and request.client) else ""
        _trusted = (
            request is None
            or _is_loopback_host(client_host)
            or (client_host == "testclient" and _TEST_ISOLATION_ALLOWED)
        )
        if not _trusted:
            return public
        # The database and file reads below run in a worker thread: on the
        # loop they held every other request (finished recalls included) for
        # seconds while the daemon warmed up (tests/server/test_health_never_...).
        ops, integrity, projection, reindex = await asyncio.to_thread(
            lambda: (_ops_failure_counts(engine, application), _version_integrity_payload(),
                     _projection_health(), _reindex_health(application.state)))
        return {
            "status": "ok",
            "ready": fully_ready,
            "readiness": readiness,
            "pid": os.getpid(),
            "engine": "initialized" if engine else "unavailable",
            "version": getattr(application, 'version', 'unknown'),
            # v3.4.52: clients can poll this to wait for embedding model
            # readiness before issuing recall calls.
            "embedding_warm": embedding_ready,
            # v3.6.8: True iff the semantic channel actually fired on the last
            # health probe; includes self-heal counters.
            "recall_health": recall_health,
            **(identity.public_health_fields() if identity is not None else {}),
            # Lifecycle state remains backward compatible for daemon
            # discovery; channel degradation is exposed separately.
            "state": lifecycle_state,
            "runtime_state": runtime_state,
            "active_profile": profile_snapshot.profile_id,
            "profile_generation": profile_snapshot.generation,
            # operational failure counts (visible to all team members)
            **ops,
            # issue #107: does this daemon's *imported* code still match the
            # installed distribution? ``version`` above reports what this
            # process loaded, which is self-consistent and therefore cannot
            # reveal staleness on its own. Loopback-only, alongside the other
            # operational metadata.
            "version_integrity": integrity,
            # How far behind the second graph store is. A drain that stops
            # advancing is the failure that does not announce itself: every
            # other signal here stays green while the graph quietly diverges
            # from the record, and the only symptom is answers that are subtly
            # worse. A depth that does not fall is the thing to alert on.
            "projection": projection,
            "embedding_reindex": reindex,
        }

    @application.get("/recall")
    async def recall(
        request: Request,
        q: str = "", query: str = "", limit: int = CANONICAL_RECALL_LIMIT,
        session_id: str = "",
        # W3-1: the client names itself (mcp, cli, hook) so the injection
        # receipt records the delivery path; anything else is an HTTP caller.
        via: str = "",
        # W3-3 (D-44): a session start's channel arm (internal fetches only).
        drop_channel: str = "",
        # Per-request profile routing (spec section 3/5): a non-empty
        # profile_id serves this one recall against THAT profile — same
        # existence check and same 404 envelope as POST /remember — without
        # reading or moving the ProfileRuntime active pointer. Empty keeps
        # the legacy active-profile path byte-identical.
        profile_id: str = "",
        # v3.8.2 client-driven agentic: ``fast`` is left UNSET (None) by default
        # so the daemon resolves the configured policy (retrieval.client_driven_agentic,
        # ships True). The agent hot path is consumed by a frontier LLM that
        # reformulates queries far better than the local Ollama model, so it
        # skips the internal agentic round and returns fast local retrieval (all
        # six channels + reranker) plus confidence signals; the client re-queries
        # on low confidence. An explicit ?fast=true / ?fast=false always wins.
        # See recall_pipeline.resolve_hot_path_fast.
        fast: bool | None = None,
        full: bool = False,
        include_source: bool = False,
        # 4.1.25: each result's evidence features plus ``query_evidence``
        # (recall trace asks for them; ordinary recalls leave them out).
        evidence: bool = False,
        include_global: bool | None = None,
        include_shared: bool | None = None,
        window: str = "",
        as_of: str = "",
        known_as_of: str = "",
        valid_at: str = "",
        include_unknown: bool = False,
        # 4.1.25: when nothing supports the question, return the weak matches
        # (each labelled ``weak``) instead of nothing.
        show_weak: bool = False,
        # 4.1.25: up to three close memories of a real question (people's
        # surfaces send it; agents opt in).
        include_related: bool = False,
        # 4.1.25 layered recall: 0 glance, 1 recall (default), 2 context;
        # max_tokens caps the results and is never exceeded. A bad value is a 400.
        depth: str = "",
        max_tokens: str = "",
        # 4.1.18: "skip" for a recall that is not a question (context loading,
        # a per-prompt hook): never judged, nothing sent or billed.
        # "no_reorder": the answer check without the opt-in reorder (the loop
        # gate). Empty or "full": every other recall. Anything else is a 400.
        answer_check: str = "",
        # 4.1.19 facets: only memories saved under this project, saved by this
        # agent, or about this name (person, project, tool). Hard filters,
        # except that since 4.1.21 (#150) a project that matches nothing
        # found falls back to unfiltered results and says so in
        # ``project_scope``.
        project: str = "",
        saved_by: str = "",
        about: str = "",
        # 4.1.21 (#150): rank this project's memories above others of similar
        # relevance; removes nothing.
        prefer_project: str = "",
        # 4.1.22: with ``project``, keep only that project's memories even when
        # that leaves none (no fall-back to unfiltered results).
        project_strict: bool = False,
        # 4.1.19 WP8: only memories whose DISPLAYED kind matches. Refused
        # before any retrieval when it does not parse (never silently
        # ignored). See core.kind_query / retrieval.kind_filter.
        kind: str = "",
        # 4.1.22: only memories saved with these exact tags (canonical
        # identity - case/whitespace/punctuation handled by
        # core.tag_identity). Repeat ``?tags=`` for a list (a label
        # containing a comma needs this form); a single ``?tags=a,b`` is the
        # comma-separated form. Hard filter, composes with every other facet
        # as AND; never falls back the way ``project`` does - an unmatched
        # tag filter says why in ``tag_scope``.
        tags: list[str] | None = Query(default=None),
        tags_match: str = "all",
        # A caller that must answer within a deadline (a relayed call) may ask
        # for a SHORTER wait before the keyword fallback; it never lengthens
        # the default. Read leniently: an unusable value is ignored.
        budget_s: str = "",
        # How a remote caller came in (set by the MCP side for remote keys);
        # it can only hide more, so a local caller sending it hurts only itself.
        caller_view: str = "",
    ):
        _update_activity()
        search_query = q or query  # Accept both ?q= and ?query= for compatibility
        from superlocalmemory.core.answer_check_scope import wants_context, wants_skip
        _skip_check = wants_skip(answer_check)
        _context_load = wants_context(answer_check)
        _check_request = (answer_check or "").strip().lower()
        if not _skip_check and _check_request not in ("", "full", "no_reorder"):
            from starlette.responses import JSONResponse
            return JSONResponse(
                {"error": "invalid_answer_check",
                 "message": "answer_check must be one of: skip, no_reorder, full"},
                status_code=400,
            )
        from superlocalmemory.core.recall_layers import parse_depth, parse_max_tokens
        try:
            _depth, _max_tokens = parse_depth(depth), parse_max_tokens(max_tokens)
        except ValueError as exc:
            from starlette.responses import JSONResponse
            return JSONResponse({"error": "invalid_layers", "message": str(exc)},
                                status_code=400)
        from superlocalmemory.core.kind_query import InvalidKind, resolve_kind
        try:
            _kind = resolve_kind(kind)
        except InvalidKind as exc:
            from superlocalmemory.server.kind_error import invalid_kind_http
            raise invalid_kind_http(exc)
        # 4.1.20 (R5): refused before any retrieval, never run unfiltered.
        from superlocalmemory.server.time_filter_error import checked_window_or_400
        window = checked_window_or_400(window)
        if not isinstance(window, str):
            return window
        engine = _get_engine_or_503()
        from superlocalmemory.server.caller_workspace import route_to_bound
        # A signed-in person's own workspace when they name none (finding 2).
        req_profile = (profile_id or "").strip() or route_to_bound(engine._profile_id)
        # 4.1.14 audit: permission before existence on the read path, the
        # same order the write path enforces. Existence-first lets a caller
        # without READ probe which profile ids exist (404 vs data); READ on
        # the served namespace comes first so present-but-forbidden reads
        # 403 without confirming existence.
        from superlocalmemory.access.rbac import Permission
        from superlocalmemory.server.rbac_enforce import require_permission
        require_permission(
            request, Permission.READ, profile=req_profile or engine._profile_id,
        )
        if req_profile and not _daemon_profile_exists(engine, req_profile):
            from starlette.responses import JSONResponse

            return JSONResponse(
                _unknown_profile_body(req_profile), status_code=404,
            )
        if req_profile:
            # Same one-line-per-routed-request contract as POST /remember:
            # the recall served a named namespace, silently as far as the
            # active pointer is concerned.
            logger.info(
                "per-request profile routing: %s %s profile=%s",
                "GET", "/recall", req_profile,
            )
        if not search_query:
            from superlocalmemory.server.profile_runtime import get_profile_runtime
            _empty_snapshot = get_profile_runtime(application.state).snapshot
            return {
                "results": [], "count": 0, "query_type": "none",
                "retrieval_time_ms": 0,
                # 4.1.14 audit: even the empty-query shape echoes the served
                # namespace — never let a routed call look active-profiled.
                "profile": req_profile or _empty_snapshot.profile_id,
                "profile_generation": _empty_snapshot.generation,
            }
        # Phase 4b: normalize as_of at HTTP boundary. Invalid → return error.
        _as_of_raw = as_of.strip() if as_of else ""
        if _as_of_raw:
            from superlocalmemory.retrieval.temporal_utils import normalize_as_of
            _as_of_norm = normalize_as_of(_as_of_raw)
            if _as_of_norm is None:
                # Audit P1a: hard-reject with HTTP 400 (a bare dict serializes as
                # 200, so status-code-only clients would miss the rejection).
                from starlette.responses import JSONResponse
                return JSONResponse(
                    {
                        "error": "invalid_as_of",
                        "message": f"Cannot parse as_of: {_as_of_raw!r}",
                    },
                    status_code=400,
                )
            as_of = _as_of_norm
        else:
            as_of = ""
        def _normalize_temporal_query(value: str, error_code: str):
            raw = value.strip() if value else ""
            if not raw:
                return ""
            from superlocalmemory.retrieval.temporal_utils import normalize_as_of
            normalized = normalize_as_of(raw)
            if normalized is None:
                from starlette.responses import JSONResponse
                return JSONResponse(
                    {"error": error_code, "message": f"Cannot parse {error_code}: {raw!r}"},
                    status_code=400,
                )
            return normalized
        known_as_of = _normalize_temporal_query(known_as_of, "invalid_known_as_of")
        if not isinstance(known_as_of, str):
            return known_as_of
        valid_at = _normalize_temporal_query(valid_at, "invalid_valid_at")
        if not isinstance(valid_at, str):
            return valid_at
        # v3.8.2: resolve the client-driven-agentic default now so the concrete
        # bool drives BOTH the full-recall semaphore below and engine.recall().
        from superlocalmemory.core.recall_pipeline import resolve_hot_path_fast
        fast = resolve_hot_path_fast(fast, engine._config)
        # S9-DASH-02: session_id for the outcome-queue producer.
        # Priority: ?session_id= > X-SLM-Session-Id header > synthetic
        # "http:<ts>". Without a session_id the recall still works
        # (outcome just can't be hook-matched).
        effective_sid = session_id
        if not effective_sid:
            effective_sid = request.headers.get("X-SLM-Session-Id", "")
        if not effective_sid:
            import time as _t
            effective_sid = f"http:{int(_t.time() * 1000)}"
        recall_actor = getattr(request.state, "authenticated_actor", "")
        if not recall_actor:
            from superlocalmemory.server.write_identity import (
                require_http_mutation_actor,
            )
            recall_actor = require_http_mutation_actor(
                request,
                getattr(application.state, "daemon_descriptor", None),
                actor_kind="http-recall",
            )
        # Phase-1/D2: clamp cross-profile scope flags per enterprise recall policy.
        from superlocalmemory.core.admission import enforce_read_scope
        include_global, include_shared = enforce_read_scope(include_global, include_shared)
        # Everything from here to the response body is shared with saved views
        # (server/recall_core.py), so a view and this route cannot drift apart.
        from superlocalmemory.retrieval.remote_view import parse_view
        from superlocalmemory.server.recall_core import (
            VIAS,
            RecallCall,
            parse_budget_s,
            run_recall,
        )

        call = RecallCall(
            query=search_query, limit=limit, session_id=effective_sid,
            agent_id=recall_actor, fast=fast, profile_id=req_profile,
            include_global=include_global, include_shared=include_shared,
            window=window, as_of=as_of, known_as_of=known_as_of, valid_at=valid_at,
            include_unknown=include_unknown,
            facets=_facet_kwargs(
                project, saved_by, about, _kind, prefer_project,
                _recall_tags_param(tags), tags_match, project_strict=project_strict,
            ).get("facets"),
            skip_answer_check=_skip_check, no_reorder=_check_request == "no_reorder",
            full=full, include_source=include_source,
            include_marker=bool(session_id), include_evidence=bool(evidence),
            show_weak=bool(show_weak), include_related=bool(include_related),
            context_load=_context_load, depth=_depth, max_tokens=_max_tokens,
            budget_s=parse_budget_s(budget_s),
            caller_view=parse_view(caller_view),
            via=via if via in VIAS else "",
            drop_channel=drop_channel if via == "internal" else "",
        )
        try:
            from superlocalmemory.server.recall_core import as_http

            return as_http(await run_recall(engine, call, app_state=application.state))
        except Exception:
            # L3-06: never let str(exc) leave the server — it can carry a
            # local path, a stack value, or other internal detail that is
            # none of the caller's business.
            logger.exception("GET /recall failed")
            raise HTTPException(500, detail="recall failed; see server logs")

    @application.post("/remember")
    async def remember(
        req: RememberRequest,
        request: Request,
        wait: bool = False,
        # How a remote caller came in; it can only hide more.
        caller_view: str = "",
    ):
        """Journal and commit a bounded, immediately-queryable receipt.

        ``wait`` remains accepted for compatibility, but never permits inline
        enrichment on this path. The daemon materializer owns all model, graph,
        vector, and post-hook work after this response.
        """
        # The 1.5 s ceiling counts from here, not from the durable write
        # (tests/test_server/test_remember_ceiling_counts_from_the_request.py).
        _request_started = time.monotonic()
        trusted_actor_id = _require_write_actor(request)
        _update_activity()
        engine = _get_engine_or_503()
        # Per-request profile routing (spec section 3/5): a non-empty
        # profile_id is PURE ROUTING — this one write is served against that
        # profile while the ProfileRuntime active pointer and its generation
        # stay untouched. Routing replaces the stale-client guard for these
        # requests (the daemon is no longer single-profile for them); the
        # guard keeps its legacy slot below for an empty profile_id, where it
        # is trivially satisfied and unreachable for routed requests.
        from superlocalmemory.server.caller_workspace import route_to_bound
        # A signed-in person's own workspace when they name none (finding 2).
        req_profile = (req.profile_id or "").strip() or route_to_bound(engine._profile_id)
        if not req_profile:
            # Pass the STRIPPED value: whitespace-only input normalizes to
            # the empty legacy shape, so the guard stays a no-op for it
            # instead of 409ing on a truthy-but-blank string (#audit).
            _require_remember_profile(req_profile, engine._profile_id)
        # Single write-target id for everything below: the routed profile,
        # or the engine's active profile on the legacy path. Never a 409.
        write_profile = req_profile or engine._profile_id

        # v3.6.15 multi-scope: resolve the write scope. ``None`` (not specified
        # by the caller) → the configured default_scope (personal). Shared
        # memory is opt-in, so the default keeps every write private.
        from superlocalmemory.memory_core.save_scope import default_scope as _default_scope

        scope = req.scope or _default_scope(engine._config)
        shared_with = req.shared_with

        # Keep the daemon compatibility route behind the exact RBAC/session
        # boundary used by dashboard mutations. Machine authentication proves
        # the caller may reach this daemon; WRITE permission proves the
        # authenticated dashboard user may mutate this profile. This must run
        # before either the trust pre-hook or the durable admission journal.
        from superlocalmemory.access.rbac import Permission
        from superlocalmemory.server.rbac_enforce import (
            require_permission,
            resolve_actor_roles,
        )

        require_permission(request, Permission.WRITE, profile=write_profile)
        if scope in {"shared", "global"}:
            require_permission(request, Permission.SHARE, profile=write_profile)
        # Unknown-profile rejection comes AFTER the permission gate. With
        # existence checked first, a company-mode caller without WRITE could
        # probe which profile ids exist: 404 for an absent one vs 403 for a
        # present-but-forbidden one. Permission first keeps both codes intact
        # while closing the oracle.
        if req_profile and not _daemon_profile_exists(engine, req_profile):
            from starlette.responses import JSONResponse

            return JSONResponse(
                _unknown_profile_body(req_profile), status_code=404,
            )
        if req_profile:
            # One line per routed request, nothing on the legacy path. A
            # daemon serving a multi-client fleet is otherwise a black box
            # about which namespace each write actually went to — the
            # routing is invisible in both the response envelope and the
            # pointer, which never moves.
            logger.info(
                "per-request profile routing: %s %s profile=%s",
                "POST", "/remember", req_profile,
            )
        runtime = getattr(application.state, "canonical_remember_runtime", None)
        if runtime is None:
            raise HTTPException(
                503,
                detail="canonical remember writer is not ready; retry shortly",
            )

        # An unknown kind is the caller's mistake: say so (422), before any
        # admission work, rather than storing the memory untyped.
        declared_kind = None
        if (req.kind or "").strip():
            from superlocalmemory.storage.memory_kinds import parse_kind

            declared_kind = parse_kind(req.kind)
            if declared_kind is None:
                from superlocalmemory.core.kind_query import InvalidKind
                from superlocalmemory.server.kind_error import invalid_kind_http
                raise invalid_kind_http(InvalidKind(req.kind))

        # A slot claim too (D-36): a malformed one is refused before anything is
        # journaled, never stored as a memory with no claim.
        slot_claim = None
        # The side fields are stored outside the memory text, so the text screen never sees
        # them: screen them here, before they are encoded or journaled (Fable audit A-11).
        from superlocalmemory.trust.secret_screen import screen_field, screen_fields

        if req.slot is not None or req.slot_value is not None:
            from superlocalmemory.truth.slot_claims import encode as encode_slot_claim
            from superlocalmemory.truth.slot_keys import SlotSpecError

            try:
                slot_claim = encode_slot_claim(screen_field(req.slot), screen_field(req.slot_value))
            except SlotSpecError as exc:
                raise HTTPException(
                    422, detail={"code": "INVALID_SLOT", "message": str(exc)}) from exc

        # Cues (W3-8): checked here, refused before anything is journaled.
        cue_specs = None
        if req.cues:
            from superlocalmemory.core.cue_triggers import CueError, parse_cues

            try:
                cue_specs = [c.spec for c in parse_cues(screen_fields(req.cues))]
            except CueError as exc:
                raise HTTPException(
                    422, detail={"code": "INVALID_CUE", "message": str(exc)}) from exc

        # A source file (D-38): fingerprinted now, refused before anything is
        # journaled when it is not a local file this machine can read. A remote
        # app never names one: it would probe this machine's files.
        lease_meta = None
        if req.source_file:
            from superlocalmemory.truth.leases import SourceFileError, fingerprint

            if caller_view:
                raise HTTPException(422, detail={
                    "code": "INVALID_SOURCE_FILE",
                    "message": "source_file is for local callers only"})
            try:
                import asyncio as _asyncio  # a hash must not hold the event loop

                lease_meta = (await _asyncio.to_thread(fingerprint, req.source_file)).as_meta()
            except SourceFileError as exc:
                raise HTTPException(
                    422, detail={"code": "INVALID_SOURCE_FILE", "message": str(exc)}) from exc

        # Same for ``replaces``: refused here, before the try below would turn
        # the 422 into a 500, and before anything is journaled or saved.
        replaces_id = None
        if req.replaces is not None:
            from superlocalmemory.core.remember_replaces import check_replaceable
            from superlocalmemory.core.replaces_input import ReplacesRejected

            try:
                # What ``replaces`` names must belong to the profile this write
                # targets: the routed one, or the active one on the legacy
                # path. The writer accepts a replacement routed to another
                # profile (core/mutation_routing.py); WRITE and the CORRECT
                # policy are checked on that same profile.
                replaces_id = await asyncio.to_thread(
                    check_replaceable, engine._db, replaces=req.replaces,
                    profile_id=write_profile, scope=scope,
                )
                from superlocalmemory.retrieval.remote_view import hidden_among, parse_view

                view = parse_view(caller_view)
                if view:
                    # A remote app replaces only what it may see: a hidden memory is
                    # refused with the answer for an id that does not exist.
                    from superlocalmemory.core.remember_replaces import named_facts, not_found

                    named = await asyncio.to_thread(named_facts, engine._db.execute,
                                                    replaces_id, write_profile)
                    if hidden_among(view, engine._db, write_profile, [f.fact_id for f in named]):
                        raise not_found(replaces_id)
            except ReplacesRejected as exc:
                raise HTTPException(422, detail=exc.as_error()) from exc

        try:
            from superlocalmemory.core.remember_runtime import (
                validate_deterministic_admission,
            )
            from superlocalmemory.storage.admission_journal import Actor, RememberRequest

            meta = {}
            if req.tags:
                meta["tags"] = req.tags
            extra = getattr(req, "metadata", None)
            if isinstance(extra, dict):
                # L3-13: a caller's own metadata must never set a reserved
                # _slm_* key directly -- that would let a plain /remember
                # body forge a CONFIRMED kind (e.g. a standing rule) through a
                # door with none of the memory-kind routes' permission checks.
                from superlocalmemory.core.metadata_guard import strip_reserved_metadata

                meta.update(strip_reserved_metadata(extra))
            # Who saved it: the connection's agent when a capability holder
            # names it, else the claimed label, marked as claimed (L-15).
            from superlocalmemory.core.agent_attribution import CHANNEL_HEADER, dashboard_signal
            from superlocalmemory.core.agent_attribution import bind as _bind_agent

            meta = _bind_agent(
                meta, _trusted_connection_agent(request, trusted_actor_id),
                dashboard_signal(request.headers.get(CHANNEL_HEADER, ""), trusted_actor_id))
            from superlocalmemory.core.agent_attribution import write_speaker

            _write_speaker = write_speaker(req.speaker, meta)
            if "project" in meta:
                # #150: one rule for what a project is (core.project_identity);
                # a value that names none ("/", "  ") is not saved as one.
                from superlocalmemory.core.project_identity import storable_project

                meta["project"] = storable_project(meta["project"])
            if declared_kind is not None:
                from superlocalmemory.storage.memory_kinds import METADATA_KEY

                meta[METADATA_KEY] = declared_kind.value
            if slot_claim is not None:  # reserved key: set only here, after stripping
                from superlocalmemory.truth.slot_claims import METADATA_KEY as SLOT_KEY

                meta[SLOT_KEY] = slot_claim
            if lease_meta is not None:  # reserved key: set only here, after stripping
                from superlocalmemory.truth.leases import METADATA_KEY as LEASE_KEY

                meta[LEASE_KEY] = lease_meta
            if cue_specs:  # reserved key: set only here, after stripping; bound by core/cue_binding
                from superlocalmemory.core.cue_binding import METADATA_KEY as CUES_KEY

                meta[CUES_KEY] = cue_specs

            from superlocalmemory.memory_core import (
                pii_redaction_enabled,
                prepare_key,
                prepare_metadata,
                prepare_user_text,
            )

            prepared = prepare_user_text(engine._config, req.content)
            redact = pii_redaction_enabled(engine._config)
            meta, _ = prepare_metadata(meta, pii_redaction=redact)
            store_config = getattr(engine._config, "store", None)
            # Length limits judge what the caller sent, as before.
            validate_deterministic_admission(
                req.content,
                max_verbatim_chars=getattr(
                    store_config,
                    "max_verbatim_chars",
                    24_000,
                ),
                max_ingest_bytes=getattr(
                    store_config,
                    "max_ingest_bytes",
                    1_048_576,
                ),
            )

            # Trust policy is intentionally outside both the journal and the
            # coordinator transaction. It can reject or audit a caller, but
            # cannot hold SQLite's sole writer while hooks do their work.
            engine._hooks.run_pre("store", {
                "operation": "store",
                "agent_id": trusted_actor_id,
                "profile_id": write_profile,
                "content_preview": prepared.text[:100],
            })

            # V4 Phase 4: OperationPolicyRegistry evaluation.
            # ActorContext is server-derived — principal_id from _require_write_actor,
            # client_host from ASGI request, session_token_hash from server headers.
            # NONE of these values come from the request body (RememberRequest).
            # This block runs BEFORE the durable admission journal is written.
            from superlocalmemory.core.actor_context import (
                ActorContext as _ActorContext,
            )
            from superlocalmemory.core.actor_context import (
                Transport as _Transport,
            )
            from superlocalmemory.core.operation_policy_registry import (
                _DEFAULT_REGISTRY as _policy_registry,
            )
            from superlocalmemory.core.operation_request import OperationKind as _OpKind

            _client_host = (
                request.client.host if request.client is not None else ""
            ) or ""
            _token_raw = (
                request.headers.get("x-slm-user-session", "")
                or (request.cookies.get("slm_session", "") if request.cookies else "")
            ) or ""
            _token_hash = (
                hashlib.sha256(_token_raw.encode()).hexdigest()[:16]
                if _token_raw else ""
            )
            # Detect single-user vs. company mode from the RBAC engine (server-side
            # state). Fail-open if the RBAC state cannot be read — a 503 from RBAC
            # already blocks the request via _rbac_write_gate. Here we only need the
            # mode string for unknown-kind fallback; REMEMBER is always a known kind.
            _rbac_state = getattr(application.state, "rbac", None)
            try:
                _is_company = bool(
                    _rbac_state is not None and _rbac_state.user_count() > 0
                )
            except Exception:
                _is_company = False
            _policy_mode = "company" if _is_company else "local"

            _http_actor = _ActorContext(
                principal_id=trusted_actor_id,
                roles=resolve_actor_roles(request, profile=write_profile),
                # The daemon's ACTIVE profile stays truthful here: per-request
                # routing does not move it, and policy evaluates the caller
                # against the profile it is actually serving.
                active_profile_id=engine._profile_id,
                transport=_Transport.HTTP,
                client_host=_client_host,
                session_token_hash=_token_hash,
            )
            _policy_decision = _policy_registry.evaluate(
                _OpKind.REMEMBER, _http_actor, _policy_mode,
            )
            if not _policy_decision.allowed:
                # Map to PermissionError: the except block below converts this
                # to HTTP 403 — consistent with AdmissionAuthorizationError.
                raise PermissionError(
                    f"operation policy denied REMEMBER: {_policy_decision.reason}"
                )
            if replaces_id is not None:
                # Retiring a memory is a correction: the same CORRECT policy
                # review_correction is held to, checked before anything is
                # saved. REMEMBER alone (open to members) is not enough.
                _correct_decision = _policy_registry.evaluate(
                    _OpKind.CORRECT, _http_actor, _policy_mode,
                )
                if not _correct_decision.allowed:
                    raise PermissionError(
                        "operation policy denied CORRECT for replaces: "
                        f"{_correct_decision.reason}"
                    )

            # A rule or decision declared on the save is its explicit promotion for the
            # instruction firewall (trust/declared_promotion): who and which door come from
            # the connection, never from the body, and are journaled with the save so a
            # deferred commit promotes it too.
            _promote_as = None
            if declared_kind is not None:
                from superlocalmemory.trust import declared_promotion

                if declared_promotion.wanted(declared_kind.value):
                    from superlocalmemory.server import decision_door

                    _who = decision_door.decider_for(request, trusted_actor_id, "")
                    _promote_as = (_who.actor, _who.channel)

            admission = RememberRequest(
                content=prepared.text,
                profile_id=write_profile,
                source_type="http",
                idempotency_key=(
                    prepare_key(req.idempotency_key, pii_redaction=redact)
                    if req.idempotency_key else uuid.uuid4().hex
                ),
                metadata=meta,
                scope=scope,
                shared_with=tuple(shared_with or ()),
                trusted_actor_id=trusted_actor_id,
                session_id=req.session_id,
                session_date=req.session_date,
                speaker=_write_speaker[0],
                role=_write_speaker[1],
                # Journaled with the save: if the writer is busy and the save
                # is accepted (202), the replacement is applied when the
                # background commit lands rather than silently dropped.
                replaces=replaces_id or "",
                promote_by=_promote_as[0] if _promote_as else "",
                promote_channel=_promote_as[1] if _promote_as else "",
            )
            actor = Actor(
                principal_id=trusted_actor_id,
                allowed_profiles=frozenset({write_profile}),
                allowed_scopes=frozenset({scope}),
            )
            # The whole request has a 1.5 s ceiling, and the two phases below
            # are sequential, so the ceiling has to be shared between them
            # rather than granted twice. Measured from here.
            _store_started = time.monotonic()
            receipt = await asyncio.to_thread(
                runtime.remember,
                admission,
                actor,
                deadline_ms=_REMEMBER_JOURNAL_DEADLINE_MS,
                accept_after_ms=_REMEMBER_ADMISSION_DEADLINE_MS,
            )
            payload = dict(receipt.payload)
            if wait:
                from superlocalmemory.server.remember_completion import wait_for_completion
                payload = await wait_for_completion(engine, payload, write_profile)
            if payload.get("status") == "accepted":
                # The writer was busy past the deadline. The memory is durable
                # in the admission journal and is being committed now; it is
                # not searchable yet, and the answer says exactly that.
                return _accepted_remember_response(
                    payload, write_profile, replaces=req.replaces,
                )
            fact_ids = list(payload.get("fact_ids") or [])
            # Only now, with the new memory durably saved, is the old one marked.
            # Never raises: a failed mark is reported in ``replaced``.
            replaced = None
            if replaces_id is not None:
                from superlocalmemory.core.remember_replaces import replace_after_save

                replaced = await asyncio.to_thread(
                    replace_after_save, runtime, engine, replaces=replaces_id,
                    profile_id=write_profile, successor_fact_ids=fact_ids,
                    operation_id=str(payload["operation_id"]),
                    trusted_actor_id=trusted_actor_id,
                    routed=bool(req_profile),
                )
            if _promote_as is not None:
                from superlocalmemory.core.mutations import purge_profile_context_cache
                from superlocalmemory.core.remember_runtime import promotion_key

                try:  # the save stands either way; a failed promotion is logged, never raised
                    _promoted = await asyncio.to_thread(
                        runtime.promote_declared, write_profile, fact_ids,
                        declared_kind.value, by=_promote_as[0], channel=_promote_as[1],
                        idempotency_key=promotion_key(
                            write_profile, str(payload.get("operation_id") or "")))
                    if _promoted.get("promoted"):
                        purge_profile_context_cache(engine, write_profile)
                except Exception as exc:  # noqa: BLE001
                    logger.warning("declared %s was saved but not promoted (%s)",
                                   declared_kind.value, type(exc).__name__)

            # The durable receipt is already committed above; nothing below can
            # fail this write. What remains is the window in which the memory can
            # only be found by quoting its own wording — a fact with no vector is
            # invisible to the semantic channel, so the memory describing what is
            # happening right now is the hardest one to find.
            #
            # Every entry point — command line, tool interface, dashboard —
            # arrives here, so closing the window here closes it for all of them
            # rather than for whichever door happened to be used.
            #
            # Strictly bounded, because this daemon serves many sessions at once:
            # the work runs off the event loop, on a two-worker pool, and yields
            # to any recall in flight. Past the deadline the caller gets exactly
            # the previous behaviour and the background materializer finishes the
            # job.
            # A caller that did not ask to wait still gets a real attempt, not a
            # token one. Almost no client passes wait=true, so a small budget
            # here meant almost every memory in practice was returned findable by
            # wording only — the default path deciding the product's behaviour.
            #
            # But it gets what is LEFT of the ceiling, not a second full budget.
            # The durable write above can legitimately consume most of the 1.5 s
            # under contention, and granting the full enrichment window on top of
            # that produced receipts well past 3 s — over a ceiling the changelog
            # states. A caller that asked to wait may exceed the shared ceiling,
            # because that is what asking to wait means; nobody else may.
            _elapsed = time.monotonic() - _store_started
            _remaining = _REMEMBER_TOTAL_CEILING_SECONDS - (time.monotonic() - _request_started)
            if wait:
                enrich_budget = 0.0
            else:
                # The hand-off grace below is part of the ceiling, not on top of it.
                enrich_budget = min(
                    1.0, _REMEMBER_ENRICHMENT_WAIT_SECONDS,
                    max(0.0, _remaining - _ENRICHMENT_HANDOFF_GRACE_SECONDS),
                )
            if enrich_budget <= 0.0 and not wait:
                logger.warning(
                    "the durable write used the whole %.1fs budget (%.2fs) — this "
                    "memory is findable by its wording and the background pass "
                    "will attach its vector",
                    _REMEMBER_TOTAL_CEILING_SECONDS, _elapsed,
                )
            enriched = len(fact_ids) if wait else 0
            # Taken before submitting, released by the worker. If none is free
            # the pool is already saturated, and queueing behind it would mean
            # writing to the database after this response has been sent — so the
            # write is simply reported as findable by wording and the background
            # pass picks it up, which is the intended degradation.
            # Explicit wait already completed canonical materialization above.
            _permit = enrich_budget > 0.0 and _enrichment_semaphore.acquire(blocking=False)
            if not _permit and enrich_budget > 0.0:
                logger.warning(
                    "inline enrichment at capacity for %d fact(s) — deferred to "
                    "the background pass", len(fact_ids),
                )
            try:
                if not _permit:
                    raise _EnrichmentAtCapacity
                loop = asyncio.get_running_loop()
                try:
                    _pending = loop.run_in_executor(
                        _enrichment_executor(),
                        functools.partial(
                            _enrich_and_release,
                            engine, fact_ids, enrich_budget,
                            profile_id=write_profile,
                        ),
                    )
                except BaseException:
                    # Never handed to a worker, so nothing will release it.
                    _enrichment_semaphore.release()
                    raise
                enriched = await asyncio.wait_for(
                    _pending, timeout=enrich_budget + _ENRICHMENT_HANDOFF_GRACE_SECONDS,
                )
            except _EnrichmentAtCapacity:
                pass
            except (TimeoutError, asyncio.TimeoutError):
                # Worth seeing. Sustained timeouts mean writes are coming back
                # findable by wording only, which is a real degradation and was
                # previously visible at debug level alone.
                logger.warning(
                    "inline enrichment exceeded its budget for %d fact(s) — "
                    "deferred to the background pass", len(fact_ids),
                )
            except Exception as exc:
                logger.warning(
                    "inline enrichment unavailable (%s: %s) — deferred to the "
                    "background pass", type(exc).__name__, exc,
                )

            searchable = "meaning" if enriched == len(fact_ids) and fact_ids else "wording"
            response = {
                "ok": True,
                # The profile this write actually landed in: the routed
                # profile when the request named one, else the active one.
                # A routed caller must not be told the daemon's active
                # profile served their write.
                "profile": write_profile,
                "fact_ids": fact_ids,
                "count": len(fact_ids),
                # Storing a memory and being able to find it again are different
                # things, and reporting only the first is how a caller ends up
                # believing a memory is retrievable when it is not yet.
                "searchable_by": searchable,
                "enriched_now": enriched,
                "operation_id": payload["operation_id"],
                # One-release compatibility alias. The durable operation ID is
                # opaque and replaces the integer pending.db row identifier.
                "pending_id": payload["pending_id"],
                "status": payload.get("status", "queryable"),
                "materialization_state": payload["materialization_state"],
                "commit_sequence": payload.get("commit_sequence"),
                "note": (
                    "stored and searchable by meaning"
                    if searchable == "meaning"
                    else "stored and searchable by wording; "
                         "searchable by meaning shortly"
                ),
                # Explicit wait completes the canonical operation after admission.
                "wait_ignored": False if wait else True,
            }
            if replaced is not None:
                # Only when asked, so a plain remember response is unchanged.
                response["replaced"] = replaced
            if declared_kind is not None:  # never silent: core/kind_on_resave.py
                from superlocalmemory.core.kind_on_resave import kind_conflict
                conflict = await asyncio.to_thread(
                    kind_conflict, engine._db, fact_ids=fact_ids,
                    profile_id=write_profile, declared=declared_kind.value)
                if conflict is not None:
                    response["kind_conflict"] = conflict
            return response
        except HTTPException:
            raise
        except Exception as exc:
            # 4.1.14 audit: an unknown profile surfacing late (deleted
            # between the existence gate and admission) must stay a 404,
            # not a 503 retryable — a deleted profile never heals by
            # retrying. The coordinator wraps failures, so walk the cause
            # chain for the distinctive type instead of matching strings.
            from superlocalmemory.core.ingestion_command import (
                UnknownProfileError,
            )
            from superlocalmemory.core.remember_admission import AdmissionRejected
            from superlocalmemory.core.remember_runtime import CanonicalRememberUnavailable
            from superlocalmemory.storage.admission_journal import (
                AdmissionAuthorizationError,
                AdmissionPayloadError,
                IdempotencyConflict,
            )
            _cause: BaseException | None = exc
            _unknown = False
            _seen: set[int] = set()
            while _cause is not None and id(_cause) not in _seen:
                _seen.add(id(_cause))
                if isinstance(_cause, UnknownProfileError):
                    _unknown = True
                    break
                _cause = _cause.__cause__ or _cause.__context__
            if _unknown:
                from starlette.responses import JSONResponse

                return JSONResponse(
                    _unknown_profile_body(req_profile or write_profile),
                    status_code=404,
                )
            from superlocalmemory.core.remember_runtime import CanonicalRememberBusy

            if isinstance(exc, CanonicalRememberBusy):
                # Saturation, not a fault: nothing was stored, and the caller
                # is told when to come back.
                logger.warning("remember refused under load: %s", exc)
                raise HTTPException(
                    503,
                    detail=(
                        "too many saves are arriving at once, so this one was "
                        f"not saved. Retry in {exc.retry_after_seconds} s; "
                        "resending with the same idempotency_key is safe and "
                        "never stores it twice."
                    ),
                    headers={"Retry-After": str(exc.retry_after_seconds)},
                ) from exc
            if isinstance(exc, CanonicalRememberUnavailable) or (
                isinstance(exc, AdmissionRejected) and exc.retryable
            ):
                # Contention no longer lands here (it is accepted, 202). What
                # remains is a writer that could not finish: say which part.
                logger.error("canonical remember writer failed: %s", exc)
                raise HTTPException(
                    503,
                    detail=_remember_writer_failure_detail(exc),
                    headers={"Retry-After": "5"},
                ) from exc
            if isinstance(exc, AdmissionRejected):
                raise HTTPException(
                    422,
                    detail="remember admission was rejected by deterministic policy",
                ) from exc
            if isinstance(exc, (AdmissionAuthorizationError, PermissionError)):
                raise HTTPException(403, detail="remember admission is not authorized") from exc
            # Known limit: a retry of a key saved before redaction was turned on
            # conflicts here (422) and is not treated as a duplicate, unlike
            # /ingest and /import. The journal compares the request as sent.
            if isinstance(
                exc,
                (AdmissionPayloadError, IdempotencyConflict),
            ):
                raise HTTPException(422, detail=str(exc)) from exc
            logger.exception("canonical remember admission failed")
            raise HTTPException(500, detail="canonical remember admission failed") from exc

    @application.post("/observe")
    async def observe(req: ObserveRequest, request: Request):
        _update_activity()
        from superlocalmemory.server.write_identity import (
            authenticated_request_actor,
        )
        actor_id = authenticated_request_actor(
            request,
            getattr(application.state, "daemon_descriptor", None),
            actor_kind="http-observe",
        )
        # A caller bound to another workspace observes into it. The shared
        # workspace keeps its existing gate-free path (machine hooks call this).
        engine = getattr(application.state, "engine", None)
        routed = ""
        if engine is not None:
            from superlocalmemory.server.acting_profile import acting_profile

            routed = acting_profile(engine.profile_id)
            if routed == engine.profile_id:
                routed = ""
            else:
                from superlocalmemory.access.rbac import Permission
                from superlocalmemory.server.rbac_enforce import require_permission

                require_permission(request, Permission.WRITE, profile=routed)
        result = _observe_buffer.enqueue(
            req.content,
            trusted_actor_id=actor_id,
            profile_id=routed,
        )
        return result

    # v3.4.26: CCQ consolidation via daemon so MCP clients don't need to
    # import CognitiveConsolidator (which pulls sentence-transformers).
    @application.post("/consolidate/cognitive")
    async def consolidate_cognitive_endpoint(request: Request, body: dict = Body(default_factory=dict)):
        _update_activity()
        engine = _get_engine_or_503()
        # The workspace this caller is in (finding N10): checked, run and
        # reported against the same value, never the shared engine's.
        from superlocalmemory.server.acting_profile import (
            acting_profile,
            unknown_profile_response,
        )
        pid = acting_profile(engine.profile_id, body.get("profile_id"))
        from superlocalmemory.access.rbac import Permission
        from superlocalmemory.server.rbac_enforce import require_permission
        require_permission(request, Permission.WRITE, profile=pid)
        if (missing := unknown_profile_response(engine, pid)) is not None:
            return missing
        from superlocalmemory.server.route_mutations import (
            authorize_route_mutation,
        )
        authorization = authorize_route_mutation(
            request,
            operation="update",
            source_agent_id="http-cognitive-consolidation",
            profile_id=pid,
        )
        try:
            from superlocalmemory.encoding.cognitive_consolidator import (
                CognitiveConsolidator,
            )
            consolidator = CognitiveConsolidator(db=engine._db)
            result = consolidator.run_pipeline(pid)
            authorization.complete()
            return {
                "ok": True,
                "profile_id": pid,
                "clusters_processed": result.clusters_processed,
                "blocks_created": result.blocks_created,
            }
        except HTTPException:
            raise
        except Exception:
            logger.exception("POST /consolidate/cognitive failed")
            raise HTTPException(500, detail="cognitive consolidation failed; see server logs")

    # v3.4.26: run_maintenance via daemon so MCP doesn't import
    # EbbinghausCurve, ForgettingScheduler, or ConsolidationWorker.
    @application.post("/maintenance/run")
    async def run_maintenance_endpoint(request: Request, body: dict = Body(default_factory=dict)):
        _update_activity()
        engine = _get_engine_or_503()
        from superlocalmemory.access.rbac import Permission
        from superlocalmemory.server.acting_profile import (
            acting_profile,
            unknown_profile_response,
        )
        from superlocalmemory.server.rbac_enforce import (
            require_global_manage,
            require_permission,
        )
        # The vector-store step is installation-wide, so the caller needs
        # authority over every workspace; the per-workspace steps then run on,
        # and are authorized against, the workspace the caller is in (N10).
        pid = acting_profile(engine.profile_id, body.get("profile_id"))
        require_global_manage(request)
        require_permission(request, Permission.MANAGE, profile=pid)
        if (missing := unknown_profile_response(engine, pid)) is not None:
            return missing
        from superlocalmemory.server.route_mutations import (
            authorize_route_mutation,
        )
        authorization = authorize_route_mutation(
            request,
            operation="update",
            source_agent_id="http-maintenance",
            profile_id=pid,
        )
        try:
            results: dict = {}
            try:
                from superlocalmemory.core.maintenance import run_maintenance as _run_maint
                maint_result = _run_maint(engine._db, engine._config, pid)
                results["langevin"] = {"updated": maint_result.get("langevin_updated", 0)}
            except Exception:
                logger.exception("maintenance langevin step failed")
                results["langevin"] = {"error": "internal error"}
            try:
                from superlocalmemory.learning.forgetting_scheduler import (
                    ForgettingScheduler,
                )
                from superlocalmemory.math.ebbinghaus import EbbinghausCurve
                ebb = EbbinghausCurve(engine._config.forgetting)
                sched = ForgettingScheduler(
                    engine._db, ebb, engine._config.forgetting,
                )
                results["forgetting"] = sched.run_decay_cycle(pid, force=False)
            except Exception:
                logger.exception("maintenance forgetting step failed")
                results["forgetting"] = {"error": "internal error"}
            try:
                from superlocalmemory.learning.consolidation_worker import (
                    ConsolidationWorker,
                )
                cw = ConsolidationWorker(
                    engine._db.db_path,
                    engine._db.db_path.parent / "learning.db",
                )
                count = cw._generate_patterns(pid, False)
                results["behavioral"] = {"patterns_mined": count}
            except Exception:
                logger.exception("maintenance behavioral step failed")
                results["behavioral"] = {"error": "internal error"}
            try:
                from superlocalmemory.core.maintenance_scheduler import (
                    compact_vector_store,
                )
                results["vector"] = compact_vector_store()
            except Exception:
                logger.exception("maintenance vector compaction failed")
                results["vector"] = {"ok": False, "error": "internal error"}
            authorization.complete()
            return {"ok": True, "profile": pid, **results}
        except HTTPException:
            raise
        except Exception:
            logger.exception("POST /maintenance/run failed")
            raise HTTPException(500, detail="maintenance run failed; see server logs")

    # `slm db compact` (live): only the daemon holds the vector backends, so
    # the CLI asks it here rather than compacting in its own process.
    @application.post("/maintenance/compact")
    async def compact_vector_store_endpoint(request: Request):
        _update_activity()
        engine = _get_engine_or_503()
        from superlocalmemory.server.rbac_enforce import require_global_manage
        require_global_manage(request)
        from superlocalmemory.server.acting_profile import acting_profile
        from superlocalmemory.server.route_mutations import (
            authorize_route_mutation,
        )
        # Compaction is installation-wide; the mutation is recorded against the
        # workspace the caller is in, not the shared one.
        authorization = authorize_route_mutation(
            request,
            operation="update",
            source_agent_id="http-maintenance",
            profile_id=acting_profile(engine.profile_id),
        )
        from superlocalmemory.core.maintenance_scheduler import compact_vector_store
        out = await asyncio.to_thread(compact_vector_store)
        authorization.complete()
        return out

    # `slm db regraph` (live): the daemon alone may open the graph copy (RocksDB
    # takes an exclusive process lock), so the CLI asks it here (#296).
    @application.post("/maintenance/regraph")
    async def regraph_endpoint(request: Request):
        _update_activity()
        engine = _get_engine_or_503()
        from superlocalmemory.server.rbac_enforce import require_global_manage
        require_global_manage(request)
        from superlocalmemory.server.acting_profile import acting_profile
        from superlocalmemory.server.route_mutations import (
            authorize_route_mutation,
        )
        try:
            body = await request.json()
        except Exception:  # noqa: BLE001 - an empty body means "every profile, rebuild"
            body = {}
        body = body if isinstance(body, dict) else {}
        authorization = authorize_route_mutation(
            request,
            operation="update",
            source_agent_id="http-maintenance",
            profile_id=acting_profile(engine.profile_id),
        )
        from superlocalmemory.core.backend_orchestrator import get_orchestrator
        from superlocalmemory.core.graph_projection_check import regraph
        reports = await asyncio.to_thread(
            regraph, engine._db, get_orchestrator(),
            profile=str(body.get("profile") or ""), heal=not bool(body.get("check")),
        )
        authorization.complete()
        return {"reports": reports}

    @application.get("/status")
    async def status(request: Request):
        _update_activity()
        from superlocalmemory.server.read_gates import status_details_allowed

        if not status_details_allowed(request, application.state):
            # Company mode, no session: only what finding the daemon needs.
            from superlocalmemory.server.routes.helpers import SLM_VERSION

            descriptor = application.state.daemon_descriptor
            return {
                "status": "running",
                "version": SLM_VERSION,
                "port": descriptor.port,
                "pid": os.getpid(),
                "instance_id": descriptor.instance_id,
                "details_hidden": True,
            }
        # Non-blocking peek — status must never force a re-init.
        engine = getattr(application.state, "engine", None)
        from superlocalmemory.server.profile_runtime import get_profile_runtime

        profile_snapshot = get_profile_runtime(application.state).snapshot
        config = getattr(application.state, "config", None)
        # Counts read the database: in a worker thread, never on the event loop
        # (tests/server/test_health_never_blocks_the_event_loop.py).
        def _counts():
            fact_count = 0
            entity_count = 0
            edge_count = 0
            projection_queue_depth = 0
            if engine is not None:
                try:
                    fact_count = engine._db.get_fact_count(profile_snapshot.profile_id)
                    entities = engine._db.execute(
                        "SELECT COUNT(*) AS c FROM canonical_entities "
                        "WHERE profile_id = ?",
                        (profile_snapshot.profile_id,),
                    )
                    entity_count = int(dict(entities[0])["c"]) if entities else 0
                    edges = engine._db.execute(
                        "SELECT COUNT(*) AS c FROM graph_edges WHERE profile_id = ?",
                        (profile_snapshot.profile_id,),
                    )
                    edge_count = int(dict(edges[0])["c"]) if edges else 0
                except Exception:
                    logger.debug("daemon status count query failed", exc_info=True)
                try:
                    from superlocalmemory.storage import projection_outbox
                    projection_queue_depth = projection_outbox.depth(engine._db)
                except Exception:
                    logger.debug("projection queue depth unavailable", exc_info=True)
            return (fact_count, entity_count, edge_count, projection_queue_depth,
                    _ops_failure_counts(engine, application))

        (fact_count, entity_count, edge_count, projection_queue_depth,
         ops) = await asyncio.to_thread(_counts)
        db_path = getattr(config, "db_path", None)
        db_size_mb = (
            round(db_path.stat().st_size / 1024 / 1024, 2)
            if db_path is not None and db_path.exists()
            else 0.0
        )
        mode = getattr(getattr(config, "mode", None), "value", "unknown")
        provider = getattr(getattr(config, "llm", None), "provider", "") or "none"
        # Saves accepted while the writer was busy and not yet indexed, and
        # saves set aside because they cannot be read back. -1: unknown.
        admission = {"saves_waiting": 0, "unreadable_saves": 0}
        writer_runtime = getattr(application.state, "canonical_remember_runtime", None)
        if writer_runtime is not None:
            admission = await asyncio.to_thread(writer_runtime.admission_status)
        return {
            **admission,
            "status": "running",
            "pid": os.getpid(),
            "uptime_s": round(time.monotonic() - (_start_time or time.monotonic())),
            "mode": mode,
            "provider": provider,
            "fact_count": fact_count,
            "entity_count": entity_count,
            "edge_count": edge_count,
            "base_dir": str(getattr(config, "base_dir", "")),
            "db_path": str(db_path or ""),
            "db_size_mb": db_size_mb,
            "idle_s": round(time.monotonic() - _last_activity),
            "port": application.state.daemon_descriptor.port,
            # The truth, not the policy: null + a reason unless this daemon
            # actually has the socket bound (#4.1.22 fix -- this used to
            # report the constant 8767 even for a daemon that never took it).
            "legacy_port": (
                getattr(application.state, "legacy_port_status", None) or {}
            ).get("port"),
            "legacy_port_reason": (
                getattr(application.state, "legacy_port_status", None) or {}
            ).get("reason", "unknown"),
            "profile": profile_snapshot.profile_id,
            "profile_generation": profile_snapshot.generation,
            # Facts stored but not yet in the graph and vector projections. The
            # CLI and MCP read their own status from here, so this is where the
            # number has to be for all three surfaces to agree.
            "projection_queue_depth": projection_queue_depth,
            "kill_switch": _kill_switch_now(),
            # F2 fix: expose M028 backfill progress so operators can monitor
            # the post-upgrade fact/entity association repair state.
            "m028_backfill": getattr(
                application.state,
                "fact_entity_association_repair_status",
                None,
            ),
            # Background fill of the entity index bridge discovery reads.
            "entity_index_backfill": getattr(
                application.state, "entity_index_status", None,
            ),
            # Q7: the never-terminal sweep that runs after the backfill
            # above completes, catching a coverage gap introduced later
            # (a downgrade, a restore, a direct import).
            "entity_index_gap_sweep": getattr(
                application.state, "entity_index_gap_status", None,
            ),
            # v3.8.2: zero-pain self-heal progress (embeddings/expansion/vector
            # index backfill after an upgrade). Dashboard renders a plain
            # "Optimizing memory…" line from this. Defaults to idle before start.
            "self_heal": globals().get("_SELF_HEAL_STATUS", {"state": "idle"}),
            # operational failure counts (dead-letter, degraded, stalled)
            **ops,
        }

    @application.get("/api/v3/components")
    def components():
        """Component / dependency health (v3.8.2).

        Read-only snapshot from the central registry (core.component_registry)
        — the same source the self-heal thread acts on. Powers the dashboard
        'what's missing' report and `slm doctor`. Includes live 'retrying'
        overlays while a background repair is in flight. Never mutates state.
        """
        _update_activity()
        try:
            from superlocalmemory.core import component_registry
            cfg = getattr(application.state, "config", None)
            return component_registry.snapshot(cfg)
        except Exception:
            logger.exception("GET /api/v3/components failed")
            raise HTTPException(500, detail="component snapshot failed; see server logs")

    @application.post("/api/v3/components/heal")
    async def heal_components(request: Request):
        """Trigger a component self-heal pass (dashboard 'Retry now').

        Repairs auto-fixable missing components (re-download missing models,
        install sqlite-vec). Runs in a background thread and returns
        immediately so the HTTP request never blocks on a multi-minute
        download; the dashboard polls GET /api/v3/components to watch the
        'retrying' → 'ok' transition. Safe to call repeatedly (no-op when
        healthy). Requires the dashboard write principal, like other
        dashboard mutations.
        """
        _require_write_actor(request)
        _update_activity()
        cfg = getattr(application.state, "config", None)

        def _run():
            try:
                from superlocalmemory.core import component_healer
                res = component_healer.heal_missing(
                    cfg,
                    on_progress=lambda k, m: logger.info(
                        "Manual heal[%s]: %s", k, m,
                    ),
                )
                logger.info("Manual component heal: %s", res)
            except Exception as exc:
                logger.warning("Manual component heal failed (non-fatal): %s", exc)

        from superlocalmemory.server.manual_heal import start_manual_heal
        if not start_manual_heal(application.state, _run):
            raise HTTPException(503, detail="component repair unavailable during shutdown")
        return {"status": "started"}

    # ------------------------------------------------------------------
    # Operational Recovery & Admin Remediation  (V4 resilience slice)
    # ------------------------------------------------------------------

    @application.get("/operations/failed")
    def list_failed_operations_endpoint(
        request: Request,
        profile: str = None,
    ):
        """Return all failed/stuck/degraded operations — admin surface.

        Requires MANAGE: the owner sees every workspace, a signed-in admin
        only the workspaces they manage (OPS-22). Three categories:
        dead-letter DLQ entries, DEGRADED completion manifests, and exhausted
        projection obligations. Read-only. A store that cannot be read is a
        503 that says so, never an empty list (OPS-10).
        """
        from superlocalmemory.server.ops_scope import listing_scope

        scope = listing_scope(request, profile or None)
        _update_activity()

        config = getattr(application.state, "config", None)
        db_path = getattr(config, "db_path", None)
        from superlocalmemory.core.ops_remediation import list_failed_operations

        result = list_failed_operations(
            db_path if db_path is not None else Path("memory.db.missing"),
            allowed_profiles=scope,
        )
        if not result.get("success", False):
            from fastapi.responses import JSONResponse

            return JSONResponse(status_code=503, content=result)
        return result

    @application.post("/operations/{operation_id}/resolve")
    async def resolve_operation_endpoint(request: Request, operation_id: str):
        """Admin remediation: retry / force-reconcile / cancel a stuck operation.

        Body JSON: ``{"action": "retry"|"force_reconcile"|"cancel"}``

        Requires MANAGE on the operation's own workspace (the owner: any).
        Writes an audit event for every mutation.
        The action itself is delegated to ``core.ops_remediation.resolve_operation``.
        Returns ``{"success": bool, "action": str, "operation_id": str, ...}``.
        """
        from superlocalmemory.server.ops_scope import remediation_scope

        # MANAGE is checked by remediation_scope, on the workspaces the
        # operation belongs to (OPS-22), not on whichever one is active.
        _update_activity()

        body: dict = {}
        try:
            body = await request.json()
        except Exception:
            raise HTTPException(status_code=400, detail="JSON body required")

        action = body.get("action", "")
        if action not in ("retry", "force_reconcile", "cancel"):
            raise HTTPException(
                status_code=400,
                detail="action must be one of: retry, force_reconcile, cancel",
            )

        config = getattr(application.state, "config", None)
        db_path = getattr(config, "db_path", None)
        if db_path is None or not db_path.exists():
            raise HTTPException(status_code=503, detail="Database not available")

        engine = getattr(application.state, "engine", None)
        # MANAGE on the operation's own workspace, not the active one (OPS-22).
        scope = remediation_scope(request, db_path, operation_id)

        try:
            from superlocalmemory.core.ops_remediation import resolve_operation
            result = resolve_operation(db_path, engine, operation_id, action,
                                       profiles=scope)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))
        except Exception as exc:
            logger.warning(
                "resolve_operation endpoint error op=%s action=%s: %s",
                operation_id, action, exc, exc_info=True,
            )
            raise HTTPException(status_code=500, detail="Remediation failed")

        # Audit trail — best effort, non-blocking. The actor is the server's
        # own view of the caller (X-Actor-Id is a claim, not authority) and
        # the target is the workspace the operation belongs to (OPS-22).
        try:
            from superlocalmemory.compliance.audit import AuditChain
            from superlocalmemory.server.ops_scope import actor_label

            audit_path = state_path("audit_chain.db")
            targets = sorted(scope) if scope is not None else []
            AuditChain(str(audit_path)).log(
                operation=f"ops_resolve:{action}",
                agent_id=actor_label(request),
                profile_id=",".join(targets),
                content_hash="",
                metadata={"operation_id": operation_id, "target_profiles": targets,
                          "success": bool(result.get("success")),
                          "reason": str(result.get("reason") or "")[:200]},
            )
        except Exception:
            logger.debug("audit log for ops_resolve failed (non-fatal)", exc_info=True)

        return result

    @application.get("/list")
    async def list_facts(request: Request, limit: int = 50, kind: str = "",
                         tags: list[str] | None = Query(default=None),
                         tags_match: str = "all"):
        """Most recent memories, newest first.

        ``tags`` / ``tags_match`` (4.1.22): only memories carrying the tags, as
        GET /recall takes them; ``tag_scope`` says what was found. The fetch
        runs off the event loop, so a cold tag scan never stalls /health.

        ``kind`` (L3-20) narrows to one of the nine memory kinds, the same
        filter ``list_recent`` (MCP) and ``slm list`` (CLI) already take —
        all three doors share ``core.kind_query.list_recent_facts`` so they
        cannot drift from each other. Refused (422, INVALID_KIND) before any
        retrieval if it does not parse.
        """
        _update_activity()
        from superlocalmemory.core.kind_query import InvalidKind, kind_item, list_recent_facts, resolve_kind
        try:
            parsed_kind = resolve_kind(kind)
        except InvalidKind as exc:
            from superlocalmemory.server.kind_error import invalid_kind_http
            raise invalid_kind_http(exc)
        engine = _get_engine_or_503()
        profile_id = getattr(engine, "profile_id", None) or getattr(
            engine, "_profile_id", "default")
        # The same READ check GET /recall applies: in company mode a caller
        # without a session, or without a role on this workspace, gets nothing.
        from superlocalmemory.access.rbac import Permission
        from superlocalmemory.server.rbac_enforce import require_permission
        require_permission(request, Permission.READ, profile=profile_id)
        try:
            from superlocalmemory.core import tag_query

            _tags = tag_query.TagFilter.of(_recall_tags_param(tags), tags_match)
            facts = await asyncio.to_thread(
                list_recent_facts, engine._db, profile_id, limit, parsed_kind,
                tag_filter=_tags)
            items = [
                {
                    "content": f.content[:100],
                    "fact_type": getattr(f.fact_type, 'value', str(f.fact_type)),
                    "created_at": (f.created_at or "")[:19],
                    "fact_id": f.fact_id,
                    # A stored stub: listed, never a recall answer (WP-19).
                    "stub": bool(getattr(f, "non_answer", False)),
                    **kind_item(f),
                }
                for f in facts
            ]
            return await asyncio.to_thread(
                tag_query.with_report, {"results": items, "count": len(items)},
                engine._db, profile_id, _tags)
        except HTTPException:
            raise
        except Exception:
            logger.exception("GET /list failed")
            raise HTTPException(500, detail="list failed; see server logs")

    @application.post("/stop")
    async def stop(request: Request):
        """Gracefully stop only the capability-bound process instance."""
        _require_daemon_actor(request)
        logger.info("Stop requested via API")
        _observe_buffer.flush_sync()
        _request_graceful_shutdown()
        return {"status": "stopping"}

    @application.post("/api/daemon/restart")
    async def restart_daemon(request: Request):
        """Restart the daemon from the dashboard (non-technical end users).

        Spawns a DETACHED ``slm restart`` process (its own session) so it
        survives this daemon being stopped, then returns immediately. The child
        stops this daemon and starts a fresh one via the standard 5-step
        pipeline (namespace lock → stop → start → warmup → verify).
        """
        # Dashboard-callable: accept the install-token principal (same auth as
        # /remember and other dashboard mutations), not just the private CLI
        # capability — a non-technical user restarts from their own dashboard.
        _require_write_actor(request)
        # The install token proves a loopback caller, not a person. Restarting
        # the daemon interrupts everyone's work, so it is administration:
        # where login is required it needs a signed-in administrator (or the
        # daemon capability from the command line); personal mode is unchanged.
        from superlocalmemory.server.rbac_enforce import require_global_manage
        require_global_manage(request)
        import subprocess
        import sys as _sys

        from superlocalmemory.core.platform_utils import popen_platform_kwargs

        logger.info("Daemon restart requested via API")
        _observe_buffer.flush_sync()
        try:
            subprocess.Popen(
                [_sys.executable, "-m", "superlocalmemory.cli.main", "restart",
                 "--json"],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                # CP-04: use the shared platform kwargs (CREATE_NO_WINDOW on
                # Windows, start_new_session on POSIX) like every other Popen so
                # a GUI-triggered restart never flashes a console window.
                # close_fds defaults to True on all platforms.
                **popen_platform_kwargs(),
            )
        except Exception:
            logger.exception("Failed to spawn restart process")
            return {"success": False, "error": "Could not initiate restart"}
        return {
            "success": True,
            "status": "restarting",
            "message": "Daemon restart initiated — it will be back in a few seconds.",
        }

    _SESSION_OPEN_MAX_RESULTS = 50

    @application.post("/session/open")
    async def session_open(req: SessionOpenRequest, request: Request):
        """#49: Open a session locally — warm recall context with no model
        roundtrip, so a shell/session-start hook can call it directly
        (`slm session open`) instead of going through the MCP tool.
        """
        _update_activity()
        engine = _get_engine_or_503()
        from superlocalmemory.core.project_identity import session_context_query

        query = req.query or session_context_query(req.project_path)
        # #150: the session's project ranks its own memories first - the same
        # bounded preference session_init uses, so warming loads what it shows.
        _session_facets = _facet_kwargs("", "", "", None, req.project_path)
        # Warming loads at most what session_init would show. An unbounded
        # count from the request used to go straight into the recall.
        limit = max(1, min(int(req.max_results), _SESSION_OPEN_MAX_RESULTS))
        # A caller bound to another workspace warms that one. Binding it
        # already required READ there, so no further gate is added.
        from superlocalmemory.server.acting_profile import acting_profile
        routed = acting_profile(engine.profile_id)
        _routed = {} if routed == engine.profile_id else {"profile_id": routed}
        try:
            from superlocalmemory.core.answer_check_scope import skip_answer_check
            from superlocalmemory.server.write_identity import (
                authenticated_request_actor,
            )
            actor_id = authenticated_request_actor(
                request,
                getattr(application.state, "daemon_descriptor", None),
                actor_kind="http-session-open",
            )

            def _warm():
                # S-M2: warming a session is not a question. The query is a
                # project path or a topic; judging it would send that path and
                # the top memories to the online check and bill the user's
                # key at every session start. Results are unaffected.
                with skip_answer_check():
                    return engine.recall(query, limit=limit, agent_id=actor_id,
                                         **_routed, **_session_facets)

            # Off the event loop: a recall can take a second or more, and
            # every other client of this daemon would wait for it.
            resp = await asyncio.to_thread(_warm)
            results = (
                getattr(resp, "results", None)
                or getattr(resp, "memories", None)
                or []
            )
            return {"ok": True, "query": query, "warmed": len(results)}
        except HTTPException:
            raise
        except Exception as exc:
            # Warming is best-effort — never fail the session-open hook. The
            # exception's type only: its message can quote a path or a memory.
            logger.warning("session open warm-up failed: %s", type(exc).__name__)
            return {"ok": True, "query": query, "warmed": 0,
                    "warning": "The session context could not be warmed."}

    @application.post("/session/close")
    async def session_close(req: SessionCloseRequest, request: Request):
        """#49: Close a session locally (e.g. a Claude /quit hook calling
        `slm session close`). Creates per-entity temporal summary events.
        An empty session_id closes the most recent real session.
        """
        _update_activity()
        engine = _get_engine_or_503()
        from superlocalmemory.access.rbac import Permission
        from superlocalmemory.server.acting_profile import acting_profile
        from superlocalmemory.server.rbac_enforce import require_permission
        pid = acting_profile(engine.profile_id)
        require_permission(request, Permission.WRITE, profile=pid)
        from superlocalmemory.server.route_mutations import (
            authorize_route_mutation,
        )
        authorization = authorize_route_mutation(
            request,
            operation="update",
            source_agent_id="http-session-close",
            profile_id=pid,
        )
        def _close() -> tuple[str, int | None]:
            sid = req.session_id
            if not sid:
                # Fall back to the most recent session that has memories.
                try:
                    db = getattr(engine, "_db", None) or getattr(engine, "db", None)
                    if db is not None and hasattr(db, "execute"):
                        rows = db.execute(
                            "SELECT session_id FROM memories "
                            "WHERE session_id != '' AND profile_id = ? "
                            "ORDER BY created_at DESC LIMIT 1",
                            (pid,),
                        )
                        if rows:
                            sid = str(rows[0][0])
                except Exception as exc:
                    logger.debug("session_close fallback lookup failed: %s", exc)
            if not sid:
                return "", None
            return sid, engine.close_session(sid, profile_id=pid)

        try:
            # Every agent session end lands here; on the event loop its database
            # reads kept the daemon from answering anything else until they finished.
            sid, created = await asyncio.to_thread(_close)
            if created is None:
                return {"ok": True, "session_id": "", "summary_events_created": 0,
                        "message": "no session to close"}
            authorization.complete()
            return {"ok": True, "session_id": sid,
                    "summary_events_created": int(created)}
        except HTTPException:
            raise
        except Exception:
            logger.exception("POST /session/close failed")
            raise HTTPException(500, detail="session close failed; see server logs")


def _update_activity():
    global _last_activity
    _last_activity = time.monotonic()


_start_time: float | None = None

# v3.6.7: Starlette app returned by mcp_server.streamable_http_app().
# Set in create_app(); consumed by lifespan() to start the session manager.
_mcp_app = None


# ---------------------------------------------------------------------------
# Server entry point
# ---------------------------------------------------------------------------

def _worker_limit_mb(cmdline: list[str], default: int, pid: int | None = None) -> int:
    """The watchdog limit for one child; the picture worker has a larger one of its own (0 = none).

    A background child that registered its own limit (the graph-metrics helper,
    sized to the graph, #304) is held to that one.
    """
    if pid is not None:
        from superlocalmemory.core.background_process import memory_limits

        own = memory_limits().get(pid)
        if own:
            return own
    if any(str(part).endswith("multimodal_worker.py") for part in cmdline):
        from superlocalmemory.runtimes.media_models import watchdog_limit_mb

        return watchdog_limit_mb(default)
    return default


def _watchdog_pass(parent_pid: int, max_worker_mb: int) -> None:
    """One sweep: kill each child of ``parent_pid`` that holds more than its limit.

    Memory is the physical footprint on macOS (RSS under-reports there), via
    ``infra.proc_memory``.
    """
    import psutil

    from superlocalmemory.infra import proc_memory

    for child in psutil.Process(parent_pid).children(recursive=True):
        try:
            held_mb = proc_memory.process_memory_mb(child.pid)
            limit_mb = _worker_limit_mb(child.cmdline(), max_worker_mb, pid=child.pid)
            if 0 < limit_mb < held_mb:
                logger.warning(
                    "Memory watchdog: killing %s (PID %d, %.0f MB > %d MB limit)",
                    child.name(), child.pid, held_mb, limit_mb,
                )
                child.kill()
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            pass


def _start_memory_watchdog() -> None:
    """v3.4.7: Background watchdog that kills child workers exceeding memory limit.

    Prevents the orphan worker memory explosion that caused 16GB+ RAM usage.
    Checks every 15 seconds. Kills workers over their memory limit (2.5 GB, more
    for the picture worker). Auto-restarts them on next request (workers are
    lazy-spawned).
    """
    import threading

    MAX_WORKER_MB = int(os.environ.get("SLM_MAX_WORKER_MB", "2500"))

    def watchdog_loop():
        while True:
            time.sleep(15)  # V3.4.37: 15s (was 60s) — catch spikes faster
            try:
                _watchdog_pass(os.getpid(), MAX_WORKER_MB)
            except ImportError:
                pass  # psutil not available — watchdog disabled
            except Exception as exc:
                logger.debug("Memory watchdog error: %s", exc)

    t = threading.Thread(target=watchdog_loop, daemon=True, name="memory-watchdog")
    t.start()
    logger.info("Memory watchdog started (limit: %d MB per worker)", MAX_WORKER_MB)






def _version_integrity_payload() -> dict:
    """Report whether this daemon's imported code matches what is installed.

    Issue #107.  ``/health``'s ``version`` field reports the version this
    process loaded at import, so a stale daemon reports its *own* stale version
    perfectly happily -- self-consistent and useless as a staleness signal.
    This compares that against the distribution metadata on disk.

    Fail-open by construction: any error degrades to a ``state`` of
    ``"unknown"`` rather than raising, because ``/health`` is what clients poll
    to decide whether the daemon is usable and must not start returning 500s
    over a diagnostic.
    """
    try:
        from superlocalmemory.infra.version_integrity import check_version_integrity

        return check_version_integrity().as_dict()
    except Exception as exc:  # noqa: BLE001 - health must never fail on this
        return {"state": "unknown", "detail": f"version check failed: {exc}"}


def _materializer_actor_id() -> str:
    """Return the process-owned actor identity used by background writes."""
    descriptor = _ACTIVE_DAEMON_DESCRIPTOR
    if descriptor is None:
        from superlocalmemory.server.routes.helpers import SLM_VERSION

        descriptor = _process_descriptor(_DEFAULT_PORT, SLM_VERSION, "ready")
    return f"daemon-capability:{descriptor.capability_fingerprint}"


_run_materializer_operation = _run_operation


def _reconcile_projection_manifest(
    engine, operation_id: str, profile_id: str, fact_ids,
) -> None:
    try:
        from superlocalmemory.core.transactions.concrete_owners import (
            REQUIRED_ADMISSION_OWNERS,
            build_transaction_service,
        )
        from superlocalmemory.core.transactions.owners import ObligationKind

        if not profile_id:
            return
        context = _context_for_operation(engine, operation_id)
        if context is None:
            _terminalize_orphan_operation(engine, operation_id)
            return
        service = build_transaction_service(engine)
        with engine._db.raw_connection() as conn:
            service.record(
                conn, context,
                owners=REQUIRED_ADMISSION_OWNERS,
                kind=ObligationKind.APPLY,
            )
        service.reconcile_operation(engine._db, context)
    except Exception as exc:
        logger.warning(
            "projection reconciliation skipped for %s: %s", operation_id, exc,
        )


def _context_for_operation(engine, operation_id: str):
    import json as _json

    from superlocalmemory.core.transactions.owners import OperationContext

    db = getattr(engine, "_db", None)
    if db is None:
        return None
    rows = db.execute(
        "SELECT profile_id, final_fact_ids_json, queryable_fact_ids_json "
        "FROM ingestion_operations WHERE operation_id = ?",
        (operation_id,),
    )
    if not rows:
        return None
    row = dict(rows[0])
    if row.get("profile_id") != getattr(engine, "_profile_id", None):
        return None
    try:
        fact_ids = _json.loads(row.get("final_fact_ids_json") or "[]") or _json.loads(
            row.get("queryable_fact_ids_json") or "[]"
        )
    except (TypeError, ValueError):
        return None
    if not isinstance(fact_ids, list) or not fact_ids:
        return None
    fact_ids = [str(fid) for fid in fact_ids]
    return OperationContext(
        operation_id=operation_id,
        profile_id=row["profile_id"],
        subject_id=operation_id,
        fact_ids=tuple(fact_ids),
    )


_REDRIVE_INTERVAL_S = 30.0
_last_redrive_ts = 0.0


def _reconcile_pending_projections(
    engine, *, limit: int = 20, force: bool = False,
) -> int:
    global _last_redrive_ts
    now = time.monotonic()
    if not force and now - _last_redrive_ts < _REDRIVE_INTERVAL_S:
        return 0
    _last_redrive_ts = now
    # Erasures first, and on their own feed: an erasure id has no ingestion
    # row by design, so it must never reach the ingestion reconciler below.
    done = _reconcile_pending_erasures(engine, limit=limit)
    return done + _reconcile_pending_ingestions(engine, limit=limit)


def _reconcile_pending_erasures(engine, *, limit: int) -> int:
    try:
        from superlocalmemory.core.transactions.erase_redrive import (
            reconcile_pending_erasures,
        )

        return reconcile_pending_erasures(engine, limit=limit)
    except Exception as exc:  # noqa: BLE001
        logger.warning("erase redrive pass skipped: %s", exc)
        return 0


def _reconcile_pending_ingestions(engine, *, limit: int) -> int:
    try:
        from superlocalmemory.core.transactions.concrete_owners import (
            build_transaction_service,
        )
        from superlocalmemory.core.transactions.obligations import ObligationLedger
        from superlocalmemory.core.transactions.owners import ObligationKind

        db = getattr(engine, "_db", None)
        profile_id = getattr(engine, "_profile_id", None)
        if db is None or not profile_id:
            return 0
        ledger = ObligationLedger()
        apply_kind = ObligationKind.APPLY
        with db.raw_connection() as conn:
            op_ids = set(
                ledger.pending_operation_ids(
                    conn, profile_id=profile_id, limit=limit, kind=apply_kind,
                )
            )
            # Manifests describe ingestions; a finished erasure never gets one,
            # so it must not hold a slot in this feed.
            op_ids.update(
                ledger.operations_missing_manifest(
                    conn, profile_id=profile_id, limit=limit, kind=apply_kind,
                )
            )
        if not op_ids:
            return 0
        service = build_transaction_service(engine)
        done = 0
        for operation_id in sorted(op_ids):
            try:
                context = _context_for_operation(engine, operation_id)
                if context is None:
                    _terminalize_orphan_operation(engine, operation_id)
                    continue
                service.reconcile_operation(db, context)
                done += 1
            except Exception as exc:  # noqa: BLE001
                logger.warning(
                    "projection redrive failed for %s: %s", operation_id, exc,
                )
        return done
    except Exception as exc:  # noqa: BLE001
        logger.warning("projection redrive pass skipped: %s", exc)
        return 0


def _terminalize_orphan_operation(engine, operation_id: str) -> None:
    from superlocalmemory.core.transactions.obligations import ObligationLedger
    from superlocalmemory.core.transactions.owners import ObligationKind, ObligationState
    from superlocalmemory.core.transactions.reconciler import Reconciler
    from superlocalmemory.core.transactions.service import MAX_APPLY_ATTEMPTS

    db = getattr(engine, "_db", None)
    profile_id = getattr(engine, "_profile_id", None)
    if db is None or not profile_id:
        return
    ledger = ObligationLedger()
    with db.raw_connection() as conn:
        for obligation in ledger.fetch(conn, operation_id):
            if obligation.kind != ObligationKind.APPLY:
                # Erase obligations have no ingestion row by design; the
                # erase reconciler above owns them. Failing them here as
                # orphans is the bug this guard removes.
                continue
            if obligation.attempts >= MAX_APPLY_ATTEMPTS:
                continue
            ledger.mark(
                conn, operation_id, obligation.owner, obligation.kind,
                ObligationState.FAILED,
                detail={"phase": "orphan", "error": "ingestion record missing"},
                bump_attempts=True,
            )
        Reconciler(ledger).reconcile(
            conn, operation_id, profile_id, canonical_committed=False,
        )


def _add_projection_verdict(health: dict) -> None:
    """Add ``behind`` and ``waiting_for_promotion`` to an outbox report.

    ``behind`` is one boolean an alert can key on without knowing what a
    healthy depth looks like: rows are queued AND a projection is open to take
    them, or rows were refused. Queued rows with no projection open are not
    behind; they wait for a promotion. A report without ``projection_open``
    (an older orchestrator) is read as open.
    """
    depth = int(health.get("depth", 0) or 0)
    is_open = bool(health.get("projection_open", True))
    health["behind"] = (depth > 0 and is_open) or bool(health.get("stalled", 0))
    health["waiting_for_promotion"] = depth > 0 and not is_open


def _projection_health() -> dict:
    """Queue depth, stall count, and whether the worker is running.

    Never raises: a health endpoint that fails because one of its fields could
    not be computed is worse than the missing field.

    Takes no application. It used to accept one and never read it -- the
    orchestrator is a process singleton -- which made the signature claim a
    dependency the body did not have, and made a test that handed it a broken
    application look like it was exercising the failure path when it was only
    observing whatever the process had already built. Compare
    ``_ops_failure_counts`` directly below, which takes an application because it
    genuinely reads one.
    """
    try:
        from superlocalmemory.core.backend_orchestrator import get_orchestrator

        orchestrator = get_orchestrator()
        if orchestrator is None:
            return {"available": False}
        health = dict(orchestrator.outbox_health())
        health["available"] = True
        _add_projection_verdict(health)
        return health
    except Exception as exc:  # noqa: BLE001
        return {"available": False, "error": str(exc)[:120]}


def _ops_failure_counts(engine, application) -> dict:
    """Return operational failure counts for /status and /health.

    Always returns a dict (never raises). Counts default to 0 on any error.
    Includes: dead_letter_count, degraded_operations, exhausted_obligations,
    writer_stalled (bool), writer_stalled_op_id, writer_stalled_age_s.
    """
    result: dict = {
        "dead_letter_count": 0,
        "degraded_operations": 0,
        "exhausted_obligations": 0,
        "writer_stalled": False,
        "writer_stalled_op_id": None,
        "writer_stalled_age_s": None,
    }
    # ``application`` is explicitly passed by the route handlers.  There is no
    # module-global FastAPI app; relying on one silently returned all-zero
    # counters whenever this helper caught the resulting NameError.
    # Writer stall info from canonical coordinator
    try:
        writer_runtime = getattr(application.state, "canonical_remember_runtime", None)
        coordinator = getattr(writer_runtime, "_coordinator", None) if writer_runtime else None
        if coordinator is None:
            coordinator = getattr(application.state, "write_coordinator", None)
        if coordinator is not None and hasattr(coordinator, "inflight_info"):
            info = coordinator.inflight_info()
            result["writer_stalled"] = bool(info.get("stalled"))
            result["writer_stalled_op_id"] = info.get("op_id")
            result["writer_stalled_age_s"] = info.get("age_s")
    except Exception:
        pass

    # DB failure counts
    try:
        from superlocalmemory.core.ops_remediation import get_failure_counts
        db_path = getattr(getattr(application.state, "config", None), "db_path", None)
        if db_path is not None and db_path.exists():
            counts = get_failure_counts(db_path)
            result["dead_letter_count"] = counts.get("dead_letter_count", 0)
            result["degraded_operations"] = counts.get("degraded_operations", 0)
            result["exhausted_obligations"] = counts.get("exhausted_obligations", 0)
            # OPS-10: a count that could not be read is named, never "0 failures".
            result["failure_counts_unavailable"] = list(counts.get("unavailable") or [])
    except Exception:
        pass

    return result


def _materializer_should_idle(
    pending: object, durable_complete: int, durable_failed: int,
) -> bool:
    """Whether the materializer pass earned a sleep before the next one."""
    return _materializer_idle_rule(pending, durable_complete, durable_failed)


def _reap_stuck_ingestion(db) -> list[str]:
    """Terminalize expired enrichment leases that exhausted retries.

    Pure-SQL compare-and-swap transitions: needs no embedder, no LLM, and
    no recall quiescence — so it runs unconditionally at daemon boot and
    at the top of every materializer pass, ahead of the warmth/recall
    gates that must never gate recovery (#131). Under-attempt rows need
    no reset here; the pass reclaims them through list_materializable.
    Never raises: recovery failing must not fail startup or the pass.
    """
    try:
        from superlocalmemory.core.ingestion_command import (
            IngestionOperationRepository,
        )
        return IngestionOperationRepository(db).reap_stuck_enriching()
    except Exception as exc:
        logger.warning("ingestion stuck-lease sweep failed (non-fatal): %s", exc)
        return []


def _materialize_ingestion_one_pass(
    engine,
    *,
    limit: int = 50,
    min_queryable_age_seconds: float = 1.0,
) -> tuple[int, int]:
    """Materialize durable M018 work once; return ``(complete, failed)``."""
    return _ingestion_pass(
        engine,
        hooks=_materializer_pass_hooks(),
        emit_event=lambda *a, **k: _emit_event(*a, **k),
        limit=limit,
        min_queryable_age_seconds=min_queryable_age_seconds,
    )


def _materialize_legacy_pending_item(engine, item: dict) -> str:
    """Backfill one pre-M018 pending.db row through canonical ingestion."""
    return _legacy_item(engine, item, actor_id=_materializer_actor_id())


def _materializer_pass_hooks() -> PassHooks:
    # Call-time lookups: the names below stay patchable in this module.
    return PassHooks(
        reap=lambda db: _reap_stuck_ingestion(db),
        reconcile_manifest=lambda *a: _reconcile_projection_manifest(*a),
        reconcile_pending=lambda engine: _reconcile_pending_projections(engine),
        recalls_needing_embedder=lambda: _recalls_needing_embedder(),
    )


def _live_module():
    """The module uvicorn imported by name, where the lifespan publishes state.

    The daemon may run as ``__main__``; its own globals are then a different
    copy from the ones the lifespan sets, so the engine must be read here.
    """
    import superlocalmemory.server.unified_daemon as live

    return live


def _pending_materializer() -> PendingMaterializer:
    """The process's materializer service, built and registered on first use."""
    global _PENDING_MATERIALIZER
    if _PENDING_MATERIALIZER is None:
        from superlocalmemory.cli import pending_store

        _PENDING_MATERIALIZER = PendingMaterializer(
            engine_supplier=lambda: _live_module()._engine,
            runtime_supplier=lambda: _live_module()._profile_runtime,
            pending_store=pending_store,
            emit_event=lambda *a, **k: _emit_event(*a, **k),
            actor_id_supplier=lambda: _materializer_actor_id(),
            recalls_in_flight=lambda: _recalls_in_flight(),
            hooks=_materializer_pass_hooks(),
            idle_predicate=lambda *a: _materializer_should_idle(*a),
            ingestion_step=lambda engine, limit: _materialize_ingestion_one_pass(
                engine, limit=limit,
            ),
            legacy_step=lambda engine, item: _materialize_legacy_pending_item(
                engine, item,
            ),
        )
        _SERVICES.register(_PENDING_MATERIALIZER)
    return _PENDING_MATERIALIZER


def _start_pending_materializer() -> None:
    """Drain M018 operations and backfill the legacy pending.db queue."""
    _pending_materializer()
    _SERVICES.start("pending_materializer")


def _stop_pending_materializer(timeout: float = 5.0) -> bool:
    """Stop and join the background writer before closing its engine."""
    return _SERVICES.stop("pending_materializer", timeout)


_thread_dump_file = None


def install_thread_dump_signal() -> "os.PathLike | str | None":
    """Make ``kill -USR1 <pid>`` dump every Python thread's stack to a file.

    WHY THIS EXISTS. #137 was a 100%-CPU daemon, and on the two machines it was
    investigated on, nobody could see inside the process. macOS needs root for
    ``task_for_pid``, so py-spy is unavailable to any user not in sudoers --
    which on a managed corporate Mac is the normal case, and was the case for
    the author. The reporter on Ubuntu got py-spy attached and it was still
    blind to the threads that mattered, so they fell back to ``gdb``. Between
    them that is every standard tool defeated, for a defect whose entire
    signature is "which thread is busy, doing what".

    ``faulthandler`` needs no root, no attach, and no install: the process
    dumps its own stacks on a signal it registered itself.

    WHAT IT DOES NOT SHOW, said plainly: Python frames only. A native thread
    with no Python frame -- a LanceDB tokio worker, for instance -- is
    invisible here exactly as it was to py-spy. What it does show is which
    Python thread is where, which is the question that went unanswered for
    eleven days on the author's own machine.

    Returns the dump path, or None where the platform has no SIGUSR1.
    """
    global _thread_dump_file
    if not hasattr(signal, "SIGUSR1"):
        return None
    try:
        import faulthandler

        from superlocalmemory.infra.data_root import state_path

        path = state_path("thread-dump.log")
        # Held on a module global on purpose: faulthandler keeps the raw file
        # descriptor, so a closed or garbage-collected handle turns the next
        # signal into a crash instead of a diagnostic.
        _thread_dump_file = open(path, "a", buffering=1, encoding="utf-8")  # noqa: SIM115
        faulthandler.register(
            signal.SIGUSR1, file=_thread_dump_file,
            all_threads=True, chain=False,
        )
        logger.info(
            "thread dump armed: kill -USR1 %d  ->  %s", os.getpid(), path,
        )
        return path
    except Exception:  # noqa: BLE001 -- a diagnostic must never block start
        logger.debug("thread dump handler not installed", exc_info=True)
        return None


def _instance_lock_wait_s() -> float:
    """Seconds start_server may wait for a previous daemon to release the folder."""
    try:
        return max(0.0, float(os.environ.get("SLM_INSTANCE_LOCK_WAIT_S", "") or 20.0))
    except ValueError:
        return 20.0


def start_server(port: int = _DEFAULT_PORT) -> None:
    """Start the unified daemon. Blocks until stopped."""
    global _start_time
    install_thread_dump_signal()
    from superlocalmemory.server.open_files import raise_open_file_limit

    raise_open_file_limit()
    assert_no_durable_root_conflict()
    # The lock decides who the daemon is: nothing below (socket, logs, record)
    # runs in a process that does not own this data folder. A restart overlaps
    # with the old daemon letting go, so wait a bounded time before giving up;
    # returning (not raising) keeps the exit code 0 so no service manager loops.
    instance_lock = get_instance_lock()
    # Started by the installed service while an unowned daemon holds the
    # folder: take it back once instead of exiting 0 behind it for good.
    from superlocalmemory.server import supervisor_handover

    supervisor_handover.take_over_if_supervised(port)
    if not acquire_with_backoff(instance_lock, _instance_lock_wait_s()):
        logger.error(
            "SLM daemon will not start: another SLM daemon owns this data "
            "folder (%s)", instance_lock.path,
        )
        return
    import socket

    import uvicorn  # noqa: F401 - fail before any database is opened if it is missing

    # Bind before any migration or engine work.  A process which cannot own
    # the listener must not open the user's databases or publish lifecycle
    # state: otherwise a stale service and a manual restart can briefly run
    # two engines against one SQLite root.
    bind_host = (
        os.environ.get("SLM_DAEMON_HOST")
        or os.environ.get("SLM_HOST")
        or "127.0.0.1"
    )
    # M-01 / L-02 (3.7.9): binding beyond loopback exposes the write API to the
    # network, where the loopback trusted-actor bypass no longer protects it.
    # Warn loudly unless the operator has opted into credential enforcement.
    if bind_host not in ("127.0.0.1", "::1", "localhost") and \
            os.environ.get("SLM_REQUIRE_CREDENTIALS") != "1":
        logger.warning(
            "SLM daemon binding to %s (non-loopback): the write API is "
            "reachable from the network but SLM_REQUIRE_CREDENTIALS is not set "
            "and API-key auth may be off. A remote caller could write without "
            "credentials. Set SLM_REQUIRE_CREDENTIALS=1 and configure an API "
            "key before exposing this instance. "
            "NOTE (issue #90): SLM 3.8.4 fixes IPv4-mapped loopback address "
            "normalization — if curl/dashboard writes fail with 403 from a "
            "container, upgrade to 3.8.4. Immediate workaround: set "
            "SLM_DAEMON_HOST=127.0.0.1 (IPv4 only) or configure an API key.",
            bind_host,
        )
    listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    # This handles a just-closed connection in TIME_WAIT.  It is safe only
    # with the active-listener probe immediately below; without that guard,
    # macOS can permit a second SO_REUSEADDR listener on the same port.
    listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
            probe.settimeout(0.5)
            if probe.connect_ex(("127.0.0.1", port)) == 0:
                raise OSError("an active daemon listener already owns the port")
        listener.bind((bind_host, port))
        listener.listen(socket.SOMAXCONN)
    except OSError as exc:
        listener.close()
        instance_lock.release()
        logger.error(
            "SLM daemon will not start: %s:%d is already unavailable (%s)",
            bind_host, port, exc,
        )
        return
    # Port 0 asks the kernel for an ephemeral listener. Resolve it before
    # publishing identity or building the app's MCP origin and callback URL;
    # those require the actual port even while the descriptor is "starting".
    port = listener.getsockname()[1]
    # The lifespan uses this port for its identity and health payload too.
    os.environ["SLM_DAEMON_PORT"] = str(port)

    # v3.4.23: rotate oversized logs before anything else so both the CLI
    # path (`slm serve`) and the LaunchAgent path (__main__) are covered.
    try:
        rotate_oversized_logs()
    except Exception:
        pass  # never block startup on log housekeeping

    from superlocalmemory.server.routes.helpers import SLM_VERSION

    _publish_process_descriptor(port, SLM_VERSION, "starting")
    _start_record_guardian()
    try:
        _serve_owned(port, bind_host, listener, instance_lock)
    finally:
        # Whatever happens after the record is published (including a failure
        # before the server runs), stop the guardian, clear the record and
        # let go of the data folder. Each step is safe to repeat.
        listener.close()
        _stop_record_guardian()
        _cleanup_process_descriptor(_ACTIVE_DAEMON_DESCRIPTOR)
        instance_lock.release()
        clear_daemon_process()


def _serve_owned(port: int, bind_host: str, listener, instance_lock) -> None:
    """Run the daemon once this process owns the data folder and the port."""
    global _start_time
    import uvicorn

    # From here this process is the daemon: it alone runs the managed text model
    # (core/process_role.py), and it says so before any engine is built.
    mark_daemon_process()
    _start_time = time.monotonic()

    try:
        from superlocalmemory.migrations.v3_4_25_to_v3_4_26 import (
            is_ready as _is_ready,
        )
        from superlocalmemory.migrations.v3_4_25_to_v3_4_26 import (
            migrate as _migrate,
        )
        _data = canonical_data_root()
        if not _is_ready(_data):
            _migrate(_data)
    except Exception as exc:
        import logging as _logging
        _logging.getLogger(__name__).warning(
            "v3.4.26 migration on daemon start failed: %s", exc,
        )

    # v3.4.7: Start memory watchdog to prevent runaway workers
    _start_memory_watchdog()

    # v3.4.32: Continuous pending-queue materializer with recall priority.
    _start_pending_materializer()

    log_dir = state_path("logs")
    log_dir.mkdir(parents=True, exist_ok=True)

    from superlocalmemory.server.forwarded_guard import uvicorn_proxy_options
    from superlocalmemory.server.remote_listener import (
        REFUSAL_TEMPLATE,
        bind_socket,
        make_servers,
        serve_pair,
        try_load_config,
    )

    remote, remote_error = try_load_config(main_port=port)
    remote_sock = None
    if remote_error is not None:
        logger.error(REFUSAL_TEMPLATE.format(reason=str(remote_error)))
    elif remote is not None:
        try:
            remote_sock = bind_socket(remote.host, remote.port)
        except OSError as exc:
            logger.error(REFUSAL_TEMPLATE.format(
                reason=f"{remote.host}:{remote.port} cannot be opened ({exc})."))
    if remote_sock is None:
        config = uvicorn.Config(
            app="superlocalmemory.server.unified_daemon:create_app",
            factory=True,
            host=bind_host,
            port=port,
            log_level="warning",
            timeout_graceful_shutdown=10,
            **uvicorn_proxy_options(),
        )
        server = uvicorn.Server(config)
        try:
            server.run(sockets=[listener])
        finally:
            listener.close()
            _cleanup_process_descriptor(_ACTIVE_DAEMON_DESCRIPTOR)
            instance_lock.release()
        return

    # Remote access on: one application, two listeners, one lifespan (owned by
    # the main listener). The remote listener stops before the app shuts down.
    from uvicorn._compat import asyncio_run

    main_config = uvicorn.Config(
        create_app(), host=bind_host, port=port, log_level="warning",
        timeout_graceful_shutdown=10, **uvicorn_proxy_options(),
    )
    main_srv, remote_srv = make_servers(main_config.app, main_config, remote)
    logger.warning("Remote access listening on https://%s:%d (TLS; /mcp and /health only)",
                   remote.host, remote.port)
    try:
        asyncio_run(serve_pair(main_srv, [listener], remote_srv, [remote_sock]),
                    loop_factory=main_config.get_loop_factory())
    finally:
        listener.close()
        remote_sock.close()
        _cleanup_process_descriptor(_ACTIVE_DAEMON_DESCRIPTOR)
        instance_lock.release()


# ---------------------------------------------------------------------------
# v3.4.23 — Startup log rotation
# ---------------------------------------------------------------------------
# The LaunchAgent plist redirects stdout/stderr to daemon.log and
# daemon-error.log. Those files are managed by launchd, not Python, so
# Python's RotatingFileHandler cannot prune them. If any bug ever writes
# large amounts of data to stderr (the v3.4.22 logger-format bug produced
# ~30 KB per startup and the file grew to 69 MB), end users end up with a
# disk-eating log they never knew existed.
#
# rotate_oversized_logs() is a belt-and-suspenders guard: every time the
# daemon starts, if either log exceeds MAX_LOG_BYTES we rename the current
# file to ".1" (keeping one rotated copy) and truncate the original so
# launchd's open file descriptor keeps working. This is cheap, stateless,
# and independent of whatever caused the overflow.
# ---------------------------------------------------------------------------

_MAX_LOG_BYTES = 10 * 1024 * 1024  # 10 MB


def rotate_oversized_logs(log_dir: Optional[Path] = None,
                          max_bytes: int = _MAX_LOG_BYTES) -> None:
    """Rotate daemon.log and daemon-error.log at startup if oversized.

    Keeps one rotated copy (.1). Safe under concurrent start attempts:
    rename is atomic on POSIX, and truncation is idempotent.
    """
    log_dir = log_dir or state_path("logs")
    try:
        log_dir.mkdir(parents=True, exist_ok=True)
    except Exception:
        return
    for name in ("daemon.log", "daemon-error.log", "daemon.json.log"):
        path = log_dir / name
        try:
            if not path.exists() or path.stat().st_size <= max_bytes:
                continue
            rotated = log_dir / f"{name}.1"
            try:
                if rotated.exists():
                    rotated.unlink()
            except Exception:
                pass
            try:
                path.rename(rotated)
            except Exception:
                # If rename fails (e.g., file is the open stderr fd under
                # launchd), fall back to truncation so we at least reclaim
                # disk without breaking the redirect.
                try:
                    with open(path, "w", encoding="utf-8"):
                        pass
                except Exception:
                    pass
                continue
            # Re-create the original path as empty so launchd's redirect
            # keeps appending to a fresh file.
            try:
                path.touch()
            except Exception:
                pass
        except Exception:
            # Log rotation must never prevent daemon startup.
            continue


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

def _cli_main(argv: list[str]) -> None:
    """Start the daemon from the command line (``--start [--port=N]``)."""
    # Rotate first, then configure logging, so the first log line lands in a
    # freshly-sized file.
    rotate_oversized_logs()
    logging.basicConfig(level=_root_log_level(), format="%(asctime)s %(message)s")
    # v3.6.9 (#33): honour SLM_DAEMON_PORT env so operators can configure the
    # port without changing the launch command. --port= arg takes precedence.
    port = int(os.environ.get("SLM_DAEMON_PORT", "") or _DEFAULT_PORT)
    for arg in argv:
        if arg.startswith("--port="):
            port = int(arg.split("=")[1])
    if "--start" in argv:
        from superlocalmemory.server import launchd_priority

        if launchd_priority.reload_if_throttled():
            return
        start_server(port=port)
    else:
        print("Usage: python -m superlocalmemory.server.unified_daemon --start [--port=8765]")


if __name__ == "__main__":
    # ``python -m`` loads this file as ``__main__``, and uvicorn later imports
    # ``superlocalmemory.server.unified_daemon`` for the app: two copies of the
    # module, each with its own record descriptor. Run everything through the
    # importable module so the lifespan and the record guardian share one copy.
    import importlib

    importlib.import_module("superlocalmemory.server.unified_daemon")._cli_main(sys.argv)
