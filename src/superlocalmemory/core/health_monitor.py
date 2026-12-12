# Copyright (c) 2026 Varun Pratap Bhardwaj / Qualixar
# Licensed under AGPL-3.0-or-later - see LICENSE file
# Part of SuperLocalMemory V3 | https://qualixar.com | https://varunpratap.com

"""Enterprise-grade health monitoring for the SLM Unified Daemon.

Monitors:
  - Global memory budget (kill heaviest worker if over limit; the picture
    worker is exempt while under its own cap)
  - Worker heartbeat (kill unresponsive workers after 60s)
  - Structured JSON logging (daemon.json.log alongside text logs)
  - Extensible health check registry (Phase C/D/E add checks)

Part of Qualixar | Author: Varun Pratap Bhardwaj
License: AGPL-3.0-or-later
"""

from __future__ import annotations

import json
import logging
import os
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

from superlocalmemory.infra import proc_memory, worker_roles
from superlocalmemory.infra.data_root import state_path

logger = logging.getLogger("superlocalmemory.health_monitor")

#: What memory pressure releases, least harm first: the picture worker serves only
#: pictures and documents; without the reranker, recall keeps its fusion order.
#: The embedder is never released here (it pauses itself, ``core.embedding_memory``).
#: Workers are matched by ROLE (the marker set at spawn, ``infra.worker_roles``), never by a
#: substring of a truncated command line.
_PRESSURE_RELEASE_ORDER = worker_roles.PRESSURE_RELEASE_ORDER
#: Seconds a released worker gets to exit before it is killed (routing only).
_STOP_GRACE_S = 3.0

# Try psutil — graceful fallback if not available
try:
    import psutil
    PSUTIL_AVAILABLE = True
except ImportError:
    PSUTIL_AVAILABLE = False
    logger.info("psutil not available — health monitoring limited")


def _exited_within(proc, seconds: float) -> bool:
    """Whether ``proc`` is over, without collecting its exit status.

    ``psutil.Process.wait`` on a child of ours reaps it, and the owner's ``Popen`` then
    reports exit code 0: the background worker's supervisor counted every deliberate
    memory release as a crash, five of which open its breaker for half an hour.
    """
    deadline = time.monotonic() + seconds
    while True:
        try:
            if not proc.is_running() or proc.status() == psutil.STATUS_ZOMBIE:
                return True
        except psutil.NoSuchProcess:
            return True
        if time.monotonic() >= deadline:
            return False
        time.sleep(0.05)


def stop_process(pid: int, grace_s: float = _STOP_GRACE_S) -> bool:
    """Ask a worker to exit, and kill it if it has not within ``grace_s``."""
    try:
        proc = psutil.Process(pid)
        proc.terminate()
        if not _exited_within(proc, grace_s):
            proc.kill()
            return _exited_within(proc, grace_s)
        return True
    except psutil.NoSuchProcess:
        return False
    except psutil.AccessDenied:
        logger.warning("could not stop worker PID %d: access denied", pid)
        return False


# ---------------------------------------------------------------------------
# Health Check Registry (extensible by other phases)
# ---------------------------------------------------------------------------

_HEALTH_CHECKS: list[Callable[[], dict]] = []


def register_health_check(check_fn: Callable[[], dict]) -> None:
    """Register a health check function. Returns dict with name, status, detail."""
    _HEALTH_CHECKS.append(check_fn)


def run_all_health_checks() -> list[dict]:
    """Run all registered health checks. Returns list of results."""
    results = []
    for check_fn in _HEALTH_CHECKS:
        try:
            results.append(check_fn())
        except Exception as e:
            results.append({
                "name": getattr(check_fn, '__name__', 'unknown'),
                "status": "error",
                "detail": str(e),
            })
    return results


# ---------------------------------------------------------------------------
# Structured JSON Logger (additive — does NOT replace text logs)
# ---------------------------------------------------------------------------

_json_logger: logging.Logger | None = None


def setup_structured_logging(log_dir: Path | None = None) -> None:
    """Set up JSON structured logging alongside existing text logs.

    Creates a separate daemon.json.log file with RotatingFileHandler.
    Text logs continue working unchanged.
    """
    global _json_logger

    log_dir = log_dir or state_path("logs")
    log_dir.mkdir(parents=True, exist_ok=True)
    json_log_path = log_dir / "daemon.json.log"

    _json_logger = logging.getLogger("superlocalmemory.structured")
    _json_logger.setLevel(logging.INFO)
    _json_logger.propagate = False  # Don't send to text handler

    from logging.handlers import RotatingFileHandler
    handler = RotatingFileHandler(
        str(json_log_path), maxBytes=10 * 1024 * 1024, backupCount=5,
    )
    handler.setFormatter(logging.Formatter("%(message)s"))
    _json_logger.addHandler(handler)


def _diagnostics():
    """This store's diagnostics settings, or None when they cannot be read (then everything is logged)."""
    try:
        from superlocalmemory.core.config import load_diagnostics_config

        return load_diagnostics_config()
    except Exception:  # noqa: BLE001 - bookkeeping settings must never stop the monitor
        return None


def log_structured(**fields) -> None:
    """Emit a structured JSON log entry.

    Always includes: timestamp, level. Caller provides the rest.
    Example fields: worker_pid, memory_rss_mb, operation, latency_ms, message.

    At ``diagnostics.level=standard`` entries below WARNING are dropped, except one the caller has
    already decided to write (``_gated=True``: the health line, see ``log_policy.HealthLineGate``).
    ``full`` writes everything, as 4.2.36 did.
    """
    if _json_logger is None:
        return
    gated = fields.pop("_gated", False)
    level = fields.pop("level", "info")
    if not gated:
        cfg = _diagnostics()
        if cfg is not None:
            from superlocalmemory.infra import log_policy

            if not log_policy.structured_entry_passes(level, cfg):
                return
    entry = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "level": level,
        **fields,
    }
    try:
        _json_logger.info(json.dumps(entry, default=str))
    except Exception:
        pass


# ---------------------------------------------------------------------------
# Health Monitor Thread
# ---------------------------------------------------------------------------

class HealthMonitor:
    """Background thread monitoring worker health, RSS budget, heartbeats.

    Self-healing: if the monitor itself crashes, it logs and retries
    with exponential backoff (max 5 min sleep).
    """

    # SLM worker command-line identifiers for child process filtering
    _WORKER_IDENTIFIERS = (
        "superlocalmemory.core.embedding_worker",
        "superlocalmemory.core.reranker_worker",
        "superlocalmemory.core.recall_worker",
        # Image-and-text worker: counted in the budget, never load-bearing for text
        # recall, so it is a normal kill candidate and restarts lazily.
        "multimodal_worker",
    )
    # Workers that are LOAD-BEARING for recall quality — never kill these
    # first; prefer killing the reranker (gracefully degrades) or GC instead.
    _EMBEDDING_IDENTIFIER = "superlocalmemory.core.embedding_worker"

    def __init__(
        self,
        global_rss_budget_mb: int = 0,
        heartbeat_timeout_sec: int = 60,
        check_interval_sec: int = 15,
        enable_structured_logging: bool = True,
    ):
        # Compute RAM-scaled default when 0 is passed (or when the caller
        # explicitly passes 0 meaning "auto"). Floor at 2500 so low-RAM boxes
        # keep the old conservative behaviour.
        if global_rss_budget_mb <= 0:
            if PSUTIL_AVAILABLE:
                phys_mb = psutil.virtual_memory().total // (1024 * 1024)
                global_rss_budget_mb = max(2500, int(phys_mb * 0.40))
            else:
                global_rss_budget_mb = 8000  # safe fallback when psutil absent
        self._budget_mb = global_rss_budget_mb
        self._heartbeat_timeout = heartbeat_timeout_sec
        self._interval = check_interval_sec
        self._enable_logging = enable_structured_logging
        self._thread: threading.Thread | None = None
        self._stop_event = threading.Event()
        self._consecutive_failures = 0

    def start(self) -> None:
        """Start the health monitor in a daemon thread."""
        if not PSUTIL_AVAILABLE:
            logger.warning("Health monitor disabled: psutil not installed")
            return

        if self._enable_logging:
            setup_structured_logging()

        self._thread = threading.Thread(
            target=self._run_loop, daemon=True, name="health-monitor",
        )
        self._thread.start()
        logger.info("Health monitor started (budget=%dMB, heartbeat=%ds)",
                     self._budget_mb, self._heartbeat_timeout)

        # Register built-in health checks
        register_health_check(self._check_daemon_health)
        register_health_check(self._check_worker_health)
        register_health_check(self._check_memory_budget)

    def stop(self) -> None:
        self._stop_event.set()

    def _run_loop(self) -> None:
        """Main monitoring loop with self-healing."""
        while not self._stop_event.is_set():
            try:
                self._check_once()
                self._consecutive_failures = 0
            except Exception as exc:
                self._consecutive_failures += 1
                backoff = min(300, 30 * self._consecutive_failures)
                logger.error("Health check failed (%d consecutive): %s. Backoff %ds.",
                             self._consecutive_failures, exc, backoff)
                log_structured(
                    level="error", operation="health_check",
                    message=f"Health check failed: {exc}",
                    consecutive_failures=self._consecutive_failures,
                )
                self._stop_event.wait(backoff)
                continue

            self._stop_event.wait(self._interval)

    def _scan_workers(self, proc) -> list[dict]:
        """The SLM worker children of ``proc`` (not adapters or other children) and what each holds.

        ``rss_mb`` is the physical footprint on macOS, where RSS under-reports (see
        ``infra.proc_memory``); the key keeps its old name for the log schema.
        """
        slm_workers = []
        for child in proc.children(recursive=True):
            try:
                cmdline = " ".join(child.cmdline()).lower()
                role = worker_roles.role_of(child, cmdline)  # the FULL command line, never a cut one
                if role is not None or any(ident in cmdline for ident in self._WORKER_IDENTIFIERS):
                    slm_workers.append({
                        "pid": child.pid,
                        "rss_mb": round(proc_memory.process_memory_mb(child.pid), 1),
                        "role": role,
                        "cmdline": cmdline[:200],  # for logs only: nothing decides on it
                    })
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                continue
        return slm_workers

    def _budgeted(self, slm_workers: list[dict]) -> list[dict]:
        """The workers the global budget counts and may kill.

        The picture worker is policed by its own cap (its client and the daemon's
        memory watchdog stop it above ``media_models.watchdog_limit_mb``), and it
        is usually the largest process by far. While it is at or under that cap it
        is left out of the global total, so the budget never kills a picture worker
        that is behaving; above its cap, or with no cap (0), it counts and can be
        killed like any other non-embedder.
        """
        from superlocalmemory.runtimes import media_models

        cap_mb = media_models.watchdog_limit_mb(media_models.DEFAULT_RSS_LIMIT_MB)
        return [
            w for w in slm_workers
            if not (worker_roles.role_of_entry(w) == worker_roles.PICTURE and 0 < cap_mb and w["rss_mb"] <= cap_mb)
        ]

    def _enforce_budget(self, total_rss_mb: float, counted: list[dict]) -> None:
        """Over budget: kill one worker. Spare the embedding worker (load-bearing for
        recall quality); kill the largest other worker first (the reranker degrades
        gracefully) and fall back to the embedder only if it is the only one left."""
        if total_rss_mb <= self._budget_mb or not counted:
            return
        non_embedder = [
            w for w in counted
            if worker_roles.role_of_entry(w) != worker_roles.EMBEDDER
        ]
        candidate = (
            max(non_embedder, key=lambda w: w["rss_mb"])
            if non_embedder
            else max(counted, key=lambda w: w["rss_mb"])
        )
        logger.warning(
            "RSS budget exceeded (%.0fMB > %dMB). Killing worker PID %d (%.0fMB)",
            total_rss_mb, self._budget_mb, candidate["pid"], candidate["rss_mb"],
        )
        log_structured(
            level="warning",
            operation="rss_budget_kill",
            killed_pid=candidate["pid"],
            killed_rss_mb=candidate["rss_mb"],
            total_rss_mb=round(total_rss_mb, 1),
            spared_embedder=bool(non_embedder),
        )
        stop_process(candidate["pid"])

    def _relieve_pressure(self, slm_workers: list[dict], reading=None) -> dict | None:
        """The machine is short of memory: release one loaded model per check, least
        harm first, whatever SLM's own budget says (a laptop that hangs is the failure
        this exists for). Returns the worker released, or None."""
        from superlocalmemory.infra import memory_pressure

        reading = reading if reading is not None else memory_pressure.reading()
        if not reading.pressed:
            return None
        for role in _PRESSURE_RELEASE_ORDER:
            target = next((w for w in slm_workers if worker_roles.role_of_entry(w) == role), None)
            if target is None:
                continue
            logger.warning("Memory pressure (%s): releasing worker PID %d (%.0f MB)",
                           reading.reason, target["pid"], target["rss_mb"])
            log_structured(level="warning", operation="memory_pressure_release",
                           released_pid=target["pid"], released_mb=target["rss_mb"],
                           reason=reading.reason, available_mb=reading.available_mb,
                           kernel_level=reading.kernel_level)
            stop_process(target["pid"])
            try:  # hold the reranker's re-arm until the machine has stayed calm (no flapping)
                from superlocalmemory.retrieval import reranker

                reranker.note_pressure_release()
            except Exception:  # noqa: BLE001 - never let bookkeeping stop a release
                logger.debug("could not note the pressure release", exc_info=True)
            return target
        return None

    def _health_line_due(self, daemon_rss_mb: float, total_rss_mb: float, workers: list[dict]) -> bool:
        """Whether this check's health line is written (``log_policy.HealthLineGate``)."""
        cfg = _diagnostics()
        if cfg is None:
            return True
        gate = getattr(self, "_health_gate", None)
        if gate is None or getattr(self, "_health_gate_mode", None) != cfg.log_health_line:
            from superlocalmemory.infra import log_policy

            gate = self._health_gate = log_policy.HealthLineGate(cfg)
            self._health_gate_mode = cfg.log_health_line
        return gate.should_emit(memory_rss_mb=daemon_rss_mb, total_rss_mb=total_rss_mb,
                                worker_pids=[w["pid"] for w in workers])

    def _housekeeping(self) -> None:
        """About once an hour: quiet the HTTP client libraries and enforce the log-size cap."""
        self._checks_run = getattr(self, "_checks_run", 0) + 1
        if self._checks_run != 1 and self._checks_run % 240:
            return
        try:
            from superlocalmemory.infra import log_policy

            cfg = _diagnostics()
            if cfg is not None:
                log_policy.apply_third_party_levels(cfg)
                log_policy.enforce_log_cap(state_path("logs"), cfg)
        except Exception:  # noqa: BLE001 - housekeeping must never stop a health check
            logger.debug("log housekeeping failed", exc_info=True)

    def _check_once(self) -> None:
        """Single health check cycle."""
        proc = psutil.Process(os.getpid())
        daemon_rss_mb = proc_memory.process_memory_mb(os.getpid())

        slm_workers = self._scan_workers(proc)
        counted = self._budgeted(slm_workers)
        total_rss_mb = daemon_rss_mb + sum(w["rss_mb"] for w in counted)

        # Structured log entry: at ``standard`` only when something changed (plus a slow heartbeat)
        if self._health_line_due(daemon_rss_mb, total_rss_mb, slm_workers):
            log_structured(
                level="info",
                operation="health_check",
                memory_rss_mb=round(daemon_rss_mb, 1),
                total_rss_mb=round(total_rss_mb, 1),
                worker_count=len(slm_workers),
                workers=slm_workers,
                budget_mb=self._budget_mb,
                _gated=True,
            )
        self._housekeeping()

        self._enforce_budget(total_rss_mb, counted)
        self._relieve_pressure(slm_workers)

        # Heartbeat checks delegated to WorkerPool (Phase B wiring)
        # WorkerPool tracks last_heartbeat per worker. HealthMonitor
        # reads it here. Actual heartbeat protocol is in worker_pool.py.
        try:
            from superlocalmemory.core.worker_pool import WorkerPool
            pool = WorkerPool.shared()
            last_hb = getattr(pool, '_last_heartbeat', {})
            now = time.monotonic()
            for wpid, last_time in list(last_hb.items()):
                if now - last_time > self._heartbeat_timeout:
                    logger.warning("Worker PID %d unresponsive (no heartbeat for %ds). Killing.",
                                   wpid, int(now - last_time))
                    log_structured(
                        level="warning",
                        operation="heartbeat_kill",
                        worker_pid=wpid,
                        seconds_since_heartbeat=round(now - last_time),
                    )
                    try:
                        psutil.Process(wpid).terminate()
                    except psutil.NoSuchProcess:
                        pass
                    del last_hb[wpid]
        except Exception:
            pass  # WorkerPool not initialized yet — fine

    # -- Built-in health checks for registry --

    def _check_daemon_health(self) -> dict:
        if not PSUTIL_AVAILABLE:
            return {"name": "daemon", "status": "unknown", "detail": "psutil unavailable"}
        rss_mb = proc_memory.process_memory_mb(os.getpid())
        return {
            "name": "daemon",
            "status": "ok" if rss_mb < 500 else "warning",
            "detail": f"PID {os.getpid()}, RSS {rss_mb:.0f}MB",
        }

    def _check_worker_health(self) -> dict:
        try:
            from superlocalmemory.core.worker_pool import WorkerPool
            pool = WorkerPool.shared()
            wpid = pool.worker_pid
            if wpid:
                return {"name": "workers", "status": "ok", "detail": f"Worker PID {wpid}"}
            return {"name": "workers", "status": "warning", "detail": "No active worker"}
        except Exception as e:
            return {"name": "workers", "status": "error", "detail": str(e)}

    def _check_memory_budget(self) -> dict:
        if not PSUTIL_AVAILABLE:
            return {"name": "memory", "status": "unknown", "detail": "psutil unavailable"}
        total_mb = proc_memory.tree_memory_mb(os.getpid())
        status = "ok" if total_mb < self._budget_mb else "critical"
        return {
            "name": "memory",
            "status": status,
            "detail": f"{total_mb:.0f}MB / {self._budget_mb}MB budget",
        }
