# Copyright (c) 2026 Varun Pratap Bhardwaj / Qualixar
# Licensed under AGPL-3.0-or-later - see LICENSE file
"""The background worker: one supervised, low-priority child process for work that is not a live request.

The child computes with the store opened READ-ONLY; the daemon stays the only writer. Public API:

* :func:`start` (daemon start-up) picks the host from ``background.process``: the supervised worker
  process, or a thread inside the daemon running the same functions. :func:`stop` ends it.
* :func:`submit` queues a job on whichever host runs; :func:`try_submit` does so only when the worker
  PROCESS is ready, for callers that have a 4.2.36 fallback of their own.
* :func:`status` is what ``slm doctor`` and the dashboard show.

Everything is imported inside the functions: importing this package costs nothing.
"""

from __future__ import annotations

import logging
import threading
from collections.abc import Callable
from concurrent.futures import Future
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

_LOCK = threading.RLock()
_HOST: Any = None


def _base_dir(db: Any, config: Any) -> Path | None:
    for candidate in (getattr(config, "base_dir", None), getattr(db, "db_path", None) and Path(db.db_path).parent):
        if candidate:
            return Path(candidate)
    return None


def start(db: Any, config: Any = None) -> Any:
    """Start the host for ``db`` and return it (a ``Supervisor`` or a ``ThreadHost``). Idempotent.

    ``config`` is a ``BackgroundConfig``; anything else (the daemon's ``SLMConfig``, ``None``) means
    "read it from this store's config.json and the environment".
    """
    global _HOST
    with _LOCK:
        if _HOST is not None:
            return _HOST
        from superlocalmemory.core.config import BackgroundConfig, load_background_config

        settings = config if isinstance(config, BackgroundConfig) else load_background_config(_base_dir(db, config))
        lanes = None
        db_path = getattr(db, "db_path", None)
        if db_path:
            from superlocalmemory.storage.write_lanes import WriteLanes

            lanes = WriteLanes(db_path)
        if settings.process:
            from superlocalmemory.core.bgworker.supervisor import Supervisor

            log_dir = Path(db_path).parent / "logs" if db_path else None
            _HOST = Supervisor(db, settings, lanes=lanes, log_dir=log_dir).start()
        else:
            from superlocalmemory.core.bgworker.thread_host import ThreadHost

            _HOST = ThreadHost(db, settings, lanes=lanes).start()
        return _HOST


def stop() -> None:
    """Stop the host (drain, then kill). Safe to call when nothing was started."""
    global _HOST
    with _LOCK:
        host, _HOST = _HOST, None
    if host is not None:
        host.stop()


def status() -> dict[str, Any]:
    """The host's state, queue, per-family cost and the lane-2 writer's counters."""
    host = _HOST
    if host is None:
        return {"host": "none", "state": "STOPPED", "reason": "not started", "queue": 0, "families": {}}
    return host.status()


def submit(family: str, args: dict[str, Any], **kw: Any) -> Future:
    """Queue a job on the running host. Raises ``BackgroundUnavailable`` when nothing can take it."""
    host = _HOST
    if host is None:
        from superlocalmemory.core.bgworker.supervisor import BackgroundUnavailable

        raise BackgroundUnavailable("the background worker is not started")
    return host.submit(family, args, **kw)


def try_submit(family: str, args: dict[str, Any], **kw: Any) -> Future | None:
    """Like :func:`submit`, but only when the worker PROCESS is READY and the family is on; else ``None``."""
    host = _HOST
    if host is None:
        return None
    from superlocalmemory.core.bgworker.supervisor import BackgroundUnavailable, State, Supervisor

    if not isinstance(host, Supervisor) or host.state is not State.READY:
        return None
    try:
        return host.submit(family, args, **kw)
    except BackgroundUnavailable:
        return None


def run_or_here(family: str, args: dict[str, Any], *, key: str, here: Callable[[], Any], wait_s: float,
                still_running: Any = None) -> Any:
    """``family`` in the worker process when it can take it, else ``here()`` on this thread.

    A worker that fails the job falls back to ``here``. One that is still working after ``wait_s`` does not:
    a second computation beside it would only double the load, so ``still_running`` is returned and the
    result is applied when the worker finishes.
    """
    future = try_submit(family, args, key=key)
    if future is not None:
        try:
            result = future.result(timeout=wait_s)
            if result is not None:
                return result
        except TimeoutError:
            logger.warning("%s did not finish in %.0f s; it will be applied when done", family, wait_s)
            return still_running
        except Exception as exc:  # noqa: BLE001 - the same computation runs here
            logger.info("background worker could not run %s (%s); running it here", family, exc)
    return here()
