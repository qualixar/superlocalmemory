# Copyright (c) 2026 Varun Pratap Bhardwaj / Qualixar
# Licensed under AGPL-3.0-or-later - see LICENSE file
"""The ``slm doctor`` row for the background worker (4.2.37).

Asks a daemon that is already running; it never starts one. A worker that keeps crashing, is waiting to be
restarted or has stopped answering is a WARN with the reason: background jobs falling behind must be visible.
"""

from __future__ import annotations

_TROUBLE = ("broken", "backoff", "degraded")
FIX = "Run `slm restart`; if it comes back, read logs/bgworker.log in your SuperLocalMemory folder"


def background_finding(status: dict) -> tuple[str, str, str]:
    """``(status, detail, fix)`` for one answer of ``/api/background/status``."""
    state = str(status.get("state") or "unknown")
    if status.get("host") == "thread":
        return "PASS", "background jobs run inside SuperLocalMemory (no separate worker)", ""
    parts = [f"worker {state}"]
    if status.get("reason"):
        parts.append(str(status["reason"]))
    if status.get("queue"):
        parts.append(f"{status['queue']} waiting")
    if state in _TROUBLE:
        if status.get("last_error"):
            parts.append(str(status["last_error"])[:120])
        return "WARN", ", ".join(parts), FIX
    return "PASS", ", ".join(parts), ""


def _fetch() -> dict | None:
    from superlocalmemory.cli import daemon

    if not daemon.is_daemon_running():
        return None
    answer = daemon.daemon_request("GET", "/api/background/status", timeout_seconds=5, start_wait_seconds=0)
    status = (answer or {}).get("background")
    return status if isinstance(status, dict) else None


def current_finding() -> tuple[str, str, str] | None:
    """The row to show, or ``None`` when there is no running daemon to ask."""
    status = _fetch()
    return background_finding(status) if status else None


__all__ = ["FIX", "background_finding", "current_finding"]
