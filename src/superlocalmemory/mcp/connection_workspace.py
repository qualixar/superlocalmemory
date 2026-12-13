# Copyright (c) 2026 Varun Pratap Bhardwaj / Qualixar
# Licensed under AGPL-3.0-or-later - see LICENSE file
# Part of SuperLocalMemory V4 | https://qualixar.com | https://varunpratap.com

"""The profile one local MCP connection works in.

Each app that runs ``slm mcp`` (Claude Code, Codex, Antigravity, Hermes, a
bot) gets its own process, so a process-wide value is that one connection's.
It starts from ``SLM_PROFILE_ID`` when the app's MCP config sets it, and
``switch_profile`` changes it. Until either happens it is unset and the
connection follows the installation's active profile, as before 4.2.38.

While set, every tool call is pinned to it (the same per-request pin the
daemon gives an HTTP session): the local engine view, per-call routing and
every request to the daemon, which receives it as ``X-SLM-Workspace``. So one
app moving to another profile never moves the others.
"""

from __future__ import annotations

import os
import re
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar

ENV = "SLM_PROFILE_ID"
HEADER = "X-SLM-Workspace"

_lock = threading.Lock()
_STDIO_CALL: ContextVar[bool] = ContextVar("slm_stdio_call", default=False)
_chosen: str | None = None
_from_env_read = False


#: The rule ``server/routes/helpers.validate_profile_name`` applies; not
#: imported from there so ``slm mcp`` does not load the web server to start.
_NAME = re.compile(r"[A-Za-z0-9_-]+")


def _valid(profile_id: str) -> bool:
    return bool(_NAME.fullmatch(profile_id or ""))


def current() -> str | None:
    """This connection's profile, or None when it follows the installation's."""
    global _chosen, _from_env_read
    with _lock:
        if not _from_env_read:
            _from_env_read = True
            named = (os.environ.get(ENV) or "").strip()
            if named and _chosen is None and _valid(named):
                _chosen = named
        return _chosen


def choose(profile_id: str) -> None:
    """Move this connection (only) to ``profile_id``; the caller checked it exists."""
    global _chosen, _from_env_read
    if not _valid(profile_id):
        raise ValueError(f"Invalid profile name: {profile_id!r}")
    with _lock:
        _chosen = profile_id
        _from_env_read = True


def reset() -> None:
    """Forget the choice (tests; a fresh connection reads the environment again)."""
    global _chosen, _from_env_read
    with _lock:
        _chosen = None
        _from_env_read = False


@contextmanager
def stdio_call() -> Iterator[None]:
    """Mark this call as coming from one app's stdio connection."""
    token = _STDIO_CALL.set(True)
    try:
        yield
    finally:
        _STDIO_CALL.reset(token)


def in_stdio_call() -> bool:
    """True inside a tool call made over this process's stdio connection."""
    return _STDIO_CALL.get()


@contextmanager
def pinned() -> Iterator[str | None]:
    """Pin this call to the connection's profile; a no-op while none is chosen."""
    profile_id = current()
    if profile_id is None:
        yield None
        return
    from superlocalmemory.server.caller_workspace import CallerWorkspace
    from superlocalmemory.server.profile_runtime import pin_request_workspace

    with pin_request_workspace(CallerWorkspace(profile_id, bound=True)):
        yield profile_id


def request_header() -> dict[str, str]:
    """The header a request to the daemon carries for the pinned profile."""
    from superlocalmemory.server.profile_runtime import current_request_pin

    pin = current_request_pin()
    if pin is not None and getattr(pin, "bound", False) and pin.profile_id:
        return {HEADER: str(pin.profile_id)}
    named = current()
    return {HEADER: named} if named else {}
