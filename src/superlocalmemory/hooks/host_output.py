# Copyright (c) 2026 Varun Pratap Bhardwaj / Qualixar
# Licensed under AGPL-3.0-or-later - see LICENSE file
"""Getting a hook's text to the agent in apps that drop what Claude Code accepts (4.2.47).

Each app reads a hook's output its own way, and text it does not read is lost without an
error: the hook exits 0 and the agent never sees a word. Two cases are handled here.

* **Copilot, VS Code** read only JSON from a session start. ``slm hook open`` is the session
  start in that shape.
* **Grok** runs this plugin's Claude Code hooks but discards what a session start or a message
  hook returns; it does deliver ``additionalContext`` from a tool hook. Under Grok that text is
  held and handed over once, at the conversation's next tool call.
"""

from __future__ import annotations

import contextlib
import hashlib
import io
import json
import os
import time
from collections.abc import Callable, Mapping
from pathlib import Path

#: Held text older than this belongs to a turn that is over.
HELD_S = 1800
HELD_CHARS = 9000
_HOLD = frozenset({"mandate", "start", "auto_recall", "topic_shift"})
_DELIVER = {"cue": "PreToolUse", "before_web": "PreToolUse", "post_tool_outcome": "PostToolUse"}


def printed(run: Callable[[], object]) -> str:
    """What ``run`` writes to stdout; a hook's own ``sys.exit`` ends only the hook."""
    out = io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.suppress(SystemExit):
        run()
    return out.getvalue()


def context_of(text: str) -> str:
    """The words for the agent in a hook's output, plain or JSON."""
    text = text.strip()
    if not text.startswith("{"):
        return text
    try:
        said = json.loads(text).get("hookSpecificOutput") or {}
        return str(said.get("additionalContext") or "").strip()
    except (ValueError, AttributeError):
        return ""


def as_session_start(text: str) -> str:
    """A session start as JSON: the nested field (VS Code, Claude) and the flat one (Copilot)."""
    if not text.strip():
        return "{}"
    return json.dumps({"additionalContext": text, "hookSpecificOutput": {
        "hookEventName": "SessionStart", "additionalContext": text}})


# ---- Grok ------------------------------------------------------------------

def is_grok() -> bool:
    return bool(os.environ.get("GROK_WORKSPACE_ROOT") or os.environ.get("GROK_SESSION_ID"))


def _held(session_id: str) -> Path:
    from superlocalmemory.hooks._outcome_common import session_state_dir

    return session_state_dir() / f"held-{hashlib.sha256(session_id.encode()).hexdigest()[:24]}"


def _hold(session_id: str, text: str) -> None:
    """Add to what this conversation is owed. Hooks of one event run in order in Grok."""
    path = _held(session_id)
    before = _peek(path)
    if text in before:
        return
    fd = os.open(path, os.O_CREAT | os.O_WRONLY | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as out:
        out.write(f"{before}\n\n{text}".strip()[-HELD_CHARS:])


def _peek(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8") if time.time() - path.stat().st_mtime < HELD_S else ""
    except (OSError, UnicodeError):
        return ""


def for_grok(action: str, payload: Mapping, run: Callable[[], object]) -> str | None:
    """The hook's output for Grok, or None when ``action`` needs no change there."""
    session = str(payload.get("session_id") or "")
    if not session or (action not in _HOLD and action not in _DELIVER):
        return None
    text = printed(run)
    try:
        if action in _HOLD:
            words = context_of(text)
            if words:
                _hold(session, words)
            return "{}"
        said = json.loads(text) if text.strip().startswith("{") else {}
        inner = dict(said.get("hookSpecificOutput") or {})
        if inner.get("permissionDecision") == "deny":
            return text  # a refusal carries its own reason; what is held waits for the next call
        path = _held(session)
        owed = _peek(path)
        path.unlink(missing_ok=True)
        words = "\n\n".join(x for x in (owed, str(inner.get("additionalContext") or "")) if x)
        if not words:
            return text
        inner.update(hookEventName=str(payload.get("hook_event_name") or "") or _DELIVER[action],
                     additionalContext=words)
        return json.dumps({**said, "hookSpecificOutput": inner})
    except (OSError, ValueError, AttributeError):
        return text


__all__ = ["as_session_start", "context_of", "for_grok", "is_grok", "printed"]
