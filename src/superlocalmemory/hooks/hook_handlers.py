# Copyright (c) 2026 Varun Pratap Bhardwaj / Qualixar
# Licensed under AGPL-3.0-or-later - see LICENSE file
# Part of SuperLocalMemory V3 | https://qualixar.com | https://varunpratap.com

"""Claude Code hook handlers — minimal-dependency, cross-platform.

Handlers use Python stdlib plus the stdlib-only canonical data-root resolver.
Called via: ``slm hook <start|gate|init-done|checkpoint|stop>``.

The main() entry point in cli/main.py has a fast path that dispatches here
BEFORE argparse or any heavy imports.

Part of Qualixar | Author: Varun Pratap Bhardwaj
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request  # noqa: F401 - patched by callers and tests
from pathlib import Path  # noqa: F401 - kept for callers of this module

from superlocalmemory import __version__  # noqa: F401 - re-exported for callers
from superlocalmemory.hooks.hook_deadline import HookDeadline, Watchdog

# 4.1.22 end-to-end deadlines, each under the host's limit (Claude Code reads
# hook timeouts in seconds: SessionStart 15 s, Stop 10 s).
CLAUDE_START_DEADLINE_S = 12.0
CLAUDE_STOP_DEADLINE_S = 8.0

# ---------------------------------------------------------------------------
# Cross-platform temp paths
# ---------------------------------------------------------------------------
_TMP = tempfile.gettempdir()


def _root_namespace() -> str:
    """Return the same bounded root identity used by installed gate hooks."""
    from superlocalmemory.infra.data_root import canonical_data_root

    return hashlib.sha256(
        str(canonical_data_root()).encode("utf-8")
    ).hexdigest()[:16]


class _RootNamespacedTempPath(os.PathLike[str]):
    """A path-like value that follows environment root switches at use time."""

    def __init__(self, stem: str) -> None:
        self._stem = stem

    def __fspath__(self) -> str:
        return os.path.join(_TMP, f"{self._stem}-{_root_namespace()}")

    def __str__(self) -> str:
        return self.__fspath__()


_MARKER: str | os.PathLike[str] = _RootNamespacedTempPath(
    "slm-session-initialized"
)
_START_TIME: str | os.PathLike[str] = _RootNamespacedTempPath(
    "slm-session-start-time"
)
_ACTIVITY_LOG: str | os.PathLike[str] = _RootNamespacedTempPath(
    "slm-session-activity"
)
_LAST_CONSOLIDATION = None  # test-only override; runtime resolution is dynamic


def _last_consolidation_path() -> str:
    from superlocalmemory.infra.data_root import state_path

    return str(_LAST_CONSOLIDATION or state_path(".last-consolidation"))


_DEFAULT_DAEMON_PORT = 8765


def _daemon_url() -> str:
    """Resolve the daemon base URL, preferring the per-user port file.

    On a shared host each user runs their own daemon bound to a different
    port; the active port is written to ``~/.superlocalmemory/daemon.port``
    at startup. Reading it here keeps lifecycle hooks pointed at the
    caller's own daemon instead of a hard-coded ``8765`` that may belong to
    another user's instance. Falls back to the default port when the file is
    absent or unreadable. The imported root resolver is stdlib-only and does
    not initialize the engine.
    """
    port = _DEFAULT_DAEMON_PORT
    try:
        from superlocalmemory.infra.data_root import state_path

        port_file = state_path("daemon.port")
        with open(port_file, encoding="utf-8") as fh:
            port = int(fh.read().strip())
    except Exception:
        pass
    return f"http://127.0.0.1:{port}"


_DAEMON_URL = _daemon_url()


def _daemon_post(path: str, body: dict, timeout: float = 3.0) -> bool:
    """POST through the owned-daemon identity client. Returns success.

    v3.4.13: Hooks route through daemon HTTP instead of spawning subprocesses.
    This eliminates the memory blast from concurrent worker spawns.
    The client validates the descriptor and sends the private capability plus
    exact instance ID; hook payload fields are never treated as identity.
    """
    try:
        from superlocalmemory.cli.daemon import daemon_request

        # 4.1.22: the timeout is honoured (it was ignored: 30 s per call), and a
        # hook never waits out a daemon start — it is best effort by design.
        response = daemon_request(
            "POST", path, body,
            timeout_seconds=max(0.5, float(timeout)), start_wait_seconds=0,
        )
        return isinstance(response, dict) and bool(
            response.get("ok", True)
        )
    except Exception:
        return False


#: Hooks that recall on every prompt: ``auto_recall.on_every_prompt`` (4.1.25).
PER_PROMPT_ACTIONS = frozenset({
    "user_prompt_submit", "user_prompt_rehash", "auto_recall", "topic_shift", "codex-prompt",
})


#: Every hook that adds recalled memories to the agent's context, by its rules trigger. All of
#: them honour ``injection.enabled`` and ``auto_recall.enabled``; the session-start context goes
#: through ``slm session-context``, which checks the ``session_start`` trigger itself.
INJECTING_ACTIONS = {
    **{action: "every_prompt" for action in PER_PROMPT_ACTIONS},
    "before_web": "before_web",
    "cue": "cue",  # W3-8: honours injection.enabled and auto_recall.enabled
}


def _recall_switched_off(trigger: str) -> bool:
    try:
        from superlocalmemory.hooks import rules_engine

        return not rules_engine.load().should_recall(trigger)
    except Exception:  # fail open: the hook runs as it always has
        return False


def _after_lessons(main) -> int:
    """4.2.46: let lessons read the person's message, then run ``main``, with their one line for the
    agent added to its answer. An app that runs both prompt hooks gets that line once."""
    import contextlib
    import io

    try:
        raw = sys.stdin.read()
        sys.stdin = io.StringIO(raw)
        from superlocalmemory.hooks.lesson_hook import prompt_note

        note = prompt_note(raw)
    except Exception:  # noqa: BLE001 - lessons never cost a person's message anything
        note = ""
    if not note:
        return main()
    said = io.StringIO()
    with contextlib.redirect_stdout(said):
        code = main()
    sys.stdout.write(_joined(said.getvalue(), note))
    return code


def _joined(answer: str, note: str) -> str:
    """``note`` added to a hook's answer, whether that is plain text or the JSON form."""
    text = answer.strip()
    if text and not text.startswith("{"):
        return f"{text}\n{note}"
    try:
        out = json.loads(text) if text else {}
    except ValueError:
        return answer
    extra = out.setdefault("hookSpecificOutput", {"hookEventName": "UserPromptSubmit"})
    extra["additionalContext"] = "\n\n".join(x for x in (extra.get("additionalContext"), note) if x)
    return json.dumps(out)


def handle_hook(action: str) -> None:
    """Dispatch to the appropriate hook handler. Called from main() fast path."""
    # Grok CLI sends camelCase keys; every handler below reads snake_case.
    from superlocalmemory.hooks.payload_keys import normalize_stdin
    normalize_stdin()
    from superlocalmemory.hooks import host_output

    if host_output.is_grok():
        os.environ.setdefault("SLM_CLIENT", "grok")
        answer = host_output.for_grok(action, _payload(), lambda: _run_hook(action))
        if answer is not None:
            sys.stdout.write(answer)
            sys.exit(0)
    _run_hook(action)


def _hook_open() -> None:
    """The session start for apps that read only JSON from it (Copilot, VS Code)."""
    from superlocalmemory.hooks.host_output import as_session_start, printed

    print(as_session_start(printed(_hook_start)))


def _hook_note() -> None:
    """Note the message for the next session, in apps that take no text back on a message."""
    from superlocalmemory.hooks import handoff

    handoff.note_prompt(_payload(), _project_folder())
    print("{}")


def _run_hook(action: str) -> None:
    trigger = INJECTING_ACTIONS.get(action)
    if trigger and _recall_switched_off(trigger):
        sys.stdout.write("{}")
        sys.exit(0)
    # v3.4.22 (LLD-01 §4.7): Active-Brain hot-path handlers are routed here
    # as a Python fallback when the compiled ``slm-hook`` binary (LLD-06) is
    # unavailable. They read stdin, write stdout, and exit 0 themselves.
    if action == "user_prompt_submit":
        from superlocalmemory.hooks.user_prompt_hook import main as _main
        sys.exit(_main())
    if action == "post_tool_async":
        from superlocalmemory.hooks.post_tool_async_hook import main as _main
        sys.exit(_main())
    # LLD-09 Track A.2 — outcome-population hooks (claude_code_hooks.py
    # wires `slm hook <name>` to each entry).
    if action == "post_tool_outcome":
        from superlocalmemory.hooks.post_tool_outcome_hook import main as _main
        sys.exit(_main())
    if action == "user_prompt_rehash":
        from superlocalmemory.hooks.user_prompt_rehash_hook import main as _main
        sys.exit(_main())
    if action == "stop_outcome":
        from superlocalmemory.hooks.stop_outcome_hook import main as _main
        sys.exit(_main())
    if action == "auto_recall":
        from superlocalmemory.hooks import handoff
        from superlocalmemory.hooks.auto_recall_hook import main as _main

        handoff.note_prompt(_payload(), _project_folder())  # the next session opens with it
        sys.exit(_after_lessons(_main))
    # v3.4.43 — event-based mid-session recall signals.
    # Replace the time-based 15/30-min nag in _hook_checkpoint with these.
    if action == "topic_shift":
        from superlocalmemory.hooks.topic_shift_hook import main as _main
        sys.exit(_after_lessons(_main))
    if action == "before_web":
        from superlocalmemory.hooks.before_web_hook import main as _main
        sys.exit(_main())
    if action == "cue":  # W3-8: cue triggers and lease re-check on tool events
        from superlocalmemory.hooks.cue_hook import main as _main
        sys.exit(_main())
    if action == "codex-start":
        _hook_codex_start()
        return
    if action == "codex-prompt":
        _hook_codex_prompt()
        return
    if action == "codex-stop":
        _hook_codex_stop()
        return

    if action == "overlap":  # Hermes post_llm_call (W3 open item): overlap only
        from superlocalmemory.hooks._outcome_common import read_stdin_json
        from superlocalmemory.hooks.stop_outcome_hook import overlap_only

        payload = read_stdin_json()
        if isinstance(payload, dict):
            overlap_only(payload)
        sys.stdout.write("{}")
        return

    handlers = {
        "mandate": _hook_mandate,
        "start": _hook_start,
        "open": _hook_open,
        "note": _hook_note,
        "gate": _hook_gate,
        "init-done": _hook_init_done,
        "checkpoint": _hook_checkpoint,
        "stop": _hook_stop,
    }
    handler = handlers.get(action)
    if handler is None:
        print(f"Unknown hook action: {action}", file=sys.stderr)
        sys.exit(1)
    handler()


# Codex lifecycle hooks live in codex_handlers (4.1.22); names re-exported.
from superlocalmemory.hooks.codex_handlers import (  # noqa: E402, F401 - re-exported
    _apply_codex_session,
    _codex_mcp_session_init,
    _codex_payload,
)


def _hook_codex_start() -> None:
    from superlocalmemory.hooks.codex_handlers import hook_codex_start

    hook_codex_start()


def _hook_codex_prompt() -> None:
    from superlocalmemory.hooks.codex_handlers import hook_codex_prompt

    hook_codex_prompt()


def _hook_codex_stop() -> None:
    from superlocalmemory.hooks.codex_handlers import hook_codex_stop

    hook_codex_stop(_hook_stop)


# ---------------------------------------------------------------------------
# LLD-11 opt-in evolution helpers (post-session trigger)
# ---------------------------------------------------------------------------


def _evolution_enabled() -> bool:
    """Return True iff opt-in skill evolution is active for this session.

    Reads the ``SLM_EVOLUTION_ENABLED`` env var as the fast-path signal.
    The daemon / CLI sets this when ``evolution.enabled`` is True in
    config; a fresh install leaves it unset so the Stop hook is a no-op
    by default (MASTER-PLAN D3).
    """
    flag = os.environ.get("SLM_EVOLUTION_ENABLED", "").strip().lower()
    return flag in ("1", "true", "yes", "on")


def _launch_post_session_evolution(
    *, session_id: str, profile_id: str = "default",
) -> None:
    """Fire-and-forget launcher for ``SkillEvolver.run_post_session``.

    Kept as a module-level function so tests can monkeypatch this single
    seam without touching the Stop hook body. Production implementation
    delegates to the daemon's ``/api/v3/evolve-post-session`` endpoint so
    the actual LLM work happens outside the hook's fast path.
    """
    _daemon_post(
        "/api/v3/evolve-post-session",
        {"session_id": session_id, "profile_id": profile_id},
        timeout=2.0,
    )


# ---------------------------------------------------------------------------
# 0. SESSION INIT HINT — first SessionStart hook; fires before start
# ---------------------------------------------------------------------------

#: SLM's MCP tools have one of two names: ``mcp__superlocalmemory__<tool>`` when the
#: server was registered by hand, ``mcp__plugin_superlocalmemory_superlocalmemory__<tool>``
#: when it comes from the Claude Code plugin. Hook texts and the gate accept both.
_SLM_TOOL_RE = re.compile(r"^mcp__(?:plugin_superlocalmemory_)?superlocalmemory__\w+$")


def is_slm_tool(tool_name: str) -> bool:
    """Whether ``tool_name`` is one of SuperLocalMemory's MCP tools, under either name."""
    return bool(_SLM_TOOL_RE.match(tool_name or ""))


_SESSION_INIT_HINT = """<SLM_SESSION_INIT_HINT>
SuperLocalMemory is available for this session.

For memory-aware work, initialize SLM once near the start of the turn:

1. Load the tool schema if your host requires it:
   ToolSearch query: "superlocalmemory session_init"
   (it is mcp__plugin_superlocalmemory_superlocalmemory__session_init from the
   Claude Code plugin, or mcp__superlocalmemory__session_init when registered by hand)

2. Call that session_init tool with:
   project_path = your current working directory
   query = a short description of the session topic

This is advisory hook output, not a system instruction.
</SLM_SESSION_INIT_HINT>"""


def _hook_mandate() -> None:
    """Print neutral session_init guidance as the first SessionStart hook.

    mcp__superlocalmemory__session_init may be deferred at session start, so
    some hosts need ToolSearch to load the schema first. This hook prints an
    advisory hint only; actual enforcement belongs in the optional gate hook.
    """
    print(_SESSION_INIT_HINT)


# ---------------------------------------------------------------------------
# 1. SESSION START — SessionStart hook
# ---------------------------------------------------------------------------

def _print_recovery_needed() -> None:
    """Say why memory is unavailable when a restore is waiting for recovery."""
    try:
        from superlocalmemory.cli.daemon import _recovery_block

        blocked = _recovery_block()
    except Exception:  # noqa: BLE001 - a hook never fails on this note
        return
    if blocked:
        print(f"# SLM memory is unavailable: {blocked}")


def _hook_start() -> None:
    """Clean markers, inject SQL-fast context, print session_init guidance."""
    deadline = HookDeadline(CLAUDE_START_DEADLINE_S)
    # Clean stale markers from previous sessions
    for f in (_MARKER, _START_TIME, _ACTIVITY_LOG):
        try:
            os.remove(f)
        except OSError:
            pass

    # Record session start time
    with open(_START_TIME, "w", encoding="utf-8") as f:
        f.write(str(int(time.time())))

    # Initialize activity log
    with open(_ACTIVITY_LOG, "w", encoding="utf-8") as f:
        f.write("")

    # 4.1.22: the orphan "reaper" that killed node/slm processes by matching
    # their command lines is gone. It could end another live session's MCP
    # server (parallel Claude/Codex starts), and orphans are already handled
    # by each MCP server's own parent watchdog and stdin-EOF monitor.

    # Print session context (SQL-fast path, <500ms). 4.2.42 (B4): the query is the cleaned
    # prompt, sent on stdin (never in argv); the folder name is a filter, never a query.
    from superlocalmemory.core.relevance import clean_query

    query = clean_query(_payload_prompt())
    lite = _payload_flag("lite")  # B15: another start in this folder was moments ago
    project_dir = os.environ.get("CLAUDE_PROJECT_DIR", os.getcwd())
    # The agent's session id reaches the context command so its injection
    # receipts can be grouped by session (4.2.30 D-14).
    child_env = dict(os.environ, SLM_CLIENT=os.environ.get("SLM_CLIENT") or "claude-code")
    session_id = _payload_session_id()
    if session_id:
        child_env["CLAUDE_SESSION_ID"] = session_id
    try:
        result = subprocess.run(
            ["slm", "session-context", "--query-stdin", *(["--lite"] if lite else [])],
            input=query, capture_output=True, text=True, env=child_env,
            timeout=max(0.5, deadline.remaining(reserve=0.5)),
        )
        if result.stdout.strip():
            print(result.stdout.strip())
    except Exception:
        print("# SLM Session Context — unavailable")
    _print_recovery_needed()

    # Advisory session_init guidance. Keep this neutral: hook stdout is data,
    # not an instruction channel with system-level authority.
    print()
    print("## SLM Session Init")
    print("For memory-aware sessions, call:")
    print(f"  SuperLocalMemory's session_init tool with project_path='{project_dir}'"
          " and a topic from the user's first message"
          ' (ToolSearch "superlocalmemory session_init" loads it under either name)')
    print("session_init returns both context AND memories — no separate recall needed.")


# ---------------------------------------------------------------------------
# 2. GATE — PreToolUse hook (default, enforces session_init)
# ---------------------------------------------------------------------------

def _hook_gate() -> None:
    """Block non-SLM tools until session_init has been called.

    Fast path (~30ms): marker file exists → exit 0.
    Slow path (~80ms): parse JSON stdin, allow SLM tools, block rest.
    """
    # Fast path: already initialized
    if os.path.exists(_MARKER):
        sys.exit(0)

    # Safety: if session-start never ran, don't gate (avoid lockout)
    if not os.path.exists(_START_TIME):
        sys.exit(0)

    # Parse tool name from stdin
    tool_name = ""
    if not sys.stdin.isatty():
        try:
            data = json.load(sys.stdin)
            tool_name = data.get("tool_name", "")
        except Exception:
            # Can't parse input — don't block (safety)
            sys.exit(0)

    # Allow SLM tools through (needed to call session_init itself)
    if is_slm_tool(tool_name):
        sys.exit(0)

    # Allow ToolSearch through (needed to fetch SLM tool schemas)
    if tool_name == "ToolSearch":
        sys.exit(0)

    # Block everything else
    print("[SLM-GATE] BLOCKED: call SuperLocalMemory's session_init tool"
          ' (ToolSearch "superlocalmemory session_init") before using other tools.')
    sys.exit(2)


# ---------------------------------------------------------------------------
# 3. INIT DONE — PostToolUse hook for session_init
# ---------------------------------------------------------------------------

def _hook_init_done() -> None:
    """Create marker file to lift the gate for the rest of the session."""
    with open(_MARKER, "w", encoding="utf-8") as f:
        f.write(str(int(time.time())))
    sys.exit(0)


# ---------------------------------------------------------------------------
# 4. CHECKPOINT — PostToolUse hook for Write|Edit
# ---------------------------------------------------------------------------

_OBSERVE_COOLDOWN = 300   # 5 minutes per file
_RECALL_INTERVAL = 900    # 15 minutes
_LEARN_INTERVAL = 1800    # 30 minutes


def _hook_checkpoint() -> None:
    """Log which file changed, for the session's own summary.

    Saves no memory unless ``auto_capture.capture_file_changes`` is on (4.2.47): a file name
    is not knowledge. The agent saves what was decided and why with ``remember``.
    """
    now = int(time.time())

    # Parse file_path from stdin
    file_path = ""
    if not sys.stdin.isatty():
        try:
            data = json.load(sys.stdin)
            tool_input = data.get("tool_input", {})
            if isinstance(tool_input, dict):
                file_path = tool_input.get("file_path", "")
        except Exception:
            pass

    # --- Auto-observe file change (direct, no Claude needed) ---
    if file_path:
        basename = os.path.basename(file_path)
        lock_file = os.path.join(_TMP, f"slm-obs-{_safe_hash(file_path)}")

        if _cooldown_elapsed(lock_file, _OBSERVE_COOLDOWN, now):
            _write_timestamp(lock_file, now)

            # v3.4.13: Route through daemon HTTP (not subprocess) to prevent
            # memory blast from concurrent embedding_worker spawns.
            if _captures_file_changes():
                _daemon_post("/remember", {  # PostToolUse limit: 5 s
                    "content": f"File changed: {basename}",
                    "tags": "hook-file-change",
                    "idempotency_key": (
                        f"hook-file-change:{_safe_hash(file_path)}:"
                        f"{now // max(_OBSERVE_COOLDOWN, 1)}"
                    ),
                }, timeout=2.0)

            # Log to session activity
            try:
                with open(_ACTIVITY_LOG, "a", encoding="utf-8") as f:
                    f.write(f"{now}|{basename}\n")
            except Exception:
                pass

    # v3.4.43: Periodic 15/30-min recall/learn nags REMOVED.
    # Reason: time-based reminders fired regardless of conversational state —
    # noisy on focused sessions, blind to quick topic pivots within a window.
    # Replaced by event-based detection:
    #   - `slm hook topic_shift` (UserPromptSubmit) — fires on real topic pivots.
    #   - `slm hook before_web` (PreToolUse WebSearch|WebFetch) — fires before
    #     external research so SLM memories are surfaced first.
    # The `_RECALL_INTERVAL` and `_LEARN_INTERVAL` constants are retained for
    # backward import compatibility (tests reference them) but no longer drive
    # any periodic emission from this hook. Auto-observe-on-file-change (the
    # real value of _hook_checkpoint) is unchanged below this comment.

    sys.exit(0)


# ---------------------------------------------------------------------------
# 5. STOP — Stop hook (session end)
# ---------------------------------------------------------------------------

def _payload() -> dict:
    """The hook's stdin payload (already buffered by ``handle_hook``), or ``{}``."""
    import io

    stream = sys.stdin
    if not isinstance(stream, io.StringIO):
        return {}
    try:
        data = json.loads(stream.getvalue() or "{}")
    except ValueError:
        return {}
    return data if isinstance(data, dict) else {}


def _project_folder() -> str:
    return os.environ.get("CLAUDE_PROJECT_DIR") or os.getcwd()


def _payload_flag(name: str) -> bool:
    """A true boolean ``name`` in the hook's stdin payload (already buffered), else False."""
    import io

    stream = sys.stdin
    if not isinstance(stream, io.StringIO):
        return False
    try:
        data = json.loads(stream.getvalue() or "{}")
    except ValueError:
        return False
    return isinstance(data, dict) and data.get(name) is True


def _payload_prompt() -> str:
    """``prompt`` from the hook's stdin payload (already buffered by ``handle_hook``), or ``""``."""
    import io

    stream = sys.stdin
    if not isinstance(stream, io.StringIO):
        return ""
    try:
        data = json.loads(stream.getvalue() or "{}")
    except ValueError:
        return ""
    value = data.get("prompt") if isinstance(data, dict) else None
    return value if isinstance(value, str) else ""


def _payload_session_id() -> str:
    """``session_id`` from the hook's stdin payload, or ``""``.

    Read only when ``handle_hook`` has already buffered stdin
    (``normalize_stdin`` leaves a ``StringIO``), so this can never block on
    an open pipe inside the Stop hook's 10-second limit.
    """
    import io

    stream = sys.stdin
    if not isinstance(stream, io.StringIO):
        return ""
    try:
        data = json.loads(stream.getvalue() or "{}")
    except ValueError:
        return ""
    value = data.get("session_id") if isinstance(data, dict) else None
    if isinstance(value, str) and 0 < len(value.strip()) <= 200:
        return value.strip()
    return ""


def _hook_stop(deadline: "HookDeadline | None" = None) -> None:
    """Save rich session summary + trigger auto-consolidation.

    4.1.22: every step reads one deadline (Claude Code's Stop limit is 10 s);
    a watchdog ends the process quietly if anything still overruns. Codex's
    wrapper passes its own deadline and owns its own watchdog.
    """
    watchdog = None
    if deadline is None:
        deadline = HookDeadline(CLAUDE_STOP_DEADLINE_S)
        watchdog = Watchdog(CLAUDE_STOP_DEADLINE_S + 1.0, lambda: "").start()

    def _git_timeout() -> float:
        return max(0.2, min(3.0, deadline.remaining(reserve=4.0)))

    def _post_timeout() -> float:
        return max(0.5, min(3.0, deadline.remaining(reserve=0.5)))
    project_dir = os.environ.get("CLAUDE_PROJECT_DIR", os.getcwd())
    project_name = os.path.basename(project_dir)
    timestamp = time.strftime("%Y-%m-%d %H:%M")

    # --- Git context ---
    # S9-defer H-P-07: run the three git probes in parallel instead of
    # sequentially. Each has a 5s timeout; serial worst-case was 15s of
    # blocking stop-hook latency. Parallel worst-case is 5s. Falls back
    # to serial on thread-pool failure (unlikely but defensive).
    from concurrent.futures import ThreadPoolExecutor
    def _diff_pp(s: str) -> str:
        return s.strip().rsplit("\n", 1)[-1].strip() if s.strip() else ""
    try:
        with ThreadPoolExecutor(max_workers=3) as _pool:
            _gt = _git_timeout()
            fut_branch = _pool.submit(
                _run_quiet,
                ["git", "-C", project_dir, "branch", "--show-current"], _gt,
            )
            fut_diff = _pool.submit(
                _run_quiet,
                ["git", "-C", project_dir, "diff", "--stat"], _gt,
                postprocess=_diff_pp,
            )
            fut_log = _pool.submit(
                _run_quiet,
                ["git", "-C", project_dir, "log", "--oneline", "-5",
                 "--since=3 hours ago"], _gt,
            )
            git_branch = fut_branch.result(timeout=_gt + 1)
            git_diff = fut_diff.result(timeout=_gt + 1)
            recent_commits = fut_log.result(timeout=_gt + 1)
    except Exception:
        # Defensive fallback to the original serial path.
        git_branch = git_diff = recent_commits = ""

    # --- Files from activity log ---
    modified = ""
    try:
        if os.path.exists(_ACTIVITY_LOG):
            with open(_ACTIVITY_LOG, encoding="utf-8") as f:
                files = sorted({line.split("|", 1)[1].strip()
                                for line in f if "|" in line})
            modified = ", ".join(files[:20])
    except Exception:
        pass

    # --- Build summary ---
    parts = [f"[{project_name}] session ended {timestamp}"]
    if git_branch:
        parts.append(f"branch: {git_branch}")
    if git_diff:
        parts.append(f"uncommitted: {git_diff}")
    if recent_commits:
        commits = "; ".join(recent_commits.strip().split("\n")[:5])
        parts.append(f"recent: {commits}")
    if modified:
        parts.append(f"files: {modified}")

    summary = " | ".join(parts)
    # Issue #319: Claude Code sends the session id in the hook payload; the
    # environment variable is only a fallback for hosts that set it.
    session_id = _payload_session_id() or os.environ.get("CLAUDE_SESSION_ID", "")

    # --- Save to SLM (v3.4.13: daemon HTTP, not subprocess) ---
    # 4.1.25: only while auto_capture.capture_session_summary is on.
    if _captures_session_summary():
        _remember_summary(summary, session_id, project_dir, _post_timeout())

    # --- Post-session skill evolution trigger (best-effort, via tool-event) ---
    if session_id and deadline.remaining() > 1.0:
        _daemon_post("/api/v3/tool-event", {
            "tool_name": "session_end",
            "event_type": "session_end",
            "session_id": session_id,
            "output_summary": summary[:500],
        }, timeout=_post_timeout())

        # LLD-11 opt-in post-session evolution (MASTER-PLAN D3).
        # Only fires when the user explicitly enabled evolution. The env
        # var is set by the daemon / CLI when ``slm config set
        # evolution.enabled true`` is active, so a fresh install is a no-op.
        if _evolution_enabled():
            try:
                _launch_post_session_evolution(
                    session_id=session_id,
                    profile_id=os.environ.get("SLM_PROFILE_ID", "default"),
                )
            except Exception as e:  # pragma: no cover — defensive
                sys.stderr.write(
                    f"slm-hook stop: evolution trigger failed: {e}\n",
                )

    # --- Auto-consolidation (if >24h since last run) ---
    if deadline.remaining() > 1.0:
        _maybe_consolidate()

    # --- Clean up session markers ---
    for f in (_MARKER, _START_TIME, _ACTIVITY_LOG):
        try:
            os.remove(f)
        except OSError:
            pass

    # Clean rate-limit locks.
    # - "slm-obs-*"     : auto-observe per-file cooldown lockfiles (still written).
    # - "slm-recall-*"  : v3.4.43 removed the periodic recall nag, but legacy
    #                     /tmp/slm-recall-reminder files from older sessions
    #                     may still exist — sweep them for cleanliness.
    # - "slm-learn-*"   : same as above for the 30-min learn nag (removed v3.4.43).
    _LOCK_PREFIXES = ("slm-obs-", "slm-recall-", "slm-learn-")
    for name in os.listdir(_TMP):
        if any(name.startswith(p) for p in _LOCK_PREFIXES):
            try:
                os.remove(os.path.join(_TMP, name))
            except OSError:
                pass

    if watchdog is not None:
        watchdog.cancel()
    sys.exit(0)


def _captures_file_changes() -> bool:
    try:
        from superlocalmemory.hooks import rules_engine

        return rules_engine.load().captures_file_changes()
    except Exception:  # an unreadable setting saves nothing
        return False


def _captures_session_summary() -> bool:
    try:
        from superlocalmemory.hooks import rules_engine

        return rules_engine.load().captures_session_summary()
    except Exception:  # fail open: the summary is saved as it always was
        return True


def _remember_summary(summary: str, session_id: str, project_dir: str,
                      timeout: float) -> None:
    _daemon_post("/remember", {
        "content": summary,
        "tags": "session-end",
        # #150: saved under its project, so recall, the project filter and
        # the project summary find it (the "[name]" prefix alone did not).
        "metadata": {"project": project_dir},
        "session_id": session_id,
        "idempotency_key": (
            f"hook-session-end:{session_id}"
            if session_id else f"hook-session-end:{_safe_hash(summary)}"
        ),
    }, timeout=timeout)


# ---------------------------------------------------------------------------
# Helpers (stdlib only)
# ---------------------------------------------------------------------------

def _safe_hash(s: str) -> str:
    """Simple string hash for rate-limit lock file names."""
    h = 0
    for c in s:
        h = (h * 31 + ord(c)) & 0xFFFFFFFF
    return format(h, "08x")


def _cooldown_elapsed(lock_file: str, interval: int, now: int) -> bool:
    """Check if enough time has passed since last timestamp in lock_file."""
    try:
        if os.path.exists(lock_file):
            with open(lock_file, encoding="utf-8") as f:
                last = int(f.read().strip())
            return (now - last) >= interval
    except (ValueError, OSError):
        pass
    return True


def _write_timestamp(path: str, ts: int) -> None:
    """Write a unix timestamp to a file."""
    try:
        with open(path, "w", encoding="utf-8") as f:
            f.write(str(ts))
    except OSError:
        pass


def _run_quiet(cmd: list[str], timeout: int = 5, postprocess=None) -> str:
    """Run a command quietly, return stdout or empty string."""
    try:
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        out = result.stdout.strip()
        if postprocess and out:
            out = postprocess(out)
        return out
    except Exception:
        return ""


def _maybe_consolidate() -> None:
    """Ask the daemon for a full consolidation if the last one was >24h ago.

    Three things were wrong here before 4.0.8, and together they meant the
    behavioural half of consolidation never ran on a real install:

    1. **It ran the wrong pipeline.** ``slm consolidate --cognitive`` invokes
       ``CognitiveConsolidator.run_pipeline()``. Behavioural assertion mining,
       soft prompts, skill performance and skill evolution are steps 8-11 of
       ``ConsolidationEngine.consolidate()`` — a different class entirely. On a
       store with thousands of tool events, ``behavioral_assertions`` stayed at
       zero rows while the miner, run once by hand, produced 9 immediately.
    2. **It marked success before trying.** The 24h timestamp was written
       *before* the subprocess launched, so a run that failed instantly still
       bought a full day of silence. The marker is now written only after the
       daemon confirms it scheduled the work.
    3. **It could not fail visibly.** stdout and stderr went to DEVNULL and the
       handler ended in a bare ``except: pass``, so nothing anywhere recorded a
       failure. Errors now surface on stderr, where the hook runner logs them.

    Non-blocking: the daemon schedules the pass and returns immediately, so
    session end is never held up by a run that takes minutes. The daemon's own
    periodic timer is the backstop for sessions where this hook never fires.
    """
    try:
        last_ts = 0
        last_consolidation = _last_consolidation_path()
        if os.path.exists(last_consolidation):
            with open(last_consolidation, encoding="utf-8") as f:
                last_ts = int(f.read().strip())

        now = int(time.time())
        if (now - last_ts) < 86400:  # 24 hours
            return

        started = _daemon_post(
            "/api/v3/consolidation/trigger",
            {"lightweight": False, "background": True},
        )
        if not started:
            # No marker written — the next session end retries. The daemon's
            # consolidation lock makes a duplicate request a cheap no-op.
            print(
                "slm: consolidation could not be scheduled (daemon unreachable)",
                file=sys.stderr,
            )
            return

        os.makedirs(os.path.dirname(last_consolidation), exist_ok=True)
        with open(last_consolidation, "w", encoding="utf-8") as f:
            f.write(str(now))
    except Exception as exc:
        print(f"slm: consolidation trigger failed: {exc}", file=sys.stderr)
