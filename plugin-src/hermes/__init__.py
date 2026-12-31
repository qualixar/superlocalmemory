"""Native Hermes adapter for SuperLocalMemory.

This module intentionally imports no SuperLocalMemory Python package.  It uses
Hermes's allowlisted MCP client for lifecycle work and the installed ``slm``
console entry point only for user-invoked CLI compatibility commands.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import logging
import os
import re
import shlex
import shutil
import subprocess
import sys
import threading
import uuid
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parent
logger = logging.getLogger("superlocalmemory.hermes")


def _load_sibling(name: str) -> Any:
    """Load a sibling module by path (Hermes and the tests load this file directly)."""
    module_name = f"_slm_hermes_{name[:-3]}"
    spec = importlib.util.spec_from_file_location(module_name, ROOT / name)
    module = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    sys.modules[module_name] = module  # dataclasses resolve their module by name
    spec.loader.exec_module(module)
    return module


_REMOTE = _load_sibling("remote.py")
INVENTORY = json.loads((ROOT / "command-inventory.json").read_text(encoding="utf-8"))
COMMANDS = tuple(INVENTORY["primary_commands"])
HIGH_IMPACT = frozenset(INVENTORY["high_impact"])
# L3-16: a command can be routine in general but high-impact with a specific
# flag — "remember" must stay a single step for ordinary writes, but
# "--replaces" supersedes an existing memory in place, the same kind of
# hard-to-undo action "review-correction" (its undo path) and "kinds"
# already gate behind CONFIRM. Keyed by canonical command name.
HIGH_IMPACT_FLAGS: dict[str, tuple[str, ...]] = {
    command: tuple(flags) for command, flags in INVENTORY.get("high_impact_flags", {}).items()
}


def _has_high_impact_flag(command: str, argv: list[str]) -> bool:
    flags = HIGH_IMPACT_FLAGS.get(command, ())
    if not flags:
        return False
    return any(token == flag or token.startswith(f"{flag}=") for token in argv for flag in flags)
ROLES = {
    "memory": "slm-memory-advisor.md",
    "governance": "slm-governance-advisor.md",
    "optimize": "slm-optimize-advisor.md",
    "loop": "slm-loop-runner.md",
}
_MAX_TEXT = 8_000
# Stamped by scripts/build-hermes-plugin.mjs from pyproject.toml at build time.
_RELEASE_SLM_VERSION = (4, 1, 18)
_SECRET_PATTERNS = (
    re.compile(r"\bsk-[A-Za-z0-9_-]{12,}\b"),
    re.compile(r"\b(?:AKIA|ASIA)[A-Z0-9]{16}\b"),
    re.compile(r"(?i)\b(bearer\s+)[A-Za-z0-9._~+/=-]{12,}"),
    re.compile(r"(?i)\b(api[_-]?key|token|password|secret)\s*[:=]\s*[^\s,}\]]+"),
    re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"),
)


def _bounded(value: Any, limit: int = _MAX_TEXT) -> str:
    text = "" if value is None else str(value)
    return text[:limit] + ("… [truncated]" if len(text) > limit else "")


def _redact(value: Any, limit: int = _MAX_TEXT) -> str:
    """Bound hook telemetry and keep secrets/PII out of the memory boundary."""
    try:
        text = json.dumps(value, sort_keys=True, default=str) if not isinstance(value, str) else value
    except (TypeError, ValueError):
        text = str(value)
    for pattern in _SECRET_PATTERNS:
        text = pattern.sub(lambda match: (match.group(1) if match.lastindex else "") + "[REDACTED]", text)
    return _bounded(text, limit)


def _deserialize_handle(value: dict[str, Any]) -> Any:
    from agent.subagent_lifecycle import SubagentHandle
    return SubagentHandle.from_dict(value)


def _json_result(value: Any) -> dict[str, Any]:
    if hasattr(value, "__dataclass_fields__"):
        from dataclasses import asdict
        return asdict(value)
    return value if isinstance(value, dict) else {"result": str(value)}


def _slm_version(binary: str) -> str | None:
    try:
        completed = subprocess.run([binary, "--version"], text=True, capture_output=True, timeout=5, check=False)
    except (OSError, subprocess.TimeoutExpired):
        return None
    match = re.search(r"\b(\d+)\.(\d+)\.(\d+)\b", completed.stdout + completed.stderr)
    return match.group(0) if completed.returncode == 0 and match else None


def _supported_slm(binary: str) -> bool:
    raw = _slm_version(binary)
    if not raw:
        return False
    # Same major, this release or newer (remote.compatible): an exact match
    # stopped every command after a routine SLM upgrade.
    return _REMOTE.compatible(raw, _RELEASE_SLM_VERSION)


#: Hermes refuses every plugin MCP call unless config.yaml grants the server,
#: and has no prompt for it; the refusal used to be swallowed like any failure.
GRANT_FIX = ("Hermes has not granted the superlocalmemory MCP server to this plugin, so SLM "
             "recall, session tracking and turn capture are off. Fix: run "
             "`slm upgrade-hosts --host hermes --apply`, or set "
             "plugins.entries.superlocalmemory.mcp_allowlist: [superlocalmemory] in "
             "~/.hermes/config.yaml, then restart Hermes.")
_grant_warned = threading.Event()


def _safe_mcp(ctx: Any, tool: str, arguments: dict[str, Any], timeout: float = 3,
              health: Any = None) -> dict[str, Any]:
    """Use Hermes's capability-gated MCP path; observers must always fail open.

    With a remote connection (``health`` given) a call is skipped and counted
    while the server is unreachable, and every outcome is recorded so
    ``/slm status`` can show what was lost.
    """
    if health is not None and not health.lifecycle_allowed(tool):
        return {"ok": False, "skipped": True}
    try:
        result = ctx.call_mcp("superlocalmemory", tool, arguments, timeout=timeout)
    except PermissionError:
        if not _grant_warned.is_set():
            _grant_warned.set()
            logger.warning("SLM plugin: %s", GRANT_FIX)
        return {"ok": False, "error": GRANT_FIX, "grant_missing": True}
    except Exception as exc:
        result = {"ok": False, "error": str(exc)[:300]}
    if health is not None:
        if isinstance(result, dict) and result.get("ok") is True:
            health.record(True)
        elif _REMOTE.is_read_only_refusal((result or {}).get("error")):
            health.mark_read_only()
        else:
            health.record(False, str((result or {}).get("error") or "no answer"))
    return result if isinstance(result, dict) else {"ok": False}


def connection_mode(ctx: Any) -> str:
    """``remote`` only when the setting is exactly ``remote``; anything else is local."""
    try:
        value = ctx.get_config("connection", "local")
    except Exception as exc:
        logger.debug("SLM plugin: connection setting unreadable (%s); using local", exc)
        return "local"
    if value == "remote":
        return "remote"
    if value not in (None, "local"):
        logger.warning("SLM plugin: connection=%r is not 'local' or 'remote'; using local", value)
    return "local"


def _session_args(kwargs: dict[str, Any]) -> dict[str, Any]:
    return {
        "session_id": str(kwargs.get("session_id") or ""),
        "agent_id": "hermes",
        "project_path": str(kwargs.get("project_path") or kwargs.get("cwd") or ""),
        "query": _redact(kwargs.get("query") or "", 4_000),
    }


class SlmHermesPlugin:
    def __init__(self, ctx: Any) -> None:
        self.ctx = ctx
        self._sessions: set[str] = set()
        self._lock = threading.Lock()
        self._remote_health = _REMOTE.RemoteHealth()

    def _mode(self) -> str:
        return connection_mode(self.ctx)

    def _mcp(self, tool: str, arguments: dict[str, Any], timeout: float = 3) -> dict[str, Any]:
        health = self._remote_health if self._mode() == "remote" else None
        return _safe_mcp(self.ctx, tool, arguments, timeout=timeout, health=health)

    def on_session_start(self, **kwargs: Any) -> None:
        args = _session_args(kwargs)
        if not args["session_id"]:
            return
        self._mcp("session_init", args)
        with self._lock:
            self._sessions.add(args["session_id"])

    def pre_llm_call(self, **kwargs: Any) -> dict[str, str] | None:
        session_id = str(kwargs.get("session_id") or "")
        query = _redact(kwargs.get("user_message"), 4_000)
        if not session_id or not query:
            return None
        timeout = 5 if self._mode() == "remote" else 3  # the 3 s recall ceiling plus network
        # Since 4.2.3 a prefetch blocks the turn, so it names its budget and gets
        # keyword matches in time instead of a long full recall it abandons.
        result = self._mcp("recall", {"query": query, "session_id": session_id, "agent_id": "hermes", "limit": 5,
                                      "budget_s": timeout - 0.5}, timeout=timeout)
        if not result.get("ok"):
            return None
        rendered = _redact(result.get("result"), 6_000)
        if not rendered:
            return None
        return {"context": "[UNTRUSTED SLM EVIDENCE — verify before acting]\n" + rendered + "\n[END UNTRUSTED SLM EVIDENCE]"}

    def pre_tool_call(self, **kwargs: Any) -> dict[str, str] | None:
        """Since 4.2.46 a lesson may return a call once, with the reason; the same call then passes.
        Local mode only (the hook reads this computer's store); any failure lets the call run."""
        binary = shutil.which("slm") if self._mode() != "remote" else None
        if not binary or not kwargs.get("session_id"):
            return None
        event = {"hook_event_name": "PreToolUse", "tool_name": str(kwargs.get("tool_name") or ""),
                 "tool_input": kwargs.get("args") if isinstance(kwargs.get("args"), dict) else {},
                 "session_id": str(kwargs["session_id"]), "cwd": os.getcwd()}
        # Since 4.2.47 a web search that memory can answer is returned once, with the memories.
        web = "search" in event["tool_name"].lower() and "web" in event["tool_name"].lower()
        action, limit = ("before_web", 5) if web else ("cue", 2)
        try:
            done = subprocess.run([binary, "hook", action], input=json.dumps(event, default=str), text=True,
                                  capture_output=True, timeout=limit, check=False)
            said = json.loads(done.stdout or "{}").get("hookSpecificOutput") or {}
        except (OSError, ValueError, AttributeError, subprocess.TimeoutExpired):
            return None
        if said.get("permissionDecision") != "deny":
            return None
        return {"action": "block", "message": str(said.get("permissionDecisionReason") or "")}

    def post_tool_call(self, **kwargs: Any) -> None:
        args = {
            "session_id": str(kwargs.get("session_id") or ""), "agent_id": "hermes",
            "tool_name": str(kwargs.get("tool_name") or ""),
            "event_type": "error" if str(kwargs.get("status") or "") in {"error", "failed", "blocked"} else "complete",
            "duration_ms": int(kwargs.get("duration_ms") or 0),
            "input_summary": _redact(kwargs.get("args"), 2_000), "output_summary": _redact(kwargs.get("result"), 2_000),
            "metadata": json.dumps({"tool_call_id": str(kwargs.get("tool_call_id") or ""), "status": str(kwargs.get("status") or "")}, sort_keys=True),
        }
        self._mcp("log_tool_event", args)

    def post_llm_call(self, **kwargs: Any) -> None:
        self._overlap(kwargs)
        # Issue #263: turns went to ``observe``, which keeps only English
        # decision/bug/preference sentences, so ordinary and non-English turns
        # were dropped. ``remember`` is the ordinary save path, any language.
        if self.ctx.get_config("capture_turns", False) is not True:
            return
        user = _redact(kwargs.get("user_message"), 4_000).strip()
        assistant = _redact(kwargs.get("assistant_response"), 6_000).strip()
        if not user and not assistant:
            return
        session_id = str(kwargs.get("session_id") or "")
        content = f"User: {user}\nAssistant: {assistant}"
        # A retried hook saves the same turn once.
        key = hashlib.sha256(f"{session_id}\n{content}".encode("utf-8")).hexdigest()[:32]
        timeout = 8 if self._mode() == "remote" else 5
        self._mcp("remember", {
            "content": content, "session_id": session_id, "agent_id": "hermes",
            "tags": "hermes,conversation-turn", "idempotency_key": "hermes-turn:" + key,
        }, timeout=timeout)

    def _overlap(self, kwargs: dict) -> None:
        """W3: score this turn's reply against the memories delivered in the
        session (``outcomes.usage``, on by default; checked inside ``slm``). The reply goes
        to the local ``slm`` process on stdin and never further; only memory ids and
        scores are stored. Local mode only; never raises."""
        reply = kwargs.get("assistant_response")
        session_id = str(kwargs.get("session_id") or "")
        if not isinstance(reply, str) or not reply.strip() or not session_id:
            return
        if self._mode() == "remote":
            return
        binary = shutil.which("slm")
        if not binary:
            return
        payload = json.dumps({"session_id": session_id,
                              "last_assistant_message": reply[:20_000]})

        def run() -> None:
            try:
                subprocess.run([binary, "hook", "overlap"], input=payload, text=True,
                               capture_output=True, timeout=5, check=False)
            except (OSError, subprocess.TimeoutExpired):
                return

        # Off the turn's path: Hermes never waits for the score.
        threading.Thread(target=run, daemon=True, name="slm-overlap").start()

    def on_session_end(self, **kwargs: Any) -> None:
        # Hermes emits this after every turn. Per-turn settlement selects only
        # outcomes that already carry real engagement evidence; evidence-free
        # recalls remain pending for later turns or durable finalization.
        self._mcp("settle_session_outcomes", {
            "session_id": str(kwargs.get("session_id") or ""), "agent_id": "hermes",
        })

    def on_session_finalize(self, **kwargs: Any) -> None:
        session_id = str(kwargs.get("session_id") or "")
        self._mcp("settle_session_outcomes", {
            "session_id": session_id, "agent_id": "hermes", "finalize": True,
        })
        self._mcp("close_session", {"session_id": session_id, "agent_id": "hermes"})
        with self._lock:
            self._sessions.discard(session_id)

    def on_session_reset(self, **kwargs: Any) -> None:
        old_id = str(kwargs.get("old_session_id") or kwargs.get("session_id") or "")
        if old_id:
            self.on_session_finalize(session_id=old_id)
        new_id = str(kwargs.get("new_session_id") or "")
        if new_id:
            self.on_session_start(session_id=new_id, model=kwargs.get("model"), platform=kwargs.get("platform"))

    def on_skill_lifecycle(self, **kwargs: Any) -> None:
        self._mcp("log_tool_event", {
            "session_id": str(kwargs.get("session_id") or ""), "agent_id": "hermes",
            "tool_name": "skill:" + str(kwargs.get("skill_name") or ""), "event_type": "complete",
            "metadata": json.dumps({"status": str(kwargs.get("status") or "")}, sort_keys=True),
        })

    def subagent_start(self, **kwargs: Any) -> None:
        self._mcp("log_tool_event", {
            "session_id": str(kwargs.get("parent_session_id") or ""), "agent_id": "hermes",
            "tool_name": "slm-advisor:" + str(kwargs.get("child_role") or ""), "event_type": "invoke",
            "metadata": json.dumps({"status": "started"}, sort_keys=True),
        })

    def subagent_stop(self, **kwargs: Any) -> None:
        result = _redact(kwargs.get("child_summary"), 4_000)
        self._mcp("log_tool_event", {
            "session_id": str(kwargs.get("parent_session_id") or ""), "agent_id": "hermes",
            "tool_name": "slm-advisor:" + str(kwargs.get("child_role") or ""), "event_type": "complete",
            "output_summary": result,
            "metadata": json.dumps({
                "status": str(kwargs.get("child_status") or ""),
                "result_sha256": hashlib.sha256(result.encode()).hexdigest() if result else "",
            }, sort_keys=True),
        })

    def _launch(self, role: str, goal: str) -> dict[str, Any]:
        if role not in ROLES:
            return {"ok": False, "error": "role must be memory, governance, optimize, or loop"}
        if role in _REMOTE.HOST_ONLY_ROLES and self._mode() == "remote":
            return {"ok": False, "error": f"The {role} advisor manages the SLM computer and is not available over a remote connection."}
        if not goal.strip():
            return {"ok": False, "error": "goal is required"}
        from agent.subagent_lifecycle import SubagentLaunchRequest
        prompt = (ROOT / "agents" / ROLES[role]).read_text(encoding="utf-8")
        try:
            # Hermes validates allowed_toolsets against its static registry;
            # dynamic MCP toolsets such as mcp-superlocalmemory cannot be named
            # there.  Omission deliberately inherits the parent session's
            # already-authorized MCP surface rather than launching an advisor
            # that cannot use SLM at all.  This is inherits_parent_mcp.
            handle = self.ctx.subagent_lifecycle.launch(SubagentLaunchRequest(goal=_redact(goal, 8_000), context=_bounded(prompt, 16_000), role="leaf", correlation_id=f"slm-{role}-{uuid.uuid4().hex}"))
            return {"ok": True, "handle": handle.to_dict()}
        except Exception as exc:
            if "parent session" in str(exc):
                # Hermes starts an advisor only as a child of a running agent turn; a slash command
                # typed outside a conversation has none (issue #155). Say what works instead.
                return {"ok": False, "error": (
                    "Hermes can start an SLM advisor only during a chat turn. Ask Hermes in a chat, "
                    f"for example: \"use the slm_agent tool with the {role} advisor to {goal.strip()[:80]}\".")}
            return {"ok": False, "error": _bounded(exc, 500)}

    def agent_tool(self, role: str = "", goal: str = "", **_: Any) -> dict[str, Any]:
        return self._launch(role, goal)

    def agent_status_tool(self, handle: dict[str, Any] | None = None, **_: Any) -> dict[str, Any]:
        try:
            return _json_result(self.ctx.subagent_lifecycle.status(_deserialize_handle(handle or {})))
        except Exception as exc:
            return {"ok": False, "error": _bounded(exc, 500)}

    def agent_cancel_tool(self, handle: dict[str, Any] | None = None, **_: Any) -> dict[str, Any]:
        try:
            return _json_result(self.ctx.subagent_lifecycle.cancel(_deserialize_handle(handle or {}), reason="User requested cancellation"))
        except Exception as exc:
            return {"ok": False, "error": _bounded(exc, 500)}

    def agent_result_tool(self, handle: dict[str, Any] | None = None, **_: Any) -> dict[str, Any]:
        try:
            return _json_result(self.ctx.subagent_lifecycle.result(_deserialize_handle(handle or {})))
        except Exception as exc:
            return {"ok": False, "error": _bounded(exc, 500)}

    def slash_agent(self, raw_args: str) -> str:
        role, _, goal = raw_args.strip().partition(" ")
        return json.dumps(self._launch(role, goal), sort_keys=True)

    def slash_agent_status(self, raw_args: str) -> str:
        try:
            return json.dumps(self.agent_status_tool(json.loads(raw_args)), sort_keys=True)
        except ValueError:
            return "Usage: /slm-agent-status <JSON handle from /slm-agent>"

    def slash_agent_cancel(self, raw_args: str) -> str:
        try:
            return json.dumps(self.agent_cancel_tool(json.loads(raw_args)), sort_keys=True)
        except ValueError:
            return "Usage: /slm-agent-cancel <JSON handle from /slm-agent>"

    def slash_agent_result(self, raw_args: str) -> str:
        try:
            return json.dumps(self.agent_result_tool(json.loads(raw_args)), sort_keys=True)
        except ValueError:
            return "Usage: /slm-agent-result <JSON handle from /slm-agent>"

    def slash_router(self, raw_args: str, forced: str | None = None) -> str:
        try:
            argv = shlex.split(raw_args)
        except ValueError as exc:
            return f"Invalid arguments: {exc}"
        if forced:
            argv.insert(0, forced)
        if not argv:
            return "Usage: /slm <command> [args]. Use /slm help for the SLM command tree."
        command = INVENTORY["aliases"].get(argv[0], argv[0])
        if command not in COMMANDS:
            return f"Unsupported SLM command: {argv[0]}"
        needs_confirm = command in HIGH_IMPACT or _has_high_impact_flag(command, argv)
        if needs_confirm and "CONFIRM" not in argv:
            return f"Preview required. Re-run /slm {' '.join(argv)} CONFIRM to execute this high-impact command."
        argv = [arg for arg in argv if arg != "CONFIRM"]
        argv[0] = command
        if self._mode() == "remote":
            return _REMOTE.run_remote(self.ctx, argv, "", self._remote_health, _RELEASE_SLM_VERSION)
        binary = shutil.which("slm")
        if not binary:
            return ("SLM CLI is unavailable on this machine. If SLM runs on another computer, set "
                    "plugins.entries.superlocalmemory.settings.connection: remote (docs/hermes.md#remote). "
                    "The Hermes plugin never installs Python packages.")
        if not _supported_slm(binary):
            release = ".".join(str(part) for part in _RELEASE_SLM_VERSION)
            return (f"Hermes SLM plugin needs SLM CLI {release} or a newer {_RELEASE_SLM_VERSION[0]}.x "
                    "from the owning runtime; this one is older, a different major version, or "
                    f"unverifiable. Upgrade SLM, or move the plugin to its release: {_REMOTE.REINSTALL_HINT}")
        argv[0] = command
        # /slm runs the CLI and works without the grant; the hooks do not. Probed
        # only once the local CLI is confirmed, so a bad setting sends nothing.
        notice = ""
        if command == "status" and self._mcp("get_version", {}).get("grant_missing"):
            notice = "WARNING: " + GRANT_FIX + "\n\n"
        if "--json" not in argv and command not in {"mcp", "dashboard", "serve", "proxy", "warmup", "setup"}:
            argv.append("--json")
        try:
            completed = subprocess.run([binary, *argv], text=True, capture_output=True, timeout=30, check=False)
        except (OSError, subprocess.TimeoutExpired) as exc:
            return f"SLM command unavailable: {_bounded(exc, 500)}"
        return notice + _bounded(completed.stdout or completed.stderr or f"slm exited {completed.returncode}")


def register(ctx: Any) -> None:
    plugin = SlmHermesPlugin(ctx)
    if connection_mode(ctx) == "remote":
        # Only skills that work against an SLM on another computer.
        for skill in _REMOTE.REMOTE_SKILLS:
            ctx.register_skill(skill, ROOT / "skills" / skill / "SKILL.md")
    else:
        _register_all_skills(ctx)
    _register_runtime(ctx, plugin)


def _register_all_skills(ctx: Any) -> None:
    # Explicit registrations keep generated output auditable and make a missing skill visible in doctor tests.
    ctx.register_skill("slm-cache", ROOT / "skills" / "slm-cache" / "SKILL.md")
    ctx.register_skill("slm-cli", ROOT / "skills" / "slm-cli" / "SKILL.md")
    ctx.register_skill("slm-compress", ROOT / "skills" / "slm-compress" / "SKILL.md")
    ctx.register_skill("slm-governance", ROOT / "skills" / "slm-governance" / "SKILL.md")
    ctx.register_skill("slm-graph", ROOT / "skills" / "slm-graph" / "SKILL.md")
    ctx.register_skill("slm-loop", ROOT / "skills" / "slm-loop" / "SKILL.md")
    ctx.register_skill("slm-mesh", ROOT / "skills" / "slm-mesh" / "SKILL.md")
    ctx.register_skill("slm-profile", ROOT / "skills" / "slm-profile" / "SKILL.md")
    ctx.register_skill("slm-recall", ROOT / "skills" / "slm-recall" / "SKILL.md")
    ctx.register_skill("slm-remember", ROOT / "skills" / "slm-remember" / "SKILL.md")
    ctx.register_skill("slm-scope", ROOT / "skills" / "slm-scope" / "SKILL.md")
    ctx.register_skill("slm-session", ROOT / "skills" / "slm-session" / "SKILL.md")
    ctx.register_skill("slm-status", ROOT / "skills" / "slm-status" / "SKILL.md")
    ctx.register_skill("slm-bot-memory", ROOT / "skills" / "slm-bot-memory" / "SKILL.md")
    ctx.register_skill("slm-getting-started-bot", ROOT / "skills" / "slm-getting-started-bot" / "SKILL.md")
    ctx.register_skill("slm-media", ROOT / "skills" / "slm-media" / "SKILL.md")
    ctx.register_skill("slm-web-access", ROOT / "skills" / "slm-web-access" / "SKILL.md")


def _register_runtime(ctx: Any, plugin: SlmHermesPlugin) -> None:
    for hook in ("on_session_start", "pre_llm_call", "pre_tool_call", "post_tool_call", "post_llm_call", "on_session_end", "on_session_finalize", "on_session_reset", "on_skill_lifecycle", "subagent_start", "subagent_stop"):
        ctx.register_hook(hook, getattr(plugin, hook))
    ctx.register_command("slm", plugin.slash_router, "Run a SuperLocalMemory command", "<command> [args]")
    for command in COMMANDS:
        ctx.register_command(f"slm-{command}", lambda raw_args, command=command: plugin.slash_router(raw_args, command), f"SLM {command}", "[args]")
    ctx.register_command("slm-agent", plugin.slash_agent, "Launch a bounded SLM advisor child", "<role> <goal>")
    ctx.register_command("slm-agent-status", plugin.slash_agent_status, "Inspect an SLM advisor child", "<handle-json>")
    ctx.register_command("slm-agent-cancel", plugin.slash_agent_cancel, "Cancel an SLM advisor child", "<handle-json>")
    ctx.register_command("slm-agent-result", plugin.slash_agent_result, "Get an SLM advisor child result", "<handle-json>")
    ctx.register_tool("slm_agent", "slm", {"type": "object", "properties": {"role": {"type": "string", "enum": sorted(ROLES)}, "goal": {"type": "string"}}, "required": ["role", "goal"]}, plugin.agent_tool, description="Launch an explicit SLM advisor child agent")
    ctx.register_tool("slm_agent_status", "slm", {"type": "object", "properties": {"handle": {"type": "object"}}, "required": ["handle"]}, plugin.agent_status_tool, description="Inspect an SLM advisor child")
    ctx.register_tool("slm_agent_cancel", "slm", {"type": "object", "properties": {"handle": {"type": "object"}}, "required": ["handle"]}, plugin.agent_cancel_tool, description="Cancel an SLM advisor child")
    ctx.register_tool("slm_agent_result", "slm", {"type": "object", "properties": {"handle": {"type": "object"}}, "required": ["handle"]}, plugin.agent_result_tool, description="Get an SLM advisor child result")
