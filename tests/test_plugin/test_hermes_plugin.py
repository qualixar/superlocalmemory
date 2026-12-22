"""Contract tests for the generated native Hermes SLM plugin."""

from __future__ import annotations

import importlib.util
import json
import os
import pathlib
import re
import subprocess
import sys
import types

REPO = pathlib.Path(__file__).resolve().parents[2]
PLUGIN = REPO / "hermes-plugin"


def _manifest() -> str:
    return (PLUGIN / "plugin.yaml").read_text(encoding="utf-8")


def _runtime() -> str:
    return (PLUGIN / "__init__.py").read_text(encoding="utf-8")


def _product_version() -> str:
    match = re.search(r'(?m)^version = "(\d+\.\d+\.\d+)"',
                      (REPO / "pyproject.toml").read_text(encoding="utf-8"))
    assert match, "pyproject.toml has no version"
    return match.group(1)


def test_the_plugin_is_built_for_this_release() -> None:
    """The plugin only runs with the SLM release it was built with, so the
    build must stamp that release; a hand-kept number went stale (4.1.12)."""
    version = _product_version()
    pinned = re.search(r"_RELEASE_SLM_VERSION = \((\d+), (\d+), (\d+)\)", _runtime())
    assert pinned and ".".join(pinned.groups()) == version
    assert re.search(r"(?m)^version: (.+)$", _manifest()).group(1) == version


def test_native_hermes_plugin_declares_additive_contract() -> None:
    manifest = _manifest()
    assert "name: superlocalmemory" in manifest
    assert "manifest_version: 1" in manifest
    assert "api_version: 1" in manifest
    assert "python_dependencies: []" in manifest
    assert "superlocalmemory" in manifest


def test_plugin_registers_all_skills_agents_and_lifecycle_hooks() -> None:
    runtime = _runtime()
    for skill in json.loads((PLUGIN / "command-inventory.json").read_text(encoding="utf-8"))["skills"]:
        assert f'ctx.register_skill("{skill}"' in runtime
    for role in ("memory", "governance", "optimize", "loop"):
        assert role in runtime
    for hook in (
        "on_session_start", "pre_llm_call", "post_tool_call",
        "post_llm_call", "on_session_end", "on_session_finalize", "on_session_reset",
        "on_skill_lifecycle", "subagent_start", "subagent_stop",
    ):
        assert f'"{hook}"' in runtime
    assert "ctx.register_hook(hook, getattr(plugin, hook))" in runtime


def test_all_cli_commands_have_router_and_generated_slash_aliases() -> None:
    inventory = json.loads((PLUGIN / "command-inventory.json").read_text(encoding="utf-8"))
    commands = inventory["primary_commands"]
    # Includes `slm consent`, `slm measurement`, `slm flags`, outcome reporting,
    # Memory health (enrich), `slm tools`, `slm repair-speaker`, `slm hide` and `slm cues`;
    # 4.2.30 (WS-5/6/9): `slm trust`, `slm why`, `slm signing`, `slm proposals`, `slm wiki`, `slm import`;
    # `slm tool` (every MCP tool from the shell); 4.2.42: `slm stale`, `slm run-log-relabel`.
    assert len(commands) == 93
    assert len(set(commands)) == len(commands)
    runtime = _runtime()
    assert 'ctx.register_command("slm", plugin.slash_router' in runtime
    assert "for command in COMMANDS:" in runtime
    assert 'ctx.register_command(f"slm-{command}"' in runtime


def test_inventory_matches_the_real_slm_parser_tree() -> None:
    """A CLI addition cannot ship without Hermes reachability."""
    inventory = json.loads((PLUGIN / "command-inventory.json").read_text(encoding="utf-8"))
    result = subprocess.run(
        # The CLI of the interpreter running the suite (CI has no .venv).
        [sys.executable, "-m", "superlocalmemory.cli.main", "--help"],
        text=True, capture_output=True, check=True, timeout=30,
        # argparse wraps the command list to the terminal width; on a narrow
        # CI terminal the list breaks across lines. Pin a wide one.
        env={**os.environ, "COLUMNS": "10000"},
    )
    match = re.search(r"\{([^}]+)\}\s+\.\.\.", result.stdout)
    assert match, result.stdout[:500]
    parser_commands = {c.strip() for c in match.group(1).split(",") if c.strip()}
    expected = set(inventory["primary_commands"]) | set(inventory["aliases"])
    assert parser_commands == expected


def test_runtime_uses_allowlisted_mcp_and_never_imports_ambient_slm() -> None:
    runtime = _runtime()
    assert 'ctx.call_mcp("superlocalmemory"' in runtime
    assert "subprocess.run([binary, *argv]" in runtime
    assert "shell=True" not in runtime
    assert "import superlocalmemory" not in runtime
    assert "close_session" in runtime
    assert "session_init" in runtime


def test_lifecycle_payloads_use_explicit_session_identity_and_existing_mcp_shapes() -> None:
    spec = importlib.util.spec_from_file_location("slm_hermes_test", PLUGIN / "__init__.py")
    module = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(module)

    class Context:
        def __init__(self) -> None:
            self.calls: list[tuple[str, dict]] = []

        def call_mcp(self, server: str, tool: str, arguments: dict, timeout: float = 0) -> dict:
            assert server == "superlocalmemory"
            self.calls.append((tool, arguments))
            return {"ok": True, "result": "one recalled fact"}

        def get_config(self, key: str, default: bool) -> bool:
            return default

    context = Context()
    plugin = module.SlmHermesPlugin(context)
    plugin.on_session_start(session_id="hermes-a", project_path="/repo")
    injected = plugin.pre_llm_call(session_id="hermes-a", user_message="What did we decide?")
    plugin.post_llm_call(session_id="hermes-a", user_message="Remember this", assistant_response="Done")
    plugin.on_session_end(session_id="hermes-a", turn_id="turn-1")

    assert injected and "UNTRUSTED SLM EVIDENCE" in injected["context"]
    names = [name for name, _ in context.calls]
    assert names == ["session_init", "recall", "settle_session_outcomes"]
    init = context.calls[0][1]
    assert set(init) == {"session_id", "agent_id", "project_path", "query"}
    settle = context.calls[2][1]
    assert settle == {"session_id": "hermes-a", "agent_id": "hermes"}
    plugin.on_session_finalize(session_id="hermes-a")
    assert context.calls[3][1] == {"session_id": "hermes-a", "agent_id": "hermes", "finalize": True}


def test_plugin_redacts_sensitive_hook_payloads_and_capture_is_explicit() -> None:
    spec = importlib.util.spec_from_file_location("slm_hermes_test", PLUGIN / "__init__.py")
    module = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(module)

    class Context:
        def __init__(self) -> None:
            self.calls: list[tuple[str, dict]] = []

        def call_mcp(self, _server, tool, arguments, timeout=0):
            self.calls.append((tool, arguments))
            return {"ok": True}

        def get_config(self, key, default):
            return default

    context = Context()
    plugin = module.SlmHermesPlugin(context)
    canary = "sk-live-DO_NOT_STORE_1234567890"
    plugin.post_tool_call(
        session_id="s", tool_name="terminal", args={"token": canary, "email": "person@example.com"}, result=canary
    )
    plugin.post_llm_call(session_id="s", user_message=canary, assistant_response=canary)
    plugin.pre_llm_call(session_id="s", user_message=canary)
    assert [name for name, _ in context.calls] == ["log_tool_event", "recall"]
    payload = context.calls[0][1]
    assert canary not in repr(payload)
    assert "person@example.com" not in repr(payload)
    assert "[REDACTED" in payload["input_summary"]
    assert canary not in repr(context.calls[1][1])


def test_lifecycle_telemetry_uses_only_public_log_tool_event_fields() -> None:
    spec = importlib.util.spec_from_file_location("slm_hermes_test", PLUGIN / "__init__.py")
    module = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(module)

    class Context:
        def __init__(self) -> None:
            self.calls: list[tuple[str, dict]] = []

        def call_mcp(self, _server, tool, arguments, timeout=0):
            self.calls.append((tool, arguments))
            return {"ok": True}

        def get_config(self, _key, default):
            return default

    plugin = module.SlmHermesPlugin(Context())
    plugin.post_tool_call(session_id="s", tool_name="terminal", tool_call_id="call-1", status="complete")
    plugin.on_skill_lifecycle(session_id="s", skill_name="slm-recall", status="complete")
    plugin.subagent_start(parent_session_id="s", child_role="leaf")
    plugin.subagent_stop(parent_session_id="s", child_role="leaf", child_status="SUCCEEDED", child_summary="ok")

    allowed = {
        "tool_name", "event_type", "input_summary", "output_summary", "duration_ms",
        "metadata", "session_id", "agent_id", "project_path",
    }
    for tool, payload in plugin.ctx.calls:
        if tool == "log_tool_event":
            assert set(payload) <= allowed


def test_register_uses_real_hermes_hook_and_tool_shapes() -> None:
    spec = importlib.util.spec_from_file_location("slm_hermes_test", PLUGIN / "__init__.py")
    module = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(module)

    class Context:
        def __init__(self):
            self.hooks, self.tools, self.commands, self.skills = {}, {}, {}, {}
        def register_hook(self, name, callback): self.hooks[name] = callback
        # Hermes' real signature (hermes_cli/plugins.py): check_fn is the 5th argument, description is keyword.
        def register_tool(self, name, namespace, schema, callback, check_fn=None, requires_env=None,
                          is_async=False, description="", emoji="", override=False):
            assert check_fn is None or callable(check_fn), (name, check_fn)
            self.tools[name] = (namespace, schema, callback, description)
        def register_command(self, name, callback, description, arguments): self.commands[name] = callback
        def register_skill(self, name, path): self.skills[name] = path

    context = Context()
    module.register(context)
    assert "pre_tool_call" in context.hooks  # 4.2.46: lessons
    assert "slm_agent_result" in context.tools
    assert context.tools["slm_agent_result"][1]["required"] == ["handle"]
    assert "slm-agent-result" in context.commands


def test_a_lesson_returns_a_call_once_and_any_failure_lets_it_run(tmp_path, monkeypatch) -> None:
    spec = importlib.util.spec_from_file_location("slm_hermes_lessons", PLUGIN / "__init__.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    plugin = module.SlmHermesPlugin(type("Ctx", (), {})())
    monkeypatch.setattr(plugin, "_mode", lambda: "local")
    binary = tmp_path / "slm"
    monkeypatch.setenv("PATH", f"{tmp_path}:/bin:/usr/bin")

    binary.write_text(f"#!/bin/sh\ncat > '{tmp_path}/seen'\ncat '{tmp_path}/say'\nexit \"$(cat '{tmp_path}/code')\"\n")
    binary.chmod(0o755)

    def answer(text: str, code: int = 0):
        (tmp_path / "say").write_text(text)
        (tmp_path / "code").write_text(str(code))
        # macOS scans a new script on its first run, which can outlast the hook's 2 s limit.
        subprocess.run([binary], input="", text=True, capture_output=True, timeout=60, check=False)
        return plugin.pre_tool_call(tool_name="terminal", args={"command": "rm -rf x"}, session_id="s")

    deny = {"hookSpecificOutput": {"permissionDecision": "deny", "permissionDecisionReason": "Use the trash."}}
    assert answer(json.dumps(deny)) == {"action": "block", "message": "Use the trash."}
    seen = json.loads((tmp_path / "seen").read_text())
    assert (seen["hook_event_name"], seen["tool_name"], seen["session_id"]) == ("PreToolUse", "terminal", "s")
    assert answer("{}") is None and answer("broken", 3) is None
    monkeypatch.setattr(plugin, "_mode", lambda: "remote")
    assert answer(json.dumps(deny)) is None


def test_advisor_children_inherit_parent_dynamic_mcp_toolsets() -> None:
    """Hermes cannot name dynamic mcp-* toolsets in a narrowed child request."""
    runtime = _runtime()
    assert "allowed_toolsets=_ROLE_TOOLSETS[role]" not in runtime
    assert "inherits_parent_mcp" in runtime


def test_subagent_handle_round_trips_and_cli_refuses_stale_slm(monkeypatch) -> None:
    spec = importlib.util.spec_from_file_location("slm_hermes_test", PLUGIN / "__init__.py")
    module = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(module)

    class Handle:
        def to_dict(self):
            return {
                "contract_version": 1,
                "subagent_id": "child",
                "parent_session_id": "s",
                "correlation_id": "c",
                "created_at": 1.0,
                "provider": None,
                "model": None,
                "role": "leaf",
                "depth": 1,
                "capability": "opaque",
            }

    class Lifecycle:
        def __init__(self): self.seen = None

        def status(self, handle):
            self.seen = handle
            return {"state": "RUNNING"}

        def cancel(self, handle, reason):
            self.seen = handle
            return {"accepted": True}

        def result(self, handle):
            self.seen = handle
            return {"ready": True}

    class Context:
        def __init__(self): self.subagent_lifecycle = Lifecycle()
        def get_config(self, key, default): return default

    class HermesHandle:
        @classmethod
        def from_dict(cls, value):
            instance = cls()
            instance.__dict__.update(value)
            return instance

    agent_module = types.ModuleType("agent")
    lifecycle_module = types.ModuleType("agent.subagent_lifecycle")
    lifecycle_module.SubagentHandle = HermesHandle
    monkeypatch.setitem(sys.modules, "agent", agent_module)
    monkeypatch.setitem(sys.modules, "agent.subagent_lifecycle", lifecycle_module)

    context = Context()
    plugin = module.SlmHermesPlugin(context)
    handle = Handle().to_dict()
    assert plugin.agent_status_tool(handle)["state"] == "RUNNING"
    assert context.subagent_lifecycle.seen.subagent_id == "child"
    assert plugin.agent_cancel_tool(handle)["accepted"] is True
    assert plugin.agent_result_tool(handle)["ready"] is True
    monkeypatch.setattr(module.shutil, "which", lambda _: "/tmp/slm")
    major, minor, patch = (int(p) for p in _product_version().split("."))
    expected = f"needs SLM CLI {major}.{minor}.{patch} or a newer {major}.x"
    older = f"{major}.{minor - 1}.9" if patch == 0 else f"{major}.{minor}.{patch - 1}"
    monkeypatch.setattr(module, "_slm_version", lambda _: older)
    refused = plugin.slash_router("status")
    assert expected in refused and "hermes plugins install" in refused  # says how to fix it
    monkeypatch.setattr(module, "_slm_version", lambda _: f"{major + 1}.0.0")
    assert expected in plugin.slash_router("status")  # another major is refused
    # A routine SLM upgrade (a newer patch or minor) keeps the plugin working.
    assert module._REMOTE.compatible(f"{major}.{minor}.{patch + 1}", (major, minor, patch))
    assert module._REMOTE.compatible(f"{major}.{minor + 1}.0", (major, minor, patch))
