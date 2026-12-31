# Copyright (c) 2026 Varun Pratap Bhardwaj / Qualixar
# Licensed under AGPL-3.0-or-later - see LICENSE file
# Part of SuperLocalMemory v4.2.35 — Antigravity 2.x Plugin Full Parity Tests

"""Behavioral tests for antigravity-plugin/scripts/antigravity_hook_adapter.py (v4.2.35).

Verifies all 6 v4.2.34->v4.2.35 parity fixes:
  1. Persistent session markers under $SLM_DATA_DIR/.agy_session_markers (survives Stop).
  2. Antigravity 2.x ``systemMessage.systemMessage`` envelope.
  3. Forwarding ``session_id`` (conversationId), ``cwd``, and normalized Antigravity 2.x
     + legacy tool names to ``post_tool_outcome`` and ``checkpoint``.
  4. Returning ``before_web``, ``cue``, and turn-2+ ``auto_recall`` stdout back to host.
  5. Root ``hooks.json`` matchers covering both Antigravity 2.x and legacy tool names.
"""

from __future__ import annotations

import json
import os
import platform
import uuid
from pathlib import Path

import pytest

from tests.test_plugin._plugin_sandbox import (
    REPO,
    SYSTEM_PATH,
    run,
    stub_slm,
    system_path_has_slm,
)

pytestmark = [
    pytest.mark.skipif(platform.system() == "Windows", reason="POSIX shell hooks"),
    pytest.mark.skipif(system_path_has_slm(), reason="an slm in /usr/bin or /bin defeats the sandbox"),
]

ANTIGRAVITY = REPO / "antigravity-plugin"
ADAPTER = ANTIGRAVITY / "scripts" / "antigravity_hook_adapter.py"
ROOT_HOOKS = ANTIGRAVITY / "hooks.json"


def _env(tmp_path: Path) -> dict[str, str]:
    from tests._portable import GUARD_ENV

    home = tmp_path / "home"
    home.mkdir(exist_ok=True)
    return {
        "HOME": str(home),
        "PATH": SYSTEM_PATH,
        "SLM_DATA_DIR": str(tmp_path / "slm-data"),
        **GUARD_ENV,
    }


def test_pre_invocation_fires_once_survives_stop_and_runs_auto_recall_on_turn_2(tmp_path):
    stub_slm(tmp_path / "slm-data" / "venv" / "bin" / "slm", "venv")
    env = _env(tmp_path)
    cid = f"conv-{uuid.uuid4().hex}"

    # Turn 1: mandate + start emitted via systemMessage.systemMessage
    r1 = run(
        ["python3", str(ADAPTER), "pre-invocation"],
        env,
        stdin=json.dumps({"conversationId": cid, "workspacePaths": ["/repo"]}),
    )
    assert r1.returncode == 0
    out1 = json.loads(r1.stdout)
    ctx1 = out1["injectSteps"][0]["systemMessage"]["systemMessage"]
    assert "ARGS:hook mandate" in ctx1 and "ARGS:hook start" in ctx1

    # Stop fires at end of Turn 1 — MUST NOT erase the session marker!
    r_stop = run(
        ["python3", str(ADAPTER), "stop"],
        env,
        stdin=json.dumps({"conversationId": cid, "workspacePaths": ["/repo"]}),
    )
    assert r_stop.returncode == 0
    assert json.loads(r_stop.stdout)["decision"] == "allow"

    # Turn 2 without prompt -> empty injectSteps (no duplicate mandate/start!)
    r2 = run(
        ["python3", str(ADAPTER), "pre-invocation"],
        env,
        stdin=json.dumps({"conversationId": cid, "workspacePaths": ["/repo"]}),
    )
    assert r2.returncode == 0
    assert json.loads(r2.stdout) == {"injectSteps": []}

    # Turn 2 WITH prompt -> runs auto_recall (not mandate/start!)
    r3 = run(
        ["python3", str(ADAPTER), "pre-invocation"],
        env,
        stdin=json.dumps({
            "conversationId": cid,
            "workspacePaths": ["/repo"],
            "prompt": "How did we configure the SQLite cache invalidation hook?",
        }),
    )
    assert r3.returncode == 0
    out3 = json.loads(r3.stdout)
    ctx3 = out3["injectSteps"][0]["systemMessage"]["systemMessage"]
    assert "ARGS:hook auto_recall" in ctx3
    assert "ARGS:hook mandate" not in ctx3


def _pre_tool(env, conv, tool="search_web", query="superlocalmemory cache"):
    return run(
        ["python3", str(ADAPTER), "pre-tool"],
        env,
        stdin=json.dumps({
            "conversationId": conv,
            "cwd": "/repo",
            "toolCall": {"name": tool, "args": {"query": query}},
        }),
    )


def _pre_invocation(env, conv, *, turn=2, prompt=None):
    data = {"conversationId": conv, "workspacePaths": ["/repo"], "invocationNum": turn}
    if prompt:
        data["prompt"] = prompt
    return run(["python3", str(ADAPTER), "pre-invocation"], env, stdin=json.dumps(data))


def _injected(result):
    """The single injected message text, or None when nothing was injected."""
    steps = json.loads(result.stdout)["injectSteps"]
    if not steps:
        return None
    assert len(steps) == 1
    return steps[0]["systemMessage"]["systemMessage"]


def _cue_files(tmp_path):
    folder = tmp_path / "slm-data" / ".agy_session_markers"
    return sorted(folder.glob("*.cue")) if folder.exists() else []


def test_pre_tool_hands_the_reminder_to_the_next_invocation_not_to_systemMessage(tmp_path):
    """Antigravity ignores systemMessage from PreToolUse, so the text waits in a file."""
    stub_slm(tmp_path / "slm-data" / "venv" / "bin" / "slm", "venv")
    env = _env(tmp_path)

    r = _pre_tool(env, "conv-web-1")

    assert r.returncode == 0
    assert json.loads(r.stdout) == {"decision": "allow"}
    cues = _cue_files(tmp_path)
    assert len(cues) == 1
    text = cues[0].read_text(encoding="utf-8")
    assert "ARGS:hook before_web" in text and "ARGS:hook cue" in text
    assert '"session_id": "conv-web-1"' in text
    assert not list(cues[0].parent.glob("*.tmp*")), "no temp file is left behind"


def test_the_reminder_reaches_the_agent_exactly_once(tmp_path):
    stub_slm(tmp_path / "slm-data" / "venv" / "bin" / "slm", "venv")
    env = _env(tmp_path)
    _pre_tool(env, "conv-once")

    first = _injected(_pre_invocation(env, "conv-once"))
    second = _injected(_pre_invocation(env, "conv-once"))

    assert first is not None
    assert "ARGS:hook before_web" in first and "ARGS:hook cue" in first
    assert first.count("ARGS:hook before_web") == 1
    assert second is None
    assert _cue_files(tmp_path) == []


def test_the_reminder_comes_before_recalled_text_in_one_message(tmp_path):
    stub_slm(tmp_path / "slm-data" / "venv" / "bin" / "slm", "venv")
    env = _env(tmp_path)
    _pre_invocation(env, "conv-both", turn=0)  # the conversation's start
    _pre_tool(env, "conv-both")

    r = _pre_invocation(env, "conv-both", turn=0, prompt="How did we configure the SQLite cache hook?")

    text = _injected(r)
    assert "ARGS:hook cue" in text and "ARGS:hook auto_recall" in text
    assert text.index("ARGS:hook cue") < text.index("ARGS:hook auto_recall")
    assert len(json.loads(r.stdout)["injectSteps"]) == 1


def test_two_conversations_do_not_mix_their_reminders(tmp_path):
    stub_slm(tmp_path / "slm-data" / "venv" / "bin" / "slm", "venv")
    env = _env(tmp_path)
    _pre_tool(env, "conv-alpha", query="alpha topic")
    _pre_tool(env, "conv-beta", query="beta topic")

    beta = _injected(_pre_invocation(env, "conv-beta"))
    alpha = _injected(_pre_invocation(env, "conv-alpha"))

    assert "beta topic" in beta and "alpha topic" not in beta
    assert "alpha topic" in alpha and "beta topic" not in alpha
    assert _cue_files(tmp_path) == []


def test_an_invocation_with_no_reminder_and_no_prompt_injects_nothing(tmp_path):
    stub_slm(tmp_path / "slm-data" / "venv" / "bin" / "slm", "venv")

    r = _pre_invocation(_env(tmp_path), "conv-quiet")

    assert json.loads(r.stdout) == {"injectSteps": []}


def test_a_long_reminder_is_cut_to_4000_characters(tmp_path):
    stub_slm(tmp_path / "slm-data" / "venv" / "bin" / "slm", "venv")
    env = _env(tmp_path)
    _pre_tool(env, "conv-long", query="x" * 6000)

    cue = _cue_files(tmp_path)[0].read_text(encoding="utf-8")
    assert len(cue) == 4000
    assert len(_injected(_pre_invocation(env, "conv-long"))) == 4000


def test_with_no_conversation_id_the_reminder_is_dropped(tmp_path):
    stub_slm(tmp_path / "slm-data" / "venv" / "bin" / "slm", "venv")
    env = _env(tmp_path)

    r = run(
        ["python3", str(ADAPTER), "pre-tool"],
        env,
        stdin=json.dumps({"cwd": "/repo", "toolCall": {"name": "search_web", "args": {"query": "q"}}}),
    )

    assert r.returncode == 0 and json.loads(r.stdout) == {"decision": "allow"}
    assert _cue_files(tmp_path) == []
    assert not (tmp_path / "slm-data" / ".agy_session_markers").exists() or not any(
        (tmp_path / "slm-data" / ".agy_session_markers").iterdir())


@pytest.mark.skipif(hasattr(os, "geteuid") and os.geteuid() == 0,
                    reason="root ignores directory permissions")
def test_an_unwritable_marker_folder_drops_the_reminder_without_failing(tmp_path):
    stub_slm(tmp_path / "slm-data" / "venv" / "bin" / "slm", "venv")
    env = _env(tmp_path)
    folder = tmp_path / "slm-data" / ".agy_session_markers"
    folder.mkdir(parents=True)
    folder.chmod(0o500)
    try:
        r = _pre_tool(env, "conv-locked")
    finally:
        folder.chmod(0o700)

    assert r.returncode == 0
    assert json.loads(r.stdout) == {"decision": "allow"}
    assert list(folder.iterdir()) == []


def test_a_reminder_from_a_tool_that_needs_none_writes_nothing(tmp_path):
    """A tool outside the cue set (and not a web tool) produces no text, so no file."""
    stub_slm(tmp_path / "slm-data" / "venv" / "bin" / "slm", "venv")
    env = _env(tmp_path)

    r = _pre_tool(env, "conv-none", tool="search_files")

    assert json.loads(r.stdout) == {"decision": "allow"}
    assert _cue_files(tmp_path) == []


def test_the_generated_adapter_never_returns_systemMessage_from_pre_tool():
    source = ADAPTER.read_text(encoding="utf-8")
    pre_tool = source[source.index('elif event == "pre-tool"'):source.index('elif event == "post-tool"')]
    assert "systemMessage" not in pre_tool


def test_post_tool_forwards_session_id_and_normalized_antigravity_2_tool_names(tmp_path):
    # Write a small stub that records every hook invocation payload to a log file
    log_file = tmp_path / "hook_calls.jsonl"
    slm_bin = tmp_path / "slm-data" / "venv" / "bin" / "slm"
    slm_bin.parent.mkdir(parents=True, exist_ok=True)
    slm_bin.write_text(
        "#!/usr/bin/env python3\n"
        "import json, sys\n"
        f"with open({str(log_file)!r}, 'a', encoding='utf-8') as f:\n"
        "    f.write(json.dumps({'args': sys.argv[1:], 'stdin': sys.stdin.read()}) + '\\n')\n"
        "print('{}')\n",
        encoding="utf-8",
    )
    slm_bin.chmod(0o755)

    r = run(
        ["python3", str(ADAPTER), "post-tool"],
        _env(tmp_path),
        stdin=json.dumps({
            "conversationId": "conv-edit-42",
            "workspacePaths": ["/repo"],
            "toolCall": {"name": "edit_file", "args": {"Path": "/repo/app.py"}},
            "toolResponse": "ok",
        }),
    )
    assert r.returncode == 0
    assert json.loads(r.stdout) == {}

    calls = [json.loads(line) for line in log_file.read_text(encoding="utf-8").splitlines()]
    actions = [c["args"] for c in calls]
    assert ["hook", "post_tool_outcome"] in actions
    assert ["hook", "checkpoint"] in actions

    payload = json.loads(calls[0]["stdin"])
    assert payload["session_id"] == "conv-edit-42"
    assert payload["tool_name"] == "Edit"
    assert payload["raw_tool_name"] == "edit_file"
    assert payload["tool_input"]["file_path"] == "/repo/app.py"
    assert payload["cwd"] == "/repo"


def test_root_hooks_json_matches_antigravity_2_and_legacy_tools():
    data = json.loads(ROOT_HOOKS.read_text(encoding="utf-8"))["slm-lifecycle"]
    pre_matcher = data["PreToolUse"][0]["matcher"]
    post_matcher = data["PostToolUse"][0]["matcher"]
    for tool in ("search_web", "web_search", "web_fetch", "edit_file", "write_file", "read_file"):
        assert tool in pre_matcher
    for tool in (
        "read_file", "write_file", "edit_file", "run_command", "search_web",
        "invoke_subagent", "view_file", "write_to_file", "replace_file_content",
    ):
        assert tool in post_matcher


def test_every_tool_the_full_profile_offers_fits_antigravitys_64_character_limit():
    """Antigravity rejects a tool whose full name is over 64 characters; the one that
    is (observe_bounded_loop_evidence, 67) is switched off in mcp_config.json."""
    from superlocalmemory.mcp.profiles import _PROFILE_DEFINITIONS

    config = json.loads((ANTIGRAVITY / "mcp_config.json").read_text(encoding="utf-8"))
    server = config["mcpServers"]["superlocalmemory"]
    disabled = set(server.get("disabledTools", []))
    prefix = "mcp_superlocalmemory_superlocalmemory_"

    assert "observe_bounded_loop_evidence" in disabled
    assert len(prefix + "observe_bounded_loop_evidence") == 67
    assert disabled <= _PROFILE_DEFINITIONS["full"]
    too_long = [t for t in _PROFILE_DEFINITIONS["full"] - disabled if len(prefix + t) > 64]
    assert too_long == []
    # The server and its tool names are not renamed to get there.
    assert list(config["mcpServers"]) == ["superlocalmemory"]
    assert (ANTIGRAVITY / "scripts" / "antigravity_hook_adapter.py").exists()


def _calls(tmp_path, env, conv, steps):
    """What each PreInvocation of one conversation injected, as Antigravity sends them."""
    out = []
    for inv, message in steps:
        data = {"conversationId": conv, "rootConversationId": conv, "workspacePaths": ["/repo"],
                "lastUserInput": message, "hookEventName": "PreInvocation"}
        if inv is not None:
            data["invocationNum"] = inv
        r = run(["python3", str(ADAPTER), "pre-invocation"], env, stdin=json.dumps(data))
        text = _injected(r) or ""
        out.append("start" if "ARGS:hook start" in text else "recall" if "hook auto_recall" in text else "")
    return out


FIRST, SECOND = "How is the cache invalidated?", "Now write the failing test"


def test_a_message_is_recalled_once_however_many_steps_the_turn_takes(tmp_path):
    """PreInvocation runs before every model call with the same lastUserInput."""
    stub_slm(tmp_path / "slm-data" / "venv" / "bin" / "slm", "venv")
    got = _calls(tmp_path, _env(tmp_path), "steps", [
        (0, FIRST), (1, FIRST), (2, FIRST), (3, FIRST), (0, SECOND), (1, SECOND), (2, SECOND),
        (0, SECOND)])  # the same words sent again are a new message
    assert got == ["start", "", "", "", "recall", "", "", "recall"]


def test_a_host_without_invocation_numbers_recalls_once_per_message(tmp_path):
    stub_slm(tmp_path / "slm-data" / "venv" / "bin" / "slm", "venv")
    got = _calls(tmp_path, _env(tmp_path), "old", [
        (None, FIRST), (None, FIRST), (None, SECOND), (None, SECOND), (None, FIRST)])
    assert got == ["start", "", "recall", "", "recall"]


def test_a_tool_reminder_still_arrives_in_the_middle_of_a_turn(tmp_path):
    stub_slm(tmp_path / "slm-data" / "venv" / "bin" / "slm", "venv")
    env = _env(tmp_path)
    assert _calls(tmp_path, env, "mid", [(0, FIRST)]) == ["start"]
    _pre_tool(env, "mid")
    text = _injected(_pre_invocation(env, "mid", turn=1, prompt=FIRST))
    assert "ARGS:hook cue" in text and "auto_recall" not in text


def test_the_first_message_gets_its_own_memories_as_in_claude_code(tmp_path):
    stub_slm(tmp_path / "slm-data" / "venv" / "bin" / "slm", "venv")
    env = _env(tmp_path)
    data = {"conversationId": "c", "rootConversationId": "c", "invocationNum": 0,
            "workspacePaths": ["/repo"], "lastUserInput": FIRST}
    text = _injected(run(["python3", str(ADAPTER), "pre-invocation"], env, stdin=json.dumps(data)))
    assert text.index("hook mandate") < text.index("hook start") < text.index("hook auto_recall")
    data.update(conversationId="child", rootConversationId="c")  # a subagent is lite
    text = _injected(run(["python3", str(ADAPTER), "pre-invocation"], env, stdin=json.dumps(data)))
    assert "hook start" in text and "auto_recall" not in text


def _slm_says(tmp_path, answers):
    """An slm that answers each hook action with its own JSON."""
    from tests.test_plugin._plugin_sandbox import write_exe

    cases = "".join(f"*'hook {action}'*) echo '{json.dumps(out)}' ;; " for action, out in answers.items())
    write_exe(tmp_path / "slm-data" / "venv" / "bin" / "slm",
              "#!/bin/sh\ncase \"$1\" in --version) echo 'superlocalmemory 9.9.9'; exit 0;; esac\n"
              f"cat >/dev/null\ncase \"$*\" in {cases} esac\n")


def _search(env):
    r = run(["python3", str(ADAPTER), "pre-tool"], env, stdin=json.dumps(
        {"conversationId": "w", "toolCall": {"name": "search_web", "args": {"Query": "release steps"}}}))
    return json.loads(r.stdout)


def test_a_search_memory_can_answer_is_returned_with_the_memories(tmp_path):
    """Text parked for the next step arrives after the search has already run."""
    _slm_says(tmp_path, {"before_web": {"hookSpecificOutput": {
        "hookEventName": "PreToolUse", "permissionDecision": "deny",
        "permissionDecisionReason": "Read these memories first"}}})
    assert _search(_env(tmp_path)) == {"decision": "deny", "reason": "Read these memories first"}


def test_a_search_memory_does_not_stop_runs_and_its_note_follows(tmp_path):
    _slm_says(tmp_path, {"before_web": {"hookSpecificOutput": {
        "hookEventName": "PreToolUse", "additionalContext": "a memory beside the result"}}})
    env = _env(tmp_path)
    assert _search(env) == {"decision": "allow"}
    data = {"conversationId": "w", "invocationNum": 2, "workspacePaths": ["/repo"], "lastUserInput": FIRST}
    text = _injected(run(["python3", str(ADAPTER), "pre-invocation"], env, stdin=json.dumps(data)))
    assert "a memory beside the result" in text
