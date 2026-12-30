# Copyright (c) 2026 Varun Pratap Bhardwaj / Qualixar
# Licensed under AGPL-3.0-or-later - see LICENSE file
"""4.2.47: a hook's text must arrive, in the shape each app reads.

The web hook printed plain text, which Claude Code and Codex drop on PreToolUse; Copilot drops
any plain text; Grok drops what a session start or a message hook returns. All exited 0."""

from __future__ import annotations

import io
import json
import os
from pathlib import Path

import pytest

from superlocalmemory.hooks import before_web_hook as web
from superlocalmemory.hooks import hook_handlers, host_output

REPO = Path(__file__).resolve().parents[2]
MEMORY = "The release is a tag push; CI publishes."


@pytest.fixture(autouse=True)
def _data(tmp_path, monkeypatch):
    monkeypatch.setenv("SLM_DATA_DIR", str(tmp_path))
    for name in ("SLM_CLIENT", "GROK_WORKSPACE_ROOT", "GROK_SESSION_ID"):
        monkeypatch.delenv(name, raising=False)


def _web(monkeypatch, capsys, query="slm release steps", tool="WebSearch", session="s", found=MEMORY):
    monkeypatch.setattr(web, "_queue_context", lambda *a: found)
    monkeypatch.setattr(web, "_lookup_l2_web_cache", lambda q: "")
    key = "url" if tool == "WebFetch" else "query"
    monkeypatch.setattr("sys.stdin", io.StringIO(json.dumps(
        {"session_id": session, "tool_name": tool, "tool_input": {key: query}})))
    assert web.main() == 0
    out = capsys.readouterr().out
    return json.loads(out)["hookSpecificOutput"] if out else None


def test_a_search_memory_can_answer_is_returned_once_then_runs(monkeypatch, capsys):
    first = _web(monkeypatch, capsys)
    assert first["hookEventName"] == "PreToolUse" and first["permissionDecision"] == "deny"
    assert MEMORY in first["permissionDecisionReason"]
    assert "same call again" in first["permissionDecisionReason"]
    again = _web(monkeypatch, capsys, query="SLM  release steps")
    assert "permissionDecision" not in again and MEMORY in again["additionalContext"]
    assert _web(monkeypatch, capsys, session="other")["permissionDecision"] == "deny"


def test_a_page_fetch_is_never_stopped(monkeypatch, capsys):
    out = _web(monkeypatch, capsys, query="https://example.com/a", tool="WebFetch")
    assert "permissionDecision" not in out and MEMORY in out["additionalContext"]


def test_a_search_memory_knows_nothing_about_runs_untouched(monkeypatch, capsys):
    assert _web(monkeypatch, capsys, found="") is None


def test_a_conversation_is_stopped_at_most_five_times(monkeypatch, capsys):
    got = [_web(monkeypatch, capsys, query=f"topic number {n}") for n in range(7)]
    assert [("permissionDecision" in g) for g in got] == [True] * 5 + [False] * 2


def test_no_session_id_never_stops_a_search(monkeypatch, capsys):
    assert "permissionDecision" not in _web(monkeypatch, capsys, session="")


def test_copilot_gets_the_flat_reply_too(monkeypatch, capsys):
    monkeypatch.setenv("SLM_CLIENT", "copilot")
    monkeypatch.setattr(web, "_queue_context", lambda *a: MEMORY)
    monkeypatch.setattr("sys.stdin", io.StringIO(json.dumps(
        {"session_id": "s", "tool_name": "WebSearch", "tool_input": {"query": "release steps"}})))
    web.main()
    out = json.loads(capsys.readouterr().out)
    assert out["permissionDecision"] == "deny" and MEMORY in out["permissionDecisionReason"]
    assert out["hookSpecificOutput"]["permissionDecision"] == "deny"


def test_a_session_start_as_json_carries_both_spellings():
    out = json.loads(host_output.as_session_start("where you stopped"))
    assert out["additionalContext"] == out["hookSpecificOutput"]["additionalContext"] == "where you stopped"
    assert host_output.as_session_start(" \n") == "{}"


def test_every_copilot_hook_that_should_speak_answers_in_json():
    hooks = json.loads((REPO / "copilot-plugin/.github/hooks/slm-hooks.json").read_text())["hooks"]
    commands = {event: " ".join(h["bash"] for h in rows) for event, rows in hooks.items()}
    assert "hook open" in commands["sessionStart"] and "hook start" not in commands["sessionStart"]
    assert "hook before_web" in commands["PreToolUse"]


# ---- Grok -------------------------------------------------------------------

def _grok(action, says, session="g", event=""):
    payload = {"session_id": session, "hook_event_name": event}
    return host_output.for_grok(action, payload, lambda: print(says, end=""))


def _added(text):
    return json.dumps({"hookSpecificOutput": {"hookEventName": "X", "additionalContext": text}})


def test_grok_gets_the_start_and_the_message_memories_at_its_next_tool_call():
    assert _grok("start", "## Last session: fixed login") == "{}"
    assert _grok("auto_recall", _added(MEMORY)) == "{}"
    out = json.loads(_grok("cue", "{}", event="PreToolUse"))["hookSpecificOutput"]
    assert "fixed login" in out["additionalContext"] and MEMORY in out["additionalContext"]
    assert out["hookEventName"] == "PreToolUse"
    assert _grok("cue", "{}") == "{}"  # once


def test_in_grok_a_refusal_keeps_what_is_held_for_the_next_call():
    _grok("auto_recall", _added(MEMORY))
    deny = json.dumps({"hookSpecificOutput": {"permissionDecision": "deny", "permissionDecisionReason": "x"}})
    assert _grok("before_web", deny) == deny
    assert MEMORY in _grok("post_tool_outcome", "{}", event="PostToolUse")


def test_grok_conversations_do_not_mix_and_old_text_is_dropped(tmp_path):
    _grok("auto_recall", _added(MEMORY), session="a")
    assert _grok("cue", "{}", session="b") == "{}"
    held = host_output._held("a")
    os.utime(held, (1, 1))
    assert _grok("cue", "{}", session="a") == "{}"


def test_only_grok_takes_that_path(monkeypatch):
    seen = []
    monkeypatch.setattr(hook_handlers, "_run_hook", seen.append)
    monkeypatch.setattr("sys.stdin", io.StringIO('{"session_id": "s"}'))
    hook_handlers.handle_hook("start")
    assert seen == ["start"]
    monkeypatch.setenv("GROK_WORKSPACE_ROOT", "/w")
    monkeypatch.setattr(hook_handlers, "_run_hook", lambda a: print("hello from start"))
    monkeypatch.setattr("sys.stdin", io.StringIO('{"session_id": "s"}'))
    with pytest.raises(SystemExit) as done:
        hook_handlers.handle_hook("start")
    assert done.value.code == 0 and "hello from start" in host_output._peek(host_output._held("s"))
