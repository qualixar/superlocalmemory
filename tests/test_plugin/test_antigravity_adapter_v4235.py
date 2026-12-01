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


def test_pre_tool_returns_before_web_and_cue_context(tmp_path):
    stub_slm(tmp_path / "slm-data" / "venv" / "bin" / "slm", "venv")
    env = _env(tmp_path)
    r = run(
        ["python3", str(ADAPTER), "pre-tool"],
        env,
        stdin=json.dumps({
            "conversationId": "conv-web-1",
            "cwd": "/repo",
            "toolCall": {"name": "search_web", "args": {"query": "superlocalmemory cache"}},
        }),
    )
    assert r.returncode == 0
    out = json.loads(r.stdout)
    assert out["decision"] == "allow"
    assert "ARGS:hook before_web" in out["systemMessage"]
    assert "ARGS:hook cue" in out["systemMessage"]
    assert '"session_id": "conv-web-1"' in out["systemMessage"]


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
