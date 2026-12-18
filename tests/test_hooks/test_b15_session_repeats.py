# Copyright (c) 2026 Varun Pratap Bhardwaj / Qualixar
# Licensed under AGPL-3.0-or-later - see LICENSE file
"""4.2.42 gate maths B15: one stale-files line; a start soon after another in the same folder is lite."""

from __future__ import annotations

import importlib.util
import io
import json
import time
from argparse import Namespace
from pathlib import Path
from unittest.mock import MagicMock, patch

from superlocalmemory.core import session_brief as sb
from superlocalmemory.hooks import hook_handlers

ADAPTER = Path(__file__).resolve().parents[2] / "antigravity-plugin/scripts/antigravity_hook_adapter.py"
BUILDER = Path(__file__).resolve().parents[2] / "scripts/build-antigravity-plugin.mjs"


def _adapter():
    spec = importlib.util.spec_from_file_location("agy_adapter_b15", ADAPTER)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_159_stale_files_one_line(monkeypatch):
    lines = [f"[source changed] f{i}.md: a memory saved from it may be out of date" for i in range(3)]
    monkeypatch.setattr(sb, "stale_here", lambda conn, pid, ws: (lines, 159))
    out = sb._stale_notes(None, "default", sb.Workspace(root="/x", name="x", keys=("x",)))
    assert out == ['[source changed] 159 files changed since saved memories; run "slm stale" to list.']
    monkeypatch.setattr(sb, "stale_here", lambda conn, pid, ws: ([], 0))
    assert sb._stale_notes(None, "default", sb.Workspace(root="/x")) == []


def test_second_start_within_600s_is_lite_under_600_bytes(tmp_path, monkeypatch):
    agy = _adapter()
    monkeypatch.setenv("SLM_DATA_DIR", str(tmp_path))
    first = agy.lifecycle_marker({"conversationId": "conv-1"})
    agy.write_marker(first, "/work/repo", full=True)
    second = agy.lifecycle_marker({"conversationId": "conv-2"})
    assert agy.recent_full_start("/work/repo", second) is True
    assert agy.recent_full_start("/work/other", second) is False
    # the hook passes --lite to session-context, with the prompt still on stdin
    monkeypatch.setattr("sys.stdin", io.StringIO(json.dumps(
        {"prompt": "fix the failing pytest in retrieval", "lite": True})))
    with patch("superlocalmemory.hooks.hook_handlers.subprocess.run") as run, \
            patch("superlocalmemory.hooks.hook_handlers.subprocess.Popen"):
        run.return_value = MagicMock(stdout="", returncode=0)
        hook_handlers._hook_start()
    argv = [c.args[0] for c in run.call_args_list if "session-context" in c.args[0]][0]
    assert "--lite" in argv


def test_lite_session_context_is_small_and_has_no_profile_summary(tmp_path, monkeypatch, capsys):
    from superlocalmemory.cli.commands import cmd_session_context
    from superlocalmemory.storage import schema
    from superlocalmemory.storage.database import DatabaseManager
    from superlocalmemory.storage.models import AtomicFact, FactType, MemoryRecord

    monkeypatch.setenv("SLM_DATA_DIR", str(tmp_path))
    monkeypatch.delenv("CLAUDE_PROJECT_DIR", raising=False)
    (tmp_path / "config.json").write_text(json.dumps({"mode": "a"}), encoding="utf-8")
    db = DatabaseManager(tmp_path / "memory.db")
    db.initialize(schema)
    for i in range(6):
        text = f"Note {i}: fix the failing pytest in retrieval. " + "pytest retrieval detail " * 30
        mid = db.store_memory(MemoryRecord(profile_id="default", content=text))
        db.store_fact(AtomicFact(profile_id="default", memory_id=mid, content=text,
                                 fact_type=FactType.SEMANTIC, importance=0.9))
    db.store_core_block(block_id="b1", profile_id="default", block_type="user_profile",
                        content="Varun prefers prose.", source_fact_ids="[]", char_count=20)
    cmd_session_context(Namespace(json=False, full=False, max_age_days=0, lite=True,
                                  query="fix the failing pytest in retrieval"))
    out = capsys.readouterr().out
    assert 0 < len(out.encode()) <= 600
    assert out.count("[rel ") <= 2 and "Varun prefers prose" not in out
    cmd_session_context(Namespace(json=False, full=False, max_age_days=0, lite=False,
                                  query="fix the failing pytest in retrieval"))
    assert "Varun prefers prose" in capsys.readouterr().out   # the full start keeps it


def test_start_after_600s_is_full(tmp_path, monkeypatch):
    agy = _adapter()
    monkeypatch.setenv("SLM_DATA_DIR", str(tmp_path))
    first = agy.lifecycle_marker({"conversationId": "conv-1"})
    agy.write_marker(first, "/work/repo", full=True, t=time.time() - 601)
    second = agy.lifecycle_marker({"conversationId": "conv-2"})
    assert agy.recent_full_start("/work/repo", second) is False


def test_a_lite_start_does_not_extend_the_window(tmp_path, monkeypatch):
    agy = _adapter()
    monkeypatch.setenv("SLM_DATA_DIR", str(tmp_path))
    lite = agy.lifecycle_marker({"conversationId": "conv-1"})
    agy.write_marker(lite, "/work/repo", full=False)
    other = agy.lifecycle_marker({"conversationId": "conv-2"})
    assert agy.recent_full_start("/work/repo", other) is False


def test_native_root_conversation_id_identifies_subagents_over_time_window(tmp_path, monkeypatch):
    agy = _adapter()
    monkeypatch.setenv("SLM_DATA_DIR", str(tmp_path))
    first = agy.lifecycle_marker({"conversationId": "root-1"})
    agy.write_marker(first, "/work/repo", full=True)

    # Child subagent: rootConversationId != conversationId -> always lite
    sub_payload = {"conversationId": "sub-1", "rootConversationId": "root-1"}
    assert agy.is_subagent(sub_payload, "/work/other", agy.lifecycle_marker(sub_payload)) is True

    # Separate root chat opened right after in same folder: rootConversationId == conversationId -> full!
    root2_payload = {"conversationId": "root-2", "rootConversationId": "root-2"}
    assert agy.is_subagent(root2_payload, "/work/repo", agy.lifecycle_marker(root2_payload)) is False

    # Legacy payload without rootConversationId -> falls back to recent_full_start
    legacy_payload = {"conversationId": "legacy-2"}
    assert agy.is_subagent(legacy_payload, "/work/repo", agy.lifecycle_marker(legacy_payload)) is True

    # Antigravity sends prompt in lastUserInput
    assert agy.extract_user_prompt({"lastUserInput": "fix pytest in retrieval"}) == "fix pytest in retrieval"


def test_builder_template_carries_the_same_functions():
    text = BUILDER.read_text(encoding="utf-8")
    assert "def recent_full_start" in text and "def write_marker" in text and "def is_subagent" in text
