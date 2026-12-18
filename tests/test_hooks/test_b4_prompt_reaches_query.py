# Copyright (c) 2026 Varun Pratap Bhardwaj / Qualixar
# Licensed under AGPL-3.0-or-later - see LICENSE file
"""4.2.42 gate maths B4: the prompt, not the folder name, is the first-turn query (on stdin)."""

from __future__ import annotations

import io
import json
import re
from argparse import Namespace
from pathlib import Path
from unittest.mock import MagicMock, patch

from superlocalmemory.hooks import hook_handlers

ADAPTER = Path(__file__).resolve().parents[2] / "antigravity-plugin/scripts/antigravity_hook_adapter.py"
BUILDER = Path(__file__).resolve().parents[2] / "scripts/build-antigravity-plugin.mjs"
PROMPT = "fix the failing pytest in retrieval"


def _run_start(monkeypatch, payload: dict) -> MagicMock:
    monkeypatch.setattr("sys.stdin", io.StringIO(json.dumps(payload)))
    with patch("superlocalmemory.hooks.hook_handlers.subprocess.run") as run, \
            patch("superlocalmemory.hooks.hook_handlers.subprocess.Popen"):
        run.return_value = MagicMock(stdout="", returncode=0)
        hook_handlers._hook_start()
    return run


def test_hook_start_passes_prompt_via_stdin(monkeypatch):
    run = _run_start(monkeypatch, {"prompt": PROMPT, "session_id": "s1"})
    ctx_calls = [c for c in run.call_args_list if "session-context" in c.args[0]]
    assert len(ctx_calls) == 1
    argv, kwargs = ctx_calls[0].args[0], ctx_calls[0].kwargs
    assert "--query-stdin" in argv
    assert PROMPT not in " ".join(argv)           # never in argv (visible in ps)
    assert "Documents" not in argv                # the folder name is not a query
    assert kwargs["input"].strip() == PROMPT


def test_hook_start_without_prompt_sends_empty_query(monkeypatch):
    run = _run_start(monkeypatch, {"session_id": "s1"})
    ctx = [c for c in run.call_args_list if "session-context" in c.args[0]][0]
    assert ctx.kwargs["input"] == ""


def test_hook_start_cleans_the_pasted_blocks(monkeypatch):
    prompt = PROMPT + " <pasted_content id=\"9\">" + "junk " * 300 + "</pasted_content>"
    run = _run_start(monkeypatch, {"prompt": prompt})
    ctx = [c for c in run.call_args_list if "session-context" in c.args[0]][0]
    assert "junk" not in ctx.kwargs["input"]


def test_no_prompt_no_dynamic_memories(tmp_path, monkeypatch, capsys):
    from superlocalmemory.cli.commands import cmd_session_context
    from superlocalmemory.storage import schema
    from superlocalmemory.storage.database import DatabaseManager
    from superlocalmemory.storage.models import AtomicFact, FactType, MemoryRecord

    monkeypatch.setenv("SLM_DATA_DIR", str(tmp_path))
    (tmp_path / "config.json").write_text(json.dumps({"mode": "a"}), encoding="utf-8")
    db = DatabaseManager(tmp_path / "memory.db")
    db.initialize(schema)
    mid = db.store_memory(MemoryRecord(profile_id="default", content="Varun prefers prose."))
    db.store_fact(AtomicFact(profile_id="default", memory_id=mid, content="Varun prefers prose.",
                             fact_type=FactType.SEMANTIC, importance=0.95))
    cmd_session_context(Namespace(json=False, full=False, query="", query_stdin=True,
                                  max_age_days=0))
    monkeypatch.setattr("sys.stdin", io.StringIO(""))
    assert "prefers prose" not in capsys.readouterr().out


def test_adapter_and_builder_send_the_prompt_in_the_start_payload():
    for path in (ADAPTER, BUILDER):
        text = path.read_text(encoding="utf-8")
        assert re.search(r'enriched\["prompt"\]\s*=\s*', text), path.name
