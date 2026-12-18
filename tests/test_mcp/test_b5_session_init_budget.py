# Copyright (c) 2026 Varun Pratap Bhardwaj / Qualixar
# Licensed under AGPL-3.0-or-later - see LICENSE file
"""4.2.42 gate maths B5: session_init is capped in bytes and sends each fact's text once."""

from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from superlocalmemory.mcp import session_start
from superlocalmemory.mcp._pool_adapter import PoolFact, PoolRecallItem, PoolRecallResponse
from superlocalmemory.mcp.tools_active import register_active_tools

LONG = " ".join(f"word{i}" for i in range(60))


class _Server:
    def __init__(self):
        self.tools = {}

    def tool(self, *a, **k):
        def deco(fn):
            self.tools[fn.__name__] = fn
            return fn
        return deco


def _run(n_facts=25, n_rules=15, text_len=1):
    facts = [PoolRecallItem(
        fact=PoolFact(fact_id=f"fact-{i:02d}", memory_id=f"m-{i}",
                      content=f"FACTTEXT{i:02d} fix pytest retrieval {LONG * text_len}"),
        score=0.9, evidence={"cosine": 0.95 - i * 0.002}) for i in range(n_facts)]
    rules = [SimpleNamespace(fact_id=f"rule-{i:02d}", memory_id=f"rm-{i}", kind="rule",
                             content=f"RULETEXT{i:02d} always check the pytest suite. {LONG}",
                             importance=0.9, access_count=3, created_at="2026-12-01T00:00:00Z")
             for i in range(n_rules)]
    rules_engine = MagicMock()
    rules_engine.should_recall.return_value = True
    rules_engine.get_recall_config.return_value = {"enabled": True, "max_memories_injected": 25}
    server = _Server()
    get_engine = MagicMock()
    register_active_tools(server, get_engine)
    engine = MagicMock()
    engine.profile_id = "default"
    engine.db.get_pinned.return_value = []
    get_engine.return_value = engine
    with patch("superlocalmemory.hooks.rules_engine.RulesEngine", return_value=rules_engine), \
            patch("superlocalmemory.mcp._pool_adapter.pool_recall",
                  return_value=PoolRecallResponse(results=facts)), \
            patch.object(session_start, "_priority_facts", return_value=([], rules, [])):
        return asyncio.run(server.tools["session_init"](
            project_path="/workspace", query="fix the failing pytest in retrieval", max_results=25))


def test_init_25_facts_15_rules_under_6000_bytes():
    out = _run()
    assert out["success"] is True, out
    rows = out["memories"]
    size = len(out["context"].encode()) + len(json.dumps(rows, separators=(",", ":")).encode())
    assert size <= 6000, size
    assert len(rows) <= 8
    assert out["context"].count("[END UNTRUSTED SLM EVIDENCE") == 1  # the frame still closes


def test_no_fact_text_twice():
    out = _run(n_facts=8, n_rules=0)
    ctx = out["context"]
    for row in out["memories"]:
        marker = f"FACTTEXT{row['fact_id'][-2:]}"
        if marker in ctx:
            assert "preview" not in row and "content" not in row   # id only
        else:
            assert len(row.get("preview", "")) <= 161
    blob = ctx + json.dumps(out["memories"])
    for i in range(8):
        assert blob.count(f"FACTTEXT{i:02d}") <= 1


def test_preview_is_cut_at_a_word_boundary():
    out = _run(n_facts=8, n_rules=0, text_len=3)
    previews = [r["preview"] for r in out["memories"] if "preview" in r]
    for p in previews:
        assert len(p) <= 161
        assert p.endswith("…") and not p[:-1].endswith("wor")  # whole words only
