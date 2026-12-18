# Copyright (c) 2026 Varun Pratap Bhardwaj / Qualixar
# Licensed under AGPL-3.0-or-later - see LICENSE file
"""4.2.42 gate maths B6: the hook block is at most 1500 bytes, 3 memories, no mid-word cut."""

from __future__ import annotations

import json
from argparse import Namespace

from superlocalmemory.core import injection as inj
from superlocalmemory.core.injection import InjectableMemory, render_context

QUERY = "fix the failing pytest in retrieval"
BODY = " ".join(f"retrieval pytest word{i}" for i in range(120))


def _mems(n=10):
    return [InjectableMemory(content=f"MEM{i:02d} {BODY}", score=0.9, fact_id=f"f{i:02d}",
                             importance=0.9 - i / 100, rel=0.9 - i / 100, score_kind="lex")
            for i in range(n)]


def test_hook_10_long_memories_under_1500_bytes_max_3():
    out = render_context(_mems(), mode="B", cap_bytes=1500, max_dynamic=3, mem_max_chars=400)
    assert len(out.encode()) <= 1500, len(out.encode())
    assert sum(1 for i in range(10) if f"MEM{i:02d}" in out) <= 3
    assert out.count("[END UNTRUSTED SLM EVIDENCE") == 1 and "[rel 0.90]" in out


def test_no_mid_word_cut():
    out = render_context(_mems(1), mode="B", cap_bytes=1500, max_dynamic=3, mem_max_chars=400)
    line = [ln for ln in out.splitlines() if "MEM00" in ln][0]
    text = line.split("] ", 1)[1].split(" (provenance")[0]
    assert text.endswith("…")
    last = text[:-1].split()[-1]
    assert last in BODY.split() or last.startswith("MEM")   # a whole word


def test_one_huge_line_is_cut_not_dropped():
    big = InjectableMemory(content="x" * 5000, score=1.0, fact_id="", pinned=True, importance=1.0)
    out = render_context([big], mode="B", cap_bytes=600, mem_max_chars=None)
    assert len(out.encode()) <= 600 and "xxx" in out


def test_session_context_command_obeys_the_hook_budget(tmp_path, monkeypatch, capsys):
    from superlocalmemory.cli.commands import cmd_session_context
    from superlocalmemory.storage import schema
    from superlocalmemory.storage.database import DatabaseManager
    from superlocalmemory.storage.models import AtomicFact, FactType, MemoryRecord

    monkeypatch.setenv("SLM_DATA_DIR", str(tmp_path))
    monkeypatch.delenv("CLAUDE_PROJECT_DIR", raising=False)
    (tmp_path / "config.json").write_text(json.dumps({"mode": "a"}), encoding="utf-8")
    db = DatabaseManager(tmp_path / "memory.db")
    db.initialize(schema)
    for i in range(10):
        text = f"Note {i}: fix the failing pytest in retrieval. " + BODY
        mid = db.store_memory(MemoryRecord(profile_id="default", content=text))
        db.store_fact(AtomicFact(profile_id="default", memory_id=mid, content=text,
                                 fact_type=FactType.SEMANTIC, importance=0.9))
    cmd_session_context(Namespace(json=False, full=False, query=QUERY, max_age_days=0))
    out = capsys.readouterr().out
    assert 0 < len(out.encode()) <= 1500
    assert out.count("[rel ") <= 3
