# Copyright (c) 2026 Varun Pratap Bhardwaj / Qualixar
# Licensed under AGPL-3.0-or-later - see LICENSE file
"""4.2.42 gate maths B10: showing a memory never makes it core, and never counts as an access."""

from __future__ import annotations

import json
from argparse import Namespace

from superlocalmemory.core.config import InjectionConfig
from superlocalmemory.core.injection import InjectableMemory, select_core_block


def test_access_count_does_not_pin():
    busy = InjectableMemory(content="A rarely important but often shown note about caching.",
                            score=0.5, fact_id="busy", importance=0.1, access_count=50,
                           taint="system")
    keep = InjectableMemory(content="A memory with high importance for the profile.",
                            score=0.5, fact_id="keep", importance=0.95, access_count=0,
                           taint="system")
    core = select_core_block([busy, keep], InjectionConfig())
    assert [m.fact_id for m in core] == ["keep"]


def test_inject_5_times_access_count_unchanged(tmp_path, monkeypatch, capsys):
    from superlocalmemory.cli.commands import cmd_session_context
    from superlocalmemory.storage import schema
    from superlocalmemory.storage.database import DatabaseManager
    from superlocalmemory.storage.models import AtomicFact, FactType, MemoryRecord

    monkeypatch.setenv("SLM_DATA_DIR", str(tmp_path))
    monkeypatch.delenv("CLAUDE_PROJECT_DIR", raising=False)
    (tmp_path / "config.json").write_text(json.dumps({"mode": "a"}), encoding="utf-8")
    db = DatabaseManager(tmp_path / "memory.db")
    db.initialize(schema)
    text = "Always run the pytest suite for retrieval before a release."
    mid = db.store_memory(MemoryRecord(profile_id="default", content=text))
    fid = db.store_fact(AtomicFact(profile_id="default", memory_id=mid, content=text,
                                   fact_type=FactType.SEMANTIC, importance=0.5))
    for _ in range(5):
        cmd_session_context(Namespace(json=False, full=False, max_age_days=0,
                                      query="run the pytest suite for retrieval"))
    assert "pytest suite" in capsys.readouterr().out
    row = db.execute("SELECT access_count, pinned FROM atomic_facts WHERE fact_id=?", (fid,))[0]
    assert row["access_count"] == 0 and not row["pinned"]
