# Copyright (c) 2026 Varun Pratap Bhardwaj / Qualixar
# Licensed under AGPL-3.0-or-later - see LICENSE file
"""Shared fixtures of the background worker tests."""

from __future__ import annotations

import os
import random
import sys
from pathlib import Path

import pytest

from superlocalmemory.storage.models import AtomicFact, EdgeType, GraphEdge, MemoryRecord

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = REPO_ROOT / "src"


def worker_env(**extra: str) -> dict[str, str]:
    """Environment for a spawned worker in a test: it must import THIS checkout, not an installed copy."""
    env = {k: v for k, v in os.environ.items() if not k.startswith("SLM_BGWORKER")}
    parts = [str(SRC_DIR), str(REPO_ROOT)]
    if env.get("PYTHONPATH"):
        parts.append(env["PYTHONPATH"])
    env["PYTHONPATH"] = os.pathsep.join(parts)
    env.update(extra)
    return env


def build_graph(manager, count: int = 60, profile: str = "default") -> list[str]:
    """``count`` facts in four dense clusters with a few bridges, stored through the real store."""
    manager.store_memory(MemoryRecord(memory_id=f"m-{profile}", profile_id=profile, content="parent record"))
    rng = random.Random(5)
    ids = [manager.store_fact(AtomicFact(memory_id=f"m-{profile}", profile_id=profile,
                                         content=f"synthetic memory {i} in cluster {i % 4}"))
           for i in range(count)]
    for i, a in enumerate(ids):
        for b in ids[i + 1:]:
            same = ids.index(b) % 4 == i % 4
            if (same and rng.random() < 0.5) or (not same and rng.random() < 0.03):
                manager.store_edge(GraphEdge(source_id=a, target_id=b, edge_type=EdgeType.SEMANTIC,
                                             weight=round(rng.uniform(0.2, 1.0), 3), profile_id=profile))
    return ids


@pytest.fixture
def graph_db(engine_with_mock_deps):
    manager = engine_with_mock_deps._db
    build_graph(manager)
    return manager


@pytest.fixture
def python_exe() -> str:
    return sys.executable
