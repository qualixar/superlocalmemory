"""Consolidation's graph step computes outside the daemon, like the scheduled one (plan 4.2.37, WP-5).

It called ``compute_graph_metrics`` without ``isolate``, so PageRank and community detection ran on the daemon's
interpreter after every 50 saves, beside ``remember`` and ``recall``.
"""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from superlocalmemory.core import graph_metrics
from superlocalmemory.core.graph_analyzer import GraphAnalyzer


@pytest.mark.parametrize("kind, isolate", [("file", True), ("none", False), ("memory", False), ("mock", False)])
def test_the_graph_step_uses_the_separate_process_when_it_can(monkeypatch, tmp_path, kind, isolate) -> None:
    (tmp_path / "memory.db").write_bytes(b"")
    db = {"file": SimpleNamespace(db_path=tmp_path / "memory.db"), "none": SimpleNamespace(),
          "memory": SimpleNamespace(db_path=":memory:"), "mock": MagicMock()}[kind]
    seen: dict = {}

    def fake(_db, profile_id, **kwargs):
        seen.update(kwargs)
        return graph_metrics.GraphMetricsReport(profile_id=profile_id, error="stop here")

    monkeypatch.setattr(graph_metrics, "compute_graph_metrics", fake)

    GraphAnalyzer(db=db).compute_and_store("default")

    assert seen.get("isolate", False) is isolate
