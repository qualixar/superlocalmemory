# Copyright (c) 2026 Varun Pratap Bhardwaj / Qualixar
# Licensed under AGPL-3.0-or-later - see LICENSE file
"""Hook tests run against their own data root, never the machine's real one.

The per-prompt hook writes a small per-turn marker under the data root (A-17), so a hook test that
reached the real ``~/.superlocalmemory`` would write there, and two tests sending the same prompt in
one session would see each other's marker.
"""

from __future__ import annotations

import os

import pytest


@pytest.fixture(autouse=True)
def _hook_tests_own_data_root(tmp_path, monkeypatch):
    if not os.environ.get("SLM_DATA_DIR"):
        monkeypatch.setenv("SLM_DATA_DIR", str(tmp_path / "slm-home"))


@pytest.fixture(autouse=True)
def _hook_gate_reads_a_bare_store(monkeypatch):
    """The relevance gate (4.2.43) reads the store for term weights; a hook test has none, so
    it gets a bare in-memory one (flat weights: a plain term overlap), never the real one."""
    import contextlib
    import sqlite3

    from superlocalmemory.hooks import auto_recall_hook

    conn = sqlite3.connect(":memory:")

    @contextlib.contextmanager
    def bare():
        yield conn

    monkeypatch.setattr(auto_recall_hook, "_gate_conn", bare)
    yield
    conn.close()
