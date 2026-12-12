# Copyright (c) 2026 Varun Pratap Bhardwaj / Qualixar
# Licensed under AGPL-3.0-or-later - see LICENSE file
"""The background worker is a worker role, released under memory pressure before the reranker."""

from __future__ import annotations

import sys

import pytest

from superlocalmemory.core import health_monitor as hm
from superlocalmemory.infra import memory_pressure as mp
from superlocalmemory.infra import worker_roles as roles

PRESSED = mp.Reading(True, 1900.0, 2048.0, mp.LEVEL_WARNING, "pressure")
BGWORKER_ARGV = [sys.executable, "-m", "superlocalmemory.core.bgworker.process"]
RERANKER_ARGV = [sys.executable, "-m", "superlocalmemory.core.reranker_worker"]
EMBEDDER_ARGV = [sys.executable, "-m", "superlocalmemory.core.embedding_worker"]
PICTURE_ARGV = [sys.executable, "/x/runtimes/multimodal_worker.py"]


class _Child:
    def __init__(self, pid, argv, env=None):
        self.pid, self._argv, self._env = pid, argv, env or {}

    def cmdline(self):
        return list(self._argv)

    def environ(self):
        return dict(self._env)


class _Parent:
    def __init__(self, children):
        self._children = children

    def children(self, recursive=True):
        return list(self._children)


@pytest.fixture
def stopped(monkeypatch):
    got: list[int] = []
    monkeypatch.setattr(hm, "stop_process", lambda pid, *a, **k: got.append(pid) or True)
    monkeypatch.setattr(hm.proc_memory, "process_memory_mb", lambda pid: 1000.0)
    return got


def _monitor():
    return hm.HealthMonitor(global_rss_budget_mb=10**6, enable_structured_logging=False)


def test_the_bgworker_is_a_known_role_with_its_own_command_line_fragment() -> None:
    assert roles.BGWORKER == "bgworker" and roles.BGWORKER in roles.ROLES
    assert roles.classify_cmdline(" ".join(BGWORKER_ARGV)) == roles.BGWORKER
    assert roles.with_role({"A": "1"}, roles.BGWORKER)[roles.ROLE_ENV] == "bgworker"


def test_the_release_order_is_picture_then_bgworker_then_reranker() -> None:
    assert roles.PRESSURE_RELEASE_ORDER == (roles.PICTURE, roles.BGWORKER, roles.RERANKER)
    assert roles.EMBEDDER not in roles.PRESSURE_RELEASE_ORDER


def test_pressure_releases_the_bgworker_before_the_reranker_and_never_the_embedder(stopped) -> None:
    children = [_Child(1, EMBEDDER_ARGV), _Child(2, RERANKER_ARGV),
                _Child(3, BGWORKER_ARGV, {roles.ROLE_ENV: roles.BGWORKER})]
    monitor = _monitor()
    released = monitor._relieve_pressure(monitor._scan_workers(_Parent(children)), PRESSED)
    assert released is not None and released["pid"] == 3 and stopped == [3]
    # the bgworker is gone: the next check releases the reranker, still not the embedder
    children = [_Child(1, EMBEDDER_ARGV), _Child(2, RERANKER_ARGV)]
    released = monitor._relieve_pressure(monitor._scan_workers(_Parent(children)), PRESSED)
    assert released is not None and released["pid"] == 2 and stopped == [3, 2]


def test_a_loaded_picture_worker_still_goes_before_the_bgworker(stopped) -> None:
    children = [_Child(2, RERANKER_ARGV), _Child(3, BGWORKER_ARGV), _Child(4, PICTURE_ARGV)]
    monitor = _monitor()
    released = monitor._relieve_pressure(monitor._scan_workers(_Parent(children)), PRESSED)
    assert released["pid"] == 4
