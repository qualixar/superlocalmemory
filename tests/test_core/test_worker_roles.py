# Copyright (c) 2026 Varun Pratap Bhardwaj / Qualixar
# Licensed under AGPL-3.0-or-later - see LICENSE file
"""A worker's role is a stable marker set at spawn, never a substring of a truncated command line.

4.2.36 stored ``cmdline[:200]`` in the health monitor and then looked for the picture worker's file
name in it. A picture worker started from a deep virtualenv path puts ``multimodal_worker.py`` past
column 200, so under memory pressure the picture worker was not found and the RERANKER was killed
instead; the next recall cold-spawned a reranker and waited out its 15 s timeout.
"""

from __future__ import annotations

import subprocess
import sys
import types

import pytest

from superlocalmemory.core import health_monitor as hm
from superlocalmemory.infra import memory_pressure as mp

PRESSED = mp.Reading(True, 1900.0, 2048.0, mp.LEVEL_WARNING, "pressure")
DEEP = "/Users/someone/.superlocalmemory/runtimes/media/" + "venv-" + "x" * 160 + "/bin/python"
PICTURE_ARGV = [DEEP, "-I", "/Users/someone/.superlocalmemory/runtimes/media/site-packages/"
                "superlocalmemory/runtimes/multimodal_worker.py"]
RERANKER_ARGV = [sys.executable, "-m", "superlocalmemory.core.reranker_worker"]
EMBEDDER_ARGV = [sys.executable, "-m", "superlocalmemory.core.embedding_worker"]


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


def test_a_deep_path_picture_worker_is_released_before_the_reranker(stopped) -> None:
    """The 2026-12-11 incident: the reranker died because the picture worker's path was long."""
    assert len(" ".join(PICTURE_ARGV)) > 200 and "multimodal_worker.py" not in " ".join(PICTURE_ARGV)[:200]
    children = [_Child(1, EMBEDDER_ARGV), _Child(2, RERANKER_ARGV), _Child(3, PICTURE_ARGV)]
    monitor = _monitor()
    workers = monitor._scan_workers(_Parent(children))
    released = monitor._relieve_pressure(workers, PRESSED)
    assert released is not None and released["pid"] == 3
    assert stopped == [3]


def test_the_role_marker_wins_over_the_command_line(stopped) -> None:
    """A worker is what it was spawned as, whatever its argv looks like."""
    from superlocalmemory.infra import worker_roles as roles

    children = [_Child(2, RERANKER_ARGV, {roles.ROLE_ENV: roles.RERANKER}),
                _Child(3, ["/opt/renamed-python", "/opt/some_wrapper.py"], {roles.ROLE_ENV: roles.PICTURE})]
    monitor = _monitor()
    workers = monitor._scan_workers(_Parent(children))
    assert {w["pid"]: w["role"] for w in workers} == {2: roles.RERANKER, 3: roles.PICTURE}


def test_an_unreadable_environment_falls_back_to_the_full_command_line(stopped) -> None:
    from superlocalmemory.infra import worker_roles as roles

    class _Denied(_Child):
        def environ(self):
            raise PermissionError("not ours")

    workers = _monitor()._scan_workers(_Parent([_Denied(3, PICTURE_ARGV)]))
    assert workers[0]["role"] == roles.PICTURE


def test_the_embedder_is_still_spared_by_the_budget(stopped) -> None:
    from superlocalmemory.infra import worker_roles as roles

    monitor = _monitor()
    monitor._budget_mb = 100
    workers = monitor._scan_workers(_Parent([_Child(1, EMBEDDER_ARGV, {roles.ROLE_ENV: roles.EMBEDDER}),
                                             _Child(2, RERANKER_ARGV)]))
    monitor._enforce_budget(5000.0, workers)
    assert stopped == [2]


def test_spawn_environment_carries_the_role() -> None:
    from superlocalmemory.infra import worker_roles as roles

    env = roles.with_role({"A": "1"}, roles.RERANKER)
    assert env["A"] == "1" and env[roles.ROLE_ENV] == roles.RERANKER
    with pytest.raises(ValueError):
        roles.with_role({}, "not-a-role")


def test_the_reranker_spawn_sets_its_role(monkeypatch) -> None:
    import importlib.util

    from superlocalmemory.infra import worker_roles as roles
    from superlocalmemory.retrieval import reranker as patched

    # The suite replaces CrossEncoderReranker with a mock for every test, so load a private copy.
    spec = importlib.util.spec_from_file_location("_real_reranker_for_roles", patched.__file__)
    real = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(real)
    seen: dict = {}
    fake = types.SimpleNamespace(Popen=lambda argv, **kw: seen.update(env=kw.get("env") or {}) or object(),
                                 PIPE=subprocess.PIPE, DEVNULL=subprocess.DEVNULL)
    monkeypatch.setattr(real, "subprocess", fake)
    instance = real.CrossEncoderReranker.__new__(real.CrossEncoderReranker)
    instance._worker_argv = lambda: ["python", "-m", "superlocalmemory.core.reranker_worker"]
    instance._spawn_process()
    assert seen["env"].get(roles.ROLE_ENV) == roles.RERANKER


def test_the_picture_worker_environment_sets_its_role() -> None:
    from superlocalmemory.infra import worker_roles as roles
    from superlocalmemory.runtimes.worker_client import MediaWorkerClient

    client = MediaWorkerClient.__new__(MediaWorkerClient)
    client.rss_limit_mb = 4096
    assert client._worker_env().get(roles.ROLE_ENV) == roles.PICTURE


def test_every_model_worker_spawn_site_names_the_right_role() -> None:
    """Opus review F1-1: the guard must read the CODE. Each file that starts a model worker must call
    ``with_role(env, worker_roles.<ITS role>)``, and no unlisted file may start one."""
    import pathlib
    import re

    src = pathlib.Path(__import__("superlocalmemory").__file__).parent
    expected = {
        "core/embeddings.py": "EMBEDDER", "core/worker_pool.py": "RECALL",
        "retrieval/reranker.py": "RERANKER", "runtimes/worker_client.py": "PICTURE",
    }
    starts_a_worker = re.compile(r"core\.(embedding|reranker|recall)_worker|multimodal_worker|WORKER_PATH")
    for path in src.rglob("*.py"):
        rel = path.relative_to(src).as_posix()
        text = path.read_text(encoding="utf-8")
        if "Popen(" in text and starts_a_worker.search(text) and rel not in expected:
            if "subprocess.Popen" in text and re.search(r"-m[\"',\s]+superlocalmemory\.core\.\w+_worker", text):
                raise AssertionError(f"{rel} starts a model worker but is not in the role table")
    for rel, role in expected.items():
        text = (src / rel).read_text(encoding="utf-8")
        assert re.search(rf"with_role\([^)]*worker_roles\.{role}\)", text), \
            f"{rel} must start its worker with role {role}"


def test_a_pressure_release_tells_the_reranker_to_hold_its_rearm(stopped, monkeypatch) -> None:
    from superlocalmemory.retrieval import reranker

    noted: list[bool] = []
    monkeypatch.setattr(reranker, "note_pressure_release", lambda: noted.append(True))
    workers = _monitor()._scan_workers(_Parent([_Child(3, PICTURE_ARGV)]))
    assert _monitor()._relieve_pressure(workers, PRESSED) is not None
    assert noted == [True]
