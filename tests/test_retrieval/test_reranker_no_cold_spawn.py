# Copyright (c) 2026 Varun Pratap Bhardwaj / Qualixar
# Licensed under AGPL-3.0-or-later - see LICENSE file
"""A live recall never cold-starts the reranker (4.2.37, plan 2.2).

4.2.36: when the reranker worker died (killed under memory pressure, crashed, recycled) while the
object still believed its model was loaded, the next recall spawned a new worker INSIDE the request,
sent the rerank command and waited out the 15 s response timeout while the model took 13-17 s to
load. It timed out, killed the worker and repeated: 5 re-arms in one afternoon, and the recalls that
paid for them took 15-19 s or fell back to keyword search.

Now a dead worker means: answer from fusion order at once, say so honestly, and let the background
warm-up (single-flight, 90 s budget, retries) bring the model back. Re-arming waits for the machine to
stay calm for a while after a pressure release. ``SLM_RERANKER_INLINE_RESPAWN=1`` restores 4.2.36.
"""

from __future__ import annotations

import importlib.util
import threading
import time

import pytest

from superlocalmemory.retrieval import reranker as patched_module


def _real_module():
    """The suite replaces CrossEncoderReranker with a mock; load a private copy of the real code."""
    spec = importlib.util.spec_from_file_location("_real_reranker_cold_spawn", patched_module.__file__)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class _Fact:
    def __init__(self, fact_id, content="text"):
        self.fact_id, self.content = fact_id, content


class _DeadProc:
    """A worker process that has exited."""

    stdin = stdout = None

    def poll(self):
        return -9


@pytest.fixture
def reranker():
    module = _real_module()
    instance = module.CrossEncoderReranker.__new__(module.CrossEncoderReranker)
    instance._lock = threading.Lock()
    instance._shutdown_event = threading.Event()
    instance._worker_proc = _DeadProc()
    instance._worker_ready = True
    instance._model_loaded = True      # the object still believes the model is there
    instance._worker_loading = False
    instance._request_count = 0
    instance._swap_lock = threading.Lock()
    instance._idle_timer = None
    instance._model_name, instance._backend = "m", "onnx"
    instance._stop_process = lambda proc, timeout=3.0: None
    instance.spawned = []
    instance.warmups = []
    def spawn():  # a cold spawn: recorded; in the test it yields no usable worker
        instance.spawned.append(time.monotonic())
        instance._worker_proc = None

    instance._ensure_worker = spawn
    instance._start_background_warmup = lambda force=False: instance.warmups.append(force) or True
    instance._swap_in_progress = lambda: False
    instance._module = module
    return instance


CANDIDATES = [(_Fact("a"), 0.9), (_Fact("b"), 0.5), (_Fact("c"), 0.1)]


def test_a_dead_worker_is_never_respawned_inside_a_request(reranker, monkeypatch) -> None:
    monkeypatch.delenv("SLM_RERANKER_INLINE_RESPAWN", raising=False)
    monkeypatch.setattr(reranker._module, "_memory_pressed", lambda: False)
    started = time.monotonic()
    results, applied, status = reranker.rerank_with_status("q", CANDIDATES, top_k=2)
    assert reranker.spawned == [], "a live request spawned a cold worker"
    assert time.monotonic() - started < 1.0
    assert applied is False and status == "fallback_not_ready"
    assert [f.fact_id for f, _ in results] == ["a", "b"], "fusion order must be kept"


def test_the_background_warmup_is_started_for_the_next_recall(reranker, monkeypatch) -> None:
    monkeypatch.setattr(reranker._module, "_memory_pressed", lambda: False)
    reranker.rerank_with_status("q", CANDIDATES, top_k=2)
    assert reranker.warmups == [False], "the dead worker must be re-warmed in the background, once"
    assert reranker._model_loaded is False


def test_the_old_behaviour_is_still_available_behind_the_flag(reranker, monkeypatch) -> None:
    monkeypatch.setenv("SLM_RERANKER_INLINE_RESPAWN", "1")
    monkeypatch.setattr(reranker._module, "_memory_pressed", lambda: False)
    reranker.rerank_with_status("q", CANDIDATES, top_k=2)
    assert len(reranker.spawned) == 1


def test_explicit_non_recall_requests_may_still_start_the_worker(reranker, monkeypatch) -> None:
    """ping/score are not on the recall path (doctor, benchmarks); they keep their lazy start."""
    monkeypatch.setattr(reranker._module, "_memory_pressed", lambda: False)
    reranker._send_request({"cmd": "ping"})
    assert len(reranker.spawned) == 1


def test_a_pressure_release_holds_the_rearm_until_the_machine_has_been_calm(reranker, monkeypatch) -> None:
    module = reranker._module
    monkeypatch.setattr(module, "_memory_pressed", lambda: False)
    clock = {"now": 1000.0}
    monkeypatch.setattr(module.time, "monotonic", lambda: clock["now"])
    reranker._model_loaded = False
    module.note_pressure_release()
    assert reranker._warmup_gate_open() is False       # released a moment ago
    clock["now"] += module._REARM_CALM_SECONDS - 1
    assert reranker._warmup_gate_open() is False       # still inside the calm period
    clock["now"] += 2
    assert reranker._warmup_gate_open() is True        # calm long enough: the model may come back


def test_pressure_itself_still_blocks_the_rearm(reranker, monkeypatch) -> None:
    module = reranker._module
    monkeypatch.setattr(module, "_memory_pressed", lambda: True)
    assert reranker._warmup_gate_open() is False


def test_the_calm_period_counts_from_the_last_pressure_seen_not_from_the_release(reranker, monkeypatch) -> None:
    """Opus review F2-1: pressure that outlasts the calm window must not re-arm the moment it dips."""
    module = reranker._module
    clock = {"now": 1000.0}
    monkeypatch.setattr(module.time, "monotonic", lambda: clock["now"])
    pressed = {"on": True}
    monkeypatch.setattr(module, "_memory_pressed", lambda: pressed["on"])
    reranker._model_loaded = False
    module.note_pressure_release()
    clock["now"] += 90                      # still pressed 90 s later (longer than the 60 s window)
    assert reranker._warmup_gate_open() is False
    pressed["on"] = False
    clock["now"] += 1
    assert reranker._warmup_gate_open() is False, "re-armed the moment pressure dipped"
    clock["now"] += module._REARM_CALM_SECONDS + 1
    assert reranker._warmup_gate_open() is True


def test_concurrent_recalls_start_exactly_one_background_warmup(reranker, monkeypatch) -> None:
    """Opus review F2-2: single-flight was claimed but not tested."""
    module = reranker._module
    monkeypatch.setattr(module, "_memory_pressed", lambda: False)
    monkeypatch.setattr(module, "_is_reranker_worker_alive", lambda: True)
    reranker._model_loaded = False
    release, entered = threading.Event(), []

    def ensure_blocking():
        entered.append(1)
        release.wait(5)

    reranker._ensure_worker = ensure_blocking
    reranker._start_background_warmup = module.CrossEncoderReranker._start_background_warmup.__get__(reranker)
    results: list[bool] = []
    threads = [threading.Thread(target=lambda: results.append(reranker._start_background_warmup())) for _ in range(3)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(5)
    time.sleep(0.2)
    release.set()
    assert sorted(results) == [False, False, True]
    assert entered == [1]
