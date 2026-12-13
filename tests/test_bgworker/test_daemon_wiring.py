# Copyright (c) 2026 Varun Pratap Bhardwaj / Qualixar
# Licensed under AGPL-3.0-or-later - see LICENSE file
"""The daemon starts and stops the background worker, and graph metrics asks it first (WP-4 spec section 7)."""

from __future__ import annotations

import logging
import types
from concurrent.futures import Future

import pytest

from superlocalmemory.core import graph_metrics as gm
from superlocalmemory.core.bgworker.supervisor import BackgroundUnavailable, JobFailed


def _daemon():
    from superlocalmemory.server import unified_daemon

    return unified_daemon


# ---------------------------------------------------------------- daemon start and stop


def _app():
    return types.SimpleNamespace(state=types.SimpleNamespace())


def test_the_daemon_stores_what_start_returned(monkeypatch) -> None:
    from superlocalmemory.core import bgworker

    handle = object()
    seen = {}
    monkeypatch.setattr(bgworker, "start", lambda db, config: seen.update(db=db, config=config) or handle)
    app, engine, config = _app(), types.SimpleNamespace(_db="the-db"), object()
    _daemon()._start_bgworker(app, engine, config)
    assert app.state.bgworker is handle and seen == {"db": "the-db", "config": config}


def test_a_start_that_raises_leaves_the_daemon_up_with_no_worker(monkeypatch, caplog) -> None:
    from superlocalmemory.core import bgworker

    def boom(db, config):
        raise RuntimeError("cannot start")

    monkeypatch.setattr(bgworker, "start", boom)
    app = _app()
    with caplog.at_level(logging.WARNING):
        _daemon()._start_bgworker(app, types.SimpleNamespace(_db="db"), object())  # must not raise
    assert app.state.bgworker is None
    assert any("background worker" in r.getMessage() for r in caplog.records)


def test_an_engine_without_a_store_starts_nothing(monkeypatch) -> None:
    from superlocalmemory.core import bgworker

    monkeypatch.setattr(bgworker, "start", lambda *a: pytest.fail("started without a store"))
    app = _app()
    _daemon()._start_bgworker(app, types.SimpleNamespace(), object())
    assert app.state.bgworker is None


def test_stop_stops_the_worker_and_swallows_its_failure(monkeypatch) -> None:
    from superlocalmemory.core import bgworker

    calls = []
    monkeypatch.setattr(bgworker, "stop", lambda: calls.append("stop"))
    app = _app()
    app.state.bgworker = object()
    _daemon()._stop_bgworker(app)
    assert calls == ["stop"] and app.state.bgworker is None
    monkeypatch.setattr(bgworker, "stop", lambda: (_ for _ in ()).throw(RuntimeError("stuck")))
    app.state.bgworker = object()
    _daemon()._stop_bgworker(app)  # must not raise
    assert app.state.bgworker is None
    _daemon()._stop_bgworker(_app())  # never started: nothing to do


def test_lifespan_starts_the_worker_after_the_health_monitor_and_stops_it_first_in_reverse_order() -> None:
    import inspect

    source = inspect.getsource(_daemon().lifespan)
    assert source.index("monitor.start()") < source.index("_start_bgworker(application, engine, config)")
    stop = source.index("_stop_bgworker(application)")
    assert stop < source.index('"health_monitor", None')  # reverse start order: the worker goes first
    assert stop < source.rindex("engine.close()")  # and before the store closes at shutdown
    assert source.count("_start_bgworker(") == 1 and source.count("_stop_bgworker(") == 1


# ---------------------------------------------------------------- root logger level


@pytest.mark.parametrize("level,expected", [("standard", logging.WARNING), ("full", logging.INFO)])
def test_the_daemon_root_logger_follows_the_diagnostics_level(monkeypatch, level, expected) -> None:
    monkeypatch.setenv("SLM_DIAGNOSTICS_LEVEL", level)
    assert _daemon()._root_log_level() == expected


def test_an_unreadable_diagnostics_setting_keeps_info(monkeypatch) -> None:
    from superlocalmemory.core import config

    monkeypatch.setattr(config, "load_diagnostics_config", lambda *a, **k: (_ for _ in ()).throw(OSError("x")))
    assert _daemon()._root_log_level() == logging.INFO


def test_the_cli_entry_configures_logging_through_it() -> None:
    import inspect

    assert "logging.basicConfig(level=_root_log_level()" in inspect.getsource(_daemon()._cli_main)


# ---------------------------------------------------------------- graph_metrics submit entry


class _Db:
    db_path = "/tmp/never-opened.db"


def _report(profile="default", **kw) -> gm.GraphMetricsReport:
    return gm.GraphMetricsReport(profile_id=profile, engine="networkx", facts=3, written=3, duration_ms=5, **kw)


def _patch_child(monkeypatch, result=None):
    calls = []
    from superlocalmemory.core import graph_metrics_process as gmp

    def fake(db, profile_id, damping):
        calls.append((profile_id, damping))
        return result or {"empty": True, "engine": "none", "notes": ["no visible facts"], "facts": 0, "edges": 0}

    monkeypatch.setattr(gmp, "compute_rows_in_child", fake)
    return calls


def test_a_ready_worker_does_the_pass_and_the_helper_process_is_not_started(monkeypatch) -> None:
    from superlocalmemory.core import bgworker

    helper = _patch_child(monkeypatch)
    submitted = []

    def try_submit(family, args, **kw):
        submitted.append((family, args, kw))
        future: Future = Future()
        future.set_result(_report())
        return future

    monkeypatch.setattr(bgworker, "try_submit", try_submit)
    report = gm._compute_graph_metrics(_Db(), "default", backend=None, damping=0.85, prefer="networkx",
                                       isolate=True)
    assert report.ok and report.written == 3 and helper == []
    family, args, kw = submitted[0]
    assert family == "graph_metrics" and args == {"db_path": "/tmp/never-opened.db", "profile_id": "default",
                                                  "damping": 0.85}
    assert kw["key"].startswith("graph_metrics:default:")
    assert report.duration_ms >= 0


def test_two_passes_never_share_a_key(monkeypatch) -> None:
    from superlocalmemory.core import bgworker

    keys = []

    def try_submit(family, args, **kw):
        keys.append(kw["key"])
        future: Future = Future()
        future.set_result(_report())
        return future

    monkeypatch.setattr(bgworker, "try_submit", try_submit)
    for _ in range(2):
        gm._compute_graph_metrics(_Db(), "default", backend=None, damping=0.85, prefer="networkx", isolate=True)
    assert len(set(keys)) == 2


def test_no_ready_worker_means_the_4_2_36_helper_process(monkeypatch) -> None:
    from superlocalmemory.core import bgworker

    helper = _patch_child(monkeypatch)
    monkeypatch.setattr(bgworker, "try_submit", lambda *a, **k: None)
    report = gm._compute_graph_metrics(_Db(), "default", backend=None, damping=0.85, prefer="networkx",
                                       isolate=True)
    assert helper == [("default", 0.85)] and report.engine == "none"


@pytest.mark.parametrize("error", [BackgroundUnavailable("stopped"), JobFailed("died"), ValueError("rejected")])
def test_a_worker_that_fails_the_job_hands_it_to_the_helper_process(monkeypatch, error) -> None:
    from superlocalmemory.core import bgworker

    helper = _patch_child(monkeypatch)

    def try_submit(*a, **k):
        future: Future = Future()
        future.set_exception(error)
        return future

    monkeypatch.setattr(bgworker, "try_submit", try_submit)
    gm._compute_graph_metrics(_Db(), "default", backend=None, damping=0.85, prefer="networkx", isolate=True)
    assert len(helper) == 1


def test_a_worker_that_never_answers_is_an_error_not_a_second_computation(monkeypatch) -> None:
    from superlocalmemory.core import bgworker

    helper = _patch_child(monkeypatch)
    monkeypatch.setattr(bgworker, "try_submit", lambda *a, **k: Future())  # never resolved
    monkeypatch.setattr(gm, "_WORKER_WAIT_SECONDS", 0.2)
    report = gm._compute_graph_metrics(_Db(), "default", backend=None, damping=0.85, prefer="networkx",
                                       isolate=True)
    assert not report.ok and "did not finish" in report.error and helper == []


def test_the_in_process_pass_never_asks_the_worker(monkeypatch, graph_db) -> None:
    from superlocalmemory.core import bgworker

    monkeypatch.setattr(bgworker, "try_submit", lambda *a, **k: pytest.fail("asked the worker"))
    assert gm.compute_graph_metrics(graph_db, "default").ok
    monkeypatch.setattr(bgworker, "try_submit", lambda *a, **k: pytest.fail("asked the worker"))
    assert gm.compute_graph_metrics(graph_db, "default", isolate=True, prefer="cozo") is not None


def test_the_scheduler_still_asks_for_the_isolated_pass() -> None:
    import inspect

    from superlocalmemory.core import maintenance_scheduler as ms

    assert "isolate=True" in inspect.getsource(ms.MaintenanceScheduler._initial_graph_metrics)
