# Copyright (c) 2026 Varun Pratap Bhardwaj / Qualixar
# Licensed under AGPL-3.0-or-later - see LICENSE file
"""``BackgroundConfig``, the in-thread host and the public API (WP-4 spec sections 6 and 7)."""

from __future__ import annotations

import json
from concurrent.futures import Future

import pytest

from superlocalmemory.core import config as cfg_mod
from superlocalmemory.core.config import BackgroundConfig, load_background_config, resolve_background
from tests.test_bgworker.conftest import REPO_ROOT, SRC_DIR

# ---------------------------------------------------------------- config


@pytest.fixture(autouse=True)
def _no_env(monkeypatch):
    monkeypatch.delenv("SLM_BACKGROUND_PROCESS", raising=False)


def _ram(monkeypatch, gb: float, platform: str = "darwin") -> None:
    import sys

    import psutil

    class _Mem:
        total = int(gb * 1024 ** 3)

    monkeypatch.setattr(psutil, "virtual_memory", lambda: _Mem)
    monkeypatch.setattr(sys, "platform", platform)


def test_the_defaults_are_on_with_enough_memory_and_one_thousand_two_hundred_megabytes(monkeypatch) -> None:
    _ram(monkeypatch, 16)
    config = resolve_background({})
    assert config.process is True and config.max_rss_mb == 1200 and dict(config.jobs) == {}


@pytest.mark.parametrize("gb,platform", [(4, "darwin"), (7.9, "linux"), (32, "win32")])
def test_the_process_is_off_by_default_on_a_small_machine_or_windows(monkeypatch, gb, platform) -> None:
    _ram(monkeypatch, gb, platform)
    assert resolve_background({}).process is False


def test_graph_metrics_follows_the_default_and_an_unknown_family_is_off() -> None:
    config = resolve_background({"process": True})
    assert config.job_enabled("graph_metrics") is True
    assert config.job_enabled("no_such_family") is False


def test_a_family_flag_in_config_json_wins_over_the_family_default() -> None:
    config = resolve_background({"process": True, "jobs": {"graph_metrics": False, "t_future": "on"}})
    assert config.job_enabled("graph_metrics") is False and config.job_enabled("t_future") is True


def test_config_json_sets_the_process_and_the_memory_budget(monkeypatch) -> None:
    _ram(monkeypatch, 4)
    config = resolve_background({"process": "true", "max_rss_mb": 900})
    assert config.process is True and config.max_rss_mb == 900


@pytest.mark.parametrize("env,file,expected", [("0", True, False), ("1", False, True), ("off", True, False),
                                               ("ON", None, True), ("maybe", True, True), ("maybe", False, False)])
def test_the_environment_overrides_the_file(monkeypatch, env, file, expected) -> None:
    section = {} if file is None else {"process": file}
    assert resolve_background(section, {"SLM_BACKGROUND_PROCESS": env}).process is expected


def test_one_on_in_the_environment_forces_the_process_even_on_a_small_machine(monkeypatch) -> None:
    _ram(monkeypatch, 2)
    assert resolve_background({}, {"SLM_BACKGROUND_PROCESS": "1"}).process is True


@pytest.mark.parametrize("raw", [-5, 0, "lots", None, True, 1.5, 100, 255])
def test_a_bad_or_tiny_memory_budget_falls_back_to_the_default(raw) -> None:
    assert resolve_background({"process": True, "max_rss_mb": raw}).max_rss_mb == 1200
    assert resolve_background({"process": True, "max_rss_mb": 256}).max_rss_mb == 256


def test_a_bad_section_is_ignored() -> None:
    for section in ("nonsense", 7, None, ["x"], {"jobs": "all"}, {"jobs": {"graph_metrics": "perhaps"}}):
        config = resolve_background(section, {"SLM_BACKGROUND_PROCESS": "1"})
        assert config.process is True and config.max_rss_mb == 1200 and dict(config.jobs) == {}


def test_load_reads_the_file_and_never_raises(tmp_path, monkeypatch) -> None:
    (tmp_path / "config.json").write_text(json.dumps({"background": {"process": True, "max_rss_mb": 700,
                                                                     "jobs": {"graph_metrics": False}}}))
    config = load_background_config(tmp_path)
    assert config.process is True and config.max_rss_mb == 700 and config.job_enabled("graph_metrics") is False
    (tmp_path / "config.json").write_text("{broken")
    assert isinstance(load_background_config(tmp_path), BackgroundConfig)
    assert isinstance(load_background_config(tmp_path / "missing"), BackgroundConfig)


def test_saving_the_config_keeps_the_background_section(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("SLM_DATA_DIR", str(tmp_path))
    (tmp_path / "config.json").write_text(json.dumps({"background": {"process": False, "max_rss_mb": 640}}))
    loaded = cfg_mod.SLMConfig.load(tmp_path / "config.json")
    loaded.save(tmp_path / "config.json")
    assert json.loads((tmp_path / "config.json").read_text())["background"] == {"process": False, "max_rss_mb": 640}


# ---------------------------------------------------------------- hosts


def _rows(db):
    return sorted(tuple(r) for r in db.execute(
        "SELECT fact_id, pagerank_score, community_id, degree_centrality, bridge_score FROM fact_importance "
        "WHERE profile_id = 'default'"))


def _args(db):
    from superlocalmemory.core import graph_metrics as gm

    return {"db_path": str(db.db_path), "profile_id": "default", "damping": gm.DEFAULT_DAMPING}


def test_the_thread_host_runs_the_same_functions_and_writes_the_same_rows(graph_db) -> None:
    from superlocalmemory.core import graph_metrics as gm
    from superlocalmemory.core.bgworker.thread_host import ThreadHost

    assert gm.compute_graph_metrics(graph_db, "default").ok
    expected = _rows(graph_db)
    graph_db.execute("DELETE FROM fact_importance WHERE profile_id = 'default'")
    host = ThreadHost(graph_db, BackgroundConfig(process=False)).start()
    try:
        report = host.submit("graph_metrics", _args(graph_db), key="k").result(timeout=120)
        assert report.ok, report.summary()
        assert _rows(graph_db) == expected
        status = host.status()
        assert status["host"] == "thread" and status["state"] == "READY"
        assert status["families"]["graph_metrics"]["jobs"] == 1
    finally:
        host.stop()
    assert host.status()["state"] == "STOPPED"


def test_the_thread_host_hands_apply_what_the_pipe_would_have_handed_it(graph_db, monkeypatch) -> None:
    from superlocalmemory.core.bgworker import registry
    from superlocalmemory.core.bgworker.thread_host import ThreadHost

    monkeypatch.setattr(registry, "_FAMILIES", dict(registry._FAMILIES))
    seen = []
    registry.register(registry.JobFamily(name="t_roundtrip", compute=lambda args: {"rows": [(1, 2)], "n": 1},
                                         apply=lambda db, payload, lanes: seen.append(payload) or payload,
                                         allow=frozenset({"t_out"})))
    host = ThreadHost(graph_db, BackgroundConfig(process=False, jobs={"t_roundtrip": True})).start()
    try:
        host.submit("t_roundtrip", {}).result(timeout=10)
    finally:
        host.stop()
    assert seen == [{"rows": [[1, 2]], "n": 1}] and isinstance(seen[0]["rows"][0], list)


def test_the_thread_host_refuses_a_family_that_is_off_and_fails_a_bad_compute(graph_db) -> None:
    from superlocalmemory.core.bgworker import registry
    from superlocalmemory.core.bgworker.supervisor import BackgroundUnavailable, JobFailed
    from superlocalmemory.core.bgworker.thread_host import ThreadHost
    from tests.test_bgworker import _families  # noqa: F401

    host = ThreadHost(graph_db, BackgroundConfig(process=False, jobs={"graph_metrics": False})).start()
    try:
        with pytest.raises(BackgroundUnavailable):
            host.submit("graph_metrics", _args(graph_db))
        with pytest.raises(registry.UnknownFamily):
            host.submit("no_such_family", {})
        host2 = ThreadHost(graph_db, BackgroundConfig(process=False, jobs={"t_boom": True})).start()
        try:
            with pytest.raises(JobFailed, match="compute exploded"):
                host2.submit("t_boom", {}).result(timeout=10)
        finally:
            host2.stop()
    finally:
        host.stop()


def test_the_process_host_the_thread_host_and_the_helper_process_write_identical_rows(graph_db, monkeypatch) -> None:
    """Spec tests 11 and 12: one fixture store, three hosts, the same ``fact_importance`` rows."""
    from superlocalmemory.core import bgworker
    from superlocalmemory.core import graph_metrics as gm
    from superlocalmemory.core.graph_metrics_process import compute_rows_in_child

    monkeypatch.setenv("PYTHONPATH", f"{SRC_DIR}:{REPO_ROOT}")
    helper = compute_rows_in_child(graph_db, "default", gm.DEFAULT_DAMPING)  # the 4.2.36 host
    assert "error" not in helper, helper
    assert gm._store_computed(graph_db, "default", 0.0, [], helper).ok
    via_helper = _rows(graph_db)
    assert len(via_helper) == 60

    results = {}
    for name, process in (("thread", False), ("process", True)):
        graph_db.execute("DELETE FROM fact_importance WHERE profile_id = 'default'")
        monkeypatch.setenv("SLM_BACKGROUND_PROCESS", "1" if process else "0")
        host = bgworker.start(graph_db, None)
        try:
            assert bgworker.status()["host"] == ("process" if process else "thread")
            if process:
                import time

                deadline = time.monotonic() + 60
                while bgworker.status()["state"] != "READY" and time.monotonic() < deadline:
                    time.sleep(0.05)
            report = bgworker.submit("graph_metrics", _args(graph_db), key=f"parity-{name}").result(timeout=120)
            assert report.ok, report.summary()
        finally:
            bgworker.stop()
        results[name] = _rows(graph_db)
        assert host is not None
    assert results["thread"] == via_helper
    assert results["process"] == via_helper


# ---------------------------------------------------------------- public API


def test_try_submit_gives_nothing_unless_the_process_host_is_ready(graph_db, monkeypatch) -> None:
    from superlocalmemory.core import bgworker

    assert bgworker.try_submit("graph_metrics", _args(graph_db)) is None  # nothing started
    assert bgworker.status()["state"] == "STOPPED"
    monkeypatch.setenv("SLM_BACKGROUND_PROCESS", "0")
    bgworker.start(graph_db, None)
    try:
        assert bgworker.try_submit("graph_metrics", _args(graph_db)) is None  # a thread host: keep 4.2.36 behaviour
    finally:
        bgworker.stop()
    assert bgworker.status()["state"] == "STOPPED" and bgworker.status()["host"] == "none"


def test_start_is_idempotent_and_stop_without_start_is_harmless(graph_db, monkeypatch) -> None:
    from superlocalmemory.core import bgworker

    bgworker.stop()
    monkeypatch.setenv("SLM_BACKGROUND_PROCESS", "0")
    first = bgworker.start(graph_db, None)
    try:
        assert bgworker.start(graph_db, None) is first
    finally:
        bgworker.stop()
        bgworker.stop()


def test_try_submit_returns_a_future_when_the_process_host_is_ready(graph_db, monkeypatch) -> None:
    import time

    from superlocalmemory.core import bgworker

    monkeypatch.setenv("PYTHONPATH", f"{SRC_DIR}:{REPO_ROOT}")
    monkeypatch.setenv("SLM_BACKGROUND_PROCESS", "1")
    bgworker.start(graph_db, None)
    try:
        deadline = time.monotonic() + 60
        while bgworker.status()["state"] != "READY" and time.monotonic() < deadline:
            time.sleep(0.05)
        future = bgworker.try_submit("graph_metrics", _args(graph_db), key="try-1")
        assert isinstance(future, Future)
        assert future.result(timeout=120).ok
        status = bgworker.status()
        assert status["host"] == "process" and status["writer"]["lane2_starved"] == 0
    finally:
        bgworker.stop()
