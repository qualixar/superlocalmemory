# Copyright (c) 2026 Varun Pratap Bhardwaj / Qualixar
# Licensed under AGPL-3.0-or-later - see LICENSE file
"""The supervisor against REAL worker processes: kill -9, SIGTERM, drain, deadline, stale build (WP-4 G7)."""

from __future__ import annotations

import os
import signal
import sqlite3
import time
from dataclasses import dataclass, field

import psutil
import pytest

from superlocalmemory.core.bgworker import supervisor as sv
from superlocalmemory.core.bgworker.supervisor import State, Supervisor, Timings
from tests.test_bgworker import _families  # noqa: F401
from tests.test_bgworker.conftest import worker_env

EXTRA = "tests.test_bgworker._families"
FAST = Timings(tick_s=0.05, backoff_base_s=0.2, hello_timeout_s=30.0, drain_wait_s=5.0)


@dataclass
class Cfg:
    process: bool = True
    max_rss_mb: int = 1200
    enabled: dict = field(default_factory=dict)

    def job_enabled(self, name: str) -> bool:
        return self.enabled.get(name, True)


def _alive(pid: int) -> bool:
    try:
        return psutil.Process(pid).is_running() and psutil.Process(pid).status() != psutil.STATUS_ZOMBIE
    except psutil.NoSuchProcess:
        return False


def _wait(predicate, timeout: float = 30.0, what: str = "condition"):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        value = predicate()
        if value:
            return value
        time.sleep(0.05)
    raise AssertionError(f"timed out waiting for {what}")


@pytest.fixture
def real(tmp_path):
    made: list[tuple[Supervisor, sqlite3.Connection]] = []

    def make(*, db=None, timings: Timings = FAST, version: str | None = None, calm_s: float = 0.3,
             cfg: Cfg | None = None) -> tuple[Supervisor, sqlite3.Connection]:
        conn = db or sqlite3.connect(str(tmp_path / "out.db"), check_same_thread=False)
        sup = Supervisor(conn, cfg or Cfg(), timings=timings, version=version, calm_s=calm_s,
                         pressure_probe=lambda: False, log_dir=tmp_path / "logs",
                         env=worker_env(SLM_BGWORKER_EXTRA_FAMILIES=EXTRA, SLM_BGWORKER_HEARTBEAT_S="0.2"))
        made.append((sup, conn))
        return sup.start(), conn

    yield make
    for sup, conn in made:
        sup.stop()
        pid = sup.status()["pid"]
        assert pid is None
        conn.close()


def _ready(sup: Supervisor) -> int:
    _wait(lambda: sup.state is State.READY, what="READY")
    return sup.status()["pid"]


def test_a_real_worker_runs_a_job_and_is_gone_within_five_seconds_of_stop(real) -> None:
    sup, conn = real()
    pid = _ready(sup)
    assert psutil.Process(pid).nice() >= 10 or os.name == "nt"
    future = sup.submit("t_echo", {"value": 4}, key="e1")
    assert future.result(timeout=30) == 1
    assert conn.execute("SELECT COUNT(*) FROM t_out").fetchone()[0] == 1
    family = sup.status()["families"]["t_echo"]
    assert family["jobs"] == 1 and family["cpu_s"] >= 0.0
    assert _wait(lambda: sup.status()["rss_mb"], what="a heartbeat with a memory size") > 0
    started = time.monotonic()
    sup.stop()
    assert time.monotonic() - started < 5.0
    _wait(lambda: not _alive(pid), 3.0, "the worker to exit")
    assert sup.state is State.STOPPED


def test_kill_nine_mid_job_redoes_the_job_and_applies_it_exactly_once(real, tmp_path) -> None:
    sup, conn = real()
    first = _ready(sup)
    running, release = tmp_path / "running", tmp_path / "release"
    future = sup.submit("t_hang", {"running": str(running), "release": str(release), "tag": "once"}, key="hang-1")
    _wait(running.exists, what="the job to start")
    assert int(running.read_text()) == first
    running.unlink()
    os.kill(first, signal.SIGKILL)
    _wait(lambda: running.exists(), 30, "the job to run again on a new worker")
    second = int(running.read_text())
    assert second != first
    release.write_text("go")
    assert future.result(timeout=30) == 1
    assert conn.execute("SELECT COUNT(*) FROM t_out").fetchone()[0] == 1  # exactly once: no duplicate rows
    assert sup.status()["restarts"]["crash"] == 1 and sup.state is State.READY


def test_sigterm_from_the_health_monitor_is_a_release_not_a_crash(real) -> None:
    sup, _ = real()
    pid = _ready(sup)
    os.kill(pid, signal.SIGTERM)
    _wait(lambda: sup.status()["released"] == 1, what="the release to be noticed")
    assert sup.status()["breaker"]["crashes_in_window"] == 0
    new_pid = _wait(lambda: sup.state is State.READY and sup.status()["pid"], what="the worker to come back")
    assert new_pid != pid


def test_a_stale_build_is_refused_and_the_process_is_stopped(real) -> None:
    sup, _ = real(version="0.0.0-stale")
    state = _wait(lambda: sup.state is State.BROKEN, what="the refusal")
    assert state and sup.status()["reason"].startswith("STALE_VERSION")
    time.sleep(1.0)
    assert sup.state is State.BROKEN and sup.status()["pid"] is None
    assert not [p for p in psutil.Process().children(recursive=True) if "bgworker" in " ".join(p.cmdline())]


def test_stop_drains_a_chunked_job_and_exits_within_five_seconds(real) -> None:
    sup, _ = real()
    pid = _ready(sup)
    future = sup.submit("t_slow", {"steps": 300}, key="long")  # 30 s of work in 0.1 s chunks
    _wait(lambda: sup.status()["running"] is not None, what="the job to be running")
    time.sleep(0.5)
    started = time.monotonic()
    sup.stop()
    assert time.monotonic() - started < 5.0
    _wait(lambda: not _alive(pid), 3.0, "the worker to exit")
    with pytest.raises(sv.BackgroundUnavailable):
        future.result(timeout=2)


def test_a_job_that_cannot_be_interrupted_is_killed_after_the_drain_wait(real) -> None:
    sup, _ = real(timings=Timings(tick_s=0.05, backoff_base_s=0.2, drain_wait_s=1.5))
    pid = _ready(sup)
    sup.submit("t_stubborn", {"seconds": 60}, key="stuck")
    _wait(lambda: sup.status()["running"] is not None, what="the job to be running")
    started = time.monotonic()
    sup.stop()
    assert 1.4 < time.monotonic() - started < 5.0
    _wait(lambda: not _alive(pid), 3.0, "the worker to be killed")


def test_a_job_past_its_deadline_is_killed_and_a_fresh_worker_takes_over(real) -> None:
    sup, _ = real()
    pid = _ready(sup)
    future = sup.submit("t_stubborn", {"seconds": 60}, key="slow", timeout_s=1.0)
    with pytest.raises(sv.JobFailed, match="deadline"):
        future.result(timeout=20)
    _wait(lambda: not _alive(pid), 5.0, "the old worker to die")
    _wait(lambda: sup.state is State.READY and sup.status()["pid"] not in (None, pid), what="a new worker")
    assert sup.status()["restarts"]["deadline"] == 1


def test_the_graph_metrics_family_writes_the_same_rows_through_the_real_worker(real, graph_db) -> None:
    from superlocalmemory.core import graph_metrics as gm

    here = gm.compute_graph_metrics(graph_db, "default")
    assert here.ok

    def rows():
        return sorted(tuple(r) for r in graph_db.execute(
            "SELECT fact_id, pagerank_score, community_id, degree_centrality, bridge_score FROM fact_importance "
            "WHERE profile_id = 'default'"))

    expected = rows()
    graph_db.execute("DELETE FROM fact_importance WHERE profile_id = 'default'")
    sup, _ = real(db=graph_db)
    _ready(sup)
    args = {"db_path": str(graph_db.db_path), "profile_id": "default", "damping": gm.DEFAULT_DAMPING}
    report = sup.submit("graph_metrics", args, key="graph_metrics:default:1").result(timeout=120)
    assert report.ok, report.summary()
    assert rows() == expected
    assert sup.status()["families"]["graph_metrics"]["cpu_s"] > 0
