# Copyright (c) 2026 Varun Pratap Bhardwaj / Qualixar
# Licensed under AGPL-3.0-or-later - see LICENSE file
"""The supervisor's state machine against a fake worker and a fake clock (WP-4 spec section 5)."""

from __future__ import annotations

import queue
import re
import sqlite3
import time
from dataclasses import dataclass, field

import pytest

from superlocalmemory import __version__
from superlocalmemory.core.bgworker import protocol as p
from superlocalmemory.core.bgworker import registry
from superlocalmemory.core.bgworker import supervisor as sv
from superlocalmemory.core.bgworker.supervisor import State, Supervisor, Timings
from tests.test_bgworker import _families  # noqa: F401  (registers the t_* families)

PRESSURE_CALM = 60.0


class FakeClock:
    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds

    def sleep(self, seconds: float) -> None:
        self.now += seconds


class FakeWorker:
    """What the supervisor sees of a worker process: bytes in, bytes out, an exit code."""

    def __init__(self, pid: int, auto_bye: bool = True) -> None:
        self.pid = pid
        self.lines: queue.Queue = queue.Queue()
        self.received: list = []
        self.rc: int | None = None
        self.auto_bye = auto_bye

    def write(self, data: bytes) -> None:
        if self.rc is not None:
            raise BrokenPipeError("worker is gone")
        message = p.decode(data)
        self.received.append(message)
        if isinstance(message, p.Drain) and self.auto_bye:
            self.say(p.Bye())
            self.die(0)

    def read_line(self):
        return self.lines.get()

    def poll(self):
        return self.rc

    def terminate(self) -> None:
        self.die(-15)

    def kill(self) -> None:
        self.die(-9)

    def wait(self, timeout: float):
        return self.rc

    def close(self) -> None:
        pass

    # test side
    def say(self, message) -> None:
        self.lines.put(p.encode(message))

    def die(self, rc: int) -> None:
        if self.rc is None:
            self.rc = rc
            self.lines.put(None)

    def sent(self, kind) -> list:
        return [m for m in self.received if isinstance(m, kind)]


@dataclass
class Cfg:
    process: bool = True
    max_rss_mb: int = 1200
    enabled: dict = field(default_factory=dict)

    def job_enabled(self, name: str) -> bool:
        return self.enabled.get(name, True)


class Rig:
    def __init__(self, *, timings: Timings | None = None, cfg: Cfg | None = None, auto_bye: bool = True,
                 version: str = __version__) -> None:
        self.clock = FakeClock()
        self.spawned: list[FakeWorker] = []
        self.pressed = False
        self.auto_bye = auto_bye
        self.conn = sqlite3.connect(":memory:", check_same_thread=False)
        self.sup = Supervisor(self.conn, cfg or Cfg(), spawn=self._spawn, clock=self.clock, sleep=self.clock.sleep,
                              timings=timings or Timings(), pressure_probe=lambda: self.pressed, version=version,
                              calm_s=PRESSURE_CALM)

    def _spawn(self) -> FakeWorker:
        worker = FakeWorker(100 + len(self.spawned), self.auto_bye)
        self.spawned.append(worker)
        return worker

    @property
    def worker(self) -> FakeWorker:
        return self.spawned[-1]

    def step(self, seconds: float = 0.0) -> None:
        self.clock.advance(seconds)
        self.sup.step()

    def hear(self, *messages, worker: FakeWorker | None = None) -> None:
        """The worker says something; wait for the reader thread to deliver it, then run one step."""
        target = worker or self.worker
        before = self.sup._inbox.qsize()
        for message in messages:
            target.say(message)
        deadline = time.monotonic() + 3.0
        while self.sup._inbox.qsize() < before + len(messages) and time.monotonic() < deadline:
            time.sleep(0.002)
        self.sup.step()

    def hello(self, build: str | None = None, protocol: int = 1) -> None:
        self.hear(p.Hello(protocol=protocol, build=build or __version__, pid=self.worker.pid))

    def boot(self) -> FakeWorker:
        """Begin, spawn and say hello: READY."""
        self.sup.begin()
        self.step()
        self.hello()
        assert self.sup.state is State.READY, self.sup.state
        return self.worker

    def die(self, rc: int = -9) -> None:
        worker = self.worker
        worker.die(rc)
        deadline = time.monotonic() + 3.0
        while self.sup._inbox.qsize() < 1 and time.monotonic() < deadline:
            time.sleep(0.002)
        self.sup.step()

    def beat(self, seconds: float = 2.0, rss: float = 300.0, job: str | None = None) -> None:
        self.clock.advance(seconds)
        self.hear(p.Heartbeat(rss_mb=rss, job=job))

    def close(self) -> None:
        self.sup.stop()
        self.conn.close()


@pytest.fixture
def rig():
    made: list[Rig] = []

    def make(**kw) -> Rig:
        made.append(Rig(**kw))
        return made[-1]

    yield make
    for item in made:
        item.close()


def _t(**kw) -> Timings:
    return Timings(**kw)


# ------------------------------------------------------------------ start and hello


def test_begin_spawns_a_worker_and_hello_makes_it_ready_and_is_acknowledged(rig) -> None:
    r = rig()
    r.sup.begin()
    assert r.sup.state is State.STARTING
    r.step()
    assert len(r.spawned) == 1 and r.sup.state is State.STARTING
    r.hello()
    assert r.sup.state is State.READY
    assert r.worker.sent(p.HelloAck)


def test_no_hello_within_twenty_seconds_kills_the_worker_and_backs_off(rig) -> None:
    r = rig()
    r.sup.begin()
    r.step()
    r.step(19.0)
    assert r.sup.state is State.STARTING and r.worker.rc is None
    r.step(1.5)
    assert r.worker.rc is not None and r.sup.state is State.BACKOFF
    assert r.sup.status()["restart_in_s"] == pytest.approx(1.0, abs=0.01)


def test_the_worker_is_started_with_its_role_marker() -> None:
    import pathlib

    import superlocalmemory

    root = pathlib.Path(superlocalmemory.__file__).parent / "core/bgworker"
    text = (root / "launcher.py").read_text(encoding="utf-8")
    assert re.search(r"with_role\([^)]*worker_roles\.BGWORKER\)", text)


# ------------------------------------------------------------------ the stale build rule (#107)


@pytest.mark.parametrize("build,protocol", [("0.0.1", 1), (__version__, 2)])
def test_a_worker_of_another_build_or_protocol_is_refused_and_never_restarted(rig, build, protocol) -> None:
    r = rig()
    r.sup.begin()
    r.step()
    r.hello(build=build, protocol=protocol)
    assert r.sup.state is State.BROKEN and r.worker.rc is not None
    assert r.sup.status()["reason"].startswith("STALE_VERSION")
    for _ in range(5):
        r.step(100_000)
    assert len(r.spawned) == 1 and r.sup.state is State.BROKEN


# ------------------------------------------------------------------ heartbeat


def test_three_missed_heartbeats_degrade_and_five_kill_the_worker(rig) -> None:
    r = rig()
    r.boot()
    r.step(5.9)
    assert r.sup.state is State.READY
    r.step(0.2)
    assert r.sup.state is State.DEGRADED
    r.beat(0.0)
    assert r.sup.state is State.READY
    r.step(10.5)
    assert r.worker.rc is not None and r.sup.state is State.BACKOFF
    assert "HEARTBEAT" in r.sup.status()["last_error"]


def test_a_degraded_worker_is_given_no_new_jobs(rig) -> None:
    r = rig()
    r.boot()
    r.step(7.0)
    assert r.sup.state is State.DEGRADED
    future = r.sup.submit("t_echo", {"value": 1})
    r.step()
    assert not r.worker.sent(p.Job)
    assert not future.done()


# ------------------------------------------------------------------ backoff


def test_the_restart_delays_double_from_one_second_to_the_five_minute_cap(rig) -> None:
    r = rig(timings=_t(breaker_crashes=1000))
    delays = []
    r.sup.begin()
    for _ in range(11):
        r.step()
        r.hello()
        r.die()
        delay = r.sup.status()["restart_in_s"]
        delays.append(round(delay, 3))
        r.step(delay + 0.01)  # respawn on the next step
    assert delays == [1, 2, 4, 8, 16, 32, 64, 128, 256, 300, 300]


def test_a_worker_that_stayed_ready_for_two_minutes_resets_the_delay(rig) -> None:
    r = rig(timings=_t(breaker_crashes=1000))
    r.boot()
    r.die()
    r.step(1.01)
    r.hello()
    r.die()
    assert r.sup.status()["restart_in_s"] == pytest.approx(2.0, abs=0.01)
    r.step(2.01)
    r.hello()
    for _ in range(61):  # 122 s of healthy heartbeats
        r.beat(2.0)
    r.die()
    assert r.sup.status()["restart_in_s"] == pytest.approx(1.0, abs=0.01)


# ------------------------------------------------------------------ the circuit breaker


def _crash_cycle(r: Rig) -> None:
    r.step()
    r.hello()
    r.die()


def test_five_crashes_inside_ten_minutes_open_the_breaker(rig) -> None:
    r = rig()
    r.sup.begin()
    for _ in range(4):
        _crash_cycle(r)
        assert r.sup.state is State.BACKOFF
        r.step(r.sup.status()["restart_in_s"] + 0.01)
    _crash_cycle(r)
    status = r.sup.status()
    assert r.sup.state is State.BROKEN and status["breaker"]["open"] is True
    assert status["breaker"]["reopens_in_s"] == pytest.approx(1800, abs=1)
    with pytest.raises(sv.BackgroundUnavailable):
        r.sup.submit("t_echo", {})


def test_crashes_more_than_ten_minutes_apart_never_open_the_breaker(rig) -> None:
    r = rig()
    r.sup.begin()
    for _ in range(8):
        _crash_cycle(r)
        assert r.sup.state is State.BACKOFF, r.sup.status()
        r.step(700.0)  # past the window and past the backoff
    assert len(r.spawned) >= 8


def test_after_thirty_minutes_one_probe_runs_and_a_healthy_probe_closes_the_breaker(rig) -> None:
    r = rig()
    r.sup.begin()
    for _ in range(4):
        _crash_cycle(r)
        r.step(r.sup.status()["restart_in_s"] + 0.01)
    _crash_cycle(r)
    assert r.sup.state is State.BROKEN
    spawned = len(r.spawned)
    r.step(1799.0)
    assert len(r.spawned) == spawned
    r.step(2.0)
    assert len(r.spawned) == spawned + 1 and r.sup.state is State.STARTING
    r.hello()
    assert r.sup.state is State.READY and r.sup.status()["breaker"]["open"] is False
    for _ in range(61):  # two healthy minutes: the probe has proved itself
        r.beat(2.0)
    r.die()  # a fresh crash after recovery is an ordinary one
    assert r.sup.state is State.BACKOFF


def test_a_probe_that_crashes_reopens_the_breaker_at_once(rig) -> None:
    r = rig()
    r.sup.begin()
    for _ in range(4):
        _crash_cycle(r)
        r.step(r.sup.status()["restart_in_s"] + 0.01)
    _crash_cycle(r)
    r.step(1801.0)
    assert r.sup.state is State.STARTING
    r.hello()
    r.die()
    assert r.sup.state is State.BROKEN


# ------------------------------------------------------------------ released under memory pressure


def test_a_worker_stopped_by_sigterm_is_released_not_crashed(rig) -> None:
    r = rig()
    r.boot()
    for _ in range(8):  # far more than the breaker allows
        r.die(-15)
        assert r.sup.state is State.BACKOFF
        status = r.sup.status()
        assert status["reason"] == "RELEASED" and status["breaker"]["crashes_in_window"] == 0
        r.step(PRESSURE_CALM + 1)
        r.hello()
        assert r.sup.state is State.READY
    assert r.sup.status()["released"] == 8 and r.sup.state is not State.BROKEN


def test_a_released_worker_waits_for_the_machine_to_stay_calm(rig) -> None:
    r = rig()
    r.boot()
    r.pressed = True
    r.die(-15)
    spawned = len(r.spawned)
    for _ in range(5):
        r.step(PRESSURE_CALM)  # still under pressure: the calm clock keeps restarting
    assert len(r.spawned) == spawned
    r.pressed = False
    r.step(PRESSURE_CALM - 1)
    assert len(r.spawned) == spawned
    r.step(2)
    assert len(r.spawned) == spawned + 1


# ------------------------------------------------------------------ memory budget


def test_a_worker_above_its_memory_budget_is_drained_and_replaced_without_a_crash(rig) -> None:
    r = rig(cfg=Cfg(max_rss_mb=1200))
    first = r.boot()
    r.beat(2.0, rss=1500.0)
    assert first.sent(p.Drain)
    r.step()
    r.step()
    assert len(r.spawned) == 2 and r.sup.state is State.STARTING
    assert r.sup.status()["breaker"]["crashes_in_window"] == 0
    assert r.sup.status()["restarts"]["rss_budget"] == 1


# ------------------------------------------------------------------ jobs


def _done(future, timeout: float = 5.0):
    return future.result(timeout=timeout)


def test_a_submitted_job_is_sent_applied_once_and_its_cost_recorded(rig) -> None:
    r = rig()
    worker = r.boot()
    future = r.sup.submit("t_echo", {"value": 5}, key="k1")
    r.step()
    job = worker.sent(p.Job)[0]
    assert job.family == "t_echo" and job.key == "k1" and job.args == {"value": 5} and job.deadline_s > 0
    r.hear(p.Result(id=job.id, ok=True, payload={"rows": [["x", "y", "z"]]}, cpu_s=1.5, wall_s=2.5))
    assert _done(future) == 1
    assert r.conn.execute("SELECT COUNT(*) FROM t_out").fetchone()[0] == 1
    family = r.sup.status()["families"]["t_echo"]
    assert family["jobs"] == 1 and family["cpu_s"] == 1.5 and family["wall_s"] == 2.5
    assert family["last_key"] == "k1"


def test_jobs_are_serial_and_ordered_by_priority_then_arrival(rig) -> None:
    r = rig()
    worker = r.boot()
    r.sup.submit("t_echo", {"n": 1}, key="low", priority=50)
    r.sup.submit("t_echo", {"n": 2}, key="first-high", priority=10)
    r.sup.submit("t_echo", {"n": 3}, key="second-high", priority=10)
    r.step()
    assert [j.key for j in worker.sent(p.Job)] == ["first-high"]  # one at a time
    for expected in ("second-high", "low"):
        r.hear(p.Result(id=worker.sent(p.Job)[-1].id, ok=True, payload={"rows": []}))
        assert worker.sent(p.Job)[-1].key == expected


def test_a_second_submit_with_the_same_key_shares_the_first_ticket(rig) -> None:
    r = rig()
    r.boot()
    one = r.sup.submit("t_echo", {}, key="same")
    two = r.sup.submit("t_echo", {}, key="same")
    assert one is two


def test_a_failed_job_fails_its_ticket_and_keeps_the_worker(rig) -> None:
    r = rig()
    worker = r.boot()
    future = r.sup.submit("t_echo", {})
    r.step()
    r.hear(p.Result(id=worker.sent(p.Job)[0].id, ok=False, error="RuntimeError: boom", cpu_s=0.2, wall_s=0.2))
    with pytest.raises(sv.JobFailed, match="boom"):
        _done(future)
    assert r.sup.state is State.READY and r.sup.status()["families"]["t_echo"]["failed"] == 1


def test_a_job_interrupted_by_a_drain_is_requeued_not_failed(rig) -> None:
    r = rig()
    worker = r.boot()
    future = r.sup.submit("t_slow", {})
    r.step()
    r.hear(p.Result(id=worker.sent(p.Job)[0].id, ok=False, error="Drained: stopped after 3 of 10 steps"))
    status = r.sup.status()
    assert not future.done() and status["queue"] + (1 if status["running"] else 0) == 1


def test_a_worker_killed_mid_job_gets_the_job_again_and_it_is_applied_once(rig) -> None:
    r = rig()
    first = r.boot()
    future = r.sup.submit("t_echo", {"value": 9}, key="same-key")
    r.step()
    old = first.sent(p.Job)[0]
    r.die(-9)  # kill -9 mid-job
    assert r.sup.state is State.BACKOFF and not future.done()
    r.step(1.01)
    r.hello()
    new = r.worker.sent(p.Job)[0]
    assert new.key == old.key and new.id == old.id  # the same work, redone
    r.hear(p.Result(id=new.id, ok=True, payload={"rows": [["only", "once", "1"]]}))
    assert _done(future) == 1
    assert r.conn.execute("SELECT COUNT(*) FROM t_out").fetchone()[0] == 1


def test_a_result_from_the_dead_worker_is_never_applied_twice(rig) -> None:
    r = rig()
    first = r.boot()
    future = r.sup.submit("t_echo", {}, key="dup")
    r.step()
    job = first.sent(p.Job)[0]
    r.hear(p.Result(id=job.id, ok=True, payload={"rows": [["a", "b", "c"]]}))
    _done(future)
    # the same key shows up again as a result (a replay): dropped, counted, nothing written
    again = r.sup.submit("t_echo", {}, key="dup")
    r.step()
    replay = r.worker.sent(p.Job)[-1]
    r.hear(p.Result(id=replay.id, ok=True, payload={"rows": [["a", "b", "c"]]}))
    assert _done(again) is None
    assert r.conn.execute("SELECT COUNT(*) FROM t_out").fetchone()[0] == 1
    assert r.sup.status()["families"]["t_echo"]["duplicates_dropped"] == 1


def test_a_stale_result_for_an_unknown_job_is_ignored(rig) -> None:
    r = rig()
    r.boot()
    r.hear(p.Result(id="nobody", ok=True, payload={"rows": []}))
    assert r.sup.state is State.READY and r.sup.status()["stale_results"] == 1


def test_a_job_that_kills_its_worker_three_times_is_given_up_on(rig) -> None:
    r = rig(timings=_t(breaker_crashes=1000))
    r.boot()
    future = r.sup.submit("t_echo", {}, key="poison")
    for attempt in range(3):
        r.step()
        assert r.worker.sent(p.Job), attempt
        r.die(-9)
        if attempt < 2:
            r.step(r.sup.status()["restart_in_s"] + 0.01)
            r.hello()
    with pytest.raises(sv.JobFailed, match="3"):
        _done(future)


def test_a_payload_the_family_rejects_fails_the_job_and_counts_against_the_breaker(rig) -> None:
    r = rig()
    worker = r.boot()
    future = r.sup.submit("graph_metrics", {"db_path": "x", "profile_id": "default", "damping": 0.85})
    r.step()
    r.hear(p.Result(id=worker.sent(p.Job)[0].id, ok=True, payload={"rows": [["only-one-value"]], "facts": 1}))
    with pytest.raises(ValueError):
        _done(future)
    assert r.sup.status()["breaker"]["crashes_in_window"] == 1 and r.sup.state is State.READY


def test_a_job_past_its_deadline_kills_the_worker_and_fails_without_a_retry(rig) -> None:
    r = rig()
    worker = r.boot()
    future = r.sup.submit("t_echo", {}, timeout_s=30.0)
    r.step()
    assert worker.sent(p.Job)[0].deadline_s == 30.0
    r.beat(20.0)
    r.beat(20.0)  # 40 s after the dispatch
    assert worker.rc is not None
    with pytest.raises(sv.JobFailed, match="deadline"):
        _done(future)
    assert r.sup.status()["breaker"]["crashes_in_window"] == 0  # one deadline is not yet a crash loop


def test_submit_is_refused_while_the_family_is_off_or_the_breaker_is_open(rig) -> None:
    r = rig(cfg=Cfg(enabled={"t_echo": False}))
    r.boot()
    with pytest.raises(sv.BackgroundUnavailable, match="t_echo"):
        r.sup.submit("t_echo", {})
    with pytest.raises(registry.UnknownFamily):
        r.sup.submit("not_a_family", {})


def test_the_queue_is_bounded(rig) -> None:
    r = rig(timings=_t(max_queued=3))
    r.boot()
    for index in range(4):  # one runs, three wait
        r.sup.submit("t_echo", {}, key=f"k{index}")
        r.step()
    with pytest.raises(sv.BackgroundUnavailable, match="full"):
        r.sup.submit("t_echo", {}, key="one-too-many")


def test_a_line_that_breaks_the_protocol_kills_the_worker(rig) -> None:
    r = rig()
    worker = r.boot()
    worker.lines.put(b"this is not json\n")
    deadline = time.monotonic() + 3
    while r.sup._inbox.qsize() < 1 and time.monotonic() < deadline:
        time.sleep(0.002)
    r.sup.step()
    assert worker.rc is not None and r.sup.state is State.BACKOFF
    assert "PROTOCOL_VIOLATION" in r.sup.status()["last_error"]


def test_a_failure_to_start_the_process_is_a_crash_not_an_exception(rig) -> None:
    r = rig()
    r.sup._spawn = lambda: (_ for _ in ()).throw(OSError("no such interpreter"))
    r.sup.begin()
    r.step()
    assert r.sup.state is State.BACKOFF and "SPAWN_FAILED" in r.sup.status()["last_error"]


# ------------------------------------------------------------------ stop and drain


def test_stop_drains_the_worker_and_fails_what_was_waiting(rig) -> None:
    r = rig()
    worker = r.boot()
    running = r.sup.submit("t_slow", {}, key="a")
    waiting = r.sup.submit("t_echo", {}, key="b")
    r.step()
    r.sup.stop()
    assert worker.sent(p.Drain) and worker.rc == 0
    assert r.sup.state is State.STOPPED
    for future in (running, waiting):
        with pytest.raises(sv.BackgroundUnavailable):
            future.result(timeout=2)


def test_stop_kills_a_worker_that_ignores_the_drain_after_five_seconds(rig) -> None:
    r = rig(auto_bye=False)
    worker = r.boot()
    started = r.clock.now
    r.sup.stop()
    assert worker.sent(p.Drain) and worker.rc == -9
    assert 5.0 <= r.clock.now - started <= 6.0
    assert r.sup.state is State.STOPPED


# ------------------------------------------------------------------ status


def test_status_has_the_documented_shape(rig) -> None:
    r = rig()
    r.boot()
    status = r.sup.status()
    assert set(status) >= {"host", "state", "reason", "pid", "since_s", "rss_mb", "build", "max_rss_mb", "queue",
                           "running", "restarts", "released", "stale_results", "breaker", "restart_in_s",
                           "last_error", "families"}
    assert status["host"] == "process" and status["state"] == "READY" and status["pid"] == r.worker.pid
    assert status["build"] == __version__ and status["max_rss_mb"] == 1200
    assert set(status["breaker"]) >= {"open", "crashes_in_window", "reopens_in_s"}
    assert status["queue"] == 0 and status["running"] is None
    import json

    json.dumps(status)
