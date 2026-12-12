# Copyright (c) 2026 Varun Pratap Bhardwaj / Qualixar
# Licensed under AGPL-3.0-or-later - see LICENSE file
"""The worker process: hello, serial jobs, heartbeat, drain, parent-death (WP-4 spec sections 2 and 5)."""

from __future__ import annotations

import os
import queue
import signal
import subprocess
import sys
import threading
import time

import psutil
import pytest

from superlocalmemory import __version__
from superlocalmemory.core.bgworker import protocol as p
from superlocalmemory.core.bgworker import registry
from superlocalmemory.core.bgworker.process import WorkerLoop
from tests.test_bgworker import _families  # noqa: F401  (registers the t_* families in this process too)
from tests.test_bgworker.conftest import worker_env

EXTRA = "tests.test_bgworker._families"


# ------------------------------------------------------------- in-process loop over pipes


class Wire:
    """A WorkerLoop wired to two os pipes, driven from the test as if it were the daemon."""

    def __init__(self, heartbeat_s: float = 0.05) -> None:
        self._to_worker_r, self._to_worker_w = os.pipe()
        self._from_worker_r, self._from_worker_w = os.pipe()
        self.inbox: queue.Queue = queue.Queue()
        self.eof = threading.Event()
        self.exit_code: list[int] = []
        self.loop = WorkerLoop(os.fdopen(self._to_worker_r, "rb"), os.fdopen(self._from_worker_w, "wb", buffering=0),
                               heartbeat_s=heartbeat_s, on_eof=self.eof.set)
        self._to_worker = os.fdopen(self._to_worker_w, "wb", buffering=0)
        self._reader = threading.Thread(target=self._read, name="test-wire-reader", daemon=True)
        self._runner = threading.Thread(target=lambda: self.exit_code.append(self.loop.run()),
                                        name="test-wire-runner", daemon=True)

    def _read(self) -> None:
        stream = os.fdopen(self._from_worker_r, "rb")
        while True:
            line = stream.readline()
            if not line:
                return
            self.inbox.put(p.decode(line))

    def start(self) -> "Wire":
        self._reader.start()
        self._runner.start()
        return self

    def send(self, message) -> None:
        self._to_worker.write(p.encode(message))

    def next(self, kind=None, timeout: float = 10.0):
        deadline = time.monotonic() + timeout
        while True:
            message = self.inbox.get(timeout=max(0.01, deadline - time.monotonic()))
            if kind is None or isinstance(message, kind):
                return message

    def close(self) -> None:
        try:
            self._to_worker.close()
        except OSError:
            pass
        self._runner.join(5)
        assert not self._runner.is_alive()


@pytest.fixture
def wire():
    w = Wire().start()
    try:
        yield w
    finally:
        registry.DRAIN_REQUESTED.clear()
        w.close()


def test_the_worker_says_hello_first_with_protocol_build_and_pid(wire) -> None:
    hello = wire.next()
    assert isinstance(hello, p.Hello)
    assert hello.protocol == p.PROTOCOL_VERSION and hello.build == __version__ and hello.pid == os.getpid()


def test_a_job_returns_a_result_with_cpu_and_wall_time(wire) -> None:
    wire.next(p.Hello)
    wire.send(p.HelloAck())
    wire.send(p.Job(id="j1", family="t_echo", key="k1", args={"value": 7}, deadline_s=30))
    result = wire.next(p.Result)
    assert result.id == "j1" and result.ok and result.payload["rows"] == [[7]]
    assert result.cpu_s >= 0.0 and result.wall_s >= 0.0 and result.part == result.of == 1


def test_jobs_run_one_at_a_time_in_the_order_sent(wire) -> None:
    wire.next(p.Hello)
    wire.send(p.HelloAck())
    for index in range(3):
        wire.send(p.Job(id=f"j{index}", family="t_slow", key=f"k{index}", args={"steps": 2, "tag": index},
                        deadline_s=30))
    results = [wire.next(p.Result) for _ in range(3)]
    assert [r.id for r in results] == ["j0", "j1", "j2"]


def test_an_unknown_family_and_a_failing_compute_are_failed_results_not_a_dead_worker(wire) -> None:
    wire.next(p.Hello)
    wire.send(p.HelloAck())
    wire.send(p.Job(id="a", family="no_such_family", key="k", args={}, deadline_s=30))
    wire.send(p.Job(id="b", family="t_boom", key="k", args={}, deadline_s=30))
    wire.send(p.Job(id="c", family="t_echo", key="k", args={}, deadline_s=30))
    first, second, third = wire.next(p.Result), wire.next(p.Result), wire.next(p.Result)
    assert not first.ok and "no_such_family" in first.error
    assert not second.ok and "RuntimeError" in second.error and "compute exploded" in second.error
    assert third.ok


def test_a_heartbeat_comes_while_a_job_runs_and_names_the_job(wire) -> None:
    wire.next(p.Hello)
    wire.send(p.HelloAck())
    wire.send(p.Job(id="busy", family="t_slow", key="k", args={"steps": 8}, deadline_s=30))
    beats = []
    while True:
        message = wire.next()
        if isinstance(message, p.Heartbeat):
            beats.append(message)
        if isinstance(message, p.Result):
            break
    assert len([b for b in beats if b.job == "busy"]) >= 2
    assert all(b.rss_mb >= 0 for b in beats)


def test_drain_when_idle_says_bye_and_ends_the_loop(wire) -> None:
    wire.next(p.Hello)
    wire.send(p.HelloAck())
    wire.send(p.Drain())
    assert isinstance(wire.next(p.Bye), p.Bye)
    wire._runner.join(5)
    assert wire.exit_code == [0]


def test_drain_during_a_chunked_job_stops_it_at_the_next_chunk(wire) -> None:
    wire.next(p.Hello)
    wire.send(p.HelloAck())
    wire.send(p.Job(id="long", family="t_slow", key="k", args={"steps": 200}, deadline_s=60))
    time.sleep(0.3)
    started = time.monotonic()
    wire.send(p.Drain())
    result = wire.next(p.Result)
    assert not result.ok and "stopped after" in result.error
    assert isinstance(wire.next(p.Bye), p.Bye)
    assert time.monotonic() - started < 2.0


def test_jobs_still_queued_at_drain_are_dropped_for_the_daemon_to_resubmit(wire) -> None:
    wire.next(p.Hello)
    wire.send(p.HelloAck())
    wire.send(p.Job(id="first", family="t_slow", key="k1", args={"steps": 200}, deadline_s=60))
    wire.send(p.Job(id="second", family="t_echo", key="k2", args={}, deadline_s=60))
    time.sleep(0.3)
    wire.send(p.Drain())
    seen = []
    while True:
        message = wire.next()
        if isinstance(message, p.Result):
            seen.append(message.id)
        if isinstance(message, p.Bye):
            break
    assert seen == ["first"]


def test_a_cancelled_queued_job_is_never_run(wire) -> None:
    wire.next(p.Hello)
    wire.send(p.HelloAck())
    wire.send(p.Job(id="a", family="t_slow", key="k1", args={"steps": 5}, deadline_s=60))
    wire.send(p.Job(id="b", family="t_echo", key="k2", args={}, deadline_s=60))
    wire.send(p.Cancel(id="b"))
    wire.send(p.Job(id="c", family="t_echo", key="k3", args={}, deadline_s=60))
    ids = [wire.next(p.Result).id, wire.next(p.Result).id]
    assert ids == ["a", "c"]


def test_a_big_result_arrives_in_parts_that_reassemble(wire) -> None:
    wire.next(p.Hello)
    wire.send(p.HelloAck())
    wire.send(p.Job(id="big", family="t_many", key="k", args={"count": 100_000}, deadline_s=60))
    assembler = p.PartAssembler()
    parts, done = 0, None
    while done is None:
        message = wire.next(p.Result, timeout=60)
        parts += 1
        done = assembler.add(message)
    assert parts > 1 and len(done.payload["rows"]) == 100_000 and done.payload["rows"][99_999][0] == "row-0099999"


def test_the_end_of_the_input_ends_the_loop_and_tells_the_host(wire) -> None:
    wire.next(p.Hello)
    wire._to_worker.close()
    assert wire.eof.wait(5)


def test_a_line_that_breaks_the_protocol_ends_the_loop(wire) -> None:
    wire.next(p.Hello)
    wire._to_worker.write(b'{"t":"run_this_sql","v":1}\n')
    wire._runner.join(5)
    assert wire.exit_code == [2]


# ------------------------------------------------------------- the real process


def _spawn(*extra_env: tuple[str, str], parent: int | None = None) -> subprocess.Popen:
    env = worker_env(SLM_BGWORKER_EXTRA_FAMILIES=EXTRA, SLM_BGWORKER_HEARTBEAT_S="0.2",
                     **dict(extra_env))
    argv = [sys.executable, "-m", "superlocalmemory.core.bgworker.process"]
    if parent is not None:
        argv += ["--parent", str(parent)]
    return subprocess.Popen(argv, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, env=env,
                            start_new_session=True)


def _read(proc: subprocess.Popen, kind, timeout: float = 20.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        line = p.read_line(proc.stdout)
        if line is None:
            raise AssertionError(f"worker ended: {proc.stderr.read().decode(errors='replace')[-2000:]}")
        message = p.decode(line)
        if isinstance(message, kind):
            return message
    raise AssertionError(f"no {kind.__name__} within {timeout}s")


@pytest.fixture
def real_worker():
    procs: list[subprocess.Popen] = []

    def make(*a, **k):
        proc = _spawn(*a, **k)
        procs.append(proc)
        return proc

    yield make
    for proc in procs:
        if proc.poll() is None:
            proc.kill()
        proc.wait(10)
        for stream in (proc.stdin, proc.stdout, proc.stderr):
            if stream:
                stream.close()


def test_the_real_worker_says_hello_runs_a_job_and_drains(real_worker) -> None:
    proc = real_worker()
    hello = _read(proc, p.Hello)
    assert hello.pid == proc.pid and hello.build == __version__ and hello.protocol == 1
    proc.stdin.write(p.encode(p.HelloAck()) + p.encode(p.Job(id="j", family="t_echo", key="k", args={"value": 3},
                                                             deadline_s=30)))
    proc.stdin.flush()
    result = _read(proc, p.Result)
    assert result.ok and result.payload["rows"] == [[3]]
    proc.stdin.write(p.encode(p.Drain()))
    proc.stdin.flush()
    _read(proc, p.Bye)
    assert proc.wait(5) == 0


def test_the_real_worker_runs_below_normal_priority(real_worker) -> None:
    proc = real_worker()
    _read(proc, p.Hello)
    if sys.platform == "win32":
        pytest.skip("no nice on Windows")
    assert psutil.Process(proc.pid).nice() >= os.nice(0) + 10


def test_a_library_printing_on_stdout_does_not_corrupt_the_channel(real_worker) -> None:
    proc = real_worker()
    _read(proc, p.Hello)
    proc.stdin.write(p.encode(p.HelloAck()) + p.encode(p.Job(id="n", family="t_noisy", key="k", args={},
                                                             deadline_s=30)))
    proc.stdin.flush()
    assert _read(proc, p.Result).ok


def test_the_worker_exits_within_two_seconds_of_its_parent_dying_by_kill_nine(tmp_path) -> None:
    """G7: kill -9 the daemon stand-in; the worker it started must be gone in 2 s.

    The worker's stdin is a FIFO this test also holds open, so the end-of-input exit can never fire
    and only the parent-death watch can end the worker.
    """
    fifo = tmp_path / "stdin.fifo"
    os.mkfifo(fifo)
    held = os.open(fifo, os.O_RDWR)
    script = tmp_path / "standin.py"
    script.write_text(
        "import os, subprocess, sys, time\n"
        "env = dict(os.environ)\n"
        f"fd = os.open({str(fifo)!r}, os.O_RDWR)\n"
        "w = subprocess.Popen([sys.executable, '-m', 'superlocalmemory.core.bgworker.process',"
        " '--parent', str(os.getpid())], stdin=fd, stdout=subprocess.DEVNULL, env=env,"
        " start_new_session=True)\n"
        "print(w.pid, flush=True)\n"
        "time.sleep(120)\n", encoding="utf-8")
    stand_in = subprocess.Popen([sys.executable, str(script)], stdout=subprocess.PIPE, env=worker_env(),
                                start_new_session=True)
    try:
        worker_pid = int(stand_in.stdout.readline())
        worker = psutil.Process(worker_pid)
        time.sleep(1.0)  # let it start and arm its parent watch
        assert worker.is_running()
        os.kill(stand_in.pid, signal.SIGKILL)
        stand_in.wait(10)
        killed_at = time.monotonic()
        while time.monotonic() - killed_at < 2.0:
            try:
                if not worker.is_running() or worker.status() == psutil.STATUS_ZOMBIE:
                    break
            except psutil.NoSuchProcess:
                break
            time.sleep(0.05)
        else:
            pytest.fail("the worker outlived its dead parent by more than 2 s")
        assert time.monotonic() - killed_at <= 2.0
    finally:
        os.close(held)
        if stand_in.poll() is None:
            stand_in.kill()
        stand_in.wait(10)
        stand_in.stdout.close()
        try:
            psutil.Process(worker_pid).kill()
        except (psutil.NoSuchProcess, NameError):
            pass


def test_the_real_worker_reads_but_never_writes_the_store(real_worker, graph_db) -> None:
    before = graph_db.execute("SELECT COUNT(*) AS n FROM fact_importance")
    proc = real_worker()
    _read(proc, p.Hello)
    args = {"db_path": str(graph_db.db_path), "profile_id": "default", "damping": 0.85}
    proc.stdin.write(p.encode(p.HelloAck()) + p.encode(p.Job(id="g", family="graph_metrics", key="k", args=args,
                                                             deadline_s=120)))
    proc.stdin.flush()
    assembler, done = p.PartAssembler(), None
    while done is None:
        done = assembler.add(_read(proc, p.Result, timeout=120))
    assert done.ok and len(done.payload["rows"]) == 60 and done.cpu_s > 0
    assert dict(graph_db.execute("SELECT COUNT(*) AS n FROM fact_importance")[0])["n"] == dict(before[0])["n"]


def test_a_non_test_module_in_the_extra_families_variable_is_never_imported(monkeypatch) -> None:
    """The env hook is a test seam: on a user's machine it must not be able to import anything."""
    import sys

    from superlocalmemory.core.bgworker import process

    monkeypatch.setenv(process.EXTRA_FAMILIES_ENV, "antigravity,this_module_must_not_load")
    sys.modules.pop("antigravity", None)
    process._load_extra_families()
    assert "antigravity" not in sys.modules
