# Copyright (c) 2026 Varun Pratap Bhardwaj / Qualixar
# Licensed under AGPL-3.0-or-later - see LICENSE file
"""The daemon's side of the background worker: spawn it, watch it, give it jobs, apply what it returns.

State machine (WP-4 spec section 5)::

    STARTING -> READY <-> DEGRADED
        ^         |            |            (3 missed heartbeats = DEGRADED, 5 = killed)
        |         v            v
     BACKOFF <- crash / hello timeout / protocol violation / dead heartbeat
        |         (delay 1 s, 2, 4 ... capped at 300 s; reset after 120 s READY)
        v
     BROKEN      5 crashes in 600 s: open for 30 min, then ONE probe. A stale build is
                 BROKEN for good (no restart loop; the #107 lesson).
     DRAINING    stop(), or the worker went over its memory budget (replaced, not a crash)
     DISABLED    ``background.process`` is off (jobs run on a thread, see ``host``)

A worker stopped by SIGTERM (the health monitor releasing it under memory pressure) is RELEASED:
no breaker count, restarted only after the machine has stayed calm.

Threads: one control thread (``slm-bgworker-supervisor``) runs :meth:`step` every tick; one reader
thread per worker turns its lines into events; one apply thread writes results through the family's
``apply``. Everything the control thread decides happens in :meth:`step`, which takes the clock, so
the whole machine is tested against a fake worker and a fake clock.
"""

from __future__ import annotations

import logging
import queue
import threading
import time
import uuid
from collections.abc import Callable
from concurrent.futures import Future, InvalidStateError
from contextlib import contextmanager
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Any

from superlocalmemory.core.bgworker import launcher, registry
from superlocalmemory.core.bgworker import protocol as p
from superlocalmemory.core.bgworker.accounting import FailureWindow, FamilyStats

logger = logging.getLogger(__name__)

_SIGTERM, _SIGKILL = -15, -9
_APPLIED_MEMORY = 64


class State(str, Enum):
    STARTING = "STARTING"
    READY = "READY"
    DEGRADED = "DEGRADED"
    BACKOFF = "BACKOFF"
    DRAINING = "DRAINING"
    BROKEN = "BROKEN"
    DISABLED = "DISABLED"
    STOPPED = "STOPPED"


class BackgroundUnavailable(RuntimeError):
    """The worker cannot take this job now (off, broken, stopping, queue full): run it another way."""


class JobFailed(RuntimeError):
    """The worker ran the job and it failed, or the worker died on it too often."""


@dataclass(frozen=True)
class Timings:
    hello_timeout_s: float = 20.0
    heartbeat_s: float = 2.0
    degraded_after_s: float = 6.0   # 3 missed heartbeats
    dead_after_s: float = 10.0      # 5 missed heartbeats
    backoff_base_s: float = 1.0
    backoff_cap_s: float = 300.0
    healthy_reset_s: float = 120.0
    breaker_crashes: int = 5
    breaker_window_s: float = 600.0
    breaker_open_s: float = 1800.0
    drain_wait_s: float = 5.0
    tick_s: float = 0.25
    max_job_attempts: int = 3
    max_queued: int = 32


@dataclass
class _Job:
    id: str
    family: registry.JobFamily
    key: str
    args: dict[str, Any]
    future: Future
    priority: int
    seq: int
    timeout_s: float
    attempts: int = 0
    deadline_at: float | None = None


class _ApplyLoop:
    """Runs ``apply`` for finished jobs, one at a time, off the control thread."""

    def __init__(self) -> None:
        self._queue: queue.Queue = queue.Queue()
        self._thread = threading.Thread(target=self._run, name="slm-bgworker-apply", daemon=True)

    def start(self) -> None:
        self._thread.start()

    def put(self, work: Callable[[], None]) -> None:
        self._queue.put(work)

    def _run(self) -> None:
        while True:
            work = self._queue.get()
            if work is None:
                return
            try:
                work()
            except Exception:  # noqa: BLE001 - one bad apply must not end the loop
                logger.exception("bgworker apply failed")

    def stop(self, timeout: float = 15.0) -> None:
        self._queue.put(None)
        if self._thread.is_alive():
            self._thread.join(timeout)


def _set(future: Future, *, result: Any = None, error: BaseException | None = None) -> None:
    try:
        if error is not None:
            future.set_exception(error)
        else:
            future.set_result(result)
    except InvalidStateError:  # the caller cancelled it
        pass


class Supervisor:
    """Owns one background worker process. See the module docstring."""

    def __init__(self, db: Any, config: Any, *, spawn: Callable[[], Any] | None = None,
                 clock: Callable[[], float] = time.monotonic, sleep: Callable[[float], None] = time.sleep,
                 timings: Timings | None = None, pressure_probe: Callable[[], bool] | None = None,
                 version: str | None = None, calm_s: float | None = None, lanes: Any = None,
                 log_dir: Path | None = None, env: dict[str, str] | None = None) -> None:
        from superlocalmemory import __version__

        self._db, self._config, self._lanes = db, config, lanes
        self._clock, self._sleep = clock, sleep
        self._t = timings or Timings()
        self._version = version or __version__
        self._spawn = spawn or (lambda: launcher.spawn_worker(log_dir, env))
        self._pressure = pressure_probe or _default_pressure
        self._calm_s = calm_s if calm_s is not None else _default_calm_s()
        self._lock = threading.RLock()
        self._inbox: queue.Queue = queue.Queue()
        self._apply = _ApplyLoop()
        self._control: threading.Thread | None = None
        self._halt = threading.Event()
        self._state = State.DISABLED
        self._reason: str | None = None
        self._since = clock()
        self._handle: Any = None
        self._reader: threading.Thread | None = None
        self._gen = 0
        self._assembler = p.PartAssembler()
        self._queue: list[_Job] = []
        self._by_key: dict[str, _Job] = {}
        self._running: _Job | None = None
        self._seq = 0
        self._applied: dict[str, list[str]] = {}
        self._stats: dict[str, FamilyStats] = {}
        self._failures = FailureWindow(self._t.breaker_window_s)
        self._deadline_strikes = FailureWindow(self._t.breaker_window_s)
        self._consecutive = 0
        self._restart_at: float | None = None
        self._waiting_calm = False
        self._pressure_seen = 0.0
        self._broken_until: float | None = None
        self._probe = False
        self._ready_since = 0.0
        self._started_at = 0.0
        self._last_hb = 0.0
        self._rss_mb: float | None = None
        self._planned: str | None = None
        self._gone = False
        self._last_error: str | None = None
        self._counts = {"crash": 0, "rss_budget": 0, "deadline": 0}
        self._released = 0
        self._stale = 0

    # ------------------------------------------------------------ public

    @property
    def state(self) -> State:
        return self._state

    def begin(self) -> None:
        """Move to STARTING (or DISABLED when the process is switched off). No threads: tests drive :meth:`step`."""
        registry.load_builtin()
        with self._lock:
            if not getattr(self._config, "process", True):
                self._enter(State.DISABLED, "background.process is off")
                return
            self._apply.start()
            self._enter(State.STARTING)

    def start(self) -> "Supervisor":
        """:meth:`begin` plus the control thread."""
        self.begin()
        if self._state is not State.DISABLED:
            self._control = threading.Thread(target=self._control_loop, name="slm-bgworker-supervisor", daemon=True)
            self._control.start()
        return self

    def submit(self, family: str, args: dict[str, Any], *, key: str | None = None, priority: int | None = None,
               timeout_s: float | None = None) -> Future:
        """Queue a job; the returned future resolves to ``apply``'s return value once the result is written."""
        fam = registry.get(family)
        with self._lock:
            self._check_accepting(fam)
            if key is not None and key in self._by_key:
                return self._by_key[key].future  # the same work is already waiting or running
            self._seq += 1
            job = _Job(id=uuid.uuid4().hex, family=fam, key=key or f"{family}:{uuid.uuid4().hex}", args=dict(args),
                       future=Future(), priority=fam.priority if priority is None else priority, seq=self._seq,
                       timeout_s=float(timeout_s or fam.deadline_s))
            self._queue.append(job)
            self._by_key[job.key] = job
            return job.future

    def _await_exit(self) -> None:
        """Wait, without the lock, for a worker that is on its way out, so that reaping it under the lock
        does not make ``submit`` and ``status`` wait with it."""
        handle, reader = self._handle, self._reader
        if handle is None or not (self._gone or handle.poll() is not None):
            return
        if handle.poll() is None:
            handle.wait(2.0)
        if reader is not None and reader is not threading.current_thread():
            reader.join(2.0)

    def step(self) -> None:
        """One pass of the control logic at the current time."""
        self._await_exit()
        with self._lock:
            now = self._clock()
            self._pump(now)
            handler = getattr(self, f"_in_{self._state.value.lower()}", None)
            if handler is not None:
                handler(now)

    def stop(self) -> None:
        """Drain the worker (finishing the current chunk, 5 s at most), then kill what is left."""
        self._halt.set()
        control = self._control
        if control is not None and control is not threading.current_thread():
            control.join(5.0)
        with self._lock:
            if self._state not in (State.STOPPED, State.DISABLED) or self._handle is not None:
                self._enter(State.DRAINING, "STOP")
                self._drain_blocking()
            self._fail_waiting(BackgroundUnavailable("the background worker was stopped"))
            self._enter(State.STOPPED)
        # outside the lock: an apply still running needs it to finish
        self._apply.stop(timeout=3.0)  # the daemon's graceful shutdown budget is short

    def status(self) -> dict[str, Any]:
        """Everything ``slm doctor`` and the dashboard show about the worker."""
        with self._lock:
            now = self._clock()
            open_now = self._state is State.BROKEN
            return {
                "host": "thread" if self._state is State.DISABLED else "process",
                "state": self._state.value, "reason": self._reason,
                "pid": getattr(self._handle, "pid", None), "since_s": round(now - self._since, 1),
                "rss_mb": self._rss_mb, "build": self._version,
                "max_rss_mb": int(getattr(self._config, "max_rss_mb", 0) or 0),
                "queue": len(self._queue),
                "running": None if self._running is None else {"family": self._running.family.name,
                                                               "key": self._running.key},
                "restarts": dict(self._counts), "released": self._released, "stale_results": self._stale,
                "breaker": {"open": open_now, "crashes_in_window": self._failures.count(now),
                            "reopens_in_s": round(max(0.0, self._broken_until - now), 1)
                            if open_now and self._broken_until is not None else None},
                "restart_in_s": round(max(0.0, self._restart_at - now), 3)
                if self._state is State.BACKOFF and self._restart_at is not None else None,
                "last_error": self._last_error,
                "families": {name: stats.as_dict() for name, stats in self._stats.items()},
                "writer": self._lanes.stats() if self._lanes is not None else None,
            }

    # ------------------------------------------------------------ control thread

    def _control_loop(self) -> None:
        while not self._halt.is_set():
            try:
                self.step()
            except Exception:  # noqa: BLE001 - the supervisor must outlive a bug in one pass
                logger.exception("bgworker supervisor step failed")
            self._halt.wait(self._t.tick_s)

    # ------------------------------------------------------------ state handlers

    def _enter(self, state: State, reason: str | None = None) -> None:
        if state is not self._state or reason != self._reason:
            level = logging.WARNING if state in (State.BACKOFF, State.BROKEN, State.DEGRADED) else logging.INFO
            logger.log(level, "bgworker %s -> %s%s", self._state.value, state.value, f" ({reason})" if reason else "")
        self._state, self._reason, self._since = state, reason, self._clock()

    def _in_starting(self, now: float) -> None:
        if self._handle is None:
            self._start_worker(now)
        elif self._exited():
            self._worker_gone(now)
        elif now - self._started_at > self._t.hello_timeout_s:
            self._kill_and_crash(now, "HELLO_TIMEOUT: no hello within "
                                      f"{self._t.hello_timeout_s:.0f} s")

    def _in_ready(self, now: float) -> None:
        if self._exited():
            return self._worker_gone(now)
        if now - self._ready_since >= self._t.healthy_reset_s:
            self._consecutive = 0
            if self._probe:  # the probe stayed healthy: the breaker is closed for good
                self._probe = False
                self._failures.clear()
        if self._check_heartbeat(now) and self._check_deadline(now):
            self._dispatch(now)

    def _in_degraded(self, now: float) -> None:
        if self._exited():
            return self._worker_gone(now)
        self._check_heartbeat(now)

    def _in_backoff(self, now: float) -> None:
        if self._waiting_calm:
            if self._pressure():
                self._pressure_seen = now
            if now - self._pressure_seen >= self._calm_s and not self._pressure():
                self._waiting_calm = False
                self._enter(State.STARTING)
                self._start_worker(now)
        elif self._restart_at is not None and now >= self._restart_at:
            self._enter(State.STARTING)
            self._start_worker(now)

    def _in_draining(self, now: float) -> None:
        if self._exited():
            self._worker_gone(now)
        elif now - self._drain_started > self._t.drain_wait_s:
            self._planned = self._planned or "drain"
            self._kill()

    def _in_broken(self, now: float) -> None:
        if self._broken_until is not None and now >= self._broken_until:
            self._probe = True
            self._broken_until = None
            self._enter(State.STARTING, "probe after the breaker was open")
            self._start_worker(now)

    # ------------------------------------------------------------ worker lifecycle

    def _start_worker(self, now: float) -> None:
        self._gen += 1
        self._planned, self._gone = None, False
        self._assembler = p.PartAssembler()
        try:
            handle = self._spawn()
        except Exception as exc:  # noqa: BLE001 - a failed start is a crash like any other
            self._handle = None
            self._crash(now, f"SPAWN_FAILED: {type(exc).__name__}: {exc}")
            return
        self._handle, self._started_at, self._last_hb, self._rss_mb = handle, now, now, None
        self._reader = threading.Thread(target=self._read_loop, args=(handle, self._gen),
                                        name="slm-bgworker-reader", daemon=True)
        self._reader.start()

    def _read_loop(self, handle: Any, gen: int) -> None:
        while True:
            try:
                line = handle.read_line()
                if line is None:
                    break
                self._inbox.put(("msg", gen, p.decode(line)))
            except p.ProtocolError as exc:
                self._inbox.put(("violation", gen, exc))
                break
            except (OSError, ValueError):
                break
        self._inbox.put(("eof", gen, None))

    def _exited(self) -> bool:
        return self._gone or (self._handle is not None and self._handle.poll() is not None)

    def _kill(self) -> None:
        handle = self._handle
        if handle is not None:
            try:
                handle.kill()
            except OSError:
                pass

    @contextmanager
    def _unlocked(self):
        """Let ``submit`` and ``status`` in while this thread waits for a process. A no-op when the caller
        does not hold the lock."""
        try:
            self._lock.release()
        except RuntimeError:
            yield
            return
        try:
            yield
        finally:
            self._lock.acquire()

    def _reap(self) -> int | None:
        """Wait for the dead worker's last words, then close it. Returns its exit code."""
        handle, reader = self._handle, self._reader
        if handle is None:
            return None
        code = handle.poll()
        with self._unlocked():
            if code is None:  # gone quiet but still running: end it, so the wait below is short
                code = handle.wait(0.2)
                if code is None:
                    try:
                        handle.kill()
                    except OSError:
                        pass
                    code = handle.wait(2.0)
            if reader is not None and reader is not threading.current_thread():
                reader.join(0.5)
        if self._handle is not handle:  # reaped by another path while the lock was open
            return code
        self._drain_inbox_for(self._gen)
        handle.close()
        self._handle, self._reader, self._gone = None, None, False
        return code

    def _worker_gone(self, now: float) -> None:
        planned = self._planned
        state = self._state
        code = self._reap()
        if self._running is not None and self._state is not State.STOPPED:
            self._requeue_running(now, died=planned is None or planned == "released")
        if planned == "deadline":
            self._counts["deadline"] += 1
            self._enter(State.STARTING)
            self._start_worker(now)
        elif state is State.DRAINING and planned == "rss_budget":
            self._counts["rss_budget"] += 1
            self._enter(State.STARTING)
            self._start_worker(now)
        elif state is State.DRAINING or planned in ("stop", "drain"):
            return
        elif code == _SIGTERM or (code == _SIGKILL and self._pressure()):
            self._release(now)
        else:
            self._crash(now, f"EXIT_{code}: the worker process ended unexpectedly")

    def _kill_and_crash(self, now: float, reason: str) -> None:
        self._planned = "killed"
        self._kill()
        self._reap()
        if self._running is not None:
            self._requeue_running(now, died=True)
        self._crash(now, reason)

    def _release(self, now: float) -> None:
        self._released += 1
        self._waiting_calm = True
        self._pressure_seen = now
        self._restart_at = None
        self._enter(State.BACKOFF, "RELEASED")

    def _crash(self, now: float, reason: str) -> None:
        self._counts["crash"] += 1
        self._last_error = reason
        self._failures.add(now)
        self._consecutive += 1
        if self._probe or self._failures.count(now) >= self._t.breaker_crashes:
            self._open_breaker(now, reason)
            return
        delay = min(self._t.backoff_cap_s, self._t.backoff_base_s * 2 ** (self._consecutive - 1))
        self._restart_at = now + delay
        self._waiting_calm = False
        self._enter(State.BACKOFF, reason)

    def _open_breaker(self, now: float, reason: str, *, permanent: bool = False) -> None:
        self._probe = False
        self._broken_until = None if permanent else now + self._t.breaker_open_s
        self._restart_at = None
        self._fail_waiting(BackgroundUnavailable(f"the background worker is {State.BROKEN.value}: {reason}"))
        self._enter(State.BROKEN, reason)

    # ------------------------------------------------------------ messages

    def _pump(self, now: float) -> None:
        while True:
            try:
                kind, gen, payload = self._inbox.get_nowait()
            except queue.Empty:
                return
            if gen != self._gen:
                continue
            if kind == "eof":
                self._gone = True
            elif kind == "violation":
                self._kill_and_crash(now, f"{p.PROTOCOL_VIOLATION}: {payload}")
            else:
                self._on_message(payload, now)

    def _drain_inbox_for(self, gen: int) -> None:
        """Handle what a dead worker left in the pipe (a result it sent just before it died counts)."""
        now = self._clock()
        while True:
            try:
                kind, g, payload = self._inbox.get_nowait()
            except queue.Empty:
                return
            if g == gen and kind == "msg":
                self._on_message(payload, now)

    def _on_message(self, message: p.Message, now: float) -> None:
        self._last_hb = now
        if isinstance(message, p.Hello):
            self._on_hello(message, now)
        elif isinstance(message, p.Heartbeat):
            self._on_heartbeat(message, now)
        elif isinstance(message, p.Result):
            self._on_result(message, now)
        elif isinstance(message, p.Bye):
            self._bye = True
        else:
            self._kill_and_crash(now, f"{p.PROTOCOL_VIOLATION}: unexpected {type(message).__name__}")

    def _on_hello(self, hello: p.Hello, now: float) -> None:
        if self._state is not State.STARTING:
            return self._kill_and_crash(now, f"{p.PROTOCOL_VIOLATION}: a second hello")
        if hello.protocol != p.PROTOCOL_VERSION or hello.build != self._version:
            reason = (f"STALE_VERSION: worker speaks protocol {hello.protocol} build {hello.build}, "
                      f"the daemon is protocol {p.PROTOCOL_VERSION} build {self._version}")
            self._planned = "refused"
            self._kill()
            self._reap()
            self._last_error = reason
            return self._open_breaker(now, reason, permanent=True)
        if not self._send(p.HelloAck(), now):
            return
        self._ready_since = now
        self._enter(State.READY)

    def _on_heartbeat(self, beat: p.Heartbeat, now: float) -> None:
        self._rss_mb = round(beat.rss_mb, 1)
        if self._state is State.DEGRADED:
            self._enter(State.READY)
        limit = int(getattr(self._config, "max_rss_mb", 0) or 0)
        if limit and beat.rss_mb > limit and self._state is State.READY:
            self._planned = "rss_budget"
            self._last_error = f"RSS_BUDGET: {beat.rss_mb:.0f} MB over {limit} MB"
            self._begin_drain(now, "RSS_BUDGET")

    def _check_heartbeat(self, now: float) -> bool:
        quiet = now - self._last_hb
        if quiet >= self._t.dead_after_s:
            self._kill_and_crash(now, f"HEARTBEAT: nothing from the worker for {quiet:.0f} s")
            return False
        if quiet >= self._t.degraded_after_s and self._state is State.READY:
            self._enter(State.DEGRADED, f"no heartbeat for {quiet:.0f} s")
        elif quiet < self._t.degraded_after_s and self._state is State.DEGRADED:
            self._enter(State.READY)
        return self._state is State.READY

    def _send(self, message: p.Message, now: float) -> bool:
        try:
            self._handle.write(p.encode(message))
            return True
        except (OSError, ValueError, AttributeError):
            self._gone = True
            return False

    # ------------------------------------------------------------ jobs

    def _check_accepting(self, family: registry.JobFamily) -> None:
        if self._state in (State.BROKEN, State.DISABLED, State.STOPPED, State.DRAINING):
            raise BackgroundUnavailable(f"the background worker is {self._state.value}")
        if not self._config.job_enabled(family.name):
            raise BackgroundUnavailable(f"job family {family.name!r} is switched off ({family.flag})")
        if len(self._queue) >= self._t.max_queued:
            raise BackgroundUnavailable("the background job queue is full")

    def _dispatch(self, now: float) -> None:
        while self._running is None and self._queue and self._state is State.READY:
            self._queue.sort(key=lambda job: (job.priority, job.seq))
            job = self._queue.pop(0)
            if job.future.cancelled():
                self._by_key.pop(job.key, None)
                continue
            job.deadline_at = now + job.timeout_s
            message = p.Job(id=job.id, family=job.family.name, key=job.key, args=job.args, deadline_s=job.timeout_s)
            self._running = job
            if not self._send(message, now):
                return

    def _check_deadline(self, now: float) -> bool:
        job = self._running
        if job is None or job.deadline_at is None or now <= job.deadline_at:
            return True
        self._running = None
        self._by_key.pop(job.key, None)
        _set(job.future, error=JobFailed(f"{job.family.name} exceeded its deadline of {job.timeout_s:.0f} s"))
        self._record(job, ok=False, cpu_s=0.0, wall_s=job.timeout_s, error="deadline exceeded", now=now)
        self._deadline_strikes.add(now)
        self._planned = "deadline"
        if self._deadline_strikes.count(now) >= 2:  # the same thing twice is a loop, not bad luck
            self._failures.add(now)
            if self._failures.count(now) >= self._t.breaker_crashes:
                self._kill()
                self._reap()
                self._open_breaker(now, "repeated job deadlines")
                return False
        self._kill()
        self._worker_gone(now)
        return False

    def _requeue_running(self, now: float, *, died: bool) -> None:
        job, self._running = self._running, None
        if job is None:
            return
        if died:
            job.attempts += 1
        if job.attempts >= self._t.max_job_attempts:
            self._by_key.pop(job.key, None)
            _set(job.future, error=JobFailed(
                f"the worker died {job.attempts} times running {job.family.name}; giving up on {job.key}"))
            return
        self._queue.append(job)

    def _on_result(self, message: p.Result, now: float) -> None:
        job = self._running
        if job is None or message.id != job.id:
            self._stale += 1
            return
        try:
            whole = self._assembler.add(message)
        except p.ProtocolError as exc:
            return self._kill_and_crash(now, f"{p.PROTOCOL_VIOLATION}: {exc}")
        if whole is None:
            return
        self._running = None
        self._by_key.pop(job.key, None)
        self._record(job, ok=whole.ok, cpu_s=whole.cpu_s, wall_s=whole.wall_s, error=whole.error, now=now)
        if not whole.ok:
            self._on_failed_result(job, whole)
            return
        try:
            registry.check_payload(job.family, whole.payload)
        except ValueError as exc:
            self._last_error = f"REJECTED_RESULT: {exc}"
            self._failures.add(now)
            _set(job.future, error=exc)
            if self._failures.count(now) >= self._t.breaker_crashes:
                self._kill()
                self._reap()
                self._open_breaker(now, self._last_error)
            return
        self._hand_to_apply(job, whole.payload or {})

    def _on_failed_result(self, job: _Job, result: p.Result) -> None:
        if (result.error or "").startswith("Drained"):
            self._by_key[job.key] = job
            self._queue.insert(0, job)
            return
        _set(job.future, error=JobFailed(f"{job.family.name}: {result.error}"))

    def _hand_to_apply(self, job: _Job, payload: dict[str, Any]) -> None:
        applied = self._applied.setdefault(job.family.name, [])
        if job.key in applied:
            self._stats[job.family.name].duplicates_dropped += 1
            _set(job.future, result=None)
            return

        def work() -> None:
            try:
                outcome = job.family.apply(self._db, payload, self._lanes)
            except Exception as exc:  # noqa: BLE001 - reported to the caller
                logger.warning("bgworker apply of %s failed: %s", job.key, exc)
                with self._lock:
                    self._stats[job.family.name].failed += 1
                    self._stats[job.family.name].last_error = f"apply: {exc}"
                _set(job.future, error=exc)
                return
            with self._lock:
                applied.append(job.key)
                del applied[:-_APPLIED_MEMORY]
            _set(job.future, result=outcome)

        self._apply.put(work)

    def _record(self, job: _Job, *, ok: bool, cpu_s: float, wall_s: float, error: str | None, now: float) -> None:
        self._stats.setdefault(job.family.name, FamilyStats()).record(
            ok=ok, cpu_s=cpu_s, wall_s=wall_s, key=job.key, error=error, at=time.time())

    def _fail_waiting(self, error: BaseException) -> None:
        for job in [*self._queue, *([self._running] if self._running else [])]:
            _set(job.future, error=error)
            self._by_key.pop(job.key, None)
        self._queue.clear()
        self._running = None

    # ------------------------------------------------------------ drain and stop

    _drain_started = 0.0
    _bye = False

    def _begin_drain(self, now: float, reason: str) -> None:
        self._drain_started = now
        self._enter(State.DRAINING, reason)
        self._send(p.Drain(), now)

    def _drain_blocking(self) -> None:
        self._planned = "stop"
        if self._handle is None:
            return
        now = self._clock()
        self._drain_started = now
        self._send(p.Drain(), now)
        deadline = now + self._t.drain_wait_s
        while self._clock() < deadline and not self._exited():
            with self._unlocked():
                self._sleep(0.05)
        if not self._exited():
            self._kill()
        self._reap()


def _default_pressure() -> bool:
    try:
        from superlocalmemory.infra import memory_pressure

        return bool(memory_pressure.pressed())
    except Exception:  # noqa: BLE001 - an unreadable reading is "not pressed"
        return False


def _default_calm_s() -> float:
    try:
        from superlocalmemory.retrieval import reranker

        return float(reranker._REARM_CALM_SECONDS)
    except Exception:  # noqa: BLE001
        return 60.0


__all__ = ["BackgroundUnavailable", "JobFailed", "State", "Supervisor", "Timings"]
