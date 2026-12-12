# Copyright (c) 2026 Varun Pratap Bhardwaj / Qualixar
# Licensed under AGPL-3.0-or-later - see LICENSE file
"""The background worker process: ``python -m superlocalmemory.core.bgworker.process``.

Started and supervised by the daemon (``supervisor``). It does one thing: run jobs, one at a time,
and send the results back. It never writes the store; a family's ``compute`` opens the store
read-only by itself and returns a payload, the daemon applies it.

* ``nice +10`` and a parent-death watch (the ``core.background_process`` pair): the worker is gone
  within about a second of the daemon dying, however the daemon died.
* The wire is the real stdout and stdin; file descriptor 1 is pointed at stderr right after start,
  so a library that prints cannot corrupt a protocol line (stderr goes to ``logs/bgworker.log``).
* ``hello`` first, then every ``heartbeat_s`` a heartbeat from a THREAD, so a long job does not
  silence it. ``drain``: queued jobs are dropped (the daemon resubmits them), the running job is
  asked to stop at its next chunk (``registry.should_stop``), then ``bye``.
"""

from __future__ import annotations

import logging
import os
import queue
import sys
import threading
import time
from typing import Any, BinaryIO, Callable

from superlocalmemory.core.background_process import _exit_with_parent, _lower_priority
from superlocalmemory.core.bgworker import protocol as p
from superlocalmemory.core.bgworker import registry

logger = logging.getLogger("superlocalmemory.bgworker")

HEARTBEAT_ENV = "SLM_BGWORKER_HEARTBEAT_S"
#: Comma-separated module names imported at start so they can register families. A test seam:
#: it lets the suite run slow, crashing or writing families in a REAL worker process.
EXTRA_FAMILIES_ENV = "SLM_BGWORKER_EXTRA_FAMILIES"
DEFAULT_HEARTBEAT_S = 2.0
_STOP = object()
_MAX_ERROR_CHARS = 2000


def cpu_seconds() -> float:
    """CPU time this process has used (user + system, every thread)."""
    try:
        import resource

        usage = resource.getrusage(resource.RUSAGE_SELF)
        return usage.ru_utime + usage.ru_stime
    except ImportError:  # Windows
        return time.process_time()


def _rss_mb() -> float:
    try:
        from superlocalmemory.infra import proc_memory

        return float(proc_memory.process_memory_mb(os.getpid()))
    except Exception:  # noqa: BLE001 - a heartbeat without a number is still a heartbeat
        return 0.0


def _describe(exc: BaseException) -> str:
    return f"{type(exc).__name__}: {exc}"[:_MAX_ERROR_CHARS]


class WorkerLoop:
    """The worker's behaviour over two byte streams, so the same code runs in the process and in tests."""

    def __init__(self, source: BinaryIO, sink: BinaryIO, *, heartbeat_s: float = DEFAULT_HEARTBEAT_S,
                 build: str | None = None, on_eof: Callable[[], None] | None = None) -> None:
        self._source, self._sink = source, sink
        self._heartbeat_s = heartbeat_s
        self._build = build
        self._on_eof = on_eof or (lambda: None)
        self._jobs: queue.Queue[Any] = queue.Queue()
        self._write_lock = threading.Lock()
        self._finished = threading.Event()
        self._draining = threading.Event()
        self._acked = threading.Event()
        self._cancelled: set[str] = set()
        self._current: str | None = None
        self._exit_code = 0

    # ------------------------------------------------------------ wire

    def _send(self, message: p.Message) -> bool:
        data = p.encode(message)
        try:
            with self._write_lock:
                self._sink.write(data)
                self._sink.flush()
            return True
        except (BrokenPipeError, OSError, ValueError):
            self._jobs.put(_STOP)
            self._on_eof()
            return False

    def _read_forever(self) -> None:
        try:
            while True:
                line = p.read_line(self._source)
                if line is None:
                    break
                self._handle(p.decode(line))
        except p.ProtocolError as exc:
            logger.error("protocol violation from the daemon: %s", exc)
            self._exit_code = 2
        except (OSError, ValueError):
            pass
        self._jobs.put(_STOP)
        self._on_eof()

    def _handle(self, message: p.Message) -> None:
        if isinstance(message, p.HelloAck):
            self._acked.set()
        elif isinstance(message, p.Job):
            if not self._draining.is_set():
                self._jobs.put(message)
        elif isinstance(message, p.Cancel):
            self._cancelled.add(message.id)
        elif isinstance(message, p.Drain):
            self._draining.set()
            registry.DRAIN_REQUESTED.set()
            self._jobs.put(_STOP)
        else:
            raise p.ProtocolError(f"the daemon sent a {type(message).__name__}, which a worker never receives")

    def _beat(self) -> None:
        self._send(p.Heartbeat(rss_mb=_rss_mb(), job=self._current))  # the daemon sees a size at once
        while not self._finished.wait(self._heartbeat_s):
            self._send(p.Heartbeat(rss_mb=_rss_mb(), job=self._current))

    # ------------------------------------------------------------ jobs

    def _execute(self, job: p.Job) -> None:
        self._current = job.id
        started_cpu, started = cpu_seconds(), time.monotonic()
        try:
            family = registry.get(job.family)
            payload = family.compute(job.args)
            error: str | None = None
        except registry.UnknownFamily:
            family, payload, error = None, None, f"unknown job family {job.family!r}"
        except registry.Drained as exc:
            family, payload, error = None, None, _describe(exc)
        except Exception as exc:  # noqa: BLE001 - reported to the daemon as a failed job
            family, payload, error = None, None, _describe(exc)
        cpu_s, wall_s = max(0.0, cpu_seconds() - started_cpu), time.monotonic() - started
        self._current = None
        if job.id in self._cancelled:
            self._cancelled.discard(job.id)
            return
        if error is not None or family is None or payload is None:
            self._send(p.Result(id=job.id, ok=False, error=error or "the job produced no payload",
                                cpu_s=cpu_s, wall_s=wall_s))
            return
        try:
            parts = list(p.split_result(job.id, payload, rows_key=family.rows_key, cpu_s=cpu_s, wall_s=wall_s))
            for part in parts:
                if not self._send(part):
                    return
        except (p.ProtocolError, TypeError, ValueError) as exc:
            self._send(p.Result(id=job.id, ok=False, error=_describe(exc), cpu_s=cpu_s, wall_s=wall_s))

    def run(self) -> int:
        """Serve until the daemon drains or goes away. Returns the process exit code."""
        from superlocalmemory import __version__

        self._send(p.Hello(protocol=p.PROTOCOL_VERSION, build=self._build or __version__, pid=os.getpid()))
        threading.Thread(target=self._read_forever, name="slm-bgworker-reader", daemon=True).start()
        threading.Thread(target=self._beat, name="slm-bgworker-heartbeat", daemon=True).start()
        try:
            while True:
                item = self._jobs.get()
                if item is _STOP:
                    break
                if self._draining.is_set():
                    continue  # accepted before the drain: the daemon resubmits it
                if item.id in self._cancelled:
                    self._cancelled.discard(item.id)
                    continue
                self._execute(item)
        finally:
            self._finished.set()
        self._send(p.Bye())
        return self._exit_code


def _load_extra_families() -> None:
    import importlib

    for name in filter(None, (part.strip() for part in os.environ.get(EXTRA_FAMILIES_ENV, "").split(","))):
        if not name.startswith("tests."):
            # Test seam only: the package ships no ``tests`` module, so on a user's machine this
            # variable can never make the worker import anything.
            logger.warning("ignoring extra family module %r (only tests.* modules are allowed)", name)
            continue
        importlib.import_module(name)


def _parent_pid(argv: list[str]) -> int:
    if "--parent" in argv:
        try:
            return int(argv[argv.index("--parent") + 1])
        except (IndexError, ValueError):
            pass
    return os.getppid()


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    _lower_priority()
    parent = _parent_pid(args)
    if os.getppid() != parent:  # the daemon died between spawning us and now
        return 1
    _exit_with_parent(parent)
    # The wire is a private copy of stdout; fd 1 becomes stderr so nothing else can write to it.
    wire = os.fdopen(os.dup(1), "wb", buffering=0)
    os.dup2(2, 1)
    logging.basicConfig(level=logging.WARNING, stream=sys.stderr,
                        format="%(asctime)s bgworker %(levelname)s %(message)s")
    registry.load_builtin()
    _load_extra_families()
    try:
        heartbeat = float(os.environ.get(HEARTBEAT_ENV, DEFAULT_HEARTBEAT_S))
    except ValueError:
        heartbeat = DEFAULT_HEARTBEAT_S
    loop = WorkerLoop(sys.stdin.buffer, wire, heartbeat_s=max(0.05, heartbeat), on_eof=lambda: os._exit(0))
    return loop.run()


if __name__ == "__main__":
    code = main()
    # The reader thread may still be blocked on stdin; a normal interpreter exit would abort on it.
    try:
        sys.stderr.flush()
    finally:
        os._exit(code)
