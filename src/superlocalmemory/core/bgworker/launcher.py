# Copyright (c) 2026 Varun Pratap Bhardwaj / Qualixar
# Licensed under AGPL-3.0-or-later - see LICENSE file
"""Starting the worker process, and the small interface the supervisor drives it through.

The supervisor talks to a :class:`WorkerHandle`, never to ``subprocess`` directly, so its state
machine is tested against a fake handle and the real process is tested separately.
"""

from __future__ import annotations

import os
import subprocess
import sys
import threading
from pathlib import Path
from typing import Any, Protocol

from superlocalmemory.core.bgworker import protocol as p
from superlocalmemory.infra import worker_roles

MODULE = "superlocalmemory.core.bgworker.process"
LOG_NAME = "bgworker.log"
_LOG_MAX_BYTES = 5 * 1024 * 1024
_LOG_KEEP_BYTES = 1024 * 1024


class WorkerHandle(Protocol):
    pid: int

    def write(self, data: bytes) -> None: ...
    def read_line(self) -> bytes | None: ...
    def poll(self) -> int | None: ...
    def terminate(self) -> None: ...
    def kill(self) -> None: ...
    def wait(self, timeout: float) -> int | None: ...
    def close(self) -> None: ...


class PopenWorker:
    """A worker process behind pipes."""

    def __init__(self, proc: subprocess.Popen) -> None:
        self._proc = proc
        self.pid = proc.pid
        self._write_lock = threading.Lock()

    def write(self, data: bytes) -> None:
        with self._write_lock:
            self._proc.stdin.write(data)
            self._proc.stdin.flush()

    def read_line(self) -> bytes | None:
        return p.read_line(self._proc.stdout)

    def poll(self) -> int | None:
        return self._proc.poll()

    def terminate(self) -> None:
        self._proc.terminate()

    def kill(self) -> None:
        try:
            self._proc.kill()
        except ProcessLookupError:
            pass

    def wait(self, timeout: float) -> int | None:
        try:
            return self._proc.wait(timeout)
        except subprocess.TimeoutExpired:
            return None

    def close(self) -> None:
        for stream in (self._proc.stdin, self._proc.stdout):
            try:
                if stream is not None:
                    stream.close()
            except OSError:
                pass


def _open_log(log_dir: Path | None) -> Any:
    """The worker's stderr: a file under ``logs/`` (a crash leaves evidence), trimmed when it grows."""
    if log_dir is None:
        return subprocess.DEVNULL
    try:
        log_dir.mkdir(parents=True, exist_ok=True)
        path = log_dir / LOG_NAME
        if path.exists() and path.stat().st_size > _LOG_MAX_BYTES:
            tail = path.read_bytes()[-_LOG_KEEP_BYTES:]
            path.write_bytes(tail[tail.find(b"\n") + 1:])
        return open(path, "ab")  # noqa: SIM115 - closed by spawn() once the child holds its own copy
    except OSError:
        return subprocess.DEVNULL


def spawn_worker(log_dir: Path | None = None, env: dict[str, str] | None = None) -> PopenWorker:
    """Start one worker: its own session, marked with its role, stderr to the log, parent pid on argv."""
    from superlocalmemory.core.platform_utils import popen_platform_kwargs

    base = {**os.environ, **(env or {})}
    marked = worker_roles.with_role(base, worker_roles.BGWORKER)
    log = _open_log(log_dir)
    try:
        proc = subprocess.Popen(
            [sys.executable, "-m", MODULE, "--parent", str(os.getpid())],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=log, env=marked,
            **popen_platform_kwargs(),
        )
    finally:
        if log is not subprocess.DEVNULL:
            log.close()
    return PopenWorker(proc)
