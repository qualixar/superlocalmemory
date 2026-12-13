# Copyright (c) 2026 Varun Pratap Bhardwaj / Qualixar
# Licensed under AGPL-3.0-or-later - see LICENSE file
"""Starting the worker process, and the small interface the supervisor drives it through.

The supervisor talks to a :class:`WorkerHandle`, never to ``subprocess`` directly, so its state
machine is tested against a fake handle and the real process is tested separately.
"""

from __future__ import annotations

import os
import queue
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


_OUTBOX_MAX = 256


class PopenWorker:
    """A worker process behind pipes."""

    def __init__(self, proc: subprocess.Popen) -> None:
        self._proc = proc
        self.pid = proc.pid
        # Writes go through their own thread: the supervisor calls ``write`` while holding its lock, and a
        # child that stops reading would otherwise block it, and every status request behind it.
        self._outbox: queue.Queue[bytes | None] = queue.Queue(maxsize=_OUTBOX_MAX)
        self._broken = False
        self._writer = threading.Thread(target=self._write_loop, name="slm-bgworker-writer", daemon=True)
        self._writer.start()

    def write(self, data: bytes) -> None:
        """Queue ``data`` for the child. Raises ``OSError`` once the pipe has failed or the child stopped
        taking messages."""
        if self._broken:
            raise OSError("the background worker's input is closed")
        try:
            self._outbox.put_nowait(data)
        except queue.Full:
            raise OSError("the background worker is not reading its input") from None

    def _write_loop(self) -> None:
        while True:
            data = self._outbox.get()
            if data is None:
                return
            try:
                self._proc.stdin.write(data)
                self._proc.stdin.flush()
            except (OSError, ValueError, AttributeError):
                self._broken = True
                return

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
        self._broken = True
        try:
            self._outbox.put_nowait(None)
        except queue.Full:
            pass  # the writer is stuck on a dead child; the closed pipe ends it
        self._writer.join(0.2)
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
