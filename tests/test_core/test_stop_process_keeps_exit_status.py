# Copyright (c) 2026 Varun Pratap Bhardwaj / Qualixar
# Licensed under AGPL-3.0-or-later - see LICENSE file
"""A worker released by the health monitor is still seen by its owner as released, not as a clean exit.

12 Dec 2026, kill test: ``stop_process`` used ``psutil.Process.wait``, which reaps a child, so the owner's
``Popen`` reported exit code 0 and the background supervisor counted a memory release as a crash.
"""

from __future__ import annotations

import subprocess
import sys

import pytest

from superlocalmemory.core.health_monitor import stop_process

pytest.importorskip("psutil")
pytestmark = pytest.mark.skipif(sys.platform == "win32", reason="signal exit codes are POSIX")


def _child(body: str) -> subprocess.Popen:
    proc = subprocess.Popen([sys.executable, "-c", body], stdout=subprocess.PIPE)
    assert proc.stdout is not None
    assert proc.stdout.readline() == b"up\n"
    return proc


def test_the_owner_sees_that_the_worker_was_terminated() -> None:
    proc = _child("import time; print('up', flush=True); time.sleep(60)")
    assert stop_process(proc.pid) is True
    assert proc.wait(10) == -15


def test_a_worker_that_ignores_the_request_is_killed_and_reported_as_killed() -> None:
    proc = _child("import signal, time; signal.signal(signal.SIGTERM, signal.SIG_IGN); "
                  "print('up', flush=True); time.sleep(60)")
    assert stop_process(proc.pid, grace_s=0.5) is True
    assert proc.wait(10) == -9


def test_a_process_that_is_already_gone_is_not_an_error() -> None:
    proc = _child("print('up', flush=True)")
    proc.wait(10)
    assert stop_process(proc.pid) is False
