# Copyright (c) 2026 Varun Pratap Bhardwaj / Qualixar
# Licensed under AGPL-3.0-or-later - see LICENSE file
"""The log policy is wired into the health monitor (4.2.37 WP-6, wiring).

4.2.36 wrote an identical-looking ``health_check`` line every 15 seconds (16,044 in one log file).
At ``standard`` a line is written when something changed and as a slow heartbeat; ``full`` keeps every
line; warnings and errors always pass.
"""

from __future__ import annotations

import json
import logging

import pytest

from superlocalmemory.core import health_monitor as hm
from superlocalmemory.core.config import resolve_diagnostics


class _Capture(logging.Handler):
    def __init__(self) -> None:
        super().__init__()
        self.lines: list[dict] = []

    def emit(self, record: logging.LogRecord) -> None:
        self.lines.append(json.loads(record.getMessage()))


@pytest.fixture
def captured(monkeypatch):
    logger = logging.getLogger("slm.test.structured")
    logger.handlers.clear()
    logger.propagate = False
    logger.setLevel(logging.DEBUG)
    handler = _Capture()
    logger.addHandler(handler)
    monkeypatch.setattr(hm, "_json_logger", logger)
    return handler


def _level(monkeypatch, level: str):
    monkeypatch.setattr(hm, "_diagnostics", lambda: resolve_diagnostics({"level": level}, environ={}))


def test_standard_drops_routine_info_entries_but_keeps_warnings(captured, monkeypatch) -> None:
    _level(monkeypatch, "standard")
    hm.log_structured(level="info", operation="something_routine")
    hm.log_structured(level="warning", operation="rss_budget_kill")
    hm.log_structured(level="error", operation="health_check")
    assert [e["operation"] for e in captured.lines] == ["rss_budget_kill", "health_check"]


def test_full_keeps_everything(captured, monkeypatch) -> None:
    _level(monkeypatch, "full")
    hm.log_structured(level="info", operation="something_routine")
    assert len(captured.lines) == 1


def test_an_unreadable_config_logs_everything(captured, monkeypatch) -> None:
    def broken():
        raise OSError("no config")

    monkeypatch.setattr(hm, "_diagnostics", lambda: None)
    hm.log_structured(level="info", operation="x")
    assert len(captured.lines) == 1


def _check(monitor, monkeypatch, *, rss: float, pids: tuple[int, ...] = (11,)):
    worker = [{"pid": p, "rss_mb": 100.0, "role": "embedder", "cmdline": "x"} for p in pids]
    monkeypatch.setattr(monitor, "_scan_workers", lambda proc: worker)
    monkeypatch.setattr(hm.proc_memory, "process_memory_mb", lambda pid: rss)
    monkeypatch.setattr(monitor, "_relieve_pressure", lambda workers: None)
    monitor._check_once()


def test_standard_writes_the_health_line_only_when_something_changed(captured, monkeypatch) -> None:
    _level(monkeypatch, "standard")
    monitor = hm.HealthMonitor(global_rss_budget_mb=10**6, enable_structured_logging=False)
    _check(monitor, monkeypatch, rss=500.0)
    _check(monitor, monkeypatch, rss=500.0)
    _check(monitor, monkeypatch, rss=500.0)
    assert [e["operation"] for e in captured.lines].count("health_check") == 1, "identical lines were repeated"
    _check(monitor, monkeypatch, rss=900.0)  # memory moved by more than the step
    _check(monitor, monkeypatch, rss=900.0, pids=(11, 12))  # a worker appeared
    assert [e["operation"] for e in captured.lines].count("health_check") == 3


def test_full_writes_every_health_line(captured, monkeypatch) -> None:
    _level(monkeypatch, "full")
    monitor = hm.HealthMonitor(global_rss_budget_mb=10**6, enable_structured_logging=False)
    for _ in range(3):
        _check(monitor, monkeypatch, rss=500.0)
    assert [e["operation"] for e in captured.lines].count("health_check") == 3


def test_the_background_worker_log_is_one_of_the_logs_the_cap_owns() -> None:
    from superlocalmemory.infra import log_policy

    assert log_policy._OWNED.match("bgworker.log") and log_policy._OWNED.match("bgworker.log.1")
    assert not log_policy._OWNED.match("mode-audit.log")
