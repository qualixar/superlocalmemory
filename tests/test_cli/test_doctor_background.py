"""``slm doctor`` says when the background worker is in trouble (plan 4.2.37, 2.1: "never silent")."""

from __future__ import annotations

import pytest

from superlocalmemory.cli import doctor_background as db


def test_a_healthy_worker_passes() -> None:
    status, detail, fix = db.background_finding(
        {"host": "process", "state": "ready", "queue": 2, "restarts": {}})

    assert (status, fix) == ("PASS", "")
    assert "ready" in detail and "2 waiting" in detail


@pytest.mark.parametrize("state", ["broken", "backoff", "degraded"])
def test_a_worker_in_trouble_warns_with_the_reason_and_a_next_step(state: str) -> None:
    status, detail, fix = db.background_finding(
        {"host": "process", "state": state, "reason": "CRASHED", "last_error": "exit 1"})

    assert status == "WARN"
    assert state in detail and "CRASHED" in detail
    assert "bgworker.log" in fix


def test_switched_off_is_said_plainly_and_is_not_a_fault() -> None:
    status, detail, _fix = db.background_finding({"host": "thread", "state": "disabled"})

    assert status == "PASS"
    assert "inside SuperLocalMemory" in detail


def test_with_no_daemon_there_is_no_row(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(db, "_fetch", lambda: None)

    assert db.current_finding() is None


def test_the_row_comes_from_the_daemon_and_the_command_never_starts_one(monkeypatch: pytest.MonkeyPatch) -> None:
    from superlocalmemory.cli import daemon

    asked: list = []
    monkeypatch.setattr(daemon, "is_daemon_running", lambda: False)
    monkeypatch.setattr(daemon, "daemon_request", lambda *a, **k: asked.append(a))
    assert db.current_finding() is None and asked == []

    monkeypatch.setattr(daemon, "is_daemon_running", lambda: True)
    monkeypatch.setattr(daemon, "daemon_request",
                        lambda *a, **k: {"background": {"host": "process", "state": "ready"}})
    assert db.current_finding()[0] == "PASS"
