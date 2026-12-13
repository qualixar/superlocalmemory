"""A daemon that accepted the stop may take a while to exit on a large store."""

from __future__ import annotations

from superlocalmemory.cli import daemon


def test_a_daemon_that_exits_after_a_minute_counts_as_stopped(monkeypatch) -> None:
    clock = {"now": 0.0}
    monkeypatch.setattr(daemon.time, "monotonic", lambda: clock["now"])
    monkeypatch.setattr(daemon.time, "sleep", lambda s: clock.update(now=clock["now"] + s))
    monkeypatch.setattr(daemon, "_is_verified_legacy_process", lambda pid: clock["now"] < 70.0)
    monkeypatch.setattr(daemon, "_is_port_available", lambda port: True)

    assert daemon.wait_for_owned_daemon_shutdown(None, legacy_pid=4321, legacy_port=1) is True
    assert 70.0 <= clock["now"] < 71.0
