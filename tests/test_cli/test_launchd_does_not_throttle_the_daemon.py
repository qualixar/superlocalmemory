"""macOS slows the disk access of a launchd job that does not say what it is.

Measured on 13 Dec 2026: the same random reads ran at 173/s in a job written
the old way and 12,698/s once the job said ``ProcessType: Interactive``. A
first start after an upgrade did not finish in hours that way.
"""

from __future__ import annotations

import plistlib

import pytest

from superlocalmemory.cli import daemon_supervisor, service_installer
from superlocalmemory.server import launchd_priority

LABEL = "com.qualixar.superlocalmemory"


def _definition(**extra) -> dict:
    return {
        "Label": LABEL,
        "ProgramArguments": ["/venv/bin/python", "-m", "superlocalmemory.server.unified_daemon"],
        "RunAtLoad": True,
        "EnvironmentVariables": {"SLM_DAEMON_PORT": "8765", "KEPT": "yes"},
        **extra,
    }


@pytest.fixture
def installed(tmp_path, monkeypatch):
    """One installed job for this data folder, written as ``definition``."""
    path = tmp_path / f"{LABEL}.plist"

    def write(definition: dict):
        path.write_bytes(plistlib.dumps(definition))
        job = daemon_supervisor.SupervisorJob("macos", LABEL, path, 8765, {}, None)
        monkeypatch.setattr(daemon_supervisor, "jobs_for", lambda port: [job])
        return path

    monkeypatch.setattr(launchd_priority.sys, "platform", "darwin")
    return write


def _spawned():
    calls = []
    return calls, lambda argv, **kwargs: calls.append((argv, kwargs))


def test_a_new_install_says_the_daemon_is_interactive() -> None:
    written = plistlib.loads(service_installer._macos_plist_content().encode())

    assert written["ProcessType"] == "Interactive"


def test_an_old_job_is_updated_and_reloaded_when_launchd_started_us(installed) -> None:
    path = installed(_definition())
    calls, spawn = _spawned()

    assert launchd_priority.reload_if_throttled({"XPC_SERVICE_NAME": LABEL}, spawn) is True

    assert plistlib.loads(path.read_bytes()) == {**_definition(), "ProcessType": "Interactive"}
    (argv, kwargs), = calls
    assert argv[-3:-1] == [LABEL, str(path)]
    # Outlives this job: launchd clears the job's process group when it goes.
    assert kwargs["start_new_session"] is True


def test_started_by_hand_the_job_is_updated_and_this_process_carries_on(installed) -> None:
    path = installed(_definition())
    calls, spawn = _spawned()

    assert launchd_priority.reload_if_throttled({"XPC_SERVICE_NAME": "0"}, spawn) is False

    assert plistlib.loads(path.read_bytes())["ProcessType"] == "Interactive"
    assert calls == []


@pytest.mark.parametrize("chosen", ["Interactive", "Background"])
def test_a_job_that_already_says_is_left_alone(installed, chosen) -> None:
    path = installed(_definition(ProcessType=chosen))
    before = path.read_bytes()
    calls, spawn = _spawned()

    assert launchd_priority.reload_if_throttled({"XPC_SERVICE_NAME": LABEL}, spawn) is False

    assert path.read_bytes() == before
    assert calls == []


def test_other_platforms_are_not_touched(installed, monkeypatch) -> None:
    path = installed(_definition())
    before = path.read_bytes()
    monkeypatch.setattr(launchd_priority.sys, "platform", "linux")

    assert launchd_priority.reload_if_throttled({"XPC_SERVICE_NAME": LABEL}, None) is False
    assert path.read_bytes() == before


def test_a_job_file_that_cannot_be_read_never_stops_a_start(installed) -> None:
    path = installed(_definition())
    path.write_text("not a plist", encoding="utf-8")

    assert launchd_priority.reload_if_throttled({"XPC_SERVICE_NAME": LABEL}, None) is False
