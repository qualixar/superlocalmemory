# Copyright (c) 2026 Varun Pratap Bhardwaj / Qualixar
# Licensed under AGPL-3.0-or-later - see LICENSE file
"""``GET /api/background/status`` reports the worker host's state and is registered in the daemon."""

from __future__ import annotations

from pathlib import Path

import pytest

from superlocalmemory.server.routes import background as routes
from tests.test_server.test_per_request_profile import _daemon


@pytest.fixture
def world(engine_with_mock_deps):
    with _daemon(engine_with_mock_deps, profiles=("work",)) as (client, app):
        yield client


def test_the_router_is_registered_in_the_daemon() -> None:
    text = (Path(routes.__file__).parents[1] / "unified_daemon.py").read_text(encoding="utf-8")
    assert '"background"' in text


def test_with_no_host_started_the_status_says_so_in_plain_fields(world, monkeypatch) -> None:
    from superlocalmemory.core import bgworker

    monkeypatch.setattr(bgworker, "_HOST", None)
    body = world.get("/api/background/status").json()
    assert body["success"] is True
    assert body["background"] == {"host": "none", "state": "STOPPED", "reason": "not started",
                                  "queue": 0, "families": {}}


def test_someone_who_may_only_read_sees_no_job_keys_or_errors(world, monkeypatch) -> None:
    from superlocalmemory.core import bgworker

    class _Host:
        def status(self) -> dict:
            return {"host": "process", "state": "READY", "queue": 1,
                    "running": {"family": "graph_metrics", "key": "graph_metrics:someone-else"},
                    "last_error": "about another profile"}

    monkeypatch.setattr(bgworker, "_HOST", _Host())
    monkeypatch.setattr(routes, "_may_manage", lambda request: False)
    assert world.get("/api/background/status").json()["background"] == {"host": "process", "state": "READY"}


def test_a_running_host_is_reported_as_the_host_describes_itself(world, monkeypatch) -> None:
    from superlocalmemory.core import bgworker

    state = {"host": "process", "state": "READY", "queue": 3, "families": {"graph": {"runs": 2}}}

    class _Host:
        def status(self) -> dict:
            return state

    monkeypatch.setattr(bgworker, "_HOST", _Host())
    assert world.get("/api/background/status").json()["background"] == state
