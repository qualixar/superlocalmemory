# Copyright (c) 2026 Varun Pratap Bhardwaj / Qualixar
# Licensed under AGPL-3.0-or-later - see LICENSE file
"""4.2.38: every daemon route serves the profile the app chose, not only save and search.

An app names its profile on each request (``X-SLM-Workspace``). Delete, edit, review,
the picture save and the status tool read the daemon's own profile instead, so an app
on another profile could not delete its own memory, and a picture it saved landed in
the installation's profile.
"""

# ruff: noqa: F811

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from superlocalmemory.server.caller_workspace import CallerWorkspace
from superlocalmemory.server.profile_runtime import pin_request_workspace
from tests.test_media.test_media_routes import BODY, make
from tests.test_security._routed_host import HOST, WORK, open_host

FACT = "The work dentist visit is on Friday at noon."


@pytest.fixture
def host(tmp_path, monkeypatch, mock_embedder):
    with open_host(tmp_path, monkeypatch, mock_embedder) as opened:
        yield opened


def _app_on(host, profile: str) -> TestClient:
    """A local app's HTTP client that names ``profile`` on every request."""
    client = TestClient(host.app, base_url="http://127.0.0.1:8765", client=("127.0.0.1", 5000))
    client.headers.update(dict(host.client.headers))
    client.headers["X-SLM-Workspace"] = profile
    return client


def test_an_app_deletes_a_memory_in_its_own_profile(host) -> None:
    fact_id = host.save(FACT, WORK, "w1")

    assert host.client.delete(f"/api/memories/{fact_id}").status_code == 404  # names no profile
    deleted = _app_on(host, WORK).delete(f"/api/memories/{fact_id}")

    assert deleted.status_code == 200, deleted.text
    assert host.rows("SELECT 1 FROM atomic_facts WHERE fact_id = ?", (fact_id,)) == []


def test_an_app_corrects_and_reviews_in_its_own_profile(host) -> None:
    fact_id = host.save(FACT, WORK, "w1")
    app = _app_on(host, WORK)

    proposed = app.patch(f"/api/memories/{fact_id}", json={
        "content": "The work dentist visit is on Monday at nine."})
    assert proposed.status_code == 202, proposed.text

    case_id = proposed.json()["correction_case"]["case_id"]
    assert case_id in app.get("/api/corrections").text
    assert case_id not in host.client.get("/api/corrections").text


def test_an_app_reads_a_memorys_facts_in_its_own_profile(host) -> None:
    fact_id = host.save(FACT, WORK, "w1")
    [row] = host.rows("SELECT memory_id FROM atomic_facts WHERE fact_id = ?", (fact_id,))

    seen = _app_on(host, WORK).get(f"/api/memories/{row['memory_id']}/facts")

    assert seen.status_code == 200, seen.text
    assert fact_id in seen.text


def test_the_status_tool_describes_the_apps_profile(host) -> None:
    host.save(FACT, WORK, "w1")

    with pin_request_workspace(CallerWorkspace(WORK, bound=True)):
        status = host.unrouted("get_status")

    assert status["profile"] == WORK, status
    assert status["fact_count"] >= 1
    assert host.unrouted("get_status")["profile"] == HOST  # an app that chose nothing


def test_a_picture_is_saved_into_the_apps_profile(monkeypatch) -> None:
    client, calls = make(monkeypatch)

    @client.app.middleware("http")
    async def _app_chose_p2(request, call_next):
        with pin_request_workspace(CallerWorkspace("p2", bound=True)):
            return await call_next(request)

    assert client.post("/api/v3/media/remember", json=BODY).status_code == 200

    assert calls[-1][1]["profile_id"] == "p2"
