# ruff: noqa: F811
"""Each app that runs ``slm mcp`` keeps its own profile (4.2.38).

Antigravity in one profile, a Claude bot in another and Hermes in a third must
work at the same time. Before 4.2.38 ``switch_profile`` over stdio moved the
whole installation, so one app's switch moved every other app with it.
"""

from __future__ import annotations

import asyncio
import json

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from tests.test_governance.test_role_surface_matrix_mcp import store  # noqa: F401


@pytest.fixture
def connection(store, monkeypatch):
    """A stdio MCP server (one app's connection) over the test store."""
    from superlocalmemory.mcp import connection_workspace
    from superlocalmemory.mcp import server as srv
    from superlocalmemory.mcp.http_transport import SLMFastMCP
    from superlocalmemory.mcp.tools_core import register_core_tools

    rbac, _ = store
    rbac.set_require_login(False)
    monkeypatch.delenv("SLM_PROFILE_ID", raising=False)
    monkeypatch.setattr("superlocalmemory.cli.daemon.is_daemon_running", lambda: False)
    connection_workspace.reset()
    engine = srv.get_engine()
    for profile in ("default", "sales"):
        engine._db.execute(
            "INSERT OR IGNORE INTO profiles (profile_id, name) VALUES (?, ?)", (profile, profile))
    probe = SLMFastMCP("one app's stdio connection")
    probe._slm_stdio = True
    register_core_tools(probe, srv.get_engine)

    @probe.tool()
    async def active_workspace() -> dict:
        return {"profile_id": srv.get_engine().profile_id}

    yield probe, engine
    connection_workspace.reset()


def _call(server, name, arguments=None) -> dict:
    result = asyncio.run(server.call_tool(name, arguments or {}))
    blocks = result[0] if isinstance(result, tuple) else result
    content = getattr(result, "content", None) or blocks
    for block in content:
        text = getattr(block, "text", None)
        if text:
            return json.loads(text)
    structured = getattr(result, "structured_content", None) or getattr(result, "structuredContent", None)
    return dict(structured or {})


def test_switching_moves_this_connection_only(connection) -> None:
    server, engine = connection

    switched = _call(server, "switch_profile", {"profile_id": "sales"})

    assert switched["success"] is True, switched
    assert switched["scope"] == "connection"
    assert _call(server, "active_workspace")["profile_id"] == "sales"
    # The installation (and so every other app) stays where it was.
    assert engine.profile_id == "default"
    assert engine._config.active_profile == "default"


def test_an_unknown_profile_is_refused_and_nothing_moves(connection) -> None:
    server, engine = connection

    refused = _call(server, "switch_profile", {"profile_id": "no-such-profile"})

    assert refused["success"] is False
    assert _call(server, "active_workspace")["profile_id"] == "default"


def test_the_app_config_can_pin_the_profile(connection, monkeypatch) -> None:
    from superlocalmemory.mcp import connection_workspace

    server, engine = connection
    monkeypatch.setenv("SLM_PROFILE_ID", "sales")
    connection_workspace.reset()

    assert _call(server, "active_workspace")["profile_id"] == "sales"
    assert engine.profile_id == "default"


def test_everyone_true_still_moves_the_installation(connection) -> None:
    server, engine = connection

    moved = _call(server, "switch_profile", {"profile_id": "sales", "everyone": True})

    assert moved["success"] is True, moved
    assert moved.get("scope") != "connection"
    assert engine.profile_id == "sales"
    _call(server, "switch_profile", {"profile_id": "default", "everyone": True})


def test_requests_to_the_daemon_carry_the_connection_profile(monkeypatch) -> None:
    from superlocalmemory.mcp import connection_workspace

    monkeypatch.setenv("SLM_PROFILE_ID", "sales")
    connection_workspace.reset()
    try:
        assert connection_workspace.request_header() == {"X-SLM-Workspace": "sales"}
        with connection_workspace.pinned() as pinned:
            assert pinned == "sales"
            assert connection_workspace.request_header() == {"X-SLM-Workspace": "sales"}
    finally:
        connection_workspace.reset()
    monkeypatch.delenv("SLM_PROFILE_ID")
    assert connection_workspace.request_header() == {}
    connection_workspace.reset()


# -- the daemon side ------------------------------------------------------------


@pytest.fixture
def daemon(store):
    from superlocalmemory.mcp import server as srv
    from superlocalmemory.server.caller_workspace import CallerWorkspaceMiddleware
    from superlocalmemory.server.profile_runtime import current_request_profile

    rbac, _ = store
    rbac.set_require_login(False)
    engine = srv.get_engine()
    engine._db.execute("INSERT OR IGNORE INTO profiles (profile_id, name) VALUES ('sales', 'sales')")
    app = FastAPI()
    app.state.rbac = rbac
    app.state.engine = engine
    app.add_middleware(CallerWorkspaceMiddleware, app_state=app.state)

    @app.get("/which")
    def which() -> dict:
        return {"profile_id": current_request_profile()}

    return app, rbac


def _which(app, headers=None, client=("127.0.0.1", 5000)) -> str:
    with TestClient(app, base_url="http://127.0.0.1:9911", client=client) as http:
        return http.get("/which", headers=headers or {}).json()["profile_id"]


def test_the_daemon_serves_the_profile_a_local_app_names(daemon) -> None:
    app, _ = daemon

    assert _which(app, {"X-SLM-Workspace": "sales"}) == "sales"
    assert _which(app) == "default"


def test_the_daemon_ignores_a_profile_that_does_not_exist(daemon) -> None:
    app, _ = daemon

    assert _which(app, {"X-SLM-Workspace": "no-such-profile"}) == "default"
    assert _which(app, {"X-SLM-Workspace": "../etc"}) == "default"


def test_the_header_cannot_choose_for_a_proxied_or_remote_caller(daemon) -> None:
    app, _ = daemon

    assert _which(app, {"X-SLM-Workspace": "sales", "X-Forwarded-For": "8.8.8.8"}) == "default"
    assert _which(app, {"X-SLM-Workspace": "sales"}, client=("10.1.2.3", 5000)) == "default"


def test_with_sign_in_required_the_header_chooses_nothing(daemon) -> None:
    app, rbac = daemon
    rbac.set_require_login(True)

    assert _which(app, {"X-SLM-Workspace": "sales"}) == "default"


def test_an_app_that_set_its_profile_recalls_over_http_not_the_socket(monkeypatch) -> None:
    """The hook socket answers in the installation's profile; HTTP carries the app's."""
    from superlocalmemory.hooks import auto_recall_hook, hook_daemon

    asked = []
    monkeypatch.setattr(hook_daemon, "socket_recall", lambda **kw: asked.append(kw) or ({}, "ok"))
    monkeypatch.setenv("SLM_PROFILE_ID", "sales")

    assert auto_recall_hook._try_socket_first("what did we decide", "s1") is None
    assert asked == []

    monkeypatch.delenv("SLM_PROFILE_ID")
    auto_recall_hook._try_socket_first("what did we decide", "s1")
    assert len(asked) == 1
