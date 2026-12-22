# Copyright (c) 2026 Varun Pratap Bhardwaj / Qualixar
# Licensed under AGPL-3.0-or-later - see LICENSE file
"""Lessons over HTTP, the CLI on top of it, and the prompt hook: who may make a lesson speak."""

from __future__ import annotations

import io
import json
import sqlite3
import sys

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from superlocalmemory.cli import lessons_cmd as cli
from superlocalmemory.core import lessons as ls
from superlocalmemory.hooks import hook_handlers, lesson_hook
from superlocalmemory.server.routes import lessons as routes
from superlocalmemory.storage.migrations import M089_lessons

LESSON = {"action": "start_agent", "when": [{"op": "missing", "field": "model"}], "advice": "Name a model.",
          "because": "always name the model for agents"}


@pytest.fixture()
def client(tmp_path, monkeypatch):
    monkeypatch.setenv("SLM_DATA_DIR", str(tmp_path))
    with sqlite3.connect(tmp_path / "memory.db") as c:
        M089_lessons.apply(c)
        c.execute("CREATE TABLE profiles (profile_id TEXT)")
        c.executemany("INSERT INTO profiles VALUES (?)", [("default",), ("work",)])
    monkeypatch.setattr("superlocalmemory.server.routes.helpers.get_active_profile", lambda: "default")
    monkeypatch.setattr("superlocalmemory.hooks.event_delivery.active_profile", lambda: "default")
    app = FastAPI()
    app.include_router(routes.router)
    from superlocalmemory.core.security_primitives import ensure_install_token

    c = TestClient(app)
    c.headers["X-Install-Token"] = ensure_install_token()
    return c


def save(client, view="", **body):
    return client.post("/api/v3/lessons", params={"caller_view": view} if view else {}, json={"lesson": LESSON, **body})


def listed(client, **params):
    return client.get("/api/v3/lessons", params=params).json()["lessons"]


def hook(action, monkeypatch, capsys, **payload):
    monkeypatch.setattr(sys, "stdin", io.StringIO(json.dumps(payload)))
    monkeypatch.setattr(sys.stdin, "isatty", lambda: False, raising=False)
    with pytest.raises(SystemExit) as done:
        hook_handlers.handle_hook(action)
    assert not done.value.code
    return capsys.readouterr().out


def test_an_agents_lesson_waits_unless_the_person_really_said_it(client, tmp_path):
    made = save(client).json()
    assert made["state"] == "suggested"
    lesson_hook.on_prompt(tmp_path, tmp_path / "memory.db", "default", "s", "Always name the model for agents, okay?")
    assert save(client).json() == {**made, "state": "active"}


def test_a_caller_from_outside_this_computer_cannot_make_a_lesson_speak(client, tmp_path):
    lesson_hook.on_prompt(tmp_path, tmp_path / "memory.db", "default", "s", "Always name the model for agents, okay?")
    assert save(client, view="remote", accept=True).json()["state"] == "suggested"


def test_accept_pause_delete_and_profiles_stay_apart(client):
    lid = save(client, accept=True).json()["lesson_id"]
    assert save(client, accept=True, profile_id="work").json()["profile_id"] == "work"
    assert client.patch(f"/api/v3/lessons/{lid}", json={"state": "paused"}).json()["state"] == "paused"
    assert listed(client)[0]["state"] == "paused" and listed(client, profile_id="work")[0]["state"] == "active"
    assert client.patch(f"/api/v3/lessons/{lid}", json={"state": "suggested"}).status_code == 422
    assert client.delete(f"/api/v3/lessons/{lid}").status_code == 200
    assert client.delete(f"/api/v3/lessons/{lid}").status_code == 404
    assert listed(client) == [] and len(listed(client, profile_id="work")) == 1
    assert client.get("/api/v3/lessons", params={"profile_id": "nobody"}).status_code == 404


def test_writing_needs_a_credential_and_a_bad_lesson_says_why(client):
    bad = client.post("/api/v3/lessons", json={"lesson": {**LESSON, "when": []}})
    assert bad.status_code == 422 and "say when it applies" in bad.text
    del client.headers["X-Install-Token"]
    assert save(client).status_code in (401, 403)


def test_the_command_line_teaches_lists_and_switches_off(client, monkeypatch, capsys, tmp_path):
    monkeypatch.setattr(cli, "_ask",
                        lambda method, path, body=None: client.request(
                            method, "/api/v3/lessons" + path, json=body).json())
    import argparse

    parser = argparse.ArgumentParser()
    cli.register_lesson_parsers(parser.add_subparsers(dest="command"))

    def slm(*argv):
        cli.run(parser.parse_args(["lessons", *argv]))
        return capsys.readouterr().out
    assert "No lessons yet" in slm()
    said = slm("add", "Use the trash.", "--action", "run_command", "--has", "command=rm -r,rm -rf", "--unless", "wipe",
               "--because", "never delete my files", "--count", "2/10")
    assert "command has rm -r or rm -rf and 2 within 10 minutes" in said
    lid = said.split()[1].rstrip(":")
    assert json.loads(slm("list", "--json"))["data"]["count"] == 1 == json.loads(slm("--json"))["data"]["count"]
    assert "you said" in slm("list") and "paused" in slm("pause", lid) and "Deleted" in slm("delete", lid)
    slm("suggest")
    assert lesson_hook.mode(tmp_path) is False
    slm("off")
    assert lesson_hook.mode(tmp_path) is None
    slm("on")
    assert lesson_hook.mode(tmp_path) is True
    with pytest.raises(SystemExit):
        slm("add", "x", "--action", "run_command")


def test_saved_rules_about_actions_are_offered_once_per_memory():
    c = sqlite3.connect(":memory:")
    c.execute("CREATE TABLE atomic_facts (memory_id, content, created_at, profile_id, "
              "memory_kind, memory_kind_source, lifecycle)")
    rows = [("m1", "Never push to main without me.", "2026-02-01", "p", "rule", "caller", "warm"),
            ("m1", "Never push", "2026-02-01", "p", "rule", "caller", "warm"),
            ("m2", "I like blue.", "2026-02-02", "p", "rule", "caller", "warm"),
            ("m3", "Run tests in the agent.", "2026-02-03", "p", "rule", "rules", "warm"),
            ("m4", "Delete nothing.", "2026-02-04", "other", "rule", "caller", "warm")]
    c.executemany("INSERT INTO atomic_facts VALUES (?,?,?,?,?,?,?)", rows)
    assert cli.candidate_rules(c, "p") == [{"rule": "Never push to main without me.", "saved": "2026-02-01"}]


@pytest.mark.parametrize("answer, kept", [("", ""), ("plain words", "plain words"), ("{}", ""),
                                          ('{"hookSpecificOutput": {"hookEventName": "UserPromptSubmit", '
                                           '"additionalContext": "memories"}}', "memories")])
def test_the_note_joins_whatever_the_hook_already_says(answer, kept):
    out = hook_handlers._joined(answer, "NOTE")
    assert "NOTE" in out and kept in out
    if not answer or answer.startswith("{"):
        assert json.loads(out)["hookSpecificOutput"]["hookEventName"] == "UserPromptSubmit"


def test_two_prompt_hooks_give_the_note_once_and_an_ordinary_message_none(client, monkeypatch, capsys):
    monkeypatch.setattr("superlocalmemory.hooks.auto_recall_hook.main", lambda: sys.stdout.write("{}") and 0)
    both = [hook(a, monkeypatch, capsys, session_id="s", prompt="Why did you push that? Never push without me.")
            for a in ("topic_shift", "auto_recall")]
    assert sum(lesson_hook.NUDGE[:30] in out for out in both) == 1
    assert "correcting" not in hook(
        "auto_recall", monkeypatch, capsys, session_id="s", prompt="Add a login page please")


def test_the_hook_returns_the_call_and_cues_still_work_when_lessons_break(client, monkeypatch, capsys):
    save(client, accept=True)
    event = {"hook_event_name": "PreToolUse", "tool_name": "Agent", "tool_input": {"prompt": "x"},
             "session_id": "s", "cwd": "/w"}
    monkeypatch.setattr("superlocalmemory.hooks.event_delivery.deliver", lambda *a, **k: "acked")
    said = json.loads(hook("cue", monkeypatch, capsys, **event))["hookSpecificOutput"]
    assert said["permissionDecision"] == "deny" and "Name a model." in said["permissionDecisionReason"]
    assert json.loads(hook("cue", monkeypatch, capsys, **event)) == {}
    monkeypatch.setattr(lesson_hook, "before_tool", lambda *a, **k: 1 / 0)
    assert json.loads(hook("cue", monkeypatch, capsys, **{**event, "session_id": "s2"})) == {}


def test_remember_refuses_a_bad_lesson_before_anything_is_sent():
    import asyncio

    from superlocalmemory.mcp.lesson_client import save_lesson

    out = asyncio.run(save_lesson({"action": "start_agent", "advice": "x"}))
    assert out["code"] == "INVALID_LESSON" and "say when it applies" in out["error"]
    assert ls.parse_lesson(LESSON).state == ls.SUGGESTED
