# Copyright (c) 2026 Varun Pratap Bhardwaj / Qualixar
# Licensed under AGPL-3.0-or-later - see LICENSE file
"""4.2.47: auto-capture keeps what was decided, fixed or preferred, not every word said.

On one real store 1,432 whole messages had been kept because of a word like "using" or
"error", and 10,688 of 27,538 memories were "File changed: x"."""

from __future__ import annotations

import io
import json

import pytest

from superlocalmemory.hooks import hook_handlers
from superlocalmemory.hooks.auto_capture import FEEDBACK_MAX_CHARS, AutoCapture


@pytest.mark.parametrize("said", [
    "Can you look at the page using the new tool and tell me about it",
    "There is an issue with the page, please check the error in the log",
    "Did we decide to use PostgreSQL for the billing service?",
    "Please get this fixed before the evening and send me the link",
    "It is still not fixed, look at the header once again",
    "<system-reminder>Linked sessions now: we decided nothing here</system-reminder>",
    "<task-notification>the build was fixed and resolved</task-notification>",
    "Look at this\n<pasted_content id=\"1\">We decided to use Redis.</pasted_content id=\"1\">\nand tell me more",
    "Run this\n```\n# never use tabs, always use spaces\n```\nand show me what happens",
])
def test_working_talk_is_not_saved(said):
    assert AutoCapture().evaluate(said).capture is False


@pytest.mark.parametrize(("said", "category"), [
    ("We decided to keep PostgreSQL for the billing service", "decision"),
    ("Fixed the login timeout: the pool was exhausted", "bug"),
    ("From now on run the tests before you commit", "preference"),
    ("Please never use teal in the videos", "preference"),
    ("I like natural light better than studio light", "preference"),
])
def test_feedback_and_outcomes_are_saved_whole(said, category):
    got = AutoCapture().evaluate(said)
    assert (got.capture, got.category, got.text) == (True, category, said)


def test_of_a_long_message_only_the_feedback_is_kept():
    chat = "Look at the page and tell me what you see there. " * 20
    got = AutoCapture().evaluate(chat + "You should never publish without asking me. " + chat)
    assert got.text == "You should never publish without asking me."


def test_a_question_beside_the_feedback_is_left_out():
    got = AutoCapture().evaluate("What do you see? From now on never deploy on a Friday.")
    assert got.text == "From now on never deploy on a Friday."


def test_a_message_that_is_only_dictation_counts_as_theirs():
    got = AutoCapture().evaluate(
        '\n<pasted_content id="6a">\nYou must always ask me before a release.\n</pasted_content id="6a">')
    assert got.text == "You must always ask me before a release."


def test_a_document_is_not_feedback():
    assert AutoCapture().evaluate("Always check the seal. " * (FEEDBACK_MAX_CHARS // 20)).capture is False


@pytest.mark.parametrize(("on", "saved"), [(False, 0), (True, 1)])
def test_an_edited_file_is_not_a_memory_unless_asked_for(tmp_path, monkeypatch, on, saved):
    monkeypatch.setenv("SLM_DATA_DIR", str(tmp_path))
    if on:
        (tmp_path / "config.json").write_text(json.dumps(
            {"rules": {"auto_capture": {"capture_file_changes": True}}}), encoding="utf-8")
    posts = []
    monkeypatch.setattr(hook_handlers, "_daemon_post", lambda *a, **k: posts.append(a))
    monkeypatch.setattr(hook_handlers, "_TMP", str(tmp_path))
    monkeypatch.setattr(hook_handlers, "_ACTIVITY_LOG", str(tmp_path / "activity"))
    monkeypatch.setattr("sys.stdin", io.StringIO(json.dumps({"tool_input": {"file_path": "/w/app.py"}})))
    with pytest.raises(SystemExit):
        hook_handlers._hook_checkpoint()
    assert len(posts) == saved and "app.py" in (tmp_path / "activity").read_text()
