# Copyright (c) 2026 Varun Pratap Bhardwaj / Qualixar
# Licensed under AGPL-3.0-or-later - see LICENSE file
"""Lessons: which action a call is, when a lesson applies, and when the person's words silence it."""

import sqlite3

import pytest

from superlocalmemory.core import lessons as ls
from superlocalmemory.storage.migrations import M089_lessons as m089

NAME_A_MODEL = {"action": "start_agent", "when": [{"op": "missing", "field": "model"}], "advice": "Name a model."}


def lesson(**raw):
    return ls.parse_lesson({**NAME_A_MODEL, **raw})


@pytest.mark.parametrize("tool, args", [
    ("Agent", {"prompt": "x"}), ("Task", {"prompt": "x"}), ("spawn_agent", {"message": "x"}),
    ("mcp__some_server__stage_start", {"engine": "codex", "prompt": "x"}), ("invoke_subagent", {"model": ""})])
def test_one_lesson_covers_every_apps_way_of_starting_an_agent(tool, args):
    assert ls.applies(lesson(), ls.call_from(tool, args))
    assert not ls.applies(lesson(), ls.call_from(tool, {**args, "model": "small"}))


def test_a_command_is_read_under_each_apps_field_name():
    rule = ls.parse_lesson({"action": "tool:Bash", "advice": "Move it to the trash.", "when": [
        {"op": "has", "field": "command", "words": ["rm -r"]},
        {"op": "has", "field": "command", "words": ["cache", "tmp"]}]})
    assert rule.action == ls.RUN_COMMAND
    for tool, args in (("Bash", {"command": "RM -rf ./cache"}), ("run_command", {"CommandLine": "rm -r /tmp/x"}),
                       ("shell", {"command": ["rm", "-rf", "tmp"]})):
        assert ls.applies(rule, ls.call_from(tool, args)), tool
    assert not ls.applies(rule, ls.call_from("Bash", {"command": "rm -rf build"}))
    assert not ls.applies(rule, ls.call_from("Write", {"content": "rm -rf cache"}))


def test_lacks_path_and_count():
    not_helpers = lesson(when=[{"op": "missing", "field": "model"},
                               {"op": "lacks", "field": "type", "words": ["explore"]}])
    assert not ls.applies(not_helpers, ls.call_from("Agent", {"subagent_type": "Explore"}))
    assert ls.applies(not_helpers, ls.call_from("Agent", {"subagent_type": "builder"}))
    generated = ls.parse_lesson({"action": "edit_file", "advice": "Edit src.",
                                 "when": [{"op": "path", "words": ["dist/**"]}]})
    assert ls.applies(generated, ls.call_from("Write", {"file_path": "/w/p/dist/a.js"}, "/w/p"))
    assert not ls.applies(generated, ls.call_from("Write", {"file_path": "/w/p/src/a.js"}, "/w/p"))
    crowd = lesson(when=[{"op": "count", "n": 3, "minutes": 30}])
    call = ls.call_from("Agent", {})
    assert [ls.applies(crowd, call, {30: n}) for n in (1, 2, 3, 4)] == [False, False, True, True]


@pytest.mark.parametrize("prompt, asked", [
    ("Do a proper audit of this script from Fable", True), ("use fable for this one", True),
    ("No, use Fable here", True), ("not only Fable, Sonnet too", True), ("Stop. Use Fable now.", True),
    ("Why are you using Fable?", False), ("We should not use Fable because of the limit", False),
    ("don\u2019t start Fable", False), ("Keep it on Sonnet instead of Fable", False), ("a fabled place", False),
    ("", False)])
def test_a_request_silences_a_lesson_and_a_complaint_does_not(prompt, asked):
    assert ls.asked_for(prompt, ["fable"]) is asked


@pytest.mark.parametrize("raw, says", [
    ({"advice": ""}, "advice"), ({"action": "everything"}, "action must be"), ({"when": []}, "say when it applies"),
    ({"when": [{"op": "regex", "field": "command", "words": [".*"]}]}, "op must be"),
    ({"when": [{"op": "has", "field": "secret", "words": ["x"]}]}, "field must be"),
    ({"when": [{"op": "has", "field": "model", "words": []}]}, "at least one word"),
    ({"when": [{"op": "count", "n": True, "minutes": 5}]}, "whole number"),
    ({"when": [{"op": "path", "words": ["*" * 9]}]}, "globs"), ({"style": "block"}, "style"),
    ({"advice": "x" * 301}, "at most 300"), ({"when": [{"op": "missing", "field": "model"}] * 5}, "at most 4")])
def test_a_lesson_that_cannot_work_is_refused_with_the_reason(raw, says):
    with pytest.raises(ls.LessonError, match=says):
        lesson(**raw)


def test_a_caller_cannot_make_its_own_lesson_active():
    assert lesson(state="active").state == ls.SUGGESTED


def test_the_same_trigger_is_the_same_lesson_however_it_is_worded():
    assert ls.lesson_key(lesson()) == ls.lesson_key(lesson(advice="Say which model."))
    assert ls.lesson_key(lesson()) != ls.lesson_key(lesson(project="/work/a"))


def test_the_second_look_quotes_the_person_and_names_the_way_through():
    text = ls.second_look_text([lesson(because="set the model explicitly")])
    assert "Name a model." in text and "set the model explicitly" in text and "same call again" in text


def test_the_tables_apply_twice_and_a_deleted_lesson_takes_its_events():
    conn = sqlite3.connect(":memory:")
    assert not m089.verify(conn)
    m089.apply(conn)
    m089.apply(conn)
    assert m089.verify(conn)
    conn.execute("INSERT INTO lessons VALUES "
                 "('l','p','','start_agent','[]','[]','a','','note','active','person','t','t')")
    conn.execute("INSERT INTO lesson_events (profile_id,lesson_id,session_id,outcome,created_at,updated_at) "
                 "VALUES ('p','l','s','spoke','t','t')")
    conn.execute("DELETE FROM lessons")
    assert conn.execute("SELECT count(*) FROM lesson_events").fetchone()[0] == 0
