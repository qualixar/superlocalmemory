# Copyright (c) 2026 Varun Pratap Bhardwaj / Qualixar
# Licensed under AGPL-3.0-or-later - see LICENSE file

"""``slm answer-check``: choosing your own answer-check endpoint (#360).

Files only: no daemon, no network. A local address is chosen without a
terminal; anything that sends memories off the machine, or a key, needs a
person at a terminal, so an agent or a script cannot choose it.
"""

from __future__ import annotations

import json
from argparse import Namespace

import pytest

from superlocalmemory.cli import answer_check_cmd as cmd
from superlocalmemory.core import answer_check_state

LOCAL = "http://127.0.0.1:8072/v1/systemone"
REMOTE = "https://decisions.example.com/v1/systemone"


@pytest.fixture
def home(tmp_path, monkeypatch):
    monkeypatch.setenv("SLM_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setattr(cmd.sys.stdin, "isatty", lambda: False, raising=False)
    return tmp_path


def _args(action="show", url="", **kw):
    base = dict(action=action, url=url, model="", key=False, remove=False, json=True)
    return Namespace(**{**base, **kw})


def _stored(home) -> dict:
    return answer_check_state.read(cmd._state_dir()) or {}


def _out(capsys) -> dict:
    return json.loads(capsys.readouterr().out.strip().splitlines()[-1])


def test_a_local_endpoint_is_chosen_without_consent(home, capsys):
    assert cmd.cmd_answer_check(_args("endpoint", LOCAL, model="StartLux-Decision")) == 0
    stored = _stored(home)
    assert stored["sufficiency_judge"] == "jev"
    assert stored["sufficiency_jev_provider"] == "custom"
    assert stored["sufficiency_jev_endpoint"] == LOCAL
    assert stored["sufficiency_jev_model"] == "StartLux-Decision"
    assert stored["sufficiency_jev_consent"] is False
    assert stored["sufficiency_jev_rerank"] is False
    data = _out(capsys)["data"]
    assert data["stays_on_this_machine"] is True
    assert data["calibrated_against_jev"] is False


def test_a_remote_endpoint_needs_a_person_at_a_terminal(home, capsys):
    assert cmd.cmd_answer_check(_args("endpoint", REMOTE)) == 1
    assert _stored(home).get("sufficiency_jev_provider", "typesafe") == "typesafe"


def test_a_key_needs_a_person_at_a_terminal(home, capsys):
    assert cmd.cmd_answer_check(_args("endpoint", LOCAL, key=True)) == 1
    assert _stored(home).get("sufficiency_jev_provider", "typesafe") == "typesafe"


@pytest.mark.parametrize("url", ["", "http://decisions.example.com/v1", "ftp://127.0.0.1/x"])
def test_an_unusable_address_changes_nothing(home, capsys, url):
    assert cmd.cmd_answer_check(_args("endpoint", url)) == 1
    assert _stored(home).get("sufficiency_jev_provider", "typesafe") == "typesafe"


def test_a_model_name_with_spaces_is_refused(home, capsys):
    assert cmd.cmd_answer_check(_args("endpoint", LOCAL, model="two words")) == 1


def test_remove_turns_the_check_off_and_forgets_the_endpoint(home, capsys):
    cmd.cmd_answer_check(_args("endpoint", LOCAL))
    capsys.readouterr()
    assert cmd.cmd_answer_check(_args("endpoint", remove=True)) == 0
    stored = _stored(home)
    assert stored["sufficiency_judge"] == "off"
    assert stored["sufficiency_jev_provider"] == "typesafe"
    assert stored["sufficiency_jev_endpoint"] == ""
    assert stored["sufficiency_jev_consent"] is False


def test_test_without_an_endpoint_is_refused(home, capsys):
    assert cmd.cmd_answer_check(_args("test")) == 1


def test_show_says_what_is_in_use(home, capsys):
    assert cmd.cmd_answer_check(_args("show")) == 0
    assert _out(capsys)["data"]["provider"] == "typesafe"


def test_the_command_is_registered_and_needs_no_daemon():
    from superlocalmemory.cli import main

    assert "answer-check" in main._NO_DAEMON_COMMANDS
    args = main.build_parser().parse_args(["answer-check", "endpoint", LOCAL, "--model", "m"])
    assert (args.action, args.url, args.model) == ("endpoint", LOCAL, "m")
