# Copyright (c) 2026 Varun Pratap Bhardwaj / Qualixar
# Licensed under AGPL-3.0-or-later - see LICENSE file
"""A sentence stored with its speaker's label is still that speaker's sentence (#366)."""

from __future__ import annotations

import sqlite3

import pytest

from superlocalmemory.cli import fidelity_cmd
from superlocalmemory.encoding.coverage_facts import source_segments
from superlocalmemory.encoding.source_fidelity import check_fact_against_source

CHAT = (
    "User: Did the backup work?\n"
    "Assistant: Yes. The nightly backup finished on the garage server without errors.\n"
    "- I'll check it again, but the old disk stays offline. No approval was given for the new disk."
)
QUOTE = "[Assistant]: The nightly backup finished on the garage server without errors."


def test_every_sentence_slm_copies_passes_its_own_check():
    segments = source_segments(CHAT)
    assert QUOTE in segments
    for segment in segments:
        assert check_fact_against_source(segment, CHAT).ok, segment


@pytest.mark.parametrize("fact", [
    "[Assistant]: Did the backup work?",
    "[Hermes]: The nightly backup finished on the garage server without errors.",
    "[Assistant]: The nightly backup finished on the garage server with errors.",
    "[Assistant]: The weekly backup finished on the garage server without errors.",
    "[Assistant]: approval was given for the new disk.",  # a fragment that drops the "No"
])
def test_a_wrong_speaker_changed_words_or_a_fragment_still_fail(fact):
    assert not check_fact_against_source(fact, CHAT).ok


@pytest.fixture()
def store(tmp_path, monkeypatch):
    monkeypatch.setattr(fidelity_cmd, "_daemon_running", lambda: False)
    path = tmp_path / "memory.db"
    with sqlite3.connect(path) as conn:
        conn.executescript(
            "CREATE TABLE memories (memory_id TEXT, content TEXT, speaker TEXT, role TEXT);"
            "CREATE TABLE atomic_facts (fact_id TEXT, memory_id TEXT, profile_id TEXT, content TEXT, "
            "quarantined INTEGER);"
            "CREATE TABLE derivation_lineage (lineage_id TEXT, object_type TEXT, object_id TEXT, "
            "unresolved_reason TEXT);")
        conn.execute("INSERT INTO memories VALUES ('m', ?, '', 'user')", (CHAT,))
        for i, (text, profile) in enumerate(((QUOTE, "a"), (QUOTE, "b"),
                                             ("[Assistant]: The disk was replaced.", "a"))):
            conn.execute("INSERT INTO atomic_facts VALUES (?, 'm', ?, ?, 1)", (f"f{i}", profile, text))
            conn.execute("INSERT INTO derivation_lineage VALUES (?, 'fact', ?, ?)",
                         (f"l{i}", f"f{i}", fidelity_cmd.REASON_PREFIX + "unsupported_entity"))
    return str(path)


def _withheld(path):
    with sqlite3.connect(path) as conn:
        return {r[0] for r in conn.execute("SELECT fact_id FROM atomic_facts WHERE quarantined = 1")}


def test_release_quotes_puts_back_exact_quotes_only(store):
    ok, message = fidelity_cmd._release_quotes(store, "a")
    assert ok and message.startswith("1 of 2") and _withheld(store) == {"f1", "f2"}
    assert fidelity_cmd._release_quotes(store)[1].startswith("1 of 2")
    assert _withheld(store) == {"f2"}
    with sqlite3.connect(store) as conn:
        reason = conn.execute("SELECT unresolved_reason FROM derivation_lineage "
                              "WHERE object_id = 'f0'").fetchone()[0]
    assert reason.startswith(fidelity_cmd.RELEASED_PREFIX)


def test_release_quotes_waits_for_the_daemon_to_stop(store, monkeypatch):
    monkeypatch.setattr(fidelity_cmd, "_daemon_running", lambda: True)
    assert fidelity_cmd._release_quotes(store)[0] is False and len(_withheld(store)) == 3
