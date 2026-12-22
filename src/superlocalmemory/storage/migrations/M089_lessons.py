# Copyright (c) 2026 Varun Pratap Bhardwaj / Qualixar
# Licensed under AGPL-3.0-or-later - see LICENSE file
"""M089: lessons, what a person taught an agent about one kind of action (4.2.46).

``lessons`` holds one row per lesson and profile; the matching is ``core/lessons.py``.
``lesson_events`` records each time one spoke and what the agent did next: ids, app and
model, never the text of a call. Deleting a lesson deletes its events.

CHECKs hold invariants only (non-empty), never a list of states or actions, which SQLite
could not extend after release (W0-29).
"""

from __future__ import annotations

import sqlite3

NAME = "M089_lessons"
DB_TARGET = "memory"
#: Additive: new tables an older build never reads.
DOWNGRADE_FLOOR = 51

DDL = """
CREATE TABLE IF NOT EXISTS lessons (
    lesson_id  TEXT NOT NULL CHECK (length(lesson_id) > 0),
    profile_id TEXT NOT NULL CHECK (length(profile_id) > 0),
    project    TEXT NOT NULL DEFAULT '',
    action     TEXT NOT NULL CHECK (length(action) > 0),
    when_json  TEXT NOT NULL,
    unless_json TEXT NOT NULL,
    advice     TEXT NOT NULL CHECK (length(advice) > 0),
    because    TEXT NOT NULL DEFAULT '',
    style      TEXT NOT NULL CHECK (length(style) > 0),
    state      TEXT NOT NULL CHECK (length(state) > 0),
    source     TEXT NOT NULL CHECK (length(source) > 0),
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    PRIMARY KEY (profile_id, lesson_id)
);
CREATE INDEX IF NOT EXISTS idx_lessons_action ON lessons (profile_id, state, action);
CREATE TABLE IF NOT EXISTS lesson_events (
    event_id   INTEGER PRIMARY KEY,
    profile_id TEXT NOT NULL,
    lesson_id  TEXT NOT NULL,
    session_id TEXT NOT NULL,
    app        TEXT NOT NULL DEFAULT '',
    model      TEXT NOT NULL DEFAULT '',
    outcome    TEXT NOT NULL CHECK (length(outcome) > 0),
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    UNIQUE (profile_id, lesson_id, session_id)
);
CREATE TRIGGER IF NOT EXISTS trg_lesson_events_erased AFTER DELETE ON lessons
BEGIN DELETE FROM lesson_events WHERE profile_id = OLD.profile_id AND lesson_id = OLD.lesson_id; END
"""

_TRIGGER = DDL[DDL.index("CREATE TRIGGER"):].strip()
_TABLES = DDL[:DDL.index("CREATE TRIGGER")]


def apply(conn: sqlite3.Connection) -> None:
    for statement in _TABLES.split(";"):
        if statement.strip():
            conn.execute(statement)
    conn.execute(_TRIGGER)


def verify(conn: sqlite3.Connection) -> bool:
    names = {r[0] for r in conn.execute("SELECT name FROM sqlite_master")}
    return {"lessons", "lesson_events", "idx_lessons_action", "trg_lesson_events_erased"} <= names


def repair(conn: sqlite3.Connection) -> None:
    apply(conn)
