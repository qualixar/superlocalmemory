# Copyright (c) 2026 Varun Pratap Bhardwaj / Qualixar
# Licensed under AGPL-3.0-or-later - see LICENSE file
"""Where lessons are kept (M089): save, read, change state, and what happened after each one.

Every function takes an open connection and one profile; nothing here reads another
profile's lessons. A store without the tables (an older build) reads as empty.
"""

from __future__ import annotations

import json
import os
import sqlite3
from collections.abc import Sequence
from dataclasses import asdict, replace
from datetime import UTC, datetime
from typing import Any

from superlocalmemory.core import lessons as ls

#: More would mean an agent is stopped all day; the oldest have to be reviewed first.
MAX_ACTIVE = 100
#: After this many times in a row where the agent went ahead anyway, the person is asked
#: whether the lesson still holds. It keeps speaking until they answer.
IGNORED_LIMIT = 3
SPOKE, CHANGED, WENT_AHEAD = "spoke", "changed", "went_ahead"
PERSON, AGENT, RULE, IMPORTED = "person", "agent", "rule", "import"

_COLS = "lesson_id, project, action, when_json, unless_json, advice, because, style, state"


def _now() -> str:
    return datetime.now(UTC).isoformat()


def _lesson(row: Sequence[Any]) -> ls.Lesson:
    lid, project, action, when, unless, advice, because, style, state = row
    return ls.Lesson(action, advice, tuple(ls.parse_condition(c) for c in json.loads(when)),
                     tuple(json.loads(unless)), because, project, style, state, lid)


def _read(conn: sqlite3.Connection, where: str, args: tuple) -> list[ls.Lesson]:
    try:
        rows = conn.execute(f"SELECT {_COLS} FROM lessons WHERE {where} ORDER BY created_at, lesson_id",  # noqa: S608
                            args).fetchall()
    except sqlite3.OperationalError:  # a store before M089
        return []
    out = []
    for row in rows:
        try:
            out.append(_lesson(row))
        except (ValueError, TypeError):  # a row a newer build wrote: skip it, keep the rest
            continue
    return out


def _in_project(project: str, cwd: str) -> bool:
    if not project:
        return True
    root = os.path.normpath(os.path.expanduser(project))
    here = os.path.normpath(cwd) if cwd else ""
    return here == root or here.startswith(root.rstrip(os.sep) + os.sep)


def active_for(conn: sqlite3.Connection, profile_id: str, action: str, cwd: str) -> list[ls.Lesson]:
    found = _read(conn, "profile_id = ? AND state = ? AND action = ?", (profile_id, ls.ACTIVE, action))
    return [x for x in found if _in_project(x.project, cwd)]


def with_unless(conn: sqlite3.Connection, profile_id: str) -> list[ls.Lesson]:
    """The active lessons a person's words can silence."""
    return [x for x in _read(conn, "profile_id = ? AND state = ?", (profile_id, ls.ACTIVE)) if x.unless]


def list_all(conn: sqlite3.Connection, profile_id: str) -> list[ls.Lesson]:
    return _read(conn, "profile_id = ?", (profile_id,))


def save(conn: sqlite3.Connection, profile_id: str, lesson: ls.Lesson, *, source: str,
         confirmed: bool) -> ls.Lesson:
    """Store or reword a lesson. Only ``confirmed`` (the person accepted it, or their own words were
    found) makes one active; an unconfirmed save never changes a lesson that is already there."""
    lid, now = ls.lesson_key(lesson), _now()
    old = conn.execute("SELECT state FROM lessons WHERE profile_id = ? AND lesson_id = ?", (profile_id, lid)).fetchone()
    if old and not confirmed:
        return next(x for x in list_all(conn, profile_id) if x.lesson_id == lid)
    state = ls.ACTIVE if confirmed else ls.SUGGESTED
    if confirmed and (not old or old[0] != ls.ACTIVE):
        _check_room(conn, profile_id)
    done = replace(lesson, lesson_id=lid, state=state)
    conn.execute(
        "INSERT INTO lessons (lesson_id, profile_id, project, action, when_json, unless_json, advice, because, style,"
        " state, source, created_at, updated_at) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)"
        " ON CONFLICT (profile_id, lesson_id) DO UPDATE SET unless_json = excluded.unless_json,"
        " advice = excluded.advice, because = excluded.because, style = excluded.style, state = excluded.state,"
        " source = excluded.source, updated_at = excluded.updated_at",
        (lid, profile_id, done.project, done.action, json.dumps([c.as_dict() for c in done.when]),
         json.dumps(list(done.unless)), done.advice, done.because, done.style, state, source, now, now))
    return done


def _check_room(conn: sqlite3.Connection, profile_id: str) -> None:
    n = conn.execute("SELECT count(*) FROM lessons WHERE profile_id = ? AND state = ?",
                     (profile_id, ls.ACTIVE)).fetchone()[0]
    if n >= MAX_ACTIVE:
        raise ls.LessonError(f"{MAX_ACTIVE} lessons are active; pause or delete one first")


def set_state(conn: sqlite3.Connection, profile_id: str, lesson_id: str, state: str) -> bool:
    if state not in ls.STATES:
        raise ls.LessonError(f"state must be one of {', '.join(ls.STATES)}")
    if state == ls.ACTIVE:
        _check_room(conn, profile_id)
        # its past is settled by the person who switched it on again
        conn.execute("UPDATE lesson_events SET outcome = 'reviewed' WHERE profile_id = ? AND lesson_id = ?"
                     " AND outcome = ?", (profile_id, lesson_id, WENT_AHEAD))
    done = conn.execute("UPDATE lessons SET state = ?, updated_at = ? WHERE profile_id = ? AND lesson_id = ?",
                        (state, _now(), profile_id, lesson_id))
    return done.rowcount == 1


def delete(conn: sqlite3.Connection, profile_id: str, lesson_id: str) -> bool:
    return conn.execute("DELETE FROM lessons WHERE profile_id = ? AND lesson_id = ?",
                        (profile_id, lesson_id)).rowcount == 1


def record(conn: sqlite3.Connection, profile_id: str, lesson_id: str, session_id: str, outcome: str,
           *, app: str = "", model: str = "") -> None:
    """One row per lesson and conversation; the outcome of its second look replaces ``spoke``."""
    now = _now()
    conn.execute(
        "INSERT INTO lesson_events (profile_id, lesson_id, session_id, app, model, outcome, created_at, updated_at)"
        " SELECT ?,?,?,?,?,?,?,? WHERE EXISTS (SELECT 1 FROM lessons WHERE profile_id = ? AND lesson_id = ?)"
        " ON CONFLICT (profile_id, lesson_id, session_id)"
        " DO UPDATE SET outcome = excluded.outcome, updated_at = excluded.updated_at",
        (profile_id, lesson_id, session_id, app[:60], model[:80], outcome, now, now, profile_id, lesson_id))


def _needs_review(conn: sqlite3.Connection, profile_id: str, lesson_id: str) -> bool:
    """Whether agents went ahead the last few times. That is a question for the person and never an
    answer: an agent that ignores a lesson does not get to switch it off."""
    last = conn.execute("SELECT outcome FROM lesson_events WHERE profile_id = ? AND lesson_id = ? AND outcome != ?"
                        " ORDER BY updated_at DESC, event_id DESC LIMIT ?",
                        (profile_id, lesson_id, SPOKE, IGNORED_LIMIT)).fetchall()
    return len(last) == IGNORED_LIMIT and all(o == WENT_AHEAD for (o,) in last)


def report(conn: sqlite3.Connection, profile_id: str) -> list[dict[str, Any]]:
    """Each lesson with how often it spoke, how often the agent changed course, and by model."""
    try:
        rows = conn.execute("SELECT lesson_id, model, outcome, count(*) FROM lesson_events WHERE profile_id = ?"
                            " GROUP BY 1, 2, 3", (profile_id,)).fetchall()
    except sqlite3.OperationalError:
        rows = []
    out = []
    for x in list_all(conn, profile_id):
        mine = [r for r in rows if r[0] == x.lesson_id]
        total = lambda o: sum(r[3] for r in mine if r[2] == o)  # noqa: E731
        models: dict[str, int] = {}
        for _, model, _, n in mine:
            if model:
                models[model] = models.get(model, 0) + n
        out.append({**asdict(x), "when": [c.as_dict() for c in x.when], "spoke": sum(r[3] for r in mine),
                    "changed": total(CHANGED), "went_ahead": total(WENT_AHEAD), "models": models,
                    "needs_review": bool(mine) and _needs_review(conn, profile_id, x.lesson_id)})
    return out
