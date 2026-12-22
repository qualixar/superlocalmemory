# Copyright (c) 2026 Varun Pratap Bhardwaj / Qualixar
# Licensed under AGPL-3.0-or-later - see LICENSE file
"""``slm lessons``: what a person taught their agents, in their own hands (4.2.46).

    slm lessons                       every lesson, what it did, and which wait for you
    slm lessons add "Name a model" --action start_agent --missing model --because "..."
    slm lessons accept|pause|delete ID
    slm lessons rules                 rules already saved that could become lessons
    slm lessons on|suggest|off        speak, learn silently, or neither

An id may be shortened to its first characters.
"""

from __future__ import annotations

import os
import re
import sys
from argparse import SUPPRESS, ArgumentParser, Namespace
from typing import Any, NoReturn

from superlocalmemory.core import lessons as ls

_BASE = "/api/v3/lessons"
_STATES = {"accept": ls.ACTIVE, "pause": ls.PAUSED}
_MODES = {"on": "on", "suggest": "shadow", "off": "off"}
RULES_SHOWN = 30


def register_lesson_parsers(sub: Any) -> None:
    p = sub.add_parser("lessons", help="What you taught your agents about their actions")
    _common(p, json=False, profile="")
    act = p.add_subparsers(dest="lessons_action")

    def command(name: str, text: str) -> ArgumentParser:
        """Both options work before and after the command's name."""
        return _common(act.add_parser(name, help=text), json=SUPPRESS, profile=SUPPRESS)

    command("list", "every lesson and what it did")
    add = command("add", "teach one yourself")
    add.add_argument("advice", help="what the agent should do instead")
    add.add_argument("--action", required=True, help=f"{', '.join(ls.ACTIONS)}, or tool:<name>")
    add.add_argument("--missing", action="append", default=[], metavar="FIELD")
    add.add_argument("--has", action="append", default=[], metavar="FIELD=WORD,WORD")
    add.add_argument("--lacks", action="append", default=[], metavar="FIELD=WORD,WORD")
    add.add_argument("--path", action="append", default=[], metavar="GLOB")
    add.add_argument("--count", metavar="N/MINUTES", help="3/30: the third one within 30 minutes")
    add.add_argument("--unless", default="", metavar="WORD,WORD", help="quiet when you just asked for one of these")
    add.add_argument("--because", default="", help="your own words")
    add.add_argument("--project", default="", help="only in this folder")
    add.add_argument("--note", action="store_true", help="only a note afterwards, no second look")
    for name, text in (("accept", "let it speak"), ("pause", "keep it, silent"),
                       ("delete", "remove it and its counts")):
        command(name, text).add_argument("lesson_id")
    command("rules", "saved rules that could become lessons")
    for name, text in (("on", "remind agents"), ("suggest", "learn, never speak"), ("off", "neither")):
        command(name, text)


def _common(p: ArgumentParser, *, json: Any, profile: Any) -> ArgumentParser:
    p.add_argument("--json", action="store_true", default=json, help="machine-readable output")
    p.add_argument("--profile", default=profile, help="another profile than the active one")
    return p


def _fail(message: str) -> NoReturn:
    print(message, file=sys.stderr)
    sys.exit(1)


def _ask(method: str, path: str, body: dict | None = None) -> dict:
    from superlocalmemory.cli.daemon import (
        DaemonConflict,
        DaemonNotFound,
        DaemonUnprocessable,
        daemon_request,
    )

    try:
        out = daemon_request(method, _BASE + path, body, preserve_conflict=True, preserve_not_found=True,
                             preserve_unprocessable=True)
    except DaemonConflict as exc:
        _fail(exc.detail)
    except (DaemonNotFound, DaemonUnprocessable) as exc:
        _fail(exc.message)
    if out is None:
        _fail("The SLM daemon is not running. Start it with: slm serve")
    return out


def _split(raw: str) -> list[str]:
    return [w.strip() for w in raw.split(",") if w.strip()]


def from_args(args: Namespace) -> dict[str, Any]:
    """The lesson the options describe; the daemon and :func:`parse_lesson` check it."""
    when: list[dict[str, Any]] = [{"op": ls.MISSING, "field": f} for f in args.missing]
    for op, given in ((ls.HAS, args.has), (ls.LACKS, args.lacks)):
        for item in given:
            name, _, words = item.partition("=")
            when.append({"op": op, "field": name.strip(), "words": _split(words)})
    if args.path:
        when.append({"op": ls.PATH, "words": args.path})
    if args.count:
        n, _, minutes = args.count.partition("/")
        if not (n.isdigit() and minutes.isdigit()):
            raise ls.LessonError("--count is N/MINUTES, for example 3/30")
        when.append({"op": ls.COUNT, "n": int(n), "minutes": int(minutes)})
    project = os.path.abspath(os.path.expanduser(args.project)) if args.project else ""
    return {"action": args.action, "advice": args.advice, "when": when, "unless": _split(args.unless),
            "because": args.because, "project": project,
            "style": ls.NOTE if args.note else ls.SECOND_LOOK}


def describe(lesson: dict[str, Any]) -> str:
    parts = []
    for c in lesson["when"]:
        if c["op"] == ls.MISSING:
            parts.append(f"no {c['field']} named")
        elif c["op"] == ls.COUNT:
            parts.append(f"{c['n']} within {c['minutes']} minutes")
        elif c["op"] == ls.PATH:
            parts.append("file " + " or ".join(c["words"]))
        else:
            parts.append(f"{c['field']} {'has' if c['op'] == ls.HAS else 'has none of'} " + " or ".join(c["words"]))
    return lesson["action"].replace("_", " ") + (f", {' and '.join(parts)}" if parts else "")


def _show(rows: list[dict[str, Any]]) -> str:
    if not rows:
        return ("No lessons yet. When you correct an agent about something it does, it can save one. Or teach one:\n"
                '  slm lessons add "Name a model for every agent" --action start_agent --missing model')
    out = []
    for r in sorted(rows, key=lambda r: (r["state"] != ls.SUGGESTED, not r["needs_review"], r["state"])):
        out.append(f"{r['lesson_id'][:8]}  {r['state']:9}  {r['advice']}")
        out.append(f"          when: {describe(r)}" + (f"  (in {r['project']})" if r["project"] else ""))
        if r["because"]:
            out.append(f'          you said: "{r["because"]}"')
        if r["spoke"]:
            out.append(f"          spoke {r['spoke']}, changed course {r['changed']}, went ahead {r['went_ahead']}")
        if r["needs_review"]:
            out.append("          Agents went ahead the last few times. Still wanted? Pause or delete it if not.")
        if r["state"] == ls.SUGGESTED:
            out.append(f"          Waits for you: slm lessons accept {r['lesson_id'][:8]}")
    return "\n".join(out)


def _full_id(rows: list[dict[str, Any]], given: str) -> str:
    hits = [r["lesson_id"] for r in rows if r["lesson_id"].startswith(given.lower())]
    if len(hits) != 1:
        _fail(f"No single lesson starts with {given!r}. See: slm lessons")
    return hits[0]


#: Words that show a saved rule is about something an agent does.
_ABOUT_ACTIONS = re.compile(
    r"\b(agents?|subagents?|model|command|run|delete|rm|push|commit|branch|deploy|publish|post|send|install|"
    r"edit|file|folder|config|token|limit|parallel|restart|kill)\b", re.I)
_RULES = """SELECT memory_id, content, created_at FROM atomic_facts
 WHERE profile_id = ? AND memory_kind = 'rule' AND memory_kind_source IN ('caller', 'user')
   AND lifecycle IN ('active', 'warm') ORDER BY created_at DESC LIMIT 4000"""


def candidate_rules(conn: Any, profile_id: str, limit: int = RULES_SHOWN) -> list[dict[str, str]]:
    """Confirmed rules about actions, one per memory, newest first. Nothing is changed."""
    best: dict[str, tuple[str, str]] = {}
    for mid, content, at in conn.execute(_RULES, (profile_id,)):
        if _ABOUT_ACTIONS.search(content or "") and len(content) > len(best.get(mid, ("",))[0]):
            best[mid] = (content, at)
    return [{"rule": " ".join(c.split())[:600], "saved": at[:10]} for c, at in best.values()][:limit]


def _rules(profile: str) -> list[dict[str, str]]:
    import sqlite3

    from superlocalmemory.hooks.event_delivery import active_profile
    from superlocalmemory.infra.data_root import canonical_data_root
    from superlocalmemory.truth.invariants import open_read_only

    conn = open_read_only(str(canonical_data_root() / "memory.db"))
    try:
        return candidate_rules(conn, profile or active_profile())
    except sqlite3.OperationalError:
        return []
    finally:
        conn.close()


def _set_mode(name: str) -> str:
    from superlocalmemory.core.feature_flags import FlagState, write_flag
    from superlocalmemory.infra.data_root import canonical_data_root

    write_flag(canonical_data_root(), "delivery.lessons", FlagState(_MODES[name]))
    return {"on": "Lessons are on: agents get one second look before they repeat something you corrected.",
            "suggest": "Lessons are saved and counted, and never speak.",
            "off": "Lessons are off. The ones you have are kept."}[name]


def _do(args: Namespace) -> tuple[dict[str, Any], str]:
    action, who = args.lessons_action or "list", args.profile
    if action in _MODES:
        return {"mode": action}, _set_mode(action)
    if action == "rules":
        rows = _rules(who)
        text = "\n".join(f"- {r['rule']}  [{r['saved']}]" for r in rows) or "No saved rules about actions."
        ask = "Ask your agent to turn the ones you still want into lessons; each waits for your yes."
        return {"rules": rows}, f"{text}\n\n{ask}"
    named = {"profile_id": who} if who else {}
    if action == "add":
        lesson = from_args(args)
        ls.parse_lesson(lesson)
        done = _ask("POST", "", {"lesson": lesson, "accept": True, **named})
        return done, f"Saved {done['lesson_id'][:8]}: {describe(lesson)}. {lesson['advice']}"
    query = f"?profile_id={who}" if who else ""
    rows = _ask("GET", query)["lessons"]
    if action == "list":
        return {"lessons": rows, "count": len(rows)}, _show(rows)
    lid = _full_id(rows, args.lesson_id)
    if action == "delete":
        return _ask("DELETE", f"/{lid}{query}"), f"Deleted {lid[:8]}."
    done = _ask("PATCH", f"/{lid}", {"state": _STATES[action], **named})
    return done, f"{lid[:8]} is {done['state']}."


def run(args: Namespace) -> None:
    try:
        data, text = _do(args)
    except ls.LessonError as exc:
        _fail(str(exc))
    if args.json:
        from superlocalmemory.cli.json_output import json_print

        json_print("lessons", data=data)
    else:
        print(text)
