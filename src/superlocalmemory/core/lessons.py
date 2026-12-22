# Copyright (c) 2026 Varun Pratap Bhardwaj / Qualixar
# Licensed under AGPL-3.0-or-later - see LICENSE file
"""Lessons: what a person taught an agent, tied to the action it is about.

A memory waits to be searched. A lesson speaks when its action comes up: "about to start
an agent with no model named: name one, because you said ...". This module is the pure
part: what a lesson is, which action a tool call is, and whether a lesson applies. No
database, no clock, no network.

* **An action, not a tool name.** Each app calls its tools differently, so tool and field
  names are mapped to a few actions here. A lesson learned in one app works in another.
* **Conditions are words, globs and counts.** No regular expression anywhere (no ReDoS),
  and every text is length-bounded, as in ``core/cue_triggers``.
* **The person's current words win.** :func:`asked_for` tells a request ("use the big
  model for this") from a complaint ("why are you using the big model"), and a lesson
  whose ``unless`` words were just asked for stays quiet.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from superlocalmemory.core.cue_triggers import MAX_STARS, path_matches

START_AGENT, RUN_COMMAND, EDIT_FILE, READ_FILE, WEB, SEND_MESSAGE = (
    "start_agent", "run_command", "edit_file", "read_file", "web", "send_message")
#: Tool names (lower case, without an ``mcp__server__`` prefix) of the supported apps.
_TOOLS: Mapping[str, frozenset[str]] = {
    START_AGENT: frozenset({"agent", "task", "spawn_agent", "start_agent", "invoke_subagent",
                            "delegate_task", "sessions_spawn", "stage_start"}),
    RUN_COMMAND: frozenset({"bash", "shell", "terminal", "run_command", "exec_command", "local_shell",
                            "run_in_terminal", "powershell", "execute_command"}),
    EDIT_FILE: frozenset({"edit", "write", "multiedit", "notebookedit", "apply_patch", "write_file",
                          "edit_file", "create_file", "write_to_file", "replace_file_content",
                          "str_replace_editor", "patch"}),
    READ_FILE: frozenset({"read", "read_file", "view_file", "view"}),
    WEB: frozenset({"websearch", "webfetch", "web_search", "web_fetch", "search_web", "read_url_content"}),
    SEND_MESSAGE: frozenset({"send_message", "sendmessage", "send_email", "reply", "post_message"}),
}
ACTIONS = tuple(_TOOLS)
#: The same field under the names different apps give it.
_FIELDS: Mapping[str, tuple[str, ...]] = {
    "model": ("model", "Model", "model_id"),
    "type": ("subagent_type", "agent_type", "engine", "TypeName", "agent"),
    "command": ("command", "CommandLine", "cmd", "script"),
    "path": ("file_path", "notebook_path", "path", "TargetFile", "AbsolutePath", "filename"),
    "text": ("prompt", "text", "message", "body", "content", "query"),
    "to": ("to", "recipient", "channel"),
    "url": ("url", "Url"),
}
FIELDS = tuple(_FIELDS)

MISSING, HAS, LACKS, PATH, COUNT = "missing", "has", "lacks", "path", "count"
SUGGESTED, ACTIVE, PAUSED, RETIRED = "suggested", "active", "paused", "retired"
STATES = (SUGGESTED, ACTIVE, PAUSED, RETIRED)
SECOND_LOOK, NOTE = "second_look", "note"
STYLES = (SECOND_LOOK, NOTE)

#: Bounds on what a lesson may hold and what it is tried on (routing-only).
MAX_CONDITIONS, MAX_WORDS, MAX_WORD, MAX_ADVICE, MAX_BECAUSE = 4, 12, 80, 300, 300
MAX_FIELD_TEXT, MAX_PROMPT = 8000, 8000
MAX_COUNT, MAX_MINUTES = 50, 24 * 60
_TOOL = re.compile(r"^[A-Za-z0-9_.\-]{1,120}$")


class LessonError(ValueError):
    """A lesson that cannot be stored; the message says what to change."""


@dataclass(frozen=True, slots=True)
class Condition:
    op: str
    field: str = ""
    words: tuple[str, ...] = ()
    n: int = 0
    minutes: int = 0

    def as_dict(self) -> dict[str, Any]:
        if self.op == COUNT:
            return {"op": COUNT, "n": self.n, "minutes": self.minutes}
        if self.op == MISSING:
            return {"op": MISSING, "field": self.field}
        out: dict[str, Any] = {"op": self.op, "words": list(self.words)}
        return out if self.op == PATH else {**out, "field": self.field}


@dataclass(frozen=True, slots=True)
class Lesson:
    action: str
    advice: str
    when: tuple[Condition, ...] = ()
    unless: tuple[str, ...] = ()
    because: str = ""
    project: str = ""
    style: str = SECOND_LOOK
    state: str = SUGGESTED
    lesson_id: str = ""


@dataclass(frozen=True, slots=True)
class Call:
    """One tool call, in SLM's words."""

    action: str
    tool: str
    fields: Mapping[str, str] = field(default_factory=dict)
    cwd: str = ""


def tool_action(tool_name: str) -> str:
    """The action a tool performs, or ``tool:<name>`` for one SLM has no word for."""
    name = tool_name.rsplit("__", 1)[-1].strip().lower()
    return next((a for a, names in _TOOLS.items() if name in names), f"tool:{name}")


def _text(value: object) -> str:
    if isinstance(value, str):
        return value[:MAX_FIELD_TEXT]
    if isinstance(value, (list, tuple)) and all(isinstance(v, str) for v in value):
        return " ".join(value)[:MAX_FIELD_TEXT]  # Codex sends a command as a list
    return ""


def call_from(tool_name: str, tool_input: Mapping[str, Any], cwd: str = "") -> Call:
    found = {name: next((t for k in keys if (t := _text(tool_input.get(k)).strip())), "")
             for name, keys in _FIELDS.items()}
    return Call(tool_action(tool_name), tool_name, {k: v for k, v in found.items() if v}, cwd)


# ---- checking what a caller asks to store ----------------------------------------------

def _words(raw: object, what: str) -> tuple[str, ...]:
    items = [raw] if isinstance(raw, str) else raw
    if not isinstance(items, (list, tuple)) or not all(isinstance(w, str) for w in items):
        raise LessonError(f"{what} must be a list of words or phrases")
    words = tuple(dict.fromkeys(w.strip() for w in items if w.strip()))
    if len(words) > MAX_WORDS or any(len(w) > MAX_WORD for w in words):
        raise LessonError(f"{what}: at most {MAX_WORDS} entries of {MAX_WORD} characters")
    return words


def _number(raw: object, high: int, what: str) -> int:
    if isinstance(raw, bool) or not isinstance(raw, int) or not 1 <= raw <= high:
        raise LessonError(f"{what} must be a whole number from 1 to {high}")
    return raw


def parse_condition(raw: object) -> Condition:
    if not isinstance(raw, Mapping):
        raise LessonError("a condition is an object with an 'op'")
    op = raw.get("op")
    if op == COUNT:
        n = _number(raw.get("n"), MAX_COUNT, "count n")
        return Condition(COUNT, n=n, minutes=_number(raw.get("minutes"), MAX_MINUTES, "count minutes"))
    if op == PATH:
        words = _words(raw.get("words"), "path")
        if not words or any(w.count("*") > MAX_STARS for w in words):
            raise LessonError(f"a path condition needs globs with at most {MAX_STARS} '*'")
        return Condition(PATH, words=words)
    if op not in (MISSING, HAS, LACKS):
        raise LessonError("condition op must be missing, has, lacks, path or count")
    name = raw.get("field")
    if name not in _FIELDS:
        raise LessonError(f"condition field must be one of: {', '.join(FIELDS)}")
    if op == MISSING:
        return Condition(MISSING, name)
    words = _words(raw.get("words"), f"'{op}' words")
    if not words:
        raise LessonError(f"a '{op}' condition needs at least one word")
    return Condition(op, name, words)


def _action(raw: object) -> str:
    action = str(raw or "").strip()
    if action in _TOOLS:
        return action
    prefix, _, name = action.partition(":")
    if prefix == "tool" and _TOOL.match(name):
        return tool_action(name)  # tool:Bash is run_command
    raise LessonError(f"action must be one of {', '.join(ACTIONS)}, or tool:<name>")


def _sentence(raw: object, cap: int, what: str, *, needed: bool) -> str:
    text = re.sub(r"\s+", " ", raw).strip() if isinstance(raw, str) else ""
    if needed and not text:
        raise LessonError(f"a lesson needs {what}")
    if len(text) > cap:
        raise LessonError(f"{what}: at most {cap} characters")
    return text


def parse_lesson(raw: object) -> Lesson:
    """A checked lesson. Its state is never read from ``raw``: the store decides it."""
    if not isinstance(raw, Mapping):
        raise LessonError("a lesson is an object with 'action' and 'advice'")
    when = raw.get("when") or ()
    if not isinstance(when, (list, tuple)) or len(when) > MAX_CONDITIONS:
        raise LessonError(f"'when' is a list of at most {MAX_CONDITIONS} conditions")
    style = raw.get("style") or SECOND_LOOK
    if style not in STYLES:
        raise LessonError("style must be second_look or note")
    action, conditions = _action(raw.get("action")), tuple(parse_condition(c) for c in when)
    if not conditions and action in _TOOLS:
        raise LessonError("say when it applies: every command or edit is too much for one lesson")
    return Lesson(action, _sentence(raw.get("advice"), MAX_ADVICE, "advice", needed=True), conditions,
                  _words(raw.get("unless") or (), "unless"),
                  _sentence(raw.get("because"), MAX_BECAUSE, "because", needed=False),
                  _sentence(raw.get("project"), 500, "project", needed=False), style)


def lesson_key(lesson: Lesson) -> str:
    """The same trigger in the same place is the same lesson, however it is worded."""
    when = sorted(json.dumps(c.as_dict(), sort_keys=True).lower() for c in lesson.when)
    raw = json.dumps([lesson.action, when, lesson.project.lower()])
    return hashlib.sha256(raw.encode()).hexdigest()[:20]


# ---- does it apply ---------------------------------------------------------------------

def _holds(c: Condition, call: Call, recent: int) -> bool:
    if c.op == COUNT:
        return recent >= c.n
    if c.op == PATH:
        path = call.fields.get("path", "")
        return bool(path) and any(path_matches(g, path, call.cwd) for g in c.words)
    value = call.fields.get(c.field, "").lower()
    if c.op == MISSING:
        return not value
    found = any(w.lower() in value for w in c.words)
    return found if c.op == HAS else not found


def applies(lesson: Lesson, call: Call, counts: Mapping[int, int] | None = None) -> bool:
    """``counts``: how many calls of this action, this one included, fell in the last N minutes."""
    if lesson.action != call.action:
        return False
    return all(_holds(c, call, (counts or {}).get(c.minutes, 1)) for c in lesson.when)


_SENTENCE = re.compile(r"[.!?\n;]+")
#: Before the word in the same sentence, these turn a mention into a complaint or a ban.
_AGAINST = re.compile(
    r"\b(?:not|never|no|stop|without|avoid|why|instead of|rather than|except|cannot)\b|n['\u2019]t\b", re.I)
#: "no, use X" and "not only X" ask for X all the same.
_NOT_AGAINST = re.compile(r"^\s*no\b\s*,|\bnot (?:only|just)\b|\bno problem\b", re.I)


def asked_for(prompt: str, words: Iterable[str]) -> bool:
    """Whether the person's message asks for one of ``words``, rather than forbidding it."""
    wanted = [w.lower() for w in words if w]
    for sentence in _SENTENCE.split(prompt[:MAX_PROMPT]):
        low = sentence.lower()
        for word in wanted:
            m = re.search(rf"(?<!\w){re.escape(word)}(?!\w)", low)
            if m and not _AGAINST.search(_NOT_AGAINST.sub(" ", low[:m.start()])):
                return True
    return False


def second_look_text(lessons: Sequence[Lesson]) -> str:
    """What the agent reads when its call comes back once. It names the way through."""
    lines = []
    for lesson in lessons:
        said = f' (they said: "{lesson.because}")' if lesson.because else ""
        lines.append(f"- {lesson.advice}{said}")
    return ("SuperLocalMemory: one second look before this step. The person taught this earlier:\n"
            + "\n".join(lines)
            + "\nThis step has not run. Change it if the lesson applies. If the person asked for it as it is, "
              "make the same call again and it will go through. Do not ask them about this message.")
