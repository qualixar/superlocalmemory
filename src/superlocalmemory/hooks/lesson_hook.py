# Copyright (c) 2026 Varun Pratap Bhardwaj / Qualixar
# Licensed under AGPL-3.0-or-later - see LICENSE file
"""Lessons at work: the second look before a tool runs, and what the person's message changes.

:func:`before_tool` is called by the cue hook on PreToolUse. A note added there reaches the
model alongside the tool's result, after the action has run, so a lesson returns the call
once instead, with the reason and the way through. The same call then passes. It is never a
permanent block, the person sees no approval, and any error lets the call through.

:func:`on_prompt` is called on each message of the person. It remembers which lessons they
just overruled by asking for the thing, and when a message reads like a lasting correction
it tells the agent how to save it. No model call; nothing leaves the machine.

State per conversation is one small private file: ids, times and hashes, never text.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import sqlite3
import time
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from superlocalmemory.core import lesson_store as store
from superlocalmemory.core import lessons as ls
from superlocalmemory.core.cue_triggers import Event

#: Second looks in one conversation, lessons in one second look, and for how many of the person's
#: messages a request keeps a lesson quiet (3: measured on 45 real sessions, 22 Dec 2026).
MAX_LOOKS, MAX_AT_ONCE, QUIET_MESSAGES = 3, 2, 3
KEEP_DAYS, MAX_TIMES, MAX_GRAMS = 2, 60, 1500
_GRAM = 4
BUSY_MS = 250


def mode(home: Path) -> bool | None:
    """True to speak, False to learn without speaking (``suggest``), None when lessons are off."""
    from superlocalmemory.core.feature_flags import FeatureFlags

    try:
        flags = FeatureFlags(home)
        state = "off" if flags.killed else flags.state("delivery.lessons").value
    except Exception:  # noqa: BLE001 - an unreadable flag is off
        return None
    return {"on": True, "shadow": False}.get(state)


def app_name() -> str:
    return (os.environ.get("SLM_HOST") or os.environ.get("SLM_AGENT_ID") or "")[:60]


# ---- the conversation's own small file ---------------------------------------------------

def _path(home: Path, session_id: str) -> Path:
    return home / "session_state" / f"lessons-{hashlib.sha256(session_id.encode()).hexdigest()[:16]}.json"


def _load(path: Path) -> dict[str, Any]:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        data = {}
    data = data if isinstance(data, dict) else {}
    shape = {"n": int, "asked": dict, "looked": dict, "times": dict, "said": list}
    return {k: data[k] if isinstance(data.get(k), t) else t() for k, t in shape.items()}


def _store(path: Path, state: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fresh = path.with_suffix(f".{os.getpid()}.tmp")
    fd = os.open(fresh, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        json.dump(state, f)
    os.replace(fresh, path)


def _sweep(folder: Path) -> None:
    cutoff = time.time() - KEEP_DAYS * 86400
    for old in folder.glob("lessons-*"):
        try:
            if old.stat().st_mtime < cutoff:
                old.unlink()
        except OSError:
            continue


# ---- before a tool runs ------------------------------------------------------------------

def _fingerprint(call: ls.Call, tool_input: Mapping[str, Any]) -> str:
    raw = json.dumps([call.tool, tool_input], sort_keys=True, default=str)
    return hashlib.sha256(raw.encode("utf-8", "replace")).hexdigest()[:16]


def _count(state: dict[str, Any], action: str, now: float) -> dict[int, int]:
    """This call added to the conversation's times for its action, and the count per window."""
    times = [t for t in state["times"].get(action, []) if isinstance(t, (int, float)) and now - t < 86400]
    times = [*times, now][-MAX_TIMES:]
    state["times"][action] = times
    return _Windows(times, now)


class _Windows(dict):
    """How many of ``times`` fell in the last N minutes, for any N a lesson names."""

    def __init__(self, times: list[float], now: float) -> None:
        super().__init__()
        self._times, self._now = times, now

    def get(self, minutes: int, default: int = 1) -> int:  # type: ignore[override]
        return sum(1 for t in self._times if self._now - t <= minutes * 60) or default

    def __bool__(self) -> bool:
        return True


def _outcomes(state: dict[str, Any], lessons: list[ls.Lesson], call: ls.Call, counts,
              mark: str) -> list[tuple[str, str]]:
    """What the agent did about a lesson it was shown: the first later call of that action tells."""
    out = []
    for x in lessons:
        shown = state["looked"].get(x.lesson_id)
        if not isinstance(shown, str) or shown == "done":
            continue
        ahead = shown == mark or ls.applies(x, call, counts)
        out.append((x.lesson_id, store.WENT_AHEAD if ahead else store.CHANGED))
        state["looked"][x.lesson_id] = "done"
    return out


def _quiet(state: Mapping[str, Any], lesson: ls.Lesson) -> bool:
    asked = state["asked"].get(lesson.lesson_id)
    return isinstance(asked, int) and state["n"] - asked < QUIET_MESSAGES


def decide(state: dict[str, Any], lessons: list[ls.Lesson], call: ls.Call, mark: str,
           now: float) -> tuple[list[ls.Lesson], list[tuple[str, str]]]:
    """(lessons to show now, outcomes of lessons shown before). Changes ``state``; pure otherwise."""
    counts = _count(state, call.action, now)
    events = _outcomes(state, lessons, call, counts, mark)
    if len({m for m in state["looked"]}) >= MAX_LOOKS:
        return [], events
    speak = [x for x in lessons if x.style == ls.SECOND_LOOK and x.lesson_id not in state["looked"]
             and not _quiet(state, x) and ls.applies(x, call, counts)][:MAX_AT_ONCE]
    for x in speak:
        state["looked"][x.lesson_id] = mark
    if speak:  # the call did not run
        state["times"][call.action] = state["times"][call.action][:-1]
    return speak, events


def before_tool(home: Path, db_path: Path, profile: str, event: Event, *, speak: bool = True,
                app: str = "", model: str = "", now: float | None = None) -> dict | None:
    """The PreToolUse answer that returns the call once, or None to let it run."""
    if event.post or not event.session_id:
        return None
    call = ls.call_from(event.tool_name, event.tool_input, event.cwd)
    conn = sqlite3.connect(f"{db_path.absolute().as_uri()}?mode=ro", uri=True, timeout=BUSY_MS / 1000)
    try:
        lessons = store.active_for(conn, profile, call.action, call.cwd)
    finally:
        conn.close()
    if not lessons:
        return None
    path = _path(home, event.session_id)
    state = _load(path)
    shown, events = decide(state, lessons, call, _fingerprint(call, event.tool_input), now or time.time())
    _store(path, state)
    events += [(x.lesson_id, store.SPOKE) for x in shown] if speak else []
    if events:
        _record(profile, event.session_id, events, app, model)
    if not shown or not speak:
        return None
    return {"hookSpecificOutput": {"hookEventName": "PreToolUse", "permissionDecision": "deny",
                                   "permissionDecisionReason": ls.second_look_text(shown)}}


def _record(profile: str, session: str, events: list[tuple[str, str]], app: str, model: str) -> None:
    """Handed to the daemon's single writer, spooled when it does not answer (4.2.8)."""
    from superlocalmemory.hooks import event_delivery as ed

    ed.deliver([ed.lesson_event(session_id=session, lesson_id=lid, outcome=outcome, profile_id=profile,
                                app=app, model=model) for lid, outcome in events], profile=profile)


# ---- when the person writes --------------------------------------------------------------

_PASTE = re.compile(r"(?s)<pasted_content\b[^>]*>(.*?)</pasted_content\b[^>]*>")
#: Wording that corrects an agent for good, not just for this task. English; other languages still
#: work through ``slm lessons add`` and the agent's own judgement.
_CORRECTS = re.compile(
    r"\bwhy (?:did|are|do|have|would) you\b|\bi (?:already |have )?(?:told|asked|said to) you\b|\b(?:never|always)\b"
    r"|\bfrom now on(?:wards)?\b|\bnext time\b|\bevery ?time\b|\bagain and again\b"
    r"|\bstop (?:using|doing|running|adding|asking)\b"
    r"|\b(?:do not|don['\u2019]t|you (?:should|must) (?:not|never|always)) \w+", re.I)
NUDGE = (
    "[SuperLocalMemory: the person may be correcting how you work. "
    "If this is meant to last beyond this task and it is "
    "about an action you take (a command, an edit, starting an agent, sending something), "
    "save it once with the remember "
    "tool: kind=\"rule\" and lesson={\"action\": \"...\", \"when\": [...], "
    "\"unless\": [words that would mean they asked for "
    "it], \"advice\": \"what to do instead\", \"because\": \"their exact words\"}. "
    "If it is only about this task, or about "
    "taste, do nothing. Do not mention this note.]")


def own_words(prompt: str) -> str:
    """The person's typing without what they pasted; a message that is only a paste counts as theirs."""
    rest = _PASTE.sub(" ", prompt).strip()
    return rest or " ".join(_PASTE.findall(prompt)).strip()


def _grams(text: str) -> list[str]:
    words = re.findall(r"\w+", text.lower())
    size = min(_GRAM, len(words))
    if size < 3:
        return []
    return [hashlib.sha256(" ".join(words[i:i + size]).encode()).hexdigest()[:12] for i in range(len(words) - size + 1)]


def said_by_person(home: Path, quote: str) -> bool:
    """Whether ``quote`` is in the person's own recent messages, checked by hashes only."""
    wanted = _grams(quote)
    if not wanted:
        return False
    cutoff = time.time() - KEEP_DAYS * 86400
    for path in (home / "session_state").glob("lessons-*.json"):
        try:
            if path.stat().st_mtime >= cutoff and set(wanted) <= set(_load(path)["said"]):
                return True
        except OSError:
            continue
    return False


def _first_to_see(home: Path, session_id: str, prompt: str) -> bool:
    """An app may run several prompt hooks at once for one message; one of them handles it."""
    folder = home / "session_state"
    folder.mkdir(parents=True, exist_ok=True)
    seed = f"{session_id}\0{prompt}\0{int(time.time() // 20)}"
    tag = hashlib.sha256(seed.encode("utf-8", "replace")).hexdigest()[:20]
    try:
        os.close(os.open(folder / f"lessons-seen-{tag}", os.O_CREAT | os.O_EXCL, 0o600))
    except FileExistsError:
        return False
    return True


def prompt_note(raw: str) -> str:
    """The prompt hooks' entry: ``raw`` is the hook's JSON. "" when there is nothing to say."""
    from superlocalmemory.hooks.event_delivery import active_profile
    from superlocalmemory.infra.data_root import canonical_data_root

    data = json.loads(raw) if raw.strip() else {}
    session, prompt = data.get("session_id"), data.get("prompt")
    if not (isinstance(session, str) and session.strip() and isinstance(prompt, str) and prompt.strip()):
        return ""
    home = canonical_data_root()
    if mode(home) is None or not _first_to_see(home, session, prompt):
        return ""
    return on_prompt(home, home / "memory.db", active_profile(), session.strip(), prompt)


def on_prompt(home: Path, db_path: Path, profile: str, session_id: str, prompt: str) -> str:
    """Note what the person asked for; return the line for the agent when they seem to correct it."""
    mine = own_words(prompt)
    if not session_id or not mine:
        return ""
    path = _path(home, session_id)
    state = _load(path)
    state["n"] += 1
    if db_path.is_file():
        conn = sqlite3.connect(f"{db_path.absolute().as_uri()}?mode=ro", uri=True, timeout=BUSY_MS / 1000)
        try:
            for x in store.with_unless(conn, profile):
                if ls.asked_for(mine, x.unless):
                    state["asked"][x.lesson_id] = state["n"]
        finally:
            conn.close()
    corrects = len(mine) <= 6000 and bool(_CORRECTS.search(mine))
    if corrects:
        state["said"] = [*state["said"], *_grams(mine)][-MAX_GRAMS:]
    _store(path, state)
    _sweep(path.parent)
    return NUDGE if corrects else ""
