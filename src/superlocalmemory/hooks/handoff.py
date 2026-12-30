# Copyright (c) 2026 Varun Pratap Bhardwaj / Qualixar
# Licensed under AGPL-3.0-or-later - see LICENSE file
"""Where the last session here stopped, for the next one to open with (4.2.47).

A new session used to open with no word of the one before it. The session-end memory is
saved once per session, and Stop runs after every reply, so it held the first reply's state
(often only a date); and the start then dropped it, because a start carries no prompt to
judge relevance by. A handoff is chosen by place, not by relevance: the project it was in.

One small file per project and profile holds the last ``SESSIONS_MAX`` sessions: what the
person asked, how the last reply ended, the branch, commits and files. Each message and each
reply rewrites that session's entry. Every app with SLM hooks writes and reads the same
file, so work left in one app is picked up in another.

Local only: owner-only files under the data folder, secrets redacted, gone after
``KEEP_DAYS``. ``auto_capture.capture_session_summary`` off means nothing is written.
Never raises: a hook must not fail over its own notes.
"""

from __future__ import annotations

import hashlib
import json
import os
import time
from collections.abc import Mapping
from pathlib import Path

SESSIONS_MAX = 3
KEEP_DAYS = 30
#: The person's messages kept for one session: the first, then the newest ones.
ASKED_MAX = 2
ASKED_CHARS = 200
ENDED_CHARS = 360
#: Read from the end of a transcript when the host sends no reply text.
TAIL_BYTES = 262_144
GIT_TIMEOUT_S = 0.8

_APPS = {"antigravity": "Antigravity", "codex": "Codex", "muse": "Muse",
         "claude-code": "Claude Code", "grok": "Grok", "copilot": "Copilot"}
_HOMES = ((".claude", "claude-code"), (".codex", "codex"), (".gemini", "antigravity"), (".muse", "muse"),
          (".grok", "grok"), (".copilot", "copilot"))
_wall = time.time  # swapped by tests


# ---- where -----------------------------------------------------------------

def project_root(folder: str) -> str:
    """The repository a folder is in (a worktree's is its main checkout), else the folder
    itself. "" for home and the filesystem root: they are no project."""
    try:
        here = Path(folder).expanduser().resolve()
        home = Path.home().resolve()
    except (OSError, RuntimeError, ValueError):
        return ""
    if not folder or here == home or here == here.parent:
        return ""
    for at in (here, *here.parents):
        if at == home or at == at.parent:
            break
        git = at / ".git"
        if git.is_file():
            try:
                target = git.read_text(encoding="utf-8").partition("gitdir:")[2].strip()
            except (OSError, UnicodeError):
                return str(at)
            main, found, _ = target.partition(f"{os.sep}.git{os.sep}worktrees{os.sep}")
            return main if found and os.path.isabs(main) else str(at)
        if git.is_dir():
            return str(at)
    return str(here)


def _folder(profile: str) -> Path:
    from superlocalmemory.infra.data_root import canonical_data_root

    name = hashlib.sha256(profile.encode("utf-8")).hexdigest()[:16]
    return canonical_data_root() / "session_state" / "handoff" / name


def _file(profile: str, root: str) -> Path:
    return _folder(profile) / (hashlib.sha256(root.encode("utf-8")).hexdigest()[:24] + ".json")


def _profile() -> str:
    from superlocalmemory.hooks.event_delivery import active_profile

    return active_profile()


def clear() -> None:
    """Remove every handoff: after an erasure no copy of the erased words may stay here."""
    import shutil

    shutil.rmtree(_folder("").parent, ignore_errors=True)


# ---- the file --------------------------------------------------------------

def _read(path: Path) -> list[dict]:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []
    rows = data.get("sessions") if isinstance(data, dict) else None
    oldest = _wall() - KEEP_DAYS * 86400
    return [r for r in rows or [] if isinstance(r, dict) and isinstance(r.get("at"), (int, float))
            and r["at"] >= oldest]


def _write(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    for old in path.parent.iterdir():
        try:
            if _wall() - old.stat().st_mtime > KEEP_DAYS * 86400:
                old.unlink()
        except OSError:
            continue
    tmp = path.with_name(f"{path.name}.tmp{os.getpid()}")
    fd = os.open(tmp, os.O_CREAT | os.O_TRUNC | os.O_WRONLY, 0o600)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as out:
            json.dump({"sessions": rows[:SESSIONS_MAX]}, out, ensure_ascii=False)
        os.replace(tmp, path)
    except OSError:
        tmp.unlink(missing_ok=True)
        raise


def _update(payload: Mapping, folder: str, change) -> None:
    session = payload.get("session_id")
    root = project_root(folder)
    if not isinstance(session, str) or not session.strip() or not root or not _wanted():
        return
    path = _file(_profile(), root)
    rows = _read(path)
    mine = next((r for r in rows if r.get("id") == session), {"id": session})
    changed = change(dict(mine))
    if changed is None:
        return
    changed.update(at=_wall(), app=_app(payload))
    _write(path, [changed, *(r for r in rows if r.get("id") != session)])


def _wanted() -> bool:
    from superlocalmemory.hooks import rules_engine

    return rules_engine.load().captures_session_summary()


def _app(payload: Mapping) -> str:
    """The app's name: what its adapter says, else whose transcript this is."""
    named = os.environ.get("SLM_CLIENT", "")
    if named:
        return _APPS.get(named, named[:40])
    parts = Path(str(payload.get("transcript_path") or "")).parts
    return next((_APPS[app] for folder, app in _HOMES if folder in parts), "agent")


# ---- writing ---------------------------------------------------------------

def _hide_personal() -> bool:
    from superlocalmemory.core.config import SLMConfig
    from superlocalmemory.core.derived_cache_policy import redaction_enabled

    return redaction_enabled(SLMConfig.load())


def _clean(text: object, limit: int, *, tail: bool = False) -> str:
    from superlocalmemory.core.security_primitives import redact_secrets

    words = " ".join(str(text or "").split())
    if not words:
        return ""
    words = redact_secrets(words, aggression="high")
    if _hide_personal():
        from superlocalmemory.core.pii import redact_pii_text

        words = redact_pii_text(words)
    if len(words) <= limit:
        return words
    if tail:
        return "…" + words[-limit:].partition(" ")[2]
    return words[:limit].rpartition(" ")[0] + "…"


def note_prompt(payload: Mapping, folder: str) -> None:
    """The person sent a message. Acknowledgements and the host's own notices are not asks."""
    try:
        from superlocalmemory.core.need_gate import rule
        from superlocalmemory.core.relevance import clean_query

        raw = payload.get("prompt")
        if not isinstance(raw, str) or raw.lstrip().startswith("<") or rule(raw) is not None:
            return
        asked = _clean(clean_query(raw), ASKED_CHARS)
        if not asked:
            return

        def add(row: dict) -> dict | None:
            have = [a for a in row.get("asked") or [] if a != asked]
            row["asked"] = [*have[:1], *[*have[1:], asked][-(ASKED_MAX - 1):]]
            return row

        _update(payload, folder, add)
    except Exception:  # noqa: BLE001 - a note never fails the hook
        return


def _git(root: str, *args: str) -> str:
    import subprocess

    try:
        done = subprocess.run(["git", "-C", root, *args], capture_output=True, text=True,
                              timeout=GIT_TIMEOUT_S, check=False)
    except (OSError, subprocess.SubprocessError, ValueError):
        return ""
    return done.stdout if done.returncode == 0 else ""


def _work(folder: str) -> dict:
    """The branch, this session's likely commits and the files still uncommitted."""
    if not os.path.exists(os.path.join(project_root(folder), ".git")):
        return {}
    status = _git(folder, "status", "--porcelain=v1", "--branch", "--untracked-files=no").splitlines()
    head = status[0][3:].split("...", 1)[0].strip() if status and status[0].startswith("## ") else ""
    files = [os.path.basename(x[3:].split(" -> ")[-1].strip().strip('"')) for x in status[1:]]
    log = _git(folder, "log", "--oneline", "-n", "3", "--since=3 hours ago")
    return {"branch": head[:120], "commits": [_clean(c, 110) for c in log.splitlines() if c.strip()],
            "files": _clean(", ".join(files[:6]), 160)}


def note_stop(payload: Mapping, folder: str) -> None:
    """A reply ended. A session that asked nothing and said nothing leaves no entry."""
    try:
        root_id = payload.get("rootConversationId")
        if isinstance(root_id, str) and root_id.strip() and root_id != payload.get("session_id"):
            return  # a subagent's end is not the session's
        ended = _clean(_reply(payload), ENDED_CHARS, tail=True)

        def end(row: dict) -> dict | None:
            if not (row.get("asked") or ended):
                return None
            return {**row, **_work(folder), "ended": ended or row.get("ended", ""), "stopped": True}

        _update(payload, folder, end)
    except Exception:  # noqa: BLE001
        return


def _reply(payload: Mapping) -> str:
    text = payload.get("last_assistant_message")
    if isinstance(text, str) and text.strip():
        return text
    path = payload.get("transcript_path") or payload.get("transcriptPath")
    if not isinstance(path, str) or not os.path.isfile(path):
        return ""
    with open(path, "rb") as f:
        f.seek(max(0, os.path.getsize(path) - TAIL_BYTES))
        lines = f.read().decode("utf-8", "replace").splitlines()
    for line in reversed(lines):
        try:
            text = _said(json.loads(line))
        except (ValueError, AttributeError):
            continue
        if text.strip():
            return text
    return ""


def _said(row: Mapping) -> str:
    """The agent's own words in one transcript line (Antigravity's shape, or Claude Code's)."""
    if row.get("type") == "PLANNER_RESPONSE":
        return row["content"] if isinstance(row.get("content"), str) else ""
    if row.get("type") != "assistant" or row.get("isSidechain"):
        return ""
    parts = (row.get("message") or {}).get("content")
    if isinstance(parts, str):
        return parts
    return " ".join(str(p.get("text") or "") for p in parts or []
                    if isinstance(p, dict) and p.get("type") == "text")


# ---- reading ---------------------------------------------------------------

def last_here(folder: str, *, profile: str, session_id: str = "",
              stopped_only: bool = False) -> tuple[str, ...]:
    """Lines for the newest other session in this project, newest first (at most two sessions).

    ``stopped_only`` is for a caller that does not know its own session id: the running
    session's first message has no reply yet, so it is not taken for the last session."""
    try:
        root = project_root(folder)
        if not root:
            return ()
        rows = [r for r in _read(_file(profile, root)) if r.get("id") != session_id
                and (r.get("stopped") or not stopped_only)]
        rows.sort(key=lambda r: -r["at"])
        rows = rows[:2]
        # The full line goes to the newest one that got somewhere; a session that only asked
        # something (still running in another window, or left at once) must not hide it.
        told = next((i for i, r in enumerate(rows) if r.get("ended")), 0)
        return tuple(_line(r, first=i == 0, brief=i != told) for i, r in enumerate(rows))
    except Exception:  # noqa: BLE001 - the start never fails over this
        return ()


def _line(row: Mapping, *, first: bool, brief: bool) -> str:
    when = time.strftime("%d %b %H:%M", time.localtime(row["at"]))
    head = "last session here" if first else "session before that"
    asked = [a for a in row.get("asked") or [] if isinstance(a, str)]
    out = [f"[{head}, {row.get('app') or 'agent'}, {when}]"]
    if asked:
        shown = asked[-1:] if brief else asked
        out.append("asked: " + " / ".join(f'"{a}"' for a in shown))
    if row.get("ended") and not brief:
        out.append(f'its last reply ended: "{row["ended"]}"')
    if row.get("branch") and not brief:
        out.append(f"branch {row['branch']}")
    if row.get("commits") and not brief:
        out.append("commits: " + "; ".join(row["commits"]))
    elif row.get("files") and not brief:
        out.append(f"uncommitted: {row['files']}")
    return " | ".join(out)


__all__ = ["clear", "last_here", "note_prompt", "note_stop", "project_root"]
