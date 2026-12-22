# Copyright (c) 2026 Varun Pratap Bhardwaj / Qualixar
# Licensed under AGPL-3.0-or-later - see LICENSE file
"""``remember(lesson=...)``: hand a lesson to the daemon, which decides whether it may speak."""

from __future__ import annotations

import asyncio
from typing import Any

_STATE_NOTE = {
    "active": "Saved. The person's agents get one second look before they repeat this.",
    "suggested": "Saved for review: their exact words were not found in their recent messages, so it stays "
                 "silent until they accept it (slm lessons accept {id}).",
    "paused": "This lesson exists and the person paused it; it was left as it is.",
    "retired": "This lesson exists and the person retired it; it was left as it is.",
}


async def save_lesson(lesson: Any, profile_id: str = "") -> dict[str, Any]:
    from superlocalmemory.cli.daemon import (
        DaemonConflict,
        DaemonNotFound,
        DaemonRefused,
        DaemonUnprocessable,
        daemon_request,
    )
    from superlocalmemory.core.lessons import LessonError, parse_lesson
    from superlocalmemory.mcp._daemon_proxy import daemon_unavailable_error
    from superlocalmemory.mcp.remote_visibility import with_view

    def refused(code: str, error: str) -> dict[str, Any]:
        return {"success": False, "code": code, "retryable": False, "error": error}

    try:
        parse_lesson(lesson)
    except LessonError as exc:
        return refused("INVALID_LESSON", str(exc))
    body: dict[str, Any] = {"lesson": lesson}
    if (profile_id or "").strip():
        body["profile_id"] = profile_id.strip()
    try:
        reply = await asyncio.to_thread(daemon_request, "POST", with_view("/api/v3/lessons"), body,
                                        preserve_conflict=True, preserve_not_found=True, preserve_unprocessable=True)
    except DaemonUnprocessable as exc:
        return refused("INVALID_LESSON", exc.message)
    except DaemonNotFound as exc:
        return refused(exc.code or "NOT_FOUND", exc.message)
    except DaemonConflict as exc:
        return refused("CONFLICT", exc.detail)
    except DaemonRefused as exc:
        return refused("NOT_AUTHORIZED", str(exc))
    if reply is None:
        return {"success": False, "code": "DAEMON_UNAVAILABLE", "retryable": True, "error": daemon_unavailable_error()}
    return {"success": True, "lesson_id": reply["lesson_id"], "state": reply["state"],
            "message": _STATE_NOTE.get(reply["state"], "Saved.").format(id=reply["lesson_id"][:8])}
