# Copyright (c) 2026 Varun Pratap Bhardwaj / Qualixar
# Licensed under AGPL-3.0-or-later - see LICENSE file
"""Lessons over HTTP: the one way every surface saves, reviews and removes them (4.2.46).

    GET    /api/v3/lessons              the profile's lessons and what followed each one
    POST   /api/v3/lessons              save one   {lesson, accept?, profile_id?}
    PATCH  /api/v3/lessons/{lesson_id}  accept, pause or retire   {state, profile_id?}
    DELETE /api/v3/lessons/{lesson_id}
    POST   /api/v3/lessons/mode         {mode: on | suggest | off}, for this computer

A lesson that arrives without ``accept`` is an agent's: it is active only when its
``because`` is found in the person's own recent messages (``lesson_hook.said_by_person``),
else it waits for review and never speaks. A caller from outside this computer cannot
accept. Reads need READ and writes need WRITE on the profile, like saved views.
"""

from __future__ import annotations

from typing import Any, Literal

from fastapi import APIRouter, HTTPException, Query, Request
from pydantic import BaseModel, ConfigDict, Field, StrictBool

from superlocalmemory.access.rbac import Permission
from superlocalmemory.core import lesson_store as store
from superlocalmemory.core.lessons import LessonError, parse_lesson

router = APIRouter(prefix="/api/v3/lessons", tags=["lessons"])
_ID = r"^[0-9a-f]{20}$"


class SaveBody(BaseModel):
    model_config = ConfigDict(extra="forbid")

    lesson: dict[str, Any] = Field(..., max_length=16)
    accept: StrictBool = False
    profile_id: str | None = Field(None, max_length=128)


class StateBody(BaseModel):
    model_config = ConfigDict(extra="forbid")

    state: Literal["active", "paused", "retired"]
    profile_id: str | None = Field(None, max_length=128)


def _db_path():
    from superlocalmemory.infra.data_root import canonical_data_root

    return canonical_data_root() / "memory.db"


def _profile(request: Request, named: str | None, permission: Permission) -> str:
    """The profile served, once the caller may use it; an unknown name reads as not found."""
    from superlocalmemory.server.rbac_enforce import require_permission
    from superlocalmemory.server.routed_profile import RoutedProfileError, routed_profile_id
    from superlocalmemory.server.routes.helpers import get_active_profile
    from superlocalmemory.truth.invariants import open_read_only

    try:
        routed = routed_profile_id(named)
    except RoutedProfileError as exc:
        raise HTTPException(422, detail=str(exc)) from exc
    profile = routed or get_active_profile()
    require_permission(request, permission, profile=profile)
    if routed:
        conn = open_read_only(str(_db_path()))
        try:
            if not conn.execute("SELECT 1 FROM profiles WHERE profile_id = ?", (routed,)).fetchone():
                raise HTTPException(404, detail=f"No profile named {routed!r}")
        finally:
            conn.close()
    return profile


def _write_gate(request: Request, named: str | None) -> str:
    from superlocalmemory.server import write_identity

    write_identity.require_write_actor(
        request, getattr(request.app.state, "daemon_descriptor", None), actor_kind="lessons")
    return _profile(request, named, Permission.WRITE)


@router.get("")
def list_lessons(request: Request, profile_id: str = Query("", max_length=128)) -> dict[str, Any]:
    from superlocalmemory.truth.invariants import open_read_only

    profile = _profile(request, profile_id or None, Permission.READ)
    conn = open_read_only(str(_db_path()))
    try:
        found = store.report(conn, profile)
    finally:
        conn.close()
    return {"profile_id": profile, "lessons": found, "count": len(found), "mode": _mode()}


#: The person's word for each state of the ``delivery.lessons`` switch.
MODES = {"on": "on", "suggest": "shadow", "off": "off"}


class ModeBody(BaseModel):
    model_config = ConfigDict(extra="forbid")

    mode: Literal["on", "suggest", "off"]


def _mode() -> str:
    from superlocalmemory.hooks.lesson_hook import mode

    return {True: "on", False: "suggest", None: "off"}[mode(_db_path().parent)]


@router.post("/mode")
def set_mode(request: Request, body: ModeBody) -> dict[str, Any]:
    from superlocalmemory.core.feature_flags import FlagState, write_flag
    from superlocalmemory.server import write_identity
    from superlocalmemory.server.rbac_enforce import require_permission

    write_identity.require_write_actor(
        request, getattr(request.app.state, "daemon_descriptor", None), actor_kind="lessons")
    require_permission(request, Permission.MANAGE)  # it changes every profile on this computer
    write_flag(_db_path().parent, "delivery.lessons", FlagState(MODES[body.mode]))
    return {"ok": True, "mode": _mode()}


@router.post("")
def save_lesson(request: Request, body: SaveBody, caller_view: str = Query("", max_length=32)) -> dict[str, Any]:
    from superlocalmemory.hooks.lesson_hook import said_by_person
    from superlocalmemory.storage.memory_write import memory_write

    profile = _write_gate(request, body.profile_id)
    db = _db_path()
    try:
        lesson = parse_lesson(body.lesson)
        local = not caller_view
        confirmed = local and (body.accept or said_by_person(db.parent, lesson.because))
        source = store.PERSON if local and body.accept else store.AGENT
        with memory_write(db) as conn:
            saved = store.save(conn, profile, lesson, source=source, confirmed=confirmed)
    except LessonError as exc:
        raise HTTPException(422, detail=str(exc)) from exc
    return {"ok": True, "lesson_id": saved.lesson_id, "state": saved.state, "profile_id": profile}


@router.patch("/{lesson_id}")
def change_state(request: Request, lesson_id: str, body: StateBody) -> dict[str, Any]:
    from superlocalmemory.storage.memory_write import memory_write

    profile = _write_gate(request, body.profile_id)
    try:
        with memory_write(_db_path()) as conn:
            done = store.set_state(conn, profile, lesson_id, body.state)
    except LessonError as exc:
        raise HTTPException(409, detail=str(exc)) from exc
    if not done:
        raise HTTPException(404, detail="No lesson with that id in this profile")
    return {"ok": True, "lesson_id": lesson_id, "state": body.state}


@router.delete("/{lesson_id}")
def delete_lesson(request: Request, lesson_id: str, profile_id: str = Query("", max_length=128)) -> dict[str, Any]:
    from superlocalmemory.storage.memory_write import memory_write

    profile = _write_gate(request, profile_id or None)
    with memory_write(_db_path()) as conn:
        done = store.delete(conn, profile, lesson_id)
    if not done:
        raise HTTPException(404, detail="No lesson with that id in this profile")
    return {"ok": True, "lesson_id": lesson_id}


def register(app: Any) -> None:
    app.include_router(router)


__all__ = ["register", "router"]
