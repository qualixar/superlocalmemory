# Copyright (c) 2026 Varun Pratap Bhardwaj / Qualixar
# Licensed under AGPL-3.0-or-later - see LICENSE file
"""The background worker's wire protocol: one JSON object per line, versioned and bounded.

Why JSON lines (WP-4 spec D1): it is the transport the embedding and reranker workers already
use, it works on Windows through ``popen_platform_kwargs``, a compromised child cannot make the
daemon execute code the way an unpickled message could, and a crash dump stays readable.

Daemon to worker: ``hello_ack``, ``job``, ``cancel``, ``drain``.
Worker to daemon: ``hello``, ``hb``, ``result`` (possibly in several parts), ``bye``.

Every line carries ``"v": PROTOCOL_VERSION``. An unknown type, an unknown version, a malformed
line, a wrong field type or a line over :data:`MAX_LINE_BYTES` is a ``PROTOCOL_VIOLATION``: the
reader drops the worker rather than guess. A result too big for one line is split by
:func:`split_result` and put back together, in order, by :class:`PartAssembler`.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, BinaryIO, Iterator

PROTOCOL_VERSION = 1
#: Longest line either side writes or accepts, newline included.
MAX_LINE_BYTES = 4 * 1024 * 1024
PROTOCOL_VIOLATION = "PROTOCOL_VIOLATION"

#: Room kept in a result part for the envelope around the rows.
_PART_ENVELOPE_BYTES = 4096


class ProtocolError(ValueError):
    """A line that breaks the protocol. ``code`` is always :data:`PROTOCOL_VIOLATION`."""

    code = PROTOCOL_VIOLATION

    def __init__(self, detail: str) -> None:
        super().__init__(detail)
        self.detail = detail


# ---------------------------------------------------------------- messages


@dataclass(frozen=True)
class Hello:
    protocol: int
    build: str
    pid: int


@dataclass(frozen=True)
class HelloAck:
    pass


@dataclass(frozen=True)
class Job:
    id: str
    family: str
    key: str
    args: dict[str, Any] = field(default_factory=dict)
    deadline_s: float = 900.0


@dataclass(frozen=True)
class Cancel:
    id: str


@dataclass(frozen=True)
class Drain:
    pass


@dataclass(frozen=True)
class Heartbeat:
    rss_mb: float
    job: str | None = None


@dataclass(frozen=True)
class Result:
    id: str
    ok: bool
    payload: dict[str, Any] | None = None
    error: str | None = None
    cpu_s: float = 0.0
    wall_s: float = 0.0
    part: int = 1
    of: int = 1


@dataclass(frozen=True)
class Bye:
    pass


Message = Hello | HelloAck | Job | Cancel | Drain | Heartbeat | Result | Bye

_TYPE_OF: dict[type, str] = {
    Hello: "hello", HelloAck: "hello_ack", Job: "job", Cancel: "cancel", Drain: "drain",
    Heartbeat: "hb", Result: "result", Bye: "bye",
}


# ---------------------------------------------------------------- field checks


def _number(value: object) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _text(raw: dict, name: str, *, empty_ok: bool = False) -> str:
    value = raw.get(name)
    if not isinstance(value, str) or (not value and not empty_ok):
        raise ProtocolError(f"field {name!r} must be a non-empty string")
    return value


def _whole(raw: dict, name: str) -> int:
    value = raw.get(name)
    if not isinstance(value, int) or isinstance(value, bool):
        raise ProtocolError(f"field {name!r} must be an integer")
    return value


def _num(raw: dict, name: str, *, positive: bool = False, default: float | None = None) -> float:
    value = raw.get(name, default)
    if not _number(value):
        raise ProtocolError(f"field {name!r} must be a number")
    if positive and value <= 0:
        raise ProtocolError(f"field {name!r} must be positive")
    return float(value)


def _mapping(raw: dict, name: str, *, required: bool) -> dict[str, Any] | None:
    value = raw.get(name)
    if value is None:
        if required:
            raise ProtocolError(f"field {name!r} must be an object")
        return None
    if not isinstance(value, dict):
        raise ProtocolError(f"field {name!r} must be an object")
    return value


# ---------------------------------------------------------------- encode / decode


def _body(message: Message) -> dict[str, Any]:
    if isinstance(message, Hello):
        return {"protocol": message.protocol, "build": message.build, "pid": message.pid}
    if isinstance(message, Job):
        return {"id": message.id, "family": message.family, "key": message.key,
                "args": message.args, "deadline_s": message.deadline_s}
    if isinstance(message, Cancel):
        return {"id": message.id}
    if isinstance(message, Heartbeat):
        return {"rss_mb": message.rss_mb, "job": message.job}
    if isinstance(message, Result):
        body: dict[str, Any] = {"id": message.id, "ok": message.ok, "cpu_s": message.cpu_s,
                                "wall_s": message.wall_s, "part": message.part, "of": message.of}
        if message.payload is not None:
            body["payload"] = message.payload
        if message.error is not None:
            body["error"] = message.error
        return body
    return {}


def encode(message: Message) -> bytes:
    """One line, newline-terminated. Raises :class:`ProtocolError` above :data:`MAX_LINE_BYTES`."""
    kind = _TYPE_OF.get(type(message))
    if kind is None:
        raise ProtocolError(f"not a protocol message: {type(message).__name__}")
    line = json.dumps({"t": kind, "v": PROTOCOL_VERSION, **_body(message)},
                      separators=(",", ":")).encode("utf-8") + b"\n"
    if len(line) > MAX_LINE_BYTES:
        raise ProtocolError(f"message of {len(line)} bytes exceeds the {MAX_LINE_BYTES} byte size limit")
    return line


def decode(line: bytes | str) -> Message:
    """The message on one line. Raises :class:`ProtocolError` for anything the protocol does not allow."""
    data = line.encode("utf-8") if isinstance(line, str) else line
    if len(data) > MAX_LINE_BYTES:
        raise ProtocolError(f"line of {len(data)} bytes exceeds the {MAX_LINE_BYTES} byte size limit")
    try:
        raw = json.loads(data.decode("utf-8"))
    except (UnicodeDecodeError, ValueError) as exc:
        raise ProtocolError(f"line is not valid JSON: {exc}") from exc
    if not isinstance(raw, dict):
        raise ProtocolError("line is not a JSON object")
    version = raw.get("v")
    if isinstance(version, bool) or version != PROTOCOL_VERSION:
        raise ProtocolError(f"protocol version {version!r} is not {PROTOCOL_VERSION}")
    kind = raw.get("t")
    builder = _BUILDERS.get(kind) if isinstance(kind, str) else None
    if builder is None:
        raise ProtocolError(f"unknown message type {kind!r}")
    return builder(raw)


def _result(raw: dict) -> Result:
    ok = raw.get("ok")
    if not isinstance(ok, bool):
        raise ProtocolError("field 'ok' must be true or false")
    error = raw.get("error")
    if error is not None and not isinstance(error, str):
        raise ProtocolError("field 'error' must be a string")
    part, of = raw.get("part", 1), raw.get("of", 1)
    if (not isinstance(part, int) or isinstance(part, bool) or not isinstance(of, int)
            or isinstance(of, bool) or not 1 <= part <= of):
        raise ProtocolError("fields 'part' and 'of' must be integers with 1 <= part <= of")
    return Result(id=_text(raw, "id"), ok=ok, payload=_mapping(raw, "payload", required=False),
                  error=error, cpu_s=_num(raw, "cpu_s", default=0.0),
                  wall_s=_num(raw, "wall_s", default=0.0), part=part, of=of)


def _heartbeat(raw: dict) -> Heartbeat:
    job = raw.get("job")
    if job is not None and not isinstance(job, str):
        raise ProtocolError("field 'job' must be a string or null")
    return Heartbeat(rss_mb=_num(raw, "rss_mb"), job=job)


_BUILDERS = {
    "hello": lambda r: Hello(protocol=_whole(r, "protocol"), build=_text(r, "build"), pid=_whole(r, "pid")),
    "hello_ack": lambda r: HelloAck(),
    "job": lambda r: Job(id=_text(r, "id"), family=_text(r, "family"), key=_text(r, "key"),
                         args=_mapping(r, "args", required=True),
                         deadline_s=_num(r, "deadline_s", positive=True)),
    "cancel": lambda r: Cancel(id=_text(r, "id")),
    "drain": lambda r: Drain(),
    "hb": _heartbeat,
    "result": _result,
    "bye": lambda r: Bye(),
}


def read_line(stream: BinaryIO) -> bytes | None:
    """The next line from a binary stream, ``None`` at end of file.

    Reads at most one byte past the limit, so a worker that streams endless bytes without a
    newline cannot grow the daemon's memory: it is a protocol violation instead.
    """
    line = stream.readline(MAX_LINE_BYTES + 1)
    if not line:
        return None
    if len(line) > MAX_LINE_BYTES or (len(line) == MAX_LINE_BYTES and not line.endswith(b"\n")):
        raise ProtocolError(f"line exceeds the {MAX_LINE_BYTES} byte size limit")
    return line


# ---------------------------------------------------------------- big results in parts


def split_result(job_id: str, payload: dict[str, Any], *, rows_key: str = "rows", cpu_s: float = 0.0,
                 wall_s: float = 0.0, max_line_bytes: int = MAX_LINE_BYTES) -> Iterator[Result]:
    """``payload`` as one or more ``result`` messages, none over ``max_line_bytes`` once encoded.

    Only the list under ``rows_key`` is divided; every other key travels with each part, so a
    part can be read on its own. :class:`PartAssembler` puts the rows back in order.
    """
    rows = payload.get(rows_key)
    meta = {k: v for k, v in payload.items() if k != rows_key}
    if not isinstance(rows, list):
        yield Result(id=job_id, ok=True, payload=payload, cpu_s=cpu_s, wall_s=wall_s)
        return
    budget = max_line_bytes - _PART_ENVELOPE_BYTES - len(json.dumps(meta, separators=(",", ":")))
    if budget <= 0:
        raise ProtocolError("the non-row part of a result does not fit one line")
    groups: list[list[Any]] = []
    current: list[Any] = []
    used = 0
    for row in rows:
        size = len(json.dumps(row, separators=(",", ":"))) + 1
        if size > budget:
            raise ProtocolError(f"one row of {size} bytes does not fit a result line")
        if current and used + size > budget:
            groups.append(current)
            current, used = [], 0
        current.append(row)
        used += size
    groups.append(current)
    for index, group in enumerate(groups, start=1):
        yield Result(id=job_id, ok=True, payload={**meta, rows_key: group}, cpu_s=cpu_s,
                     wall_s=wall_s, part=index, of=len(groups))


class PartAssembler:
    """Collects the parts of one job's result and hands back the whole once the last one arrives."""

    def __init__(self, rows_key: str = "rows") -> None:
        self._rows_key = rows_key
        self._job: str | None = None
        self._next = 1
        self._first: Result | None = None
        self._rows: list[Any] = []

    def add(self, message: Result) -> Result | None:
        """The complete result when ``message`` finishes it, else ``None``. Order is enforced."""
        if not message.ok or message.of == 1:
            self._reset()
            return message
        if self._job is None:
            if message.part != 1:
                raise ProtocolError(f"result of job {message.id} began at part {message.part}")
            self._job, self._first = message.id, message
        elif message.id != self._job or message.part != self._next:
            raise ProtocolError(f"result part {message.part} of {message.id} arrived out of order")
        self._rows.extend((message.payload or {}).get(self._rows_key, []))
        self._next = message.part + 1
        if message.part < message.of:
            return None
        first = self._first
        whole = Result(id=message.id, ok=True, cpu_s=first.cpu_s, wall_s=first.wall_s,
                       payload={**(first.payload or {}), self._rows_key: self._rows})
        self._reset()
        return whole

    def _reset(self) -> None:
        self._job, self._next, self._first, self._rows = None, 1, None, []


__all__ = [
    "MAX_LINE_BYTES", "PROTOCOL_VERSION", "PROTOCOL_VIOLATION", "Bye", "Cancel", "Drain", "Heartbeat",
    "Hello", "HelloAck", "Job", "Message", "PartAssembler", "ProtocolError", "Result", "decode",
    "encode", "read_line", "split_result",
]
