# Copyright (c) 2026 Varun Pratap Bhardwaj / Qualixar
# Licensed under AGPL-3.0-or-later - see LICENSE file
"""Which kinds of job the background worker runs, and what each one may write.

A family is one kind of background work (graph metrics first). It has two halves that never mix:

* ``compute(args) -> payload`` runs in the worker (or on a thread when the process is switched
  off). It is a pure function of the read-only store and ``args``: it cannot name a table or a
  statement, it returns a JSON-serialisable payload.
* ``apply(db, payload, lanes)`` runs in the DAEMON, the only writer. It writes through the store
  functions that already exist for that data, and ``allow`` lists the tables it may touch (a test
  records the SQL of ``apply`` and holds it to that list). There is no generic write channel.

``validate(payload)`` and the family's ``max_rows`` bound what the daemon accepts before ``apply``
sees it; a payload that fails is rejected and counted towards the circuit breaker.
"""

from __future__ import annotations

import importlib
import re
import threading
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any

HOST_PROCESS = "process"
HOST_THREAD = "thread"
_HOSTS = (HOST_PROCESS, HOST_THREAD)
_NAME = re.compile(r"^[a-z][a-z0-9_]{0,40}$")


class UnknownFamily(KeyError):
    """A job named a family that is not registered."""


class Drained(Exception):
    """Raised by a ``compute`` that stopped early because the worker was told to drain.

    The job is reported as not done and the daemon resubmits it (its key makes the replay harmless).
    """


#: Set in the worker process when the daemon asks it to drain. A ``compute`` that works in chunks
#: polls :func:`should_stop` between chunks and raises :class:`Drained`; one that cannot simply runs
#: on, and the supervisor's drain wait ends in a kill after 5 s (the job is redone).
DRAIN_REQUESTED = threading.Event()


def should_stop() -> bool:
    return DRAIN_REQUESTED.is_set()


def _accept_any(payload: dict[str, Any]) -> None:
    return None


@dataclass(frozen=True)
class JobFamily:
    name: str
    compute: Callable[[dict[str, Any]], dict[str, Any]]
    apply: Callable[[Any, dict[str, Any], Any], Any]
    allow: frozenset[str]
    validate: Callable[[dict[str, Any]], None] = _accept_any
    #: The ``background.jobs.<name>`` key of config.json that switches this family on or off.
    flag: str = ""
    host_ok: tuple[str, ...] = _HOSTS
    #: Lower runs first when several are waiting (retention 10, graph 20, learning 30, enrichment 40).
    priority: int = 50
    max_rows: int = 2_000_000
    deadline_s: float = 900.0
    #: Whether the family runs when ``background.jobs.<name>`` is not set at all.
    default_on: bool = False
    #: The list in the payload that is split across messages when it is too big for one line.
    rows_key: str = "rows"
    notes: str = field(default="", compare=False)

    def __post_init__(self) -> None:
        if not _NAME.match(self.name):
            raise ValueError(f"family name {self.name!r} must be lower-case letters, digits and underscores")
        if not self.allow:
            raise ValueError(f"family {self.name!r} must list the tables its apply may touch")
        if not self.host_ok or any(host not in _HOSTS for host in self.host_ok):
            raise ValueError(f"family {self.name!r}: host_ok must be a subset of {_HOSTS}")
        if not self.flag:
            object.__setattr__(self, "flag", f"background.jobs.{self.name}")


_FAMILIES: dict[str, JobFamily] = {}
#: Read-only view of the registered families, by name.
FAMILIES: Mapping[str, JobFamily] = MappingProxyType(_FAMILIES)


def register(family: JobFamily) -> JobFamily:
    """Add ``family``. Registering the same object again is a no-op; another family under the same name is not."""
    known = _FAMILIES.get(family.name)
    if known is not None and known is not family:
        raise ValueError(f"a job family named {family.name!r} is already registered")
    _FAMILIES[family.name] = family
    return family


def get(name: str) -> JobFamily:
    family = _FAMILIES.get(name)
    if family is None:
        raise UnknownFamily(name)
    return family


def check_payload(family: JobFamily, payload: Any) -> None:
    """Raise ``ValueError`` unless ``payload`` is acceptable for ``family``: a bounded object it validates."""
    if not isinstance(payload, dict):
        raise ValueError(f"{family.name}: the payload must be an object")
    rows = payload.get(family.rows_key)
    if isinstance(rows, list) and len(rows) > family.max_rows:
        raise ValueError(f"{family.name}: {len(rows)} rows exceed the limit of {family.max_rows}")
    family.validate(payload)


def load_builtin() -> None:
    """Import the families that ship with SLM, which registers them. Safe to call repeatedly."""
    importlib.import_module("superlocalmemory.core.bgworker.jobs")


__all__ = ["DRAIN_REQUESTED", "FAMILIES", "HOST_PROCESS", "HOST_THREAD", "Drained", "JobFamily", "UnknownFamily",
           "check_payload", "get", "load_builtin", "register", "should_stop"]
