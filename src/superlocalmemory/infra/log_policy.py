# Copyright (c) 2026 Varun Pratap Bhardwaj / Qualixar
# Licensed under AGPL-3.0-or-later - see LICENSE file

"""What the daemon writes to its log files, by ``diagnostics.level``.

``standard`` (the default): WARNING and above, the 15-second health line only
when something changed, the HTTP client's per-request lines at WARNING, and a
50 MB cap over the logs SLM owns (never state or audit files that share the folder).
``full``: INFO as in 4.2.36, rotation only.

This module only decides and trims. The daemon's start-up and the health
monitor call it (``server/unified_daemon.py`` for the root level, the third-party
levels and :func:`enforce_log_cap`; ``core/health_monitor.py`` for
:class:`HealthLineGate` and :func:`structured_entry_passes`), so every rule here
is a plain function with a test.
"""

from __future__ import annotations

import logging
import re
import time
from collections.abc import Callable
from pathlib import Path

from superlocalmemory.core.config import DiagnosticsConfig

logger = logging.getLogger(__name__)

__all__ = ["HealthLineGate", "apply_third_party_levels", "enforce_log_cap", "root_level",
           "structured_entry_passes"]

#: Libraries that write one INFO line per request they make.
_CHATTY = ("httpx", "httpcore")

_LEVELS = {"debug": logging.DEBUG, "info": logging.INFO, "warning": logging.WARNING,
           "warn": logging.WARNING, "error": logging.ERROR, "critical": logging.CRITICAL}


def root_level(cfg: DiagnosticsConfig) -> int:
    """The level the daemon's root logger is set to."""
    return _LEVELS.get(cfg.log_level.lower(), logging.WARNING)


def structured_entry_passes(level: str, cfg: DiagnosticsConfig) -> bool:
    """Whether a ``log_structured`` entry of ``level`` is written to the JSON log."""
    return _LEVELS.get(str(level).lower(), logging.INFO) >= root_level(cfg)


def apply_third_party_levels(cfg: DiagnosticsConfig) -> None:
    """At ``standard``, the HTTP client libraries log warnings and errors only."""
    if cfg.level != "standard":
        return
    for name in _CHATTY:
        logging.getLogger(name).setLevel(logging.WARNING)


class HealthLineGate:
    """Writes the periodic health line when it says something new.

    Every 15 seconds the health monitor reads the daemon's and its workers'
    memory: 16,044 identical-looking lines in one log file. At ``standard`` a
    line is written when a worker starts or stops, when total memory moves by
    ``rss_step_mb`` or more since the last line written, and as a liveness line
    every ``heartbeat_s``. At ``full`` every line is written.
    """

    def __init__(self, cfg: DiagnosticsConfig, *, heartbeat_s: float = 600.0,
                 rss_step_mb: float = 100.0,
                 clock: Callable[[], float] = time.monotonic) -> None:
        self._always = cfg.log_health_line == "always"
        self._heartbeat_s = heartbeat_s
        self._step = rss_step_mb
        self._clock = clock
        self._last: tuple[float, float, frozenset[int]] | None = None
        self._last_at = 0.0

    def should_emit(self, *, memory_rss_mb: float, total_rss_mb: float,
                    worker_pids: tuple[int, ...] | list[int]) -> bool:
        now = self._clock()
        state = (float(memory_rss_mb), float(total_rss_mb), frozenset(worker_pids))
        previous = self._last
        changed = (
            previous is None
            or state[2] != previous[2]
            or abs(state[1] - previous[1]) >= self._step
            or abs(state[0] - previous[0]) >= self._step
            or now - self._last_at >= self._heartbeat_s
        )
        if not (self._always or changed):
            return False
        self._last, self._last_at = state, now
        return True


#: The logs SLM itself writes (daemon, its JSON log, the hooks) and their rotated copies
#: ``.N`` or ``.N.gz``. The folder also holds files that are state or an audit trail
#: (``restart-last.json``, ``mode-audit.log``, ``backup-recovery.log``): cutting those
#: corrupts or erases a record, so nothing outside this pattern is ever touched.
_OWNED = re.compile(
    r"^(?:daemon|daemon-error|daemon\.json|plugin-hooks|hook-perf|topic-shift|bgworker)"
    r"\.log(?P<rotated>\.\d+(?:\.gz)?)?$")

#: The all-thread dump the daemon appends to on SIGUSR1; it sits beside the logs folder.
_THREAD_DUMP = "thread-dump.log"


def _owned(folder: Path) -> list[tuple[Path, bool]]:
    """``(path, is_rotated_copy)`` for every log SLM owns in ``folder``."""
    found: list[tuple[Path, bool]] = []
    for path in folder.iterdir():
        match = _OWNED.match(path.name)
        if match and path.is_file() and not path.is_symlink():
            found.append((path, bool(match.group("rotated"))))
    if folder.name == "logs":  # the daemon's own folder: its thread dump is one level up
        dump = folder.parent / _THREAD_DUMP
        if dump.is_file() and not dump.is_symlink():
            found.append((dump, False))
    return found


def _keep_tail(path: Path, keep: int) -> int:
    """Cut ``path`` down to its last ``keep`` bytes (from a line start); bytes freed.

    The file may be open for append in another process (launchd's redirect),
    which keeps working after a truncate.
    """
    size = path.stat().st_size
    if size <= keep:
        return 0
    with path.open("r+b") as handle:
        handle.seek(size - keep)
        tail = handle.read()
        newline = tail.find(b"\n", 0, 4096)
        if newline != -1:
            tail = tail[newline + 1:]
        handle.seek(0)
        handle.write(tail)
        handle.truncate(len(tail))
    return size - len(tail)


def enforce_log_cap(log_dir: Path | str, cfg: DiagnosticsConfig) -> int:
    """Bring the logs SLM owns under ``cfg.log_cap_mb``; returns the bytes freed.

    Only the allow-listed logs count and only they are touched (see ``_OWNED``);
    in the daemon's ``logs`` folder that includes the thread dump beside it. Oldest
    rotated copies are removed first; if the live logs alone are still over the cap,
    each is cut to its newest bytes, an equal share of 80 % of the cap (so the next
    start does not trim again at once). 0 = no cap. Never raises: a log that cannot
    be trimmed stays as it is.
    """
    cap = int(cfg.log_cap_mb) * 1024 * 1024
    folder = Path(log_dir)
    if cap <= 0 or not folder.is_dir():
        return 0
    freed = 0
    try:
        owned = _owned(folder)
        total = sum(p.stat().st_size for p, _ in owned)
        if total <= cap:
            return 0
        for path in sorted((p for p, rotated in owned if rotated),
                           key=lambda p: p.stat().st_mtime):
            if total <= cap:
                break
            size = path.stat().st_size
            path.unlink()
            total -= size
            freed += size
        if total > cap:
            live = [p for p, rotated in owned if not rotated and p.exists()]
            share = int(cap * 0.8) // max(1, len(live))
            for path in live:
                freed += _keep_tail(path, share)
    except OSError as exc:
        logger.warning("log cap: could not trim %s (%s)", folder, exc)
    return freed
