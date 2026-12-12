# Copyright (c) 2026 Varun Pratap Bhardwaj / Qualixar
# Licensed under AGPL-3.0-or-later - see LICENSE file
"""Bookkeeping the supervisor keeps and ``status()`` reports: per-family CPU and a sliding failure window."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Any

_RECENT = 50


@dataclass
class FamilyStats:
    """What one job family has cost since the supervisor started (answers WP-0 question 1 for real)."""

    jobs: int = 0
    failed: int = 0
    duplicates_dropped: int = 0
    cpu_s: float = 0.0
    wall_s: float = 0.0
    last_cpu_s: float = 0.0
    last_wall_s: float = 0.0
    last_key: str | None = None
    last_error: str | None = None
    last_at: float | None = None
    recent: deque = field(default_factory=lambda: deque(maxlen=_RECENT))

    def record(self, *, ok: bool, cpu_s: float, wall_s: float, key: str, error: str | None, at: float) -> None:
        self.jobs += 1
        self.cpu_s += cpu_s
        self.wall_s += wall_s
        self.last_cpu_s, self.last_wall_s, self.last_key, self.last_at = cpu_s, wall_s, key, at
        self.recent.append((cpu_s, wall_s))
        if not ok:
            self.failed += 1
            self.last_error = error

    def as_dict(self) -> dict[str, Any]:
        recent = list(self.recent)
        return {
            "jobs": self.jobs, "failed": self.failed, "duplicates_dropped": self.duplicates_dropped,
            "cpu_s": round(self.cpu_s, 3), "wall_s": round(self.wall_s, 3),
            "recent_cpu_s_avg": round(sum(c for c, _ in recent) / len(recent), 3) if recent else 0.0,
            "last_cpu_s": round(self.last_cpu_s, 3), "last_wall_s": round(self.last_wall_s, 3),
            "last_key": self.last_key, "last_error": self.last_error,
        }


class FailureWindow:
    """Timestamps of recent failures, counted over a sliding window (the circuit breaker's input)."""

    def __init__(self, window_s: float) -> None:
        self._window_s = window_s
        self._times: deque[float] = deque()

    def add(self, now: float) -> None:
        self._times.append(now)
        self.count(now)

    def count(self, now: float) -> int:
        while self._times and now - self._times[0] > self._window_s:
            self._times.popleft()
        return len(self._times)

    def clear(self) -> None:
        self._times.clear()
