# Copyright (c) 2026 Varun Pratap Bhardwaj / Qualixar
# Licensed under AGPL-3.0-or-later - see LICENSE file
"""The two-lane writer: lane 2 never waits in line, never holds the lock long (WP-4 spec section 4)."""

from __future__ import annotations

import sqlite3
import statistics
import threading
import time
from pathlib import Path

import pytest

from superlocalmemory.storage.write_lanes import WriteLanes
from superlocalmemory.storage.write_lock import get_write_lock


class RecordingLock:
    """Wraps the store's real RLock and records who held it, when, and for how long."""

    def __init__(self, inner) -> None:
        self._inner = inner
        self.holds: list[tuple[str, float, float]] = []
        self._started: dict[int, float] = {}
        self.blocking_calls: list[str] = []

    def acquire(self, blocking: bool = True, timeout: float = -1) -> bool:
        if blocking:
            self.blocking_calls.append(threading.current_thread().name)
        got = self._inner.acquire(blocking, timeout) if blocking else self._inner.acquire(False)
        if got:
            self._started[threading.get_ident()] = time.monotonic()
        return got

    def release(self) -> None:
        began = self._started.pop(threading.get_ident(), time.monotonic())
        self.holds.append((threading.current_thread().name, began, time.monotonic()))
        self._inner.release()

    def __enter__(self):
        self.acquire()
        return self

    def __exit__(self, *exc) -> None:
        self.release()

    def held_by_current_thread(self) -> bool:
        return threading.get_ident() in self._started


@pytest.fixture
def store(tmp_path: Path):
    path = tmp_path / "lanes.db"
    conn = sqlite3.connect(path)
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("CREATE TABLE bg (id INTEGER, payload TEXT)")
    conn.execute("CREATE TABLE fg (id INTEGER, at REAL)")
    conn.commit()
    conn.close()
    return path


def _count(path: Path, table: str) -> int:
    conn = sqlite3.connect(path)
    try:
        return conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
    finally:
        conn.close()


def _bg_writer(path: Path):
    def write(chunk: list) -> None:
        conn = sqlite3.connect(path, timeout=5.0)
        try:
            conn.executemany("INSERT INTO bg VALUES (?, ?)", chunk)
            conn.commit()
        finally:
            conn.close()
    return write


def _rows(count: int):
    for index in range(count):
        yield (index, "x" * 40)


def _foreground_write(path: Path, lock, index: int) -> float:
    """What a remember does: wait for the store's write lock, write one row, commit. Returns seconds."""
    started = time.monotonic()
    if not lock.acquire(timeout=2.0):  # the real edit budget is 2 s
        raise TimeoutError("write deadline exceeded")
    try:
        conn = sqlite3.connect(path, timeout=5.0)
        try:
            conn.execute("INSERT INTO fg VALUES (?, ?)", (index, time.time()))
            conn.commit()
        finally:
            conn.close()
    finally:
        lock.release()
    return time.monotonic() - started


# ---------------------------------------------------------------- (b) progress when idle


def test_lane_two_writes_everything_when_the_foreground_is_idle(store) -> None:
    lanes = WriteLanes(store)
    result = lanes.lane2_chunk(_rows(10_000), _bg_writer(store))
    assert result.rows == 10_000 and _count(store, "bg") == 10_000
    assert result.chunks >= 10_000 // 500
    assert lanes.stats()["lane2_rows"] == 10_000 and lanes.stats()["lane2_starved"] == 0


def test_a_chunk_is_never_more_than_five_hundred_rows(store) -> None:
    sizes: list[int] = []

    def write(chunk: list) -> None:
        sizes.append(len(chunk))
        _bg_writer(store)(chunk)

    WriteLanes(store).lane2_chunk(_rows(2_300), write)
    assert max(sizes) <= 500 and sum(sizes) == 2_300


def test_a_slow_write_shrinks_the_next_chunks_to_stay_inside_the_time_budget(store) -> None:
    sizes: list[int] = []

    def slow(chunk: list) -> None:
        sizes.append(len(chunk))
        time.sleep(0.0002 * len(chunk))  # 100 ms for 500 rows: over the 50 ms budget
        _bg_writer(store)(chunk)

    WriteLanes(store, max_ms=50, yield_ms=1).lane2_chunk(_rows(3_000), slow)
    assert sizes[0] == 500 and sizes[-1] < 300 and sum(sizes) == 3_000


# ---------------------------------------------------------------- (d) the lock is never held across a boundary


def test_the_lock_is_released_between_chunks_and_never_held_while_rows_are_produced(store) -> None:
    lock = RecordingLock(get_write_lock(store))
    lanes = WriteLanes(store, lock=lock, yield_ms=10)
    seen_locked_while_producing: list[bool] = []

    def rows():
        for index in range(1_500):
            seen_locked_while_producing.append(lock.held_by_current_thread())
            yield (index, "y")

    result = lanes.lane2_chunk(rows(), _bg_writer(store))
    assert lock.blocking_calls == [], "lane 2 must never wait in line for the lock"
    assert result.rows == 1_500 and not any(seen_locked_while_producing)
    holds = sorted(lock.holds, key=lambda h: h[1])
    assert len(holds) == result.chunks >= 3
    assert all(end - start < 0.2 for _name, start, end in holds)
    gaps = [holds[i + 1][1] - holds[i][2] for i in range(len(holds) - 1)]
    assert min(gaps) >= 0.009  # the yield between chunks, spent without the lock


# ---------------------------------------------------------------- (c) a foreground burst pauses lane 2


def test_lane_two_never_waits_in_line_it_polls_while_the_lock_is_held(store) -> None:
    lock = get_write_lock(store)
    recording = RecordingLock(lock)
    lanes = WriteLanes(store, lock=recording)
    written = []
    thread = threading.Thread(target=lambda: written.append(lanes.lane2_chunk(_rows(2_000), _bg_writer(store))),
                              name="test-lane2")
    with lock:  # the foreground holds the lock
        thread.start()
        time.sleep(0.6)
        assert _count(store, "bg") == 0 and thread.is_alive()
    thread.join(20)
    assert written and written[0].rows == 2_000
    assert recording.blocking_calls == []


def test_a_foreground_burst_all_but_stops_lane_two(store) -> None:
    lock = get_write_lock(store)
    idle_lanes = WriteLanes(store)
    began = time.monotonic()
    idle = idle_lanes.lane2_chunk(_rows(4_000), _bg_writer(store))
    idle_rate = idle.rows / (time.monotonic() - began)

    stop = threading.Event()

    def burst() -> None:
        while not stop.is_set():
            with lock:
                time.sleep(0.003)

    threads = [threading.Thread(target=burst, name=f"test-burst-{i}") for i in range(4)]
    for thread in threads:
        thread.start()
    before = _count(store, "bg")
    lane = WriteLanes(store)
    runner = threading.Thread(target=lambda: lane.lane2_chunk(_rows(20_000), _bg_writer(store)), name="test-lane2")
    runner.start()
    time.sleep(1.0)
    during = _count(store, "bg") - before
    stop.set()
    for thread in threads:
        thread.join(5)
    runner.join(30)
    # at the idle rate lane 2 would have written ~idle_rate rows in that second; at most one chunk slipped in
    assert during <= 500 and during <= 0.05 * idle_rate, (during, idle_rate)
    assert _count(store, "bg") == 24_000  # and it finished once the burst ended


def test_starvation_is_recorded_after_the_patience_and_lane_two_never_forces_the_lock(store) -> None:
    lock = get_write_lock(store)
    now = [0.0]
    state = {"calls": 0}
    real_acquire = lock.acquire

    class Busy:
        def acquire(self, blocking=True, timeout=-1):
            state["calls"] += 1
            if state["calls"] < 8_000:  # ~40 s of 5 ms polls at the fake clock
                return False
            return real_acquire(False)

        def release(self):
            lock.release()

    lanes = WriteLanes(store, lock=Busy(), lane2_patience_s=30.0, clock=lambda: now[0],
                       sleep=lambda s: now.__setitem__(0, now[0] + s))
    result = lanes.lane2_chunk(_rows(10), _bg_writer(store))
    assert result.rows == 10 and lanes.stats()["lane2_starved"] == 1  # one episode, recorded once
    assert state["calls"] >= 8_000


# ---------------------------------------------------------------- (a) foreground latency under a big lane-2 job


def test_a_hundred_thousand_row_lane_two_job_leaves_foreground_writes_fast(store) -> None:
    lock = get_write_lock(store)
    lanes = WriteLanes(store)
    job = threading.Thread(target=lambda: lanes.lane2_chunk(_rows(100_000), _bg_writer(store)), name="test-lane2")
    overlapped: list[float] = []
    errors: list[BaseException] = []
    job.start()
    time.sleep(0.1)
    for index in range(200):
        busy = job.is_alive()
        try:
            latency = _foreground_write(store, lock, index)
        except BaseException as exc:  # noqa: BLE001
            errors.append(exc)
            continue
        if busy:
            overlapped.append(latency)
        time.sleep(0.004)
    job.join(120)
    assert not errors, errors
    assert len(overlapped) >= 100, f"only {len(overlapped)} of 200 foreground writes overlapped the lane-2 job"
    overlapped.sort()
    p95 = overlapped[int(len(overlapped) * 0.95) - 1]
    assert p95 < 0.150, f"foreground p95 {p95 * 1000:.0f} ms (median {statistics.median(overlapped) * 1000:.0f} ms)"
    assert overlapped[-1] < 1.0
    assert _count(store, "bg") == 100_000 and _count(store, "fg") == 200
