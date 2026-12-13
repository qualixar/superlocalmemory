"""``remember``'s durable write does not queue behind background writers (plan 4.2.37, 2.1: lane 1 always wins).

Every memory.db writer in the daemon takes one lock. Maintenance, enrichment and consolidation each re-take it
in loops, so a save waited for all of them in turn: measured at 1 to 2.7 s during a maintenance cycle. The
canonical writer now goes to the front: background writers stand aside while it is waiting.
"""

from __future__ import annotations

import sqlite3
import threading
import time
from pathlib import Path

import pytest

from superlocalmemory.storage import write_lock
from superlocalmemory.storage.write_coordinator import WriteCoordinator


def _hold(lock, seconds: float, started: threading.Event | None = None, order: list | None = None,
          name: str = "") -> threading.Thread:
    def run() -> None:
        with lock:
            if order is not None:
                order.append(name)
            if started is not None:
                started.set()
            time.sleep(seconds)

    thread = threading.Thread(target=run, daemon=True)
    thread.start()
    return thread


def _queue_behind(lock, order: list, count: int = 4, seconds: float = 0.25) -> list[threading.Thread]:
    started = threading.Event()
    threads = [_hold(lock, seconds, started, order, "holder")]
    assert started.wait(2)
    threads += [_hold(lock, seconds, order=order, name=f"background-{i}") for i in range(count)]
    time.sleep(0.05)  # they are all waiting now
    return threads


def test_a_foreground_writer_goes_next_however_many_are_waiting(tmp_path: Path) -> None:
    lock = write_lock.get_write_lock(tmp_path / "memory.db")
    order: list = []
    threads = _queue_behind(lock, order)

    with write_lock.foreground():
        asked = time.monotonic()
        with lock:
            waited = time.monotonic() - asked
            order.append("save")
    for thread in threads:
        thread.join(5)

    assert order[:2] == ["holder", "save"]
    assert waited < 0.4


def test_the_canonical_writer_is_a_foreground_writer(tmp_path: Path) -> None:
    db = tmp_path / "memory.db"
    with sqlite3.connect(db) as conn:
        conn.execute("CREATE TABLE notes (text TEXT)")
    coordinator = WriteCoordinator(db, owner_id="test")
    assert coordinator.claim_ownership() is True
    coordinator.start()
    try:
        threads = _queue_behind(write_lock.get_write_lock(db), [])
        asked = time.monotonic()
        coordinator.execute("INSERT INTO notes VALUES ('saved')", timeout=10)
        waited = time.monotonic() - asked
        for thread in threads:
            thread.join(5)
    finally:
        coordinator.stop()
        coordinator.release_ownership()

    assert waited < 0.5


def test_a_thread_that_already_holds_the_lock_is_never_made_to_stand_aside(tmp_path: Path) -> None:
    lock = write_lock.get_write_lock(tmp_path / "memory.db")
    done = threading.Event()

    def background() -> None:
        with lock:
            waiter.start()
            time.sleep(0.1)  # the foreground writer is now waiting for us
            with lock:  # re-entry must not wait for it
                done.set()

    def save() -> None:
        with write_lock.foreground(), lock:
            pass

    waiter = threading.Thread(target=save, daemon=True)
    worker = threading.Thread(target=background, daemon=True)
    worker.start()

    assert done.wait(2)
    worker.join(2)
    waiter.join(2)


def test_a_non_blocking_background_try_is_refused_while_a_save_is_waiting(tmp_path: Path) -> None:
    lock = write_lock.get_write_lock(tmp_path / "memory.db")
    release = threading.Event()
    held = threading.Event()

    def holder() -> None:
        with lock:
            held.set()
            release.wait(5)

    def save() -> None:
        with write_lock.foreground(), lock:
            time.sleep(0.2)

    threads = [threading.Thread(target=t, daemon=True) for t in (holder, save)]
    threads[0].start()
    assert held.wait(2)
    threads[1].start()
    time.sleep(0.05)

    assert lock.acquire(blocking=False) is False
    assert lock.acquire(timeout=0.05) is False
    release.set()
    for thread in threads:
        thread.join(2)
    assert lock.acquire(blocking=False) is True
    lock.release()


def test_background_work_is_delayed_but_never_shut_out(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    lock = write_lock.get_write_lock(tmp_path / "memory.db")
    monkeypatch.setattr(write_lock, "BACKGROUND_PATIENCE_S", 0.3)
    stop = threading.Event()

    def saves() -> None:
        with write_lock.foreground():
            while not stop.is_set():
                with lock:
                    time.sleep(0.02)

    threads = [threading.Thread(target=saves, daemon=True) for _ in range(3)]
    for thread in threads:
        thread.start()
    time.sleep(0.1)
    try:
        asked = time.monotonic()
        assert lock.acquire(timeout=5) is True
        lock.release()
        assert time.monotonic() - asked < 2
    finally:
        stop.set()
        for thread in threads:
            thread.join(2)


@pytest.mark.parametrize("who", ["background", "save"])
def test_a_writer_that_loops_cannot_keep_a_waiting_one_out(tmp_path: Path, who: str) -> None:
    """Release and take again at once, as enrichment does per edge. A waiter must be next, not last."""
    lock = write_lock.get_write_lock(tmp_path / "memory.db")
    stop = threading.Event()

    def looper() -> None:
        while not stop.is_set():
            with lock:
                time.sleep(0.01)

    thread = threading.Thread(target=looper, daemon=True)
    thread.start()
    time.sleep(0.05)
    worst = 0.0
    try:
        for _ in range(20):
            asked = time.monotonic()
            if who == "save":
                with write_lock.foreground(), lock:
                    pass
            else:
                with lock:
                    pass
            worst = max(worst, time.monotonic() - asked)
            time.sleep(0.005)
    finally:
        stop.set()
        thread.join(2)

    assert worst < 0.2


def test_giving_up_leaves_the_lock_usable(tmp_path: Path) -> None:
    lock = write_lock.get_write_lock(tmp_path / "memory.db")
    release = threading.Event()
    holder = _hold(lock, 0.2)
    time.sleep(0.05)

    assert lock.acquire(timeout=0.01) is False
    assert lock.acquire(timeout=5) is True
    lock.release()
    holder.join(2)
    release.set()
    with pytest.raises(RuntimeError):
        lock.release()


def test_it_still_answers_who_owns_it(tmp_path: Path) -> None:
    lock = write_lock.get_write_lock(tmp_path / "memory.db")
    assert lock._is_owned() is False
    with lock:
        assert lock._is_owned() is True
    assert lock is write_lock.get_write_lock(tmp_path / "." / "memory.db")
