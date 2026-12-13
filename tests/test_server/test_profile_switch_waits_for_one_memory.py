"""A profile switch must wait for the memory being saved in the background.

On a 3 GB store, finishing one saved memory took longer than the switch's
5-second drain, so every dashboard switch failed with 503 (13 Dec 2026). The
runtime lets a switch wait up to 30 seconds for background units, but the
background writer took an ordinary lease that the switch did not wait for.
"""

from __future__ import annotations

import threading
import time

from superlocalmemory.daemon import materializer
from superlocalmemory.server import profile_runtime
from superlocalmemory.server.profile_runtime import ProfileRuntime


def test_a_switch_waits_for_a_memory_still_being_saved(monkeypatch) -> None:
    monkeypatch.setattr(profile_runtime, "_DRAIN_TIMEOUT_SECS", 0.2)
    monkeypatch.setattr(profile_runtime, "_BACKGROUND_SETTLE_SECS", 5.0)
    runtime = ProfileRuntime("default")
    started, finished = threading.Event(), []

    def slow_save(_engine):
        started.set()
        time.sleep(0.8)  # longer than the drain, shorter than the settle
        finished.append(time.monotonic())
        return (1, 0)

    writer = threading.Thread(
        target=materializer.run_operation, args=(runtime, lambda: object(), slow_save))
    writer.start()
    assert started.wait(2)

    snapshot = runtime.transition("work", lambda prior, target: None)
    writer.join(2)

    assert snapshot.profile_id == "work"
    assert finished, "the switch must not cut the save short"


def test_no_new_save_starts_while_a_switch_waits() -> None:
    runtime = ProfileRuntime("default")
    calls = []

    with runtime.pausing_background():
        result = materializer.run_operation(runtime, lambda: object(), calls.append)

    assert result is None and calls == []
