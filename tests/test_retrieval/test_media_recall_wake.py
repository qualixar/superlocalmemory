# Copyright (c) 2026 Varun Pratap Bhardwaj / Qualixar
# Licensed under AGPL-3.0-or-later - see LICENSE file
"""A text recall never wakes the 3.4-3.8 GB picture worker (4.2.37, plan 2.2 and rulings Q5).

4.2.36: every recall on a profile with even two pictures asked the picture worker for a query vector,
and a cold worker was started for it (``embed_query`` called ``warm_up``). The model then sat in
memory for two minutes, and under memory pressure the monitor killed the wrong worker (WP-2).

Now only a picture question wakes it. Other recalls get the non-fault status ``idle`` and nothing
starts. A warm worker is still used by every recall, but only picture questions keep it alive.
``SLM_MEDIA_RECALL_WAKE`` = intent (default) | always (4.2.36 behaviour) | never.
"""

from __future__ import annotations

import pytest

from superlocalmemory.retrieval import channel_status as chstat
from superlocalmemory.retrieval.media_channel import MediaChannel, media_intent

from ._media_support import MemoryDb, make_store, mid, unit


class WakeClient:
    """A picture worker stand-in that records how it was used."""

    model_id = "fake-model"

    def __init__(self, vector=None, warm=False) -> None:
        self.vector, self.warm = vector, warm
        self.warm_ups = 0
        self.queries: list[tuple[str, bool]] = []

    def is_warm(self) -> bool:
        return self.warm

    def warm_up(self) -> None:
        self.warm_ups += 1

    def embed_query(self, text, *, wait_s=0.3, keep_alive=True):
        self.queries.append((text, keep_alive))
        return self.vector if self.warm else None


@pytest.fixture
def world(tmp_path):
    db = MemoryDb()
    db.add("m1", "f1")
    store = make_store(tmp_path, [(mid(1), "image", "m1", unit(0)), (mid(2), "image", "m1", unit(1))])
    yield store, db
    store.close()


def _channel(store, client, db):
    return MediaChannel(lambda: store, lambda: client, db)


@pytest.fixture(autouse=True)
def _default_policy(monkeypatch):
    monkeypatch.delenv("SLM_MEDIA_RECALL_WAKE", raising=False)


def test_a_text_recall_never_wakes_a_cold_worker(world) -> None:
    store, db = world
    client = WakeClient()
    assert _channel(store, client, db).prepare("what did we decide about pricing", "default") == (None, chstat.IDLE)
    assert client.warm_ups == 0 and client.queries == []


def test_idle_is_not_a_fault() -> None:
    assert chstat.IDLE == "idle" and chstat.IDLE in chstat.ALL_STATUSES
    assert chstat.is_fault(chstat.IDLE) is False


def test_a_picture_question_wakes_a_cold_worker_and_says_warming(world) -> None:
    store, db = world
    client = WakeClient()
    channel = _channel(store, client, db)
    for _ in range(3):
        assert channel.prepare("find the screenshot of the error", "default") == (None, chstat.WARMING)
    assert client.warm_ups == 3  # one request each; the client's own warm_up is single-flight
    assert client.queries == []


def test_a_warm_worker_serves_a_picture_question_and_is_kept_alive(world) -> None:
    store, db = world
    client = WakeClient(vector=unit(0), warm=True)
    assert _channel(store, client, db).prepare("the screenshot of the error", "default") == (unit(0), None)
    assert client.queries == [("the screenshot of the error", True)]


def test_a_warm_worker_serves_a_text_question_but_is_not_kept_alive(world) -> None:
    store, db = world
    client = WakeClient(vector=unit(0), warm=True)
    assert _channel(store, client, db).prepare("what did we decide about pricing", "default") == (unit(0), None)
    assert client.queries == [("what did we decide about pricing", False)]


def test_the_old_behaviour_is_available_behind_the_flag(world, monkeypatch) -> None:
    monkeypatch.setenv("SLM_MEDIA_RECALL_WAKE", "always")
    store, db = world
    client = WakeClient()
    assert _channel(store, client, db).prepare("what did we decide about pricing", "default") == (None, chstat.WARMING)
    assert client.warm_ups == 1


def test_never_wakes_nothing_even_for_a_picture_question(world, monkeypatch) -> None:
    monkeypatch.setenv("SLM_MEDIA_RECALL_WAKE", "never")
    store, db = world
    client = WakeClient()
    assert _channel(store, client, db).prepare("the screenshot of the error", "default") == (None, chstat.IDLE)
    assert client.warm_ups == 0


@pytest.mark.parametrize("query", [
    "find the screenshot of the error", "that PHOTO from the trip", "which diagram showed the queue",
    "the scanned receipt", "pdf about taxes", "a slide with the roadmap", "whiteboard notes", "our logo",
    "screen shot of the login", "images of the office"])
def test_picture_words_are_media_intent(query) -> None:
    assert media_intent(query) is True


@pytest.mark.parametrize("query", [
    "what did we decide about pricing", "who owns the release", "homepage redesign", "imagine the outcome",
    "the figurehead of the project", "", "pagerank scores"])
def test_ordinary_questions_are_not_media_intent(query) -> None:
    assert media_intent(query) is False


def test_the_worker_client_no_longer_starts_a_worker_to_answer_a_query() -> None:
    from superlocalmemory.runtimes.worker_client import MediaWorkerClient

    client = MediaWorkerClient.__new__(MediaWorkerClient)
    started: list[bool] = []
    client.is_warm = lambda: False
    client.warm_up = lambda: started.append(True)
    assert client.embed_query("anything") is None
    assert started == [], "embed_query started the picture worker for a plain query"


def test_a_query_without_keep_alive_does_not_push_the_idle_deadline_later(monkeypatch) -> None:
    import threading

    from superlocalmemory.runtimes import worker_client as wc

    armed: list[float] = []

    class FakeTimer:
        def __init__(self, interval, fn):
            armed.append(interval)
            self.daemon = False

        def start(self):
            pass

        def cancel(self):
            pass

    clock = {"now": 1000.0}
    monkeypatch.setattr(wc.time, "monotonic", lambda: clock["now"])
    monkeypatch.setattr(threading, "Timer", FakeTimer)
    client = wc.MediaWorkerClient.__new__(wc.MediaWorkerClient)
    client.idle_s, client.rss_limit_mb, client._timer, client._idle_deadline = 120.0, 0, None, None
    monkeypatch.setattr(wc.MediaWorkerClient, "pid", property(lambda self: 4242))

    client._after_request()                      # a picture request arms the full 120 s
    clock["now"] += 100
    client._after_request(remaining=client._idle_remaining())  # a text query 100 s later: 20 s left, not 120
    assert armed == [120.0, pytest.approx(20.0)]


def _bare_client(wc, monkeypatch, armed):
    import threading

    class FakeTimer:
        def __init__(self, interval, fn):
            armed.append(interval)
            self.daemon = False

        def start(self):
            pass

        def cancel(self):
            pass

    monkeypatch.setattr(threading, "Timer", FakeTimer)
    client = wc.MediaWorkerClient.__new__(wc.MediaWorkerClient)
    client.idle_s, client.rss_limit_mb, client._timer, client._idle_deadline = 120.0, 0, None, None
    client._lock = threading.Lock()
    monkeypatch.setattr(wc.MediaWorkerClient, "pid", property(lambda self: 4242))
    return client


def test_a_text_query_at_the_idle_deadline_never_leaves_the_worker_without_a_timer(monkeypatch) -> None:
    """Opus review F3-1: remaining ~0 armed Timer(0) while the request still held the lock; the timer
    thread found the lock busy and returned, and nothing re-armed it: a 3.4 GB worker lived forever."""
    from superlocalmemory.runtimes import worker_client as wc

    armed: list[float] = []
    client = _bare_client(wc, monkeypatch, armed)
    client._after_request(remaining=0.0)
    assert armed and armed[-1] >= wc._MIN_REARM_S


def test_an_expiry_that_finds_the_worker_busy_rearms_instead_of_giving_up(monkeypatch) -> None:
    from superlocalmemory.runtimes import worker_client as wc

    armed: list[float] = []
    client = _bare_client(wc, monkeypatch, armed)
    stopped: list[bool] = []
    client._stop_locked = lambda graceful: stopped.append(graceful)
    client._lock.acquire()  # a request is running
    client._idle_expired()
    client._lock.release()
    assert stopped == [] and armed == [wc._MIN_REARM_S]


def test_an_expiry_does_not_stop_a_worker_whose_deadline_was_extended(monkeypatch) -> None:
    from superlocalmemory.runtimes import worker_client as wc

    armed: list[float] = []
    client = _bare_client(wc, monkeypatch, armed)
    stopped: list[bool] = []
    client._stop_locked = lambda graceful: stopped.append(graceful)
    client._idle_deadline = wc.time.monotonic() + 30.0  # a picture question extended it meanwhile
    client._idle_expired()
    assert stopped == [] and armed and armed[-1] > 1.0


def test_a_failed_warm_up_does_not_leave_a_half_loaded_worker_running(monkeypatch) -> None:
    """Opus review F3-2: a load that raises after the spawn used to leave the process with no timer."""
    import threading

    from superlocalmemory.runtimes import worker_client as wc

    client = wc.MediaWorkerClient.__new__(wc.MediaWorkerClient)
    client._lock, client._warming, client._halted = threading.Lock(), threading.Event(), False
    client._proc = None
    killed = threading.Event()

    def boom():
        raise RuntimeError("model load timed out")

    client._start_locked = boom
    client._kill = killed.set
    monkeypatch.setattr(wc.MediaWorkerClient, "is_warm", lambda self: False)
    client.warm_up()
    assert killed.wait(5), "the failed warm-up did not stop the worker"
