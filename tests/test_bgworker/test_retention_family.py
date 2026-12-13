"""Retention's selection runs in the worker; the daemon only removes (plan 4.2.37, WP-5 (a))."""

from __future__ import annotations

import json
from concurrent.futures import Future

import pytest

from superlocalmemory.core import bgworker
from superlocalmemory.core.bgworker.jobs import retention
from tests.test_storage.test_maintenance_hands_back_the_write_lock import _fill_expired, store  # noqa: F401


def _left(db) -> int:
    return db.execute("SELECT COUNT(*) AS c FROM consolidation_log")[0]["c"]


def _as_the_worker_would(db, sent: list):
    def submit(family, args, **kwargs):
        sent.append(family)
        payload = json.loads(json.dumps(retention.FAMILY.compute(args)))
        retention.FAMILY.validate(payload)
        future: Future = Future()
        future.set_result(retention.FAMILY.apply(db, payload, None))
        return future

    return submit


def test_the_worker_finds_and_the_daemon_removes_in_rounds(store, monkeypatch) -> None:  # noqa: F811
    _fill_expired(store, 250)
    sent: list = []
    monkeypatch.setattr(bgworker, "try_submit", _as_the_worker_would(store, sent))
    monkeypatch.setattr(retention, "BATCH", 100)

    removed = retention.sweep(store)

    assert removed["consolidation_log"] == 250 and _left(store) == 0
    assert len(sent) == 3


@pytest.mark.parametrize("outcome", ["no worker", "worker failed"])
def test_without_a_working_worker_the_sweep_still_happens(store, monkeypatch, outcome: str) -> None:  # noqa: F811
    _fill_expired(store, 30)

    def submit(family, args, **kwargs):
        if outcome == "no worker":
            return None
        future: Future = Future()
        future.set_exception(RuntimeError("boom"))
        return future

    monkeypatch.setattr(bgworker, "try_submit", submit)

    assert retention.sweep(store)["consolidation_log"] == 30
    assert _left(store) == 0


def test_computing_removes_nothing(store) -> None:  # noqa: F811
    _fill_expired(store, 5)

    payload = retention.FAMILY.compute({"db_path": str(store.db_path), "batch": 100})

    assert len(payload["selected"]["consolidation_log"]["rowids"]) == 5 and _left(store) == 5


@pytest.mark.parametrize("broken", [
    {}, {"batch": 10, "selected": []}, {"batch": 10, "selected": {"atomic_facts": {"rowids": [1]}}},
    {"batch": 10, "selected": {"consolidation_log": {"rowids": ["1; DROP TABLE x"]}}},
])
def test_only_registered_tables_and_row_numbers_are_accepted(broken: dict) -> None:
    with pytest.raises(ValueError):
        retention.FAMILY.validate(broken)
