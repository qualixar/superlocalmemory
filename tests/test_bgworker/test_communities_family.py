"""Entity communities are computed in the worker and written by the daemon (plan 4.2.37, WP-5 (a))."""

from __future__ import annotations

import json
import re
import sqlite3
from concurrent.futures import Future

import pytest

from superlocalmemory.core import bgworker
from superlocalmemory.core.bgworker.jobs import communities
from superlocalmemory.core.entity_community import EntityCommunityBuilder
from superlocalmemory.storage.models import AtomicFact, MemoryRecord


def _rows(db) -> list[tuple]:
    return sorted((r["entity_id"], r["community_id"]) for r in db.execute(
        "SELECT entity_id, community_id FROM entity_communities WHERE profile_id = 'default'", ()))


@pytest.fixture
def entity_db(engine_with_mock_deps):
    db = engine_with_mock_deps._db
    db.store_memory(MemoryRecord(memory_id="m-1", profile_id="default", content="parent"))
    for i in range(12):
        group = "abc" if i % 2 else "xyz"
        db.store_fact(AtomicFact(memory_id="m-1", profile_id="default", content=f"fact {i}",
                                 canonical_entities=[group[i % 3], group[(i + 1) % 3]]))
    return db


def _payload(db) -> dict:
    return json.loads(json.dumps(communities.FAMILY.compute(
        {"db_path": str(db.db_path), "profile_id": "default"})))


def test_the_worker_finds_the_same_communities_as_the_daemon_did(entity_db) -> None:
    EntityCommunityBuilder(entity_db).compute_and_store("default")
    in_daemon = _rows(entity_db)
    assert in_daemon
    entity_db.execute("DELETE FROM entity_communities", ())

    payload = _payload(entity_db)
    communities.FAMILY.validate(payload)
    report = communities.FAMILY.apply(entity_db, payload, None)

    assert _rows(entity_db) == in_daemon
    assert report == {"entity_count": len(in_daemon), "community_count": len({c for _, c in in_daemon})}


def test_compute_cannot_write_and_apply_writes_only_its_table(entity_db, monkeypatch) -> None:
    statements: list[str] = []
    real = sqlite3.connect

    def spying(*a, **k):
        conn = real(*a, **k)
        conn.set_trace_callback(statements.append)
        return conn

    monkeypatch.setattr(sqlite3, "connect", spying)
    payload = _payload(entity_db)
    assert not [s for s in statements if re.match(r"\s*(INSERT|UPDATE|DELETE)", s, re.I)]
    statements.clear()

    communities.FAMILY.apply(entity_db, payload, None)

    written = {m.group(1).lower() for s in statements
               for m in [re.match(r"\s*(?:INSERT(?: OR \w+)? INTO|UPDATE|DELETE FROM)\s+(\w+)", s, re.I)] if m}
    assert written == set(communities.FAMILY.allow)


@pytest.mark.parametrize("broken", [
    {"rows": []}, {"profile_id": "default", "rows": [["only-one"]]},
    {"profile_id": "default", "rows": [["entity", "not-a-number"]]}, {"profile_id": "default", "rows": None},
])
def test_a_malformed_answer_is_refused(broken: dict) -> None:
    with pytest.raises(ValueError):
        communities.FAMILY.validate(broken)


def test_the_daemon_uses_the_worker_when_it_is_ready(entity_db, monkeypatch) -> None:
    sent: list = []

    def fake(family, args, **kwargs):
        sent.append(family)
        future: Future = Future()
        future.set_result({"entity_count": 7, "community_count": 2})
        return future

    monkeypatch.setattr(bgworker, "try_submit", fake)

    assert communities.run(entity_db, "default") == {"entity_count": 7, "community_count": 2}
    assert sent == ["communities"]


@pytest.mark.parametrize("outcome", ["no worker", "worker failed"])
def test_without_a_working_worker_it_is_done_here_as_before(entity_db, monkeypatch, outcome: str) -> None:
    def fake(family, args, **kwargs):
        if outcome == "no worker":
            return None
        future: Future = Future()
        future.set_exception(RuntimeError("boom"))
        return future

    monkeypatch.setattr(bgworker, "try_submit", fake)

    report = communities.run(entity_db, "default")

    assert report["entity_count"] == len(_rows(entity_db)) > 0
