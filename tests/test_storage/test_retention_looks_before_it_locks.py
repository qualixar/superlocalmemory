"""Retention finds the expired rows without the writer lock and only removes under it (plan 4.2.37, WP-5 (a)).

Finding the rows was the slow part of a piece (held 0.7 s on a real store) and it ran inside the lock a save
needs.
"""

from __future__ import annotations

from contextlib import closing

from superlocalmemory.storage import retention_policy as rp
from superlocalmemory.storage.models import AtomicFact, MemoryRecord
from superlocalmemory.storage.read_only import open_read_only
from superlocalmemory.storage.write_lock import get_write_lock
from tests.test_storage.test_maintenance_hands_back_the_write_lock import _fill_expired, store  # noqa: F401


def _count(db, table: str = "consolidation_log") -> int:
    return db.execute(f"SELECT COUNT(*) AS c FROM {table}")[0]["c"]


def _reader(db):
    return lambda: closing(open_read_only(db.db_path))


def test_the_search_holds_no_lock_and_the_result_is_the_same(store, monkeypatch) -> None:  # noqa: F811
    _fill_expired(store, 250)
    held: list = []
    real = rp.select_expired

    def probe(conn, policy, limit):
        held.append(get_write_lock(store.db_path)._is_owned())
        return real(conn, policy, limit)

    monkeypatch.setattr(rp, "select_expired", probe)

    removed = rp.run_retention_bounded(store.raw_connection, open_reader=_reader(store), batch_size=100)

    assert removed["consolidation_log"] == 250 and _count(store) == 0
    assert held and not any(held)


def test_a_row_that_stopped_qualifying_between_the_two_steps_is_kept(store) -> None:  # noqa: F811
    _fill_expired(store, 3)
    policy = rp.REGISTERED_POLICIES["consolidation_log"]
    with _reader(store)() as conn:
        found = rp.select_expired(conn, policy, 10)
    # Its row id now belongs to something recent.
    store.execute("UPDATE consolidation_log SET timestamp = datetime('now') WHERE action_id = 'a1'")

    with store.raw_connection() as conn:
        assert rp.delete_selected(conn, policy, found) == 2
    assert _count(store) == 1


def test_a_cap_removes_the_same_rows_either_way(store) -> None:  # noqa: F811
    policy = rp.REGISTERED_POLICIES["fact_access_log"]
    store.store_memory(MemoryRecord(memory_id="m1", profile_id="default", content="parent"))
    fact = store.store_fact(AtomicFact(memory_id="m1", profile_id="default", content="read often"))
    rows = [(f"l{i}", fact, "default", f"2020-01-{1 + i % 28:02d}T00:00:{i % 60:02d}Z") for i in range(int(
        policy.cap_per_key) + 40)]
    with store.raw_connection() as conn:
        conn.executemany("INSERT INTO fact_access_log (log_id, fact_id, profile_id, accessed_at)"
                         " VALUES (?, ?, ?, ?)", rows)
        expected = rp.apply_policy(conn, policy, dry_run=True)
    assert expected == 40

    removed = rp.run_retention_bounded(store.raw_connection, open_reader=_reader(store), batch_size=16)

    assert removed["fact_access_log"] == expected
    assert _count(store, "fact_access_log") == int(policy.cap_per_key)
