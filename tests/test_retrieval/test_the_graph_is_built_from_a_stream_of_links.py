# Copyright (c) 2026 Varun Pratap Bhardwaj / Qualixar
# Licensed under AGPL-3.0-or-later - see LICENSE file
"""A full graph build reads its links a page at a time and yields the same graph.

On a 65k-fact / 944k-link store the build read every link at once (one JSON
document from the graph copy, then lists, tuples and dictionaries): 712 MB at its
peak, 487 MB of it still held afterwards, once an hour. Read in pages straight
into arrays it peaks at 26 MB. What must not change is the graph.
"""

from __future__ import annotations

import random
import sqlite3
import tracemalloc
from collections import defaultdict
from types import SimpleNamespace

import numpy as np
import pytest

from superlocalmemory.retrieval import adjacency_edges, adjacency_load
from superlocalmemory.retrieval.entity_channel import EntityGraphChannel
from superlocalmemory.retrieval.graph_adjacency import snapshot_from_maps
from superlocalmemory.retrieval.spreading import activate
from superlocalmemory.storage import schema as real_schema
from superlocalmemory.storage.database import DatabaseManager

N = 120


@pytest.fixture()
def db(tmp_path):
    manager = DatabaseManager(tmp_path / "memory.db")
    manager.initialize(real_schema)
    rng = random.Random(5)
    ids = [f"f{i:03d}" for i in range(N)]
    with manager.raw_connection() as conn:
        conn.execute("PRAGMA foreign_keys=OFF")
        conn.execute("INSERT INTO memories (memory_id, content) VALUES ('m', 'x')")
        conn.executemany(
            "INSERT INTO atomic_facts (fact_id, memory_id, content, canonical_entities_json) "
            "VALUES (?, 'm', ?, ?)",
            [(f, f, f'["e{i % 9}", "e{i % 4}"]') for i, f in enumerate(ids)])
        kinds = ("entity", "temporal", "semantic", "causal")
        rows = []
        for k in range(1500):
            a, b = rng.choice(ids), rng.choice(ids + ["not-a-visible-fact"])
            rows.append((f"x{k}", "default", a, b, kinds[k % 4], rng.choice((0.25, 0.5, 0.75, 1.0))))
        rows.append(("other", "someone-else", ids[0], ids[1], "entity", 1.0))
        conn.executemany(
            "INSERT OR IGNORE INTO graph_edges (edge_id, profile_id, source_id, target_id, edge_type, weight) "
            "VALUES (?, ?, ?, ?, ?, ?)", rows)
        conn.executemany(
            "INSERT INTO fact_importance (fact_id, profile_id, pagerank_score, community_id, computed_at) "
            "VALUES (?, 'default', ?, ?, '2026-12-31')",
            [(f, i / 1000, i % 5) for i, f in enumerate(ids[:-7])])
    yield manager
    manager.close()


def _reference(db):
    """The original build: every link into dictionaries, then arrays."""
    channel = EntityGraphChannel(db)
    channel._load_entity_maps("default")
    channel._load_graph_metrics("default")
    adj = defaultdict(list)
    for row in db.execute("SELECT DISTINCT source_id, target_id, weight FROM graph_edges "
                          "WHERE profile_id = 'default'"):
        a, b, w = tuple(row)
        adj[a].append((b, w))
        adj[b].append((a, w))
    seen = channel._visible_fact_ids
    adj = {n: [(m, w) for m, w in ns if m in seen] for n, ns in adj.items() if n in seen}
    return snapshot_from_maps(adj, channel._entity_to_facts, channel._fact_to_entities,
                              channel._graph_metrics, source="sqlite", profile_id="default", nodes=seen)


def _same(a, b) -> None:
    assert a.node_ids == b.node_ids and a.node_index == b.node_index
    for name in ("indptr", "indices", "weights", "pagerank", "community"):
        x, y = getattr(a, name), getattr(b, name)
        assert x.dtype == y.dtype and np.array_equal(x, y), name
    assert a.entity_to_facts == b.entity_to_facts and a.fact_to_entities == b.fact_to_entities
    assert (a.has_metrics, a.edge_count, a.fact_count) == (b.has_metrics, b.edge_count, b.fact_count)


@pytest.mark.parametrize("page", [1, 7, 500, 100_000])
def test_the_streamed_graph_is_the_original_graph(db, monkeypatch, page) -> None:
    monkeypatch.setattr(adjacency_edges, "PAGE_ROWS", page)
    slot = EntityGraphChannel(db)._load_adjacency_from_db("default")
    want = _reference(db)
    assert want.edge_count > 500, "fixture exercises nothing"
    _same(slot.snapshot, want)


def test_the_walk_scores_are_identical(db) -> None:
    new = EntityGraphChannel(db)._load_adjacency_from_db("default").snapshot
    old = _reference(db)
    for seeds in (["e1"], ["e2", "e3"], ["e8"]):
        a, b = (activate(s, seeds, decay=0.7, threshold=0.05, max_hops=4).scores for s in (new, old))
        assert np.array_equal(a, b) and a.any()


def test_no_read_returns_more_than_a_page(db, monkeypatch) -> None:
    monkeypatch.setattr(adjacency_edges, "PAGE_ROWS", 100)
    sizes = []
    real = db.execute

    def spy(sql, params=()):
        rows = real(sql, params)
        if "source_id, target_id, weight" in sql:
            sizes.append(len(rows))
        return rows

    monkeypatch.setattr(db, "execute", spy)
    EntityGraphChannel(db)._load_adjacency_from_db("default")
    assert len(sizes) > 5 and max(sizes) <= 100


def test_a_store_that_ignores_the_page_cursor_does_not_loop_forever() -> None:
    rows = [{"source_id": "a", "target_id": "b", "weight": 0.5}]
    fake = SimpleNamespace(execute=lambda sql, params=(): list(rows))
    pages = list(adjacency_edges.edge_pages(fake, "default"))
    assert pages == [[("a", "b", 0.5)]]


def test_the_graph_copy_answers_when_the_store_cannot_be_read(db, monkeypatch) -> None:
    from superlocalmemory.graph import cozo_adjacency

    real = db.execute

    def broken(sql, params=()):
        if "source_id, target_id, weight" in sql:
            raise sqlite3.OperationalError("disk I/O error")
        return real(sql, params)

    monkeypatch.setattr(db, "execute", broken)
    source = SimpleNamespace(name="cozo", edges=lambda *a, **k: [("f000", "f001", 0.75)])
    monkeypatch.setattr(cozo_adjacency, "adjacency_source", lambda: source)
    slot = EntityGraphChannel(db)._load_adjacency_from_db("default")
    assert slot.adjacency_source_name == "cozo" and slot.snapshot.edge_count == 1


def test_the_build_peak_does_not_hold_every_link_as_python_objects(tmp_path) -> None:
    """20,000 links: well under what a dictionary of neighbour tuples needs."""
    ids = [f"fact-{i:05d}" for i in range(500)]
    index = {f: i for i, f in enumerate(ids)}
    pages = ([(ids[(p * 7 + k) % 500], ids[(p + k * 3) % 500], 0.5) for k in range(200)] for p in range(100))
    tracemalloc.start()
    adjacency_edges.csr_from_pages(pages, index)
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    assert peak < 6_000_000, f"{peak / 1e6:.1f} MB"


def test_the_loader_no_longer_builds_a_neighbour_dictionary(db) -> None:
    slot = EntityGraphChannel(db)._load_adjacency_from_db("default")
    assert slot.adj == {}
    assert adjacency_load.load_adjacency_from_db is not None
