# Copyright (c) 2026 Varun Pratap Bhardwaj / Qualixar
# Licensed under AGPL-3.0-or-later - see LICENSE file
# Part of SuperLocalMemory V3 | https://qualixar.com | https://varunpratap.com

"""Links from the store into arrays, never all of them as Python objects.

A link costs 32 bytes in the graph recall walks and roughly 500 on the way there
when every row is fetched, copied into a tuple and appended to two neighbour lists.
At 944k links that was most of a gigabyte, allocated again at every hourly rebuild
and partly kept by the allocator. Here a page of rows is read, turned into three
numbers per link, and dropped before the next is read.
"""

from __future__ import annotations

from array import array
from collections.abc import Iterable, Iterator, Mapping
from typing import Any

import numpy as np

from superlocalmemory.storage.database import _scope_where

#: Rows read at once: about 7 MB of Python objects.
PAGE_ROWS = 20_000

Link = tuple[str, str, float]


def edge_pages(db: Any, profile_id: str, *, include_global: bool = False,
               include_shared: bool = False) -> Iterator[list[Link]]:
    """The scope's links in rowid order, ``PAGE_ROWS`` at a time.

    Each page is its own short read, so a writer never waits for the whole graph.
    A link written meanwhile is past the watermark the caller took first and is
    applied again by the write follower (retrieval/graph_catchup.read_watermark).
    """
    where, params = _scope_where(
        profile_id, include_global=include_global, include_shared=include_shared)
    after = -1
    while True:
        rows = [dict(r) for r in db.execute(
            f"SELECT rowid AS rid, source_id, target_id, weight FROM graph_edges "
            f"WHERE {where} AND rowid > ? ORDER BY rowid LIMIT ?",
            (*params, after, PAGE_ROWS))]
        if not rows:
            return
        yield [(r["source_id"], r["target_id"], float(r["weight"])) for r in rows]
        last = rows[-1].get("rid")
        if len(rows) < PAGE_ROWS or last is None or last <= after:
            return  # the end, or a stand-in store that ignores the cursor
        after = last


def csr_from_pages(pages: Iterable[Iterable[Link]], node_index: Mapping[str, int]
                   ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """``(indptr, indices, weights)``: every link in both endpoints' rows.

    Exactly the arrays ``graph_adjacency.snapshot_from_maps`` builds: rows in node
    order, each row sorted by neighbour then weight. Links naming a fact outside
    ``node_index`` are dropped. A pair joined twice by the same weight (one link per
    type) is kept once: the walk takes a maximum, so a repeat cannot change it.
    """
    source, target, weight = array("q"), array("q"), array("d")
    find = node_index.get
    for page in pages:
        for a, b, w in page:
            i, j = find(a), find(b)
            if i is not None and j is not None:
                source.append(i)
                target.append(j)
                weight.append(w)
    n = len(node_index)
    src, dst, w = _distinct(np.frombuffer(source, dtype=np.int64) if source else np.zeros(0, np.int64),
                            np.frombuffer(target, dtype=np.int64) if target else np.zeros(0, np.int64),
                            np.frombuffer(weight, dtype=np.float64) if weight else np.zeros(0))
    rows, cols = np.concatenate((src, dst)), np.concatenate((dst, src))
    weights = np.concatenate((w, w))
    order = np.lexsort((weights, cols, rows))
    indptr = np.zeros(n + 1, dtype=np.int64)
    np.cumsum(np.bincount(rows, minlength=n), out=indptr[1:])
    return indptr, cols[order], weights[order]


def _distinct(src: np.ndarray, dst: np.ndarray, weight: np.ndarray):
    """The links without exact repeats (same source, target and weight)."""
    if not src.size:
        return src, dst, weight
    order = np.lexsort((weight, dst, src))
    src, dst, weight = src[order], dst[order], weight[order]
    first = np.ones(src.size, dtype=bool)
    first[1:] = (src[1:] != src[:-1]) | (dst[1:] != dst[:-1]) | (weight[1:] != weight[:-1])
    return src[first], dst[first], weight[first]


__all__ = ["PAGE_ROWS", "csr_from_pages", "edge_pages"]
