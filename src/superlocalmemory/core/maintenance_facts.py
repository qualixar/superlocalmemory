# Copyright (c) 2026 Varun Pratap Bhardwaj / Qualixar
# Licensed under AGPL-3.0-or-later - see LICENSE file
# Part of SuperLocalMemory V3 | https://qualixar.com | https://varunpratap.com

"""The memories a maintenance pass works on, a page at a time.

WHY
---
The pass read every memory of the workspace (up to the 50,000 ceiling) through
``get_all_facts``: complete ``AtomicFact`` objects with the embedding and both
Fisher vectors as Python lists, about 100 KB each. On a 65k-fact store the daemon
went from 1.6 GB to 6-9 GB every six hours, and part of it was never handed back.
No stage reads the embedding or the Fisher mean of every memory, and no stage looks
at two memories at once.

WHAT THIS DOES
--------------
The ids are read first, with the predicate, order and ceiling ``get_all_facts``
uses, so a pass still covers the same memories in the same order whatever is saved
while it runs. Each page then reads only the columns the stages use. A memory
deleted or withheld since the ids were read is simply not in its page.
"""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any

from superlocalmemory.storage import fact_vectors as _fv
from superlocalmemory.storage.embedding_codec import decode_float_vector
from superlocalmemory.storage.json_columns import load_json_column
from superlocalmemory.storage.models import AtomicFact, MemoryLifecycle

#: Memories held at once. Also below SQLite's smallest variable limit (999).
PAGE_FACTS = 500

_COLUMNS = ("fact_id, memory_id, profile_id, content, canonical_entities_json, importance, "
            "access_count, evidence_count, created_at, lifecycle, langevin_position")


def _fact(row: dict[str, Any]) -> AtomicFact:
    """The fields the maintenance stages read; every other field is its default."""
    fact_id = row["fact_id"]
    return AtomicFact(
        fact_id=fact_id, memory_id=row["memory_id"], profile_id=row["profile_id"],
        content=row["content"], importance=row["importance"],
        access_count=row["access_count"], evidence_count=row["evidence_count"],
        created_at=row["created_at"],
        canonical_entities=load_json_column(
            row["canonical_entities_json"], [],
            column="atomic_facts.canonical_entities_json", row=fact_id),
        langevin_position=load_json_column(
            row["langevin_position"], None,
            column="atomic_facts.langevin_position", row=fact_id),
        lifecycle=(MemoryLifecycle(row["lifecycle"]) if row["lifecycle"]
                   else MemoryLifecycle.ACTIVE),
        fisher_variance=decode_float_vector(
            row["fisher_variance"], field="fisher_variance", fact_id=fact_id),
    )


def fact_pages(db: Any, profile_id: str) -> Iterator[list[AtomicFact]]:
    """The workspace's visible memories, newest first, at most ``PAGE_FACTS`` at once."""
    from superlocalmemory.storage.database import DatabaseManager, _unbounded_facts_ceiling

    if not isinstance(db, DatabaseManager):  # the small test doubles
        yield db.get_all_facts(profile_id)
        return
    visible = db.visible_fact_clause()
    ids = [row["fact_id"] for row in db.execute(
        f"SELECT fact_id FROM atomic_facts WHERE profile_id = ?{visible} "
        "ORDER BY created_at DESC LIMIT ?", (profile_id, _unbounded_facts_ceiling()))]
    variance = _fv.col_expr(db, "fisher_variance")
    for start in range(0, len(ids), PAGE_FACTS):
        page = ids[start:start + PAGE_FACTS]
        marks = ",".join("?" for _ in page)
        rows = {row["fact_id"]: dict(row) for row in db.execute(
            f"SELECT {_COLUMNS}, {variance} AS fisher_variance FROM atomic_facts "
            f"WHERE profile_id = ? AND fact_id IN ({marks}){visible}", (profile_id, *page))}
        yield [_fact(rows[fact_id]) for fact_id in page if fact_id in rows]


__all__ = ["PAGE_FACTS", "fact_pages"]
