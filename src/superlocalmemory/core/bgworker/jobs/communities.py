# Copyright (c) 2026 Varun Pratap Bhardwaj / Qualixar
# Licensed under AGPL-3.0-or-later - see LICENSE file
"""Entity communities (Louvain over which entities appear together) as a job family.

``compute`` reads the store read-only and clusters; ``apply`` replaces the profile's rows in one
transaction in the daemon. The clustering is ``EntityCommunityBuilder.detect``, the same code and seed
that ran inside the daemon before, so the communities are identical wherever it runs.
"""

from __future__ import annotations

import logging
import sqlite3
from typing import Any

from superlocalmemory.core.bgworker import registry

logger = logging.getLogger(__name__)

NAME = "communities"
_WAIT_SECONDS = 900.0


class _ReadOnlyStore:
    """The one method ``detect`` needs, over a connection that cannot write."""

    def __init__(self, conn: sqlite3.Connection) -> None:
        self._conn = conn

    def execute(self, sql: str, params: tuple = ()) -> list:
        return self._conn.execute(sql, params).fetchall()


def compute(args: dict[str, Any]) -> dict[str, Any]:
    from superlocalmemory.core.entity_community import EntityCommunityBuilder

    profile_id = str(args["profile_id"])
    conn = sqlite3.connect(f"file:{args['db_path']}?mode=ro", uri=True, timeout=10.0)
    try:
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA query_only=ON")
        mapping = EntityCommunityBuilder(_ReadOnlyStore(conn)).detect(profile_id)
    finally:
        conn.close()
    return {"profile_id": profile_id, "rows": [[entity, community] for entity, community in mapping.items()]}


def validate(payload: dict[str, Any]) -> None:
    if not isinstance(payload.get("profile_id"), str) or not payload["profile_id"]:
        raise ValueError("communities: profile_id is missing")
    rows = payload.get("rows")
    if not isinstance(rows, list):
        raise ValueError("communities: rows must be a list")
    for row in rows:
        if (not isinstance(row, (list, tuple)) or len(row) != 2 or not isinstance(row[0], str) or not row[0]
                or not isinstance(row[1], int) or isinstance(row[1], bool)):
            raise ValueError("communities: a row must be an entity and its community number")


def apply(db: Any, payload: dict[str, Any], lanes: Any) -> dict[str, int]:
    from superlocalmemory.core.entity_community import EntityCommunityBuilder

    mapping = {entity: community for entity, community in payload["rows"]}
    return EntityCommunityBuilder(db).store(str(payload["profile_id"]), mapping)


def run(db: Any, profile_id: str) -> dict[str, int]:
    """Rebuild one profile's communities: in the worker when it can, else here as before."""
    from superlocalmemory.core import bgworker
    from superlocalmemory.core.entity_community import EntityCommunityBuilder
    from superlocalmemory.storage import write_generation

    path = getattr(db, "db_path", None)
    future = None
    if path is not None:
        key = f"{NAME}:{profile_id}:{write_generation.current()}"
        future = bgworker.try_submit(NAME, {"db_path": str(path), "profile_id": profile_id}, key=key)
    if future is not None:
        try:
            report = future.result(timeout=_WAIT_SECONDS)
            if isinstance(report, dict):
                return report
        except TimeoutError:  # still running there: a second computation beside it would only double the load
            logger.warning("community detection did not finish in %.0f s; it will be applied when done",
                           _WAIT_SECONDS)
            return {"entity_count": 0, "community_count": 0}
        except Exception as exc:  # noqa: BLE001 - the same computation runs here
            logger.info("background worker could not compute communities (%s); computing here", exc)
    return EntityCommunityBuilder(db).compute_and_store(profile_id)


FAMILY = registry.register(registry.JobFamily(
    name=NAME, compute=compute, apply=apply, validate=validate, allow=frozenset({"entity_communities"}),
    priority=30, default_on=True, deadline_s=_WAIT_SECONDS, notes="Louvain over entity co-occurrence",
))
