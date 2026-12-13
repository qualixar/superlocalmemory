# Copyright (c) 2026 Varun Pratap Bhardwaj / Qualixar
# Licensed under AGPL-3.0-or-later - see LICENSE file

"""Capture derivation lineage without inventing source spans.

What is written depends on ``diagnostics.level`` (``core/config.py``). Recall
reads lineage for FACTS only (``retrieval/source_fidelity_flags``,
``core/source_fidelity_guard``). The lineage of a graph edge, a lexical row, an
entity summary or a scene says "derived from these facts", which is already
recorded by the graph and by the fact lineage, so at ``standard`` only fact
lineage is stored and the rest is derived on demand
(:func:`derive_lineage_rows`: the evidence export uses it, and
:func:`backfill_derived_lineage` writes it for a store that wants it stored).
At ``full`` every kind is stored, as before.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterator
from dataclasses import dataclass
from typing import Any


def _lineage_id(profile_id: str, object_type: str, object_id: str, operation_id: str) -> str:
    value = f"{profile_id}\0{object_type}\0{object_id}\0{operation_id}"
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _table_exists(db: Any, table: str) -> bool:
    return bool(db.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name=?", (table,),
    ))


_COMPARED = ("derivation_version", "source_status", "source_start", "source_end",
             "source_text_sha256", "source_fact_ids_json", "unresolved_reason")


def _row_values(record: dict[str, Any]) -> tuple[Any, ...]:
    return (record["derivation_version"], record["source_status"],
            record.get("source_start"), record.get("source_end"),
            record.get("source_text_sha256", ""),
            json.dumps(list(record.get("source_fact_ids", ())), separators=(",", ":")),
            record.get("unresolved_reason", ""))


def _stored_rows(db: Any, profile_id: str, operation_id: str) -> dict[str, tuple[Any, ...]]:
    """This operation's lineage rows as stored now (one indexed read)."""
    cols = ",".join(_COMPARED)
    return {str(row["lineage_id"]): tuple(row[c] for c in _COMPARED) for row in db.execute(
        f"SELECT lineage_id,{cols} FROM derivation_lineage "
        "WHERE operation_id=? AND profile_id=?", (operation_id, profile_id))}


def _record(
    db: Any,
    *,
    profile_id: str,
    object_type: str,
    object_id: str,
    operation_id: str,
    derivation_version: str,
    source_status: str,
    source_start: int | None = None,
    source_end: int | None = None,
    source_text_sha256: str = "",
    source_fact_ids: tuple[str, ...] = (),
    unresolved_reason: str = "",
) -> None:
    db.execute(
        "INSERT OR REPLACE INTO derivation_lineage "
        "(lineage_id,profile_id,object_type,object_id,operation_id,"
        "derivation_version,source_status,source_start,source_end,"
        "source_text_sha256,source_fact_ids_json,unresolved_reason) "
        "VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
        (
            _lineage_id(profile_id, object_type, object_id, operation_id),
            profile_id, object_type, object_id, operation_id,
            derivation_version, source_status, source_start, source_end,
            source_text_sha256,
            json.dumps(list(source_fact_ids), separators=(",", ":")),
            unresolved_reason,
        ),
    )


def _fact_ids(value: Any) -> tuple[str, ...]:
    try:
        decoded = json.loads(value or "[]")
    except (TypeError, ValueError):
        return ()
    if not isinstance(decoded, list):
        return ()
    return tuple(str(item) for item in decoded)


#: Bound parameters per query (SQLite's default limit is 999).
_CHUNK = 400


def _chunks(values: tuple[str, ...]) -> list[tuple[str, ...]]:
    return [values[i:i + _CHUNK] for i in range(0, len(values), _CHUNK)]


def _content_sha(content: str) -> str:
    return hashlib.sha256(content.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class LineagePlan:
    """Everything one checkpoint will write, worked out with reads only.

    Built before the checkpoint's write transaction opens and applied inside
    it (``apply_operation_lineage``), so the write lock is held for the writes
    alone. On a 22k-fact store the reads (every graph edge, summary, scene and
    lexical row of the profile) held it 2.6-4.4 s per remember.
    """

    operation_id: str
    profile_id: str
    raw_content: str
    fact_ids: tuple[str, ...]
    derivation_version: str
    present: bool
    records: tuple[dict[str, Any], ...] = ()
    #: ``(fact_id, reason)`` to withhold, atomically with the lineage rows.
    withhold: tuple[tuple[str, str], ...] = ()
    #: What each fact said when the plan was made (``None`` = missing).
    fact_hashes: tuple[tuple[str, str | None], ...] = ()

    def matches(self, *, operation_id: str, profile_id: str, raw_content: str,
                fact_ids: tuple[str, ...], derivation_version: str) -> bool:
        return (self.operation_id, self.profile_id, self.raw_content, self.fact_ids,
                self.derivation_version) == (operation_id, profile_id, raw_content,
                                             tuple(fact_ids), derivation_version)


def _fact_contents(db: Any, profile_id: str, fact_ids: tuple[str, ...]) -> dict[str, str]:
    contents: dict[str, str] = {}
    for chunk in _chunks(tuple(dict.fromkeys(fact_ids))):
        marks = ",".join("?" for _ in chunk)
        for row in db.execute(
            f"SELECT fact_id, content FROM atomic_facts WHERE profile_id=? "
            f"AND fact_id IN ({marks})", (profile_id, *chunk),
        ):
            contents[str(row["fact_id"])] = str(row["content"])
    return contents


def _from_facts(base: dict[str, Any], object_type: str, object_id: str,
                source_ids: tuple[str, ...]) -> dict[str, Any] | None:
    """The record of an object built from facts; ``None`` when none of them are this operation's."""
    if not source_ids:
        return None
    return dict(base, object_type=object_type, object_id=object_id,
                source_status="derived_from_facts", source_fact_ids=source_ids,
                unresolved_reason="direct_span_not_applicable")


def summary_record(base: dict[str, Any], object_type: str, object_id: str, fact_ids_json: Any,
                   operation_fact_ids: frozenset[str]) -> dict[str, Any] | None:
    """An entity summary or a scene that mentions some of the operation's facts."""
    return _from_facts(base, object_type, object_id, tuple(
        fid for fid in _fact_ids(fact_ids_json) if fid in operation_fact_ids))


def edge_record(base: dict[str, Any], edge_id: str, ends: tuple[str, str],
                operation_fact_ids: frozenset[str]) -> dict[str, Any] | None:
    """A graph edge touching one or both of the operation's facts."""
    return _from_facts(base, object_type="graph_edge", object_id=edge_id, source_ids=tuple(
        value for value in ends if value in operation_fact_ids))


def lexical_record(base: dict[str, Any], fact_id: str,
                   fact_lineage: dict[str, Any]) -> dict[str, Any]:
    """The lexical (BM25) row of a fact: it says what the fact's own lineage says."""
    return dict(
        base, object_type="index_bm25", object_id=fact_id,
        source_status=str(fact_lineage.get("source_status", "unresolved")),
        source_start=fact_lineage.get("source_start"), source_end=fact_lineage.get("source_end"),
        source_text_sha256=str(fact_lineage.get("source_text_sha256", "")),
        source_fact_ids=(fact_id,),
        unresolved_reason=str(fact_lineage.get("unresolved_reason", "source_fact_lineage_missing")))


def _derived_rows(
    db: Any, *, table: str, id_column: str, object_type: str, profile_id: str,
    operation_id: str, derivation_version: str, operation_fact_ids: frozenset[str],
) -> list[dict[str, Any]]:
    """Lineage of the summaries/scenes built from this operation's facts.

    Only rows whose JSON mentions one of the operation's ids are read (a
    superset, prefiltered in SQLite); each is then decoded and matched exactly
    as before. It used to decode every row of the profile.
    """
    if not operation_fact_ids or not _table_exists(db, table):
        return []
    found: dict[str, Any] = {}
    for chunk in _chunks(tuple(sorted(operation_fact_ids))):
        mentions = " OR ".join("instr(fact_ids_json, ?) > 0" for _ in chunk)
        for row in db.execute(
            f'SELECT "{id_column}",fact_ids_json FROM "{table}" '
            f"WHERE profile_id=? AND ({mentions})", (profile_id, *chunk),
        ):
            found[str(row[id_column])] = row["fact_ids_json"]
    base = dict(profile_id=profile_id, operation_id=operation_id,
                derivation_version=derivation_version)
    records = (summary_record(base, object_type, object_id, fact_ids_json, operation_fact_ids)
               for object_id, fact_ids_json in found.items())
    return [record for record in records if record is not None]


def _edge_rows(db: Any, *, profile_id: str, operation_id: str, derivation_version: str,
               operation_fact_ids: frozenset[str]) -> list[dict[str, Any]]:
    """Lineage of the graph edges touching this operation's facts (indexed reads)."""
    if not operation_fact_ids or not _table_exists(db, "graph_edges"):
        return []
    edges: dict[str, tuple[str, str]] = {}
    for chunk in _chunks(tuple(sorted(operation_fact_ids))):
        marks = ",".join("?" for _ in chunk)
        for column in ("source_id", "target_id"):
            for row in db.execute(
                f"SELECT edge_id,source_id,target_id FROM graph_edges "
                f"WHERE profile_id=? AND {column} IN ({marks})", (profile_id, *chunk),
            ):
                edges[str(row["edge_id"])] = (str(row["source_id"]), str(row["target_id"]))
    base = dict(profile_id=profile_id, operation_id=operation_id,
                derivation_version=derivation_version)
    records = (edge_record(base, edge_id, ends, operation_fact_ids) for edge_id, ends in edges.items())
    return [record for record in records if record is not None]


def _indexed_ids(db: Any, profile_id: str, fact_ids: frozenset[str]) -> set[str]:
    if not fact_ids or not _table_exists(db, "bm25_tokens"):
        return set()
    out: set[str] = set()
    for chunk in _chunks(tuple(sorted(fact_ids))):
        marks = ",".join("?" for _ in chunk)
        out.update(str(row["fact_id"]) for row in db.execute(
            f"SELECT fact_id FROM bm25_tokens WHERE profile_id=? AND fact_id IN ({marks})",
            (profile_id, *chunk)))
    return out


def _fact_record(base: dict[str, Any], fact_id: str, content: str | None,
                 raw_content: str, db: Any) -> tuple[dict[str, Any], tuple[str, str] | None]:
    """One fact's lineage row, and ``(fact_id, reason)`` when it must be withheld."""
    record = dict(base, object_type="fact", object_id=fact_id)
    if content is None:
        return dict(record, source_status="unresolved",
                    unresolved_reason="final_fact_missing"), None
    from superlocalmemory.encoding.source_spans import exact_span
    span = exact_span(content, raw_content)
    if span is not None:
        start, end = span
        return dict(record, source_status="exact", source_start=start,
                    source_end=end,
                    source_text_sha256=_content_sha(content)), None
    # A derived fact must still say what the source said; one that
    # turns 2004.6 ms into a date is withheld, other doubts are marked.
    from superlocalmemory.core.source_fidelity_guard import judge_fidelity

    reason, withhold = judge_fidelity(db, profile_id=base["profile_id"], fact_id=fact_id,
                                      content=content, raw_content=raw_content)
    reason = reason or "no_exact_span_in_raw_source"
    return (dict(record, source_status="unresolved", unresolved_reason=reason),
            (fact_id, reason) if withhold else None)


def _lineage_scope(db: Any, override: str | None) -> str:
    """``fact`` or ``all``: what this store keeps lineage for (``diagnostics.level``)."""
    if override in ("fact", "all"):
        return str(override)
    from superlocalmemory.core.config import diagnostics_for_db

    return diagnostics_for_db(db).lineage_scope


def _profile_record(base: dict[str, Any]) -> dict[str, Any]:
    return dict(base, object_type="profile", object_id=base["profile_id"],
                source_status="not_applicable",
                unresolved_reason="profile_scope_not_derived_from_source_span")


def _secondary_records(db: Any, base: dict[str, Any], operation_fact_ids: frozenset[str],
                       by_fact: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    """Lineage of what was built from an operation's facts: summaries, scenes,
    graph edges and lexical rows. Stored at ``full``; derived at ``standard``."""
    derived = dict(profile_id=base["profile_id"], operation_id=base["operation_id"],
                   derivation_version=base["derivation_version"],
                   operation_fact_ids=operation_fact_ids)
    records = _derived_rows(db, table="entity_profiles", id_column="profile_entry_id",
                            object_type="entity_summary", **derived)
    records += _derived_rows(db, table="memory_scenes", id_column="scene_id",
                             object_type="memory_scene", **derived)
    records += _edge_rows(db, profile_id=base["profile_id"],
                          operation_id=base["operation_id"],
                          derivation_version=base["derivation_version"],
                          operation_fact_ids=operation_fact_ids)
    for fact_id in sorted(_indexed_ids(db, base["profile_id"], operation_fact_ids)):
        records.append(lexical_record(base, fact_id, by_fact.get(fact_id, {})))
    return records


def plan_operation_lineage(
    db: Any,
    *,
    operation_id: str,
    profile_id: str,
    raw_content: str,
    fact_ids: tuple[str, ...],
    derivation_version: str,
    lineage_scope: str | None = None,
) -> LineagePlan:
    """Work out an operation's lineage with reads only (no write lock needed).

    ``lineage_scope`` is ``"fact"`` (facts only) or ``"all"``; left out, it is
    the store's ``diagnostics.level`` setting.
    """
    fact_ids = tuple(fact_ids)
    head = dict(operation_id=operation_id, profile_id=profile_id, raw_content=raw_content,
                fact_ids=fact_ids, derivation_version=derivation_version)
    if not _table_exists(db, "derivation_lineage"):
        return LineagePlan(**head, present=False)
    base = dict(profile_id=profile_id, operation_id=operation_id,
                derivation_version=derivation_version)
    contents = _fact_contents(db, profile_id, fact_ids)
    records: list[dict[str, Any]] = []
    withhold: list[tuple[str, str]] = []
    by_fact: dict[str, dict[str, Any]] = {}
    for fact_id in fact_ids:
        record, held = _fact_record(base, fact_id, contents.get(fact_id), raw_content, db)
        records.append(record)
        by_fact[fact_id] = record
        if held is not None:
            withhold.append(held)
    if _lineage_scope(db, lineage_scope) == "all":
        records.append(_profile_record(base))
        records.extend(_secondary_records(db, base, frozenset(fact_ids), by_fact))
    hashes = tuple((fid, _content_sha(contents[fid]) if fid in contents else None)
                   for fid in fact_ids)
    return LineagePlan(**head, present=True, records=tuple(records),
                       withhold=tuple(withhold), fact_hashes=hashes)


def _still_current(db: Any, plan: LineagePlan) -> bool:
    """Whether the facts still say what they said when ``plan`` was made.

    Read inside the write transaction (one indexed read per fact), so an edit,
    an erasure or a release that landed in between is never overwritten by a
    stale plan: the plan is then simply worked out again, under the lock.
    """
    contents = _fact_contents(db, plan.profile_id, plan.fact_ids)
    now = tuple((fid, _content_sha(contents[fid]) if fid in contents else None)
                for fid in plan.fact_ids)
    if now != plan.fact_hashes:
        return False
    if plan.withhold:
        from superlocalmemory.core.source_fidelity_guard import is_released

        return not any(is_released(db, profile_id=plan.profile_id, fact_id=fid)
                       for fid, _reason in plan.withhold)
    return True


def apply_operation_lineage(db: Any, plan: LineagePlan) -> None:
    """Write a plan: withheld facts and every lineage row (writes only).

    Call inside the checkpoint's write transaction so the withholding of a
    ``number_became_date`` fact commits atomically with its lineage and the
    checkpoint itself, exactly as when it was all done in there.
    """
    if not plan.present:
        return
    if not _still_current(db, plan):
        plan = plan_operation_lineage(
            db, operation_id=plan.operation_id, profile_id=plan.profile_id,
            raw_content=plan.raw_content, fact_ids=plan.fact_ids,
            derivation_version=plan.derivation_version)
    from superlocalmemory.core.source_fidelity_guard import withhold_fact

    for fact_id, reason in plan.withhold:
        withhold_fact(db, profile_id=plan.profile_id, fact_id=fact_id, reason=reason)
    # Each materialization checkpoints twice with the same facts; the second
    # rewrote every row (500-1,300 on a large store) for nothing. Only rows
    # that are new or different are written.
    stored = _stored_rows(db, plan.profile_id, plan.operation_id)
    for record in plan.records:
        lineage_id = _lineage_id(record["profile_id"], record["object_type"],
                                 record["object_id"], record["operation_id"])
        if stored.get(lineage_id) != _row_values(record):
            _record(db, **record)


def capture_operation_lineage(
    db: Any,
    *,
    operation_id: str,
    profile_id: str,
    raw_content: str,
    fact_ids: tuple[str, ...],
    derivation_version: str,
) -> None:
    """Persist operation lineage while distinguishing spans from derivations."""
    apply_operation_lineage(db, plan_operation_lineage(
        db, operation_id=operation_id, profile_id=profile_id, raw_content=raw_content,
        fact_ids=fact_ids, derivation_version=derivation_version))


def lineage_plan_for(db: Any, operation: Any, fact_ids: tuple[str, ...],
                     derivation_version: str) -> LineagePlan:
    """The plan a checkpoint of ``operation`` with these final facts will write."""
    return plan_operation_lineage(
        db, operation_id=operation.operation_id, profile_id=operation.profile_id,
        raw_content=operation.raw_content, fact_ids=tuple(fact_ids),
        derivation_version=derivation_version)


def apply_checkpoint_lineage(db: Any, operation: Any, plan: LineagePlan | None) -> None:
    """Inside a checkpoint: write ``plan`` if it is this checkpoint's, else work it out."""
    if plan is None or not plan.matches(
            operation_id=operation.operation_id, profile_id=operation.profile_id,
            raw_content=operation.raw_content, fact_ids=tuple(operation.final_fact_ids),
            derivation_version=operation.derivation_version):
        plan = lineage_plan_for(db, operation, operation.final_fact_ids,
                                operation.derivation_version)
    apply_operation_lineage(db, plan)


def checkpoint_with_lineage(repository: Any, operation: Any, *,
                            final_fact_ids: tuple[str, ...], derivation_version: str,
                            **checkpoint: Any) -> Any:
    """A materializer checkpoint: lineage read first, then ONE short write.

    The checkpoint row, any withheld fact and every lineage row commit
    together, instead of one commit per row with the reads in between.
    Called outside any transaction (the materializer is a saga of short
    database operations, never one long transaction).
    """
    plan = lineage_plan_for(repository.db, operation, final_fact_ids, derivation_version)
    with repository.db.transaction():
        return repository.checkpoint_enriching(
            operation.operation_id, final_fact_ids=final_fact_ids,
            derivation_version=derivation_version, lineage_plan=plan, **checkpoint)


# ---------------------------------------------------------------------------
# Lineage that is derived, not stored (diagnostics.level = standard)
# ---------------------------------------------------------------------------


def _stored_operations(db: Any, profile_id: str,
                       operation_ids: list[str] | None = None) -> dict[str, dict[str, Any]]:
    """Per operation: its derivation version, the clock of its first row and the
    stored lineage of each of its facts (this is what ``standard`` always keeps)."""
    operations: dict[str, dict[str, Any]] = {}
    only = ""
    params: tuple = (profile_id,)
    if operation_ids is not None:
        if not operation_ids:
            return operations
        only = f" AND operation_id IN ({','.join('?' for _ in operation_ids)})"
        params = (profile_id, *operation_ids)
    for row in db.execute(
        "SELECT object_id,operation_id,derivation_version,source_status,source_start,"
        "source_end,source_text_sha256,unresolved_reason,created_at FROM derivation_lineage "
        f"WHERE {'+profile_id' if operation_ids is not None else 'profile_id'}=? AND object_type='fact'{only} "
        "ORDER BY operation_id,object_id",
        params,
    ):
        entry = operations.setdefault(str(row["operation_id"]), dict(
            version=str(row["derivation_version"]), created_at=str(row["created_at"]),
            facts={}))
        # The same shape ``_fact_record`` hands to ``_secondary_records`` at save
        # time: an exact fact carries no reason, so its lexical row keeps the
        # default reason it has always had.
        record = dict(source_status=row["source_status"], source_start=row["source_start"],
                      source_end=row["source_end"],
                      source_text_sha256=row["source_text_sha256"])
        if row["unresolved_reason"]:
            record["unresolved_reason"] = row["unresolved_reason"]
        entry["facts"][str(row["object_id"])] = record
    return operations


def _lineage_row(record: dict[str, Any], created_at: str) -> dict[str, Any]:
    """A record as the ``derivation_lineage`` table holds it."""
    return {
        "lineage_id": _lineage_id(record["profile_id"], record["object_type"],
                                  record["object_id"], record["operation_id"]),
        "profile_id": record["profile_id"], "object_type": record["object_type"],
        "object_id": record["object_id"], "operation_id": record["operation_id"],
        "derivation_version": record["derivation_version"],
        "source_status": record["source_status"],
        "source_start": record.get("source_start"), "source_end": record.get("source_end"),
        "source_text_sha256": record.get("source_text_sha256", ""),
        "source_fact_ids_json": json.dumps(list(record.get("source_fact_ids", ())),
                                           separators=(",", ":")),
        "unresolved_reason": record.get("unresolved_reason", ""),
        "created_at": created_at,
    }


def _derive_for_operation(db: Any, profile_id: str, operation_id: str,
                          entry: dict[str, Any]) -> list[dict[str, Any]]:
    base = dict(profile_id=profile_id, operation_id=operation_id,
                derivation_version=entry["version"])
    records = [_profile_record(base)]
    records += _secondary_records(db, base, frozenset(entry["facts"]), entry["facts"])
    return [_lineage_row(record, entry["created_at"]) for record in records]


def derive_lineage_rows(db: Any, profile_id: str) -> Iterator[dict[str, Any]]:
    """Every row ``full`` would have stored for this profile besides the fact rows.

    Worked out from what a ``standard`` store keeps: the fact lineage (which
    operation made which fact), the graph, the summaries, the scenes and the
    lexical index. Table-shaped dicts, one per (object, operation).
    """
    if not _table_exists(db, "derivation_lineage"):
        return
    for operation_id, entry in sorted(_stored_operations(db, profile_id).items()):
        yield from _derive_for_operation(db, profile_id, operation_id, entry)


def merge_derived_lineage(stored: list[dict[str, Any]],
                          derived: Iterator[dict[str, Any]]) -> list[dict[str, Any]]:
    """``stored`` plus every derived row it does not already hold, by ``lineage_id``."""
    merged = {str(row["lineage_id"]): row for row in stored}
    for row in derived:
        merged.setdefault(str(row["lineage_id"]), row)
    return [merged[key] for key in sorted(merged)]


#: Rows written per transaction by :func:`backfill_derived_lineage`.
_BACKFILL_BATCH = 500


def backfill_derived_lineage(db: Any, profile_id: str | None = None) -> dict[str, int]:
    """Store the lineage ``standard`` leaves out (``slm db backfill-lineage``).

    For a store that moves back to ``full``, or that wants the rows on disk.
    Only rows that are missing are written, in short transactions, and a fact
    row is never touched: running it twice writes nothing the second time.
    Returns the rows written per object type.
    """
    written: dict[str, int] = {}
    if not _table_exists(db, "derivation_lineage"):
        return written
    profiles = [profile_id] if profile_id else [
        str(row["profile_id"]) for row in db.execute(
            "SELECT DISTINCT profile_id FROM derivation_lineage WHERE object_type='fact'")]
    pending: list[dict[str, Any]] = []

    def flush() -> None:
        if not pending:
            return
        with db.transaction():
            for row in pending:
                db.execute(
                    "INSERT OR IGNORE INTO derivation_lineage (lineage_id,profile_id,"
                    "object_type,object_id,operation_id,derivation_version,source_status,"
                    "source_start,source_end,source_text_sha256,source_fact_ids_json,"
                    "unresolved_reason,created_at) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
                    tuple(row[c] for c in _ROW_COLUMNS))
        for row in pending:
            written[row["object_type"]] = written.get(row["object_type"], 0) + 1
        pending.clear()

    for profile in profiles:
        for operation_id, entry in sorted(_stored_operations(db, profile).items()):
            have = _stored_rows(db, profile, operation_id)
            for row in _derive_for_operation(db, profile, operation_id, entry):
                if row["lineage_id"] in have:
                    continue
                pending.append(row)
                if len(pending) >= _BACKFILL_BATCH:
                    flush()
    flush()
    return written


_ROW_COLUMNS = ("lineage_id", "profile_id", "object_type", "object_id", "operation_id",
                "derivation_version", "source_status", "source_start", "source_end",
                "source_text_sha256", "source_fact_ids_json", "unresolved_reason",
                "created_at")


__all__ = ["LineagePlan", "apply_checkpoint_lineage", "apply_operation_lineage",
           "backfill_derived_lineage", "capture_operation_lineage", "checkpoint_with_lineage",
           "derive_lineage_rows", "lineage_plan_for", "merge_derived_lineage",
           "plan_operation_lineage"]
