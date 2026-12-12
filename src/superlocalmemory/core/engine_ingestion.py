# Copyright (c) 2026 Varun Pratap Bhardwaj / Qualixar
# Licensed under AGPL-3.0-or-later - see LICENSE file

"""Production adapter between MemoryEngine and canonical ingestion.

This is the anti-corruption layer for the expand-migrate-contract rollout:
the command owns durability and state, while the existing engine remains the
implementation of queryable projection and complete derivation.
"""

from __future__ import annotations

import hashlib
import logging
import uuid
from typing import TYPE_CHECKING, Any, Protocol

from superlocalmemory.core.derivation_lineage import checkpoint_with_lineage
from superlocalmemory.core.ingestion_command import (
    IngestionCommand,
    IngestionOperation,
    IngestionOperationRepository,
    IngestionRequest,
    MaterializationResult,
)
from superlocalmemory.storage import fact_vectors as _fv

if TYPE_CHECKING:
    from superlocalmemory.core.engine import MemoryEngine
    from superlocalmemory.memory_core import PreparedContent
    from superlocalmemory.storage.models import AtomicFact, MemoryRecord


logger = logging.getLogger(__name__)


_PREBUILT_FACT_KEY = "_slm_prebuilt_fact_v1"
_DERIVATION_VERSION = "v3.7-ingestion-1"


def _nothing_left_live(db: Any, operation: IngestionOperation) -> bool:
    """True when every queryable fact of the save is archived, erased or being erased.

    That is a save retired before it was enriched (a folder note revised or
    deleted while it was still queryable, #297), not a broken one. A fact that
    is still live in this profile, or that sits in another profile, keeps the
    "mismatch or missing fact" error: those are real faults.
    """
    ids = list(operation.queryable_fact_ids)
    if not ids:
        return False
    marks = ",".join("?" for _ in ids)
    rows = db.execute(
        f"SELECT fact_id, profile_id, COALESCE(archive_status, 'live') AS status "
        f"FROM atomic_facts WHERE fact_id IN ({marks})", tuple(ids))
    try:
        erasing = {str(dict(r)["fact_id"]) for r in db.execute(
            f"SELECT fact_id FROM projection_tombstones WHERE profile_id=? "
            f"AND fact_id IN ({marks})", (operation.profile_id, *ids))}
    except Exception:  # noqa: BLE001 -- a schema without tombstones erases nothing
        erasing = set()
    for row in map(dict, rows):
        if row["profile_id"] != operation.profile_id:
            return False
        if row["status"] == "live" and str(row["fact_id"]) not in erasing:
            return False
    return True


def _retired_in_profile(db: Any, profile_id: str, ids: set[str]) -> set[str]:
    """Which of *ids* this profile retired: archived, erased, or being erased (#325).

    A save's fact archived after the save is not a broken save, and nothing needs
    projecting for it. A fact with a row in another profile is never retired here, and
    a fact gone with no erasure record is not either: both stay real faults.
    """
    if not ids:
        return set()
    marks = ",".join("?" for _ in ids)
    rows = [dict(r) for r in db.execute(
        f"SELECT fact_id, profile_id, COALESCE(archive_status, 'live') AS status "
        f"FROM atomic_facts WHERE fact_id IN ({marks})", tuple(ids))]
    elsewhere = {str(r["fact_id"]) for r in rows if r["profile_id"] != profile_id}
    retired = {str(r["fact_id"]) for r in rows
               if r["profile_id"] == profile_id and r["status"] != "live"}
    try:
        retired |= {str(dict(r)["fact_id"]) for r in db.execute(
            f"SELECT fact_id FROM projection_tombstones WHERE profile_id=? "
            f"AND fact_id IN ({marks})", (profile_id, *ids))}
    except Exception:  # noqa: BLE001 -- a schema without tombstones erases nothing
        pass
    return retired - elsewhere


def _unaccounted(db: Any, profile_id: str, expected: Any, facts: Any) -> set[str]:
    """Expected fact ids that are neither present nor retired in this profile."""
    missing = {str(i) for i in expected} - {f.fact_id for f in facts}
    return missing - _retired_in_profile(db, profile_id, missing)


def _live_embeddings_complete(engine: "MemoryEngine", facts: Any) -> bool:
    """The save's own embeddings rule, read now: every live fact has one (#325)."""
    if engine._embedder is None:
        return True
    ids = [f.fact_id for f in facts]
    if not ids:
        return True
    marks = ",".join("?" for _ in ids)
    rows = engine._db.execute(
        f"SELECT COUNT(*) AS count FROM atomic_facts "
        f"WHERE fact_id IN ({marks}) AND {_fv.col_expr(engine._db, 'embedding')} IS NOT NULL", tuple(ids))
    return int(dict(rows[0])["count"]) == len(ids)


def _require_known_profile(engine: "MemoryEngine", profile_id: str) -> None:
    """Fail closed on a write routed to a profile that does not exist.

    4.1.14 audit: the daemon gates existence before the engine, but direct
    Python-API callers bypass the daemon. Without this, a routed write
    dies later as an IntegrityError inside the M018 transaction instead
    of a clear rejection. DB errors propagate: on a real store the
    profiles table always exists, and a write there would FK-fail anyway.
    """
    db = engine._db
    if db is None:
        raise ValueError("engine is not initialized")
    rows = db.execute(
        "SELECT 1 AS one FROM profiles WHERE profile_id = ?", (profile_id,),
    )
    if not rows:
        from superlocalmemory.core.ingestion_command import UnknownProfileError
        raise UnknownProfileError(
            f"unknown profile {profile_id!r}: per-request routing never "
            "creates a profile implicitly"
        )


class _ImmediateAdmissionDatabase(Protocol):
    """The deliberately tiny persistence surface used by receipt admission.

    The coordinator will bind this to its sole writer connection.  Keeping the
    seam this narrow prevents the immediate path from accidentally acquiring a
    model, hook, graph, or secondary-store dependency while it owns SQLite's
    write transaction.
    """

    def store_memory(self, record: "MemoryRecord") -> str: ...

    def store_fact(self, fact: "AtomicFact") -> str: ...

    def execute(self, sql: str, params: tuple = ()) -> list: ...


def _pii_redaction_enabled(engine: "MemoryEngine") -> bool:
    """Delegate to the shared save step (kept for existing importers)."""
    from superlocalmemory.memory_core import pii_redaction_enabled

    return pii_redaction_enabled(getattr(engine, "_config", None))


def content_passes_admission(content: str) -> bool:
    """Return whether raw content is eligible to reach durable ingestion.

    This is deliberately stateless: canonical admission must not populate the
    live entropy gate's duplicate window before the materialization pipeline
    evaluates the same content.
    """
    if not content or not content.strip():
        return False

    from superlocalmemory.core.injection import is_low_quality
    from superlocalmemory.encoding.entropy_gate import EntropyGate
    from superlocalmemory.encoding.non_answer import is_empty_structure, is_stub

    if is_empty_structure(content):
        return False  # "[]", "{}" and the like carry nothing to remember
    # A recognised receipt or session stub is kept durably (marked non-answer).
    return is_stub(content) or (not is_low_quality(content) and EntropyGate().should_pass(content))


def _prebuilt_fact_payload(fact: AtomicFact) -> dict:
    """Serialize the stable public AtomicFact contract into M018 metadata."""
    enum_fields = {"fact_type", "lifecycle", "signal_type"}
    fields = (
        "fact_id", "memory_id", "profile_id", "scope", "shared_with",
        "content", "fact_type", "entities", "canonical_entities",
        "observation_date", "referenced_date", "interval_start", "interval_end",
        "confidence", "importance", "evidence_count", "access_count",
        "source_turn_ids", "session_id", "embedding", "fisher_mean",
        "fisher_variance", "lifecycle", "langevin_position",
        "emotional_valence", "emotional_arousal", "signal_type", "pinned",
        "created_at", "memory_kind", "memory_kind_source", "memory_kind_confidence",
        "memory_kind_recipe", "memory_kind_at",
    )
    payload = {}
    for name in fields:
        value = getattr(fact, name)
        payload[name] = value.value if name in enum_fields else value
    return payload


_TEXT_DERIVED_VECTORS = (
    "embedding", "fisher_mean", "fisher_variance", "langevin_position",
)


def _prepared_prebuilt(engine: MemoryEngine, fact: AtomicFact) -> tuple["PreparedContent", dict]:
    """The request text and payload of a prebuilt fact, personal data removed.

    Both carry the same prepared text (background enrichment re-checks it); the
    caller's fact is left untouched.
    """
    from superlocalmemory.memory_core import (
        pii_redaction_enabled,
        prepare_metadata,
        prepare_user_text,
    )

    prepared = prepare_user_text(engine._config, fact.content)
    payload = _prebuilt_fact_payload(fact)
    payload["content"] = prepared.text
    scrubbed = prepared.pii_count
    if pii_redaction_enabled(engine._config):
        for name in ("entities", "canonical_entities"):
            payload[name], n_names = prepare_metadata(
                list(payload[name] or []), pii_redaction=True,
            )
            scrubbed += n_names
    if scrubbed:
        # Everything derived from the old text must be recomputed.
        for name in _TEXT_DERIVED_VECTORS:
            payload[name] = None
    return prepared, payload


def _prebuilt_fact_from_payload(payload: dict):
    from superlocalmemory.storage.models import (
        AtomicFact,
        FactType,
        MemoryLifecycle,
        SignalType,
    )

    values = dict(payload)
    values["fact_type"] = FactType(values.get("fact_type", FactType.SEMANTIC.value))
    values["lifecycle"] = MemoryLifecycle(
        values.get("lifecycle", MemoryLifecycle.ACTIVE.value)
    )
    values["signal_type"] = SignalType(
        values.get("signal_type", SignalType.FACTUAL.value)
    )
    return AtomicFact(**values)


def build_immediate_admission_handler(
    db: _ImmediateAdmissionDatabase,
    *,
    profile_id: str,
    max_verbatim_chars: int = 24_000,
    max_ingest_bytes: int = 1_048_576,
):
    """Build the deterministic queryable projection for one engine profile.

    ``IngestionCommand`` wraps this callback with operation creation and the
    RAW -> QUERYABLE receipt transition in one transaction.  This function is
    intentionally restricted to constructing a raw ``MemoryRecord`` and one
    embedding-free ``AtomicFact`` then persisting those two records.  All
    authorization hooks, embedding, extraction, FTS-adjacent enrichment,
    graph, provenance, and external index work run only after this receipt has
    committed through the durable materializer.
    """
    def write_queryable(request: IngestionRequest, operation_id: str) -> list[str]:
        if request.profile_id != profile_id:
            raise ValueError("ingestion request profile does not match engine")
        if not request.trusted_actor_id:
            raise ValueError("trusted actor identity is required")
        if not content_passes_admission(request.content):
            from superlocalmemory.core.ingestion_command import IngestionRejectedError

            raise IngestionRejectedError(code="admission_policy")

        from datetime import UTC, datetime

        from superlocalmemory.core.ingest_gate import apply_ingest_gate
        from superlocalmemory.storage.models import MemoryRecord

        # A memory is stored exactly as written, credentials included: keeping
        # them is part of what SLM is for. They are stripped only where text
        # leaves this machine (core/outbound_redaction.py). The stored text must
        # also equal the request, which background enrichment re-checks.
        content = request.content

        metadata = dict(request.metadata)
        metadata["ingestion_operation_id"] = operation_id
        from superlocalmemory.tagging import add_extracted

        add_extracted(metadata, content)
        if request.session_id:
            metadata.setdefault("session_id", request.session_id)
        gate = apply_ingest_gate(
            content,
            max_verbatim_chars=max_verbatim_chars,
            max_ingest_bytes=max_ingest_bytes,
            source_type=request.source_type,
        )
        if gate.rejected:
            from superlocalmemory.core.ingestion_command import IngestionRejectedError

            raise IngestionRejectedError(
                gate.rejection_reason or "ingestion produced no queryable facts",
                code=f"ingest_gate:{gate.rejection_code or 'rejected'}",
            )
        fact_content = gate.fact_content
        now = datetime.now(UTC).isoformat()
        observation_date = request.session_date or now[:10]

        prebuilt_payload = metadata.get(_PREBUILT_FACT_KEY)
        if isinstance(prebuilt_payload, dict):
            fact = _prebuilt_fact_from_payload(prebuilt_payload)
            fact.profile_id = request.profile_id
            fact.scope = request.scope
            fact.shared_with = list(request.shared_with) or None
            fact.session_id = request.session_id or fact.session_id
            fact.observation_date = fact.observation_date or observation_date
        else:
            from superlocalmemory.core.queryable_fact import queryable_fact

            fact = queryable_fact(
                fact_content, profile_id=request.profile_id, scope=request.scope,
                shared_with=request.shared_with, session_id=request.session_id,
                observation_date=observation_date, created_at=now,
            )

        from superlocalmemory.core.kind_assignment import assign_kinds, store_fact_keeping_kind
        from superlocalmemory.encoding.non_answer import is_stub, mark

        # A kind declared on the save is confirmed on the searchable fact now.
        fact = assign_kinds([fact], metadata=metadata, source_type=request.source_type,
                            classifier=None, db=db)[0]

        # A receipt is queryable through FTS immediately, but model-derived
        # values cannot participate in its write transaction.  The materializer
        # owns their later, retryable population.
        fact.embedding = None
        fact.fisher_mean = None
        fact.fisher_variance = None
        from superlocalmemory.storage.source_identity import reuse_source

        reused = None if isinstance(prebuilt_payload, dict) else reuse_source(
            db, request, metadata, fact)
        memory_id = reused or fact.memory_id or uuid.uuid4().hex
        existing = db.execute(
            "SELECT profile_id FROM memories WHERE memory_id = ?",
            (memory_id,),
        )
        if existing:
            existing_profile = str(existing[0]["profile_id"])
            if existing_profile != request.profile_id:
                raise ValueError("prebuilt fact memory belongs to a different profile")
            # Reuse the existing source row. DatabaseManager.store_memory uses
            # INSERT OR REPLACE; calling it here would delete every child fact
            # through the memory_id foreign-key cascade before recreating the
            # parent.
            fact.memory_id = memory_id
        else:
            record = MemoryRecord(
                memory_id=memory_id,
                profile_id=request.profile_id,
                content=content,
                session_id=request.session_id,
                session_date=observation_date,
                speaker=request.speaker,
                role=request.role,
                metadata=metadata,
                scope=request.scope,
                shared_with=list(request.shared_with) or None,
            )
            fact.memory_id = db.store_memory(record)
        if gate.truncated:
            from superlocalmemory.core.source_excerpt import attach_source_pointer
            fact = attach_source_pointer(fact, content, max_verbatim_chars)
        from superlocalmemory.core.description_metadata import parent_labels

        parent_rows = db.execute('SELECT * FROM memories WHERE memory_id=? AND profile_id=?',
                                 (fact.memory_id, request.profile_id))
        if parent_rows:
            import json
            parent = dict(parent_rows[0])
            labels = parent_labels(db, parent)
            from superlocalmemory.storage.json_columns import is_damaged, load_json_column

            # Metadata that is bytes, not text, is never merged into: the
            # labels would be written over it and its bytes lost.
            damaged_metadata = is_damaged(parent['metadata_json'])
            existing_metadata = load_json_column(parent['metadata_json'], {},
                                                 column='memories.metadata_json',
                                                 row=fact.memory_id)
            additions = {key: value for key, value in labels.items()
                         if not existing_metadata.get(key)}
            if additions and not damaged_metadata:
                db.execute('UPDATE memories SET metadata_json=? WHERE memory_id=? AND profile_id=?',
                           (json.dumps({**existing_metadata, **additions}),
                            fact.memory_id, request.profile_id))
        from superlocalmemory.storage import fact_origin

        with fact_origin.declare(fact_origin.for_request(request, metadata,
                                                         excerpt=gate.truncated)):
            stored = store_fact_keeping_kind(db, fact, metadata=metadata, request=request)
        # Flagged by the save that writes it, in the same transaction. Waiting
        # for background enrichment left 261 of 291 bare "session ended" rows
        # unflagged on one real store, and recall can only drop what it was
        # told is a stub. Marking the id the store returned (not the one
        # submitted) also catches the same words folding onto a row an older
        # version stored without the flag, which the dedup path returns early
        # from. ``mark`` leaves a row the user has decided about alone.
        if is_stub(fact_content):
            mark(db, stored, request.profile_id, fact_content)
        return [stored]

    return write_queryable


def local_trusted_actor_id(actor_kind: str) -> str:
    """Derive a stable local actor from the private install capability."""
    from superlocalmemory.core.security_primitives import ensure_install_token
    from superlocalmemory.infra.daemon_identity import namespace_id_for, owner_id
    from superlocalmemory.infra.data_root import canonical_data_root

    token = ensure_install_token()
    material = (
        b"superlocalmemory-local-actor-v1\0"
        + token.encode("utf-8")
        + b"\0"
        + actor_kind.encode("utf-8")
    )
    fingerprint = hashlib.sha256(material).hexdigest()
    return (
        f"local-capability:{actor_kind}:{owner_id()}:"
        f"{namespace_id_for(canonical_data_root())}:{fingerprint}"
    )


def canonical_store(
    engine: MemoryEngine,
    content: str,
    *,
    source_type: str,
    trusted_actor_id: str,
    metadata: dict | None = None,
    scope: str = "personal",
    shared_with: list[str] | tuple[str, ...] | None = None,
    session_id: str = "",
    session_date: str | None = None,
    speaker: str = "",
    role: str = "user",
    idempotency_key: str = "",
    require_complete: bool = True,
    return_receipt: bool = False,
    profile_id: str | None = None,
    trusted_metadata: dict | None = None,
) -> list[str] | IngestionOperation:
    """Submit canonical evidence, optionally waiting for enrichment completion.

    ``require_complete=False`` is the interactive/CQRS path: it commits a
    profile-scoped memory and FTS-queryable fact through M018, then returns the
    durable receipt without invoking any LLM, embedding, or graph work.  The
    daemon materializer owns that expensive, retryable enrichment.  Explicit
    complete callers retain the historical synchronous contract.

    ``trusted_metadata`` carries server-set reserved keys (never caller input).

    ``profile_id`` follows the ``engine.recall`` convention: ``None``/``""``
    targets the engine's active profile; an explicit value routes this one
    submission (journal row, queryable receipt, and every downstream
    materialization stage, which all read the profile from the durable
    operation record) without mutating the engine's active profile.
    """
    import time

    from superlocalmemory.core.ingestion_command import IngestionRequest, IngestionState
    from superlocalmemory.infra.local_diagnostics import record_operation

    started = time.monotonic()

    # 4.1.14 audit: normalize the anchor and fail closed on unknown
    # profiles FIRST — before the content gate below. Otherwise a routed
    # write to a missing profile with low-information content returns []
    # and looks like a successful no-op while persisting nothing.
    profile_id = (profile_id or "").strip() or None
    _require_known_profile(engine, profile_id or engine._profile_id)

    # Preserve the long-standing Python/API contract for rejected content:
    # low-information input is a no-op and never becomes an M018 operation.
    if not content_passes_admission(content):
        record_operation(
            "remember",
            client=trusted_actor_id,
            duration_ms=(time.monotonic() - started) * 1000.0,
            error=ValueError("content rejected by local admission policy"),
        )
        return []
    # Credentials are kept as written (see write_queryable); only text that
    # leaves this machine is screened (core/outbound_redaction.py).
    # Opt-in PII redaction (config.pii_redaction or SLM_PII_REDACTION) runs in
    # the shared save step, before the content is extracted, embedded or
    # persisted; with it off the text is stored byte-identical.
    from superlocalmemory.memory_core import (
        pii_redaction_enabled,
        prepare_key,
        prepare_metadata,
        prepare_user_text,
    )

    content = prepare_user_text(engine._config, content).text
    # A caller's metadata never sets a reserved ``_slm_*`` key; the ones the
    # server itself sets arrive in ``trusted_metadata``, after redaction.
    from superlocalmemory.core.metadata_guard import strip_reserved_metadata

    metadata, _ = prepare_metadata(
        strip_reserved_metadata(metadata),
        pii_redaction=pii_redaction_enabled(engine._config),
    )
    metadata.update(trusted_metadata or {})
    if idempotency_key:
        idempotency_key = prepare_key(
            idempotency_key, pii_redaction=pii_redaction_enabled(engine._config),
        )
    # Known limit: a retry of a key saved before redaction was turned on raises
    # IdempotencyConflict to the caller; it is not tolerated as a duplicate here.
    try:
        # Anchor already normalized and validated at function top.
        command = build_engine_ingestion_command(engine, profile_id=profile_id)
        receipt = command.submit(IngestionRequest(
            content=content,
            profile_id=profile_id or engine._profile_id,
            source_type=source_type,
            idempotency_key=idempotency_key or uuid.uuid4().hex,
            metadata=metadata,
            scope=scope,
            shared_with=tuple(shared_with or ()),
            trusted_actor_id=trusted_actor_id,
            session_id=session_id,
            session_date=session_date or "",
            speaker=speaker,
            role=role,
        ))
        if not require_complete:
            record_operation(
                "remember",
                client=trusted_actor_id,
                duration_ms=(time.monotonic() - started) * 1000.0,
            )
            return receipt if return_receipt else list(receipt.fact_ids)

        result = command.materialize(receipt.operation_id)
        if result.state is not IngestionState.COMPLETE:
            raise RuntimeError(result.last_error or "canonical materialization failed")
    except Exception as exc:
        record_operation(
            "remember",
            client=trusted_actor_id,
            duration_ms=(time.monotonic() - started) * 1000.0,
            error=exc,
        )
        raise
    record_operation(
        "remember",
        client=trusted_actor_id,
        duration_ms=(time.monotonic() - started) * 1000.0,
    )
    return result if return_receipt else list(result.fact_ids)


def canonical_store_fn(
    engine: MemoryEngine,
    *,
    source_type: str,
    trusted_actor_id: str,
):
    """Return an AutoCapture-compatible synchronous canonical store callable."""
    def store(content: str, metadata: dict | None = None) -> list[str]:
        values = dict(metadata or {})
        return canonical_store(
            engine,
            content,
            source_type=source_type,
            trusted_actor_id=trusted_actor_id,
            metadata=values,
            session_id=str(values.get("session_id") or ""),
        )

    return store


def canonical_store_fact(
    engine: MemoryEngine,
    fact: AtomicFact,
    *,
    trusted_actor_id: str,
    profile_id: str | None = None,
) -> str:
    """Durably ingest a caller-built fact without changing its public ID.

    ``profile_id`` follows the ``engine.recall`` convention: ``None`` or an
    empty string targets the engine's active profile; an explicit value
    routes this one ingestion without mutating the engine's active profile.
    The prebuilt fact's own ``profile_id`` field is not authoritative — the
    request's profile wins at the queryable-receipt write, exactly as for
    any other canonical submission.
    """
    from superlocalmemory.core.ingestion_command import IngestionRequest, IngestionState
    from superlocalmemory.core.injection import is_low_quality

    # 4.1.14 audit: guard BEFORE the low-quality early return — otherwise a
    # routed write to a missing profile with junk content reports success
    # while persisting nothing.
    profile_id = (profile_id or "").strip() or None
    _require_known_profile(engine, profile_id or engine._profile_id)
    if is_low_quality(fact.content):
        return fact.fact_id
    prepared, payload = _prepared_prebuilt(engine, fact)
    command = build_engine_ingestion_command(engine, profile_id=profile_id)
    receipt = command.submit(IngestionRequest(
        content=prepared.text,
        profile_id=profile_id or engine._profile_id,
        source_type="python-api-prebuilt",
        idempotency_key=f"prebuilt:{fact.fact_id}",
        metadata={_PREBUILT_FACT_KEY: payload},
        scope=fact.scope or "personal",
        shared_with=tuple(fact.shared_with or ()),
        trusted_actor_id=trusted_actor_id,
        session_id=fact.session_id,
        session_date=fact.observation_date or "",
    ))
    result = command.materialize(receipt.operation_id)
    if result.state is not IngestionState.COMPLETE:
        raise RuntimeError(result.last_error or "prebuilt fact materialization failed")
    if fact.fact_id not in result.fact_ids:
        raise RuntimeError("prebuilt fact ID was not preserved by canonical ingestion")
    stored = engine._db.get_fact(fact.fact_id)
    if stored is not None:
        fact.memory_id = stored.memory_id
    return fact.fact_id


def build_engine_ingestion_command(
    engine: MemoryEngine, *, profile_id: str | None = None,
) -> IngestionCommand:
    """Bind one initialized engine to the durable ingestion command.

    ``profile_id`` scopes the immediate queryable-admission writer for the
    commands this binding produces.  ``None``/``""`` (the default, used by
    every pre-existing caller) binds the engine's active profile.  The
    materializer side never reads this binding: every enrichment stage
    takes its profile from the durable ``IngestionOperation`` record, so a
    per-request profile survives journal replay and daemon restarts.
    """
    engine._require_full("canonical_ingestion")
    engine._ensure_init()
    repository = IngestionOperationRepository(engine._db)
    store_config = getattr(engine._config, "store", None)
    write_queryable = build_immediate_admission_handler(
        engine._db,
        profile_id=profile_id or engine._profile_id,
        max_verbatim_chars=getattr(store_config, "max_verbatim_chars", 24_000),
        max_ingest_bytes=getattr(store_config, "max_ingest_bytes", 1_048_576),
    )

    def validate_admission(request: IngestionRequest) -> None:
        """Apply trust policy before the journal or canonical transaction.

        V4 Phase 4 addition: evaluate the OperationPolicyRegistry AFTER the
        trust hook and BEFORE the coordinator transaction. This evaluation is
        CPU-only (dict lookup + frozenset operations, no I/O) and runs in the
        validate_admission slot which is already outside the SQLite writer.

        The default registry allows every REMEMBER from an OWNER via the
        INTERNAL transport in local mode — zero new rejections on the current
        happy path. A denial raises ValueError, which propagates through
        IngestionCommand.submit() to the caller exactly as existing slot
        violations do.
        """
        engine._hooks.run_pre("store", {
            "operation": "store",
            "agent_id": request.trusted_actor_id,
            "profile_id": request.profile_id,
            "content_preview": request.content[:100],
        })

        # Phase 4: additive policy check — runs after the trust hook.
        # Imports are lazy to avoid import-order coupling at module init.
        from superlocalmemory.core.actor_context import ActorContext, ActorRole, Transport
        from superlocalmemory.core.operation_policy_registry import _DEFAULT_REGISTRY
        from superlocalmemory.core.operation_request import OperationKind

        # A missing actor is rejected by the existing admission check with its
        # canonical message; the policy layer is strictly additive and must not
        # preempt that rejection, so it only evaluates when an actor is present.
        if request.trusted_actor_id:
            _actor = ActorContext(
                # trusted_actor_id is already server-validated by the caller;
                # it is NEVER taken from the request body here.
                principal_id=request.trusted_actor_id,
                roles=frozenset({ActorRole.OWNER}),
                active_profile_id=request.profile_id,
                transport=Transport.INTERNAL,
                client_host="",   # in-process: always local
            )
            _decision = _DEFAULT_REGISTRY.evaluate(
                OperationKind.REMEMBER,
                _actor,
                "local",  # internal Python-API path is always local/single-user
            )
            if not _decision.allowed:
                raise ValueError(
                    f"operation policy denied REMEMBER: {_decision.reason}"
                )

    def resume_checkpoint(operation: IngestionOperation) -> MaterializationResult:
        """Repair only stages whose writes have an idempotent natural key."""
        state = dict(operation.derivation_state)
        if not state.get("pipeline", False):
            return MaterializationResult(
                operation.final_fact_ids, state, operation.last_error,
            )
        facts = engine._db.get_facts_by_ids(  # withheld facts are still this op's facts
            list(operation.final_fact_ids), operation.profile_id, include_quarantined=True,
        )
        # A fact archived or erased since the save is retired, not missing (#325).
        if _unaccounted(engine._db, operation.profile_id, operation.final_fact_ids, facts):
            state["relational"] = False
            return MaterializationResult(
                operation.final_fact_ids,
                state,
                "checkpointed relational facts are missing",
            )
        if state.get("embeddings") is False:
            # #325: an embedding that landed after the save was recorded missing, and
            # nothing re-read it, so every retry failed forever. Same rule as the save:
            # complete when every live fact has one, or when no embedder is configured.
            state["embeddings"] = _live_embeddings_complete(engine, facts)
        if state.get("provenance") is False and engine._provenance is not None:
            provenance_complete = True
            for fact in facts:
                existing = engine._db.execute(
                    "SELECT 1 FROM provenance WHERE fact_id=? AND profile_id=? "
                    "AND source_type=? AND source_id=? AND created_by=? LIMIT 1",
                    (
                        fact.fact_id,
                        operation.profile_id,
                        operation.source_type,
                        operation.operation_id,
                        operation.trusted_actor_id,
                    ),
                )
                if existing:
                    continue
                try:
                    engine._provenance.record(
                        fact_id=fact.fact_id,
                        profile_id=operation.profile_id,
                        source_type=operation.source_type,
                        source_id=operation.operation_id,
                        created_by=operation.trusted_actor_id,
                    )
                except Exception:
                    provenance_complete = False
            state["provenance"] = provenance_complete
        if state.get("post_hooks") is False:
            try:
                from superlocalmemory.core.agent_attribution import audit_fields
                from superlocalmemory.core.audit_record import content_hash

                engine._hooks.run_post("store", {
                    "operation": "store",
                    "agent_id": operation.trusted_actor_id,
                    "profile_id": operation.profile_id,
                    "content_preview": operation.raw_content[:100],
                    "content_hash": content_hash(operation.raw_content),
                    "ingestion_operation_id": operation.operation_id,
                    "fact_ids": list(operation.final_fact_ids),
                    "fact_count": len(operation.final_fact_ids),
                    **audit_fields(operation.metadata),
                })
            except Exception as exc:
                return MaterializationResult(
                    operation.final_fact_ids, state, str(exc),
                )
            state["post_hooks"] = True
        incomplete = [name for name, complete in state.items() if not complete]
        return MaterializationResult(
            operation.final_fact_ids,
            state,
            "" if not incomplete else operation.last_error,
        )

    def resume_partial_relational(
        operation: IngestionOperation,
        memory_id: str,
    ) -> MaterializationResult:
        """Finish idempotent relational effects from facts committed before a crash.

        Extraction and consolidation mutate evidence and access counters, so a
        relational-start checkpoint is an at-most-once boundary for those
        stages.  The facts already committed to this operation's dedicated
        memory can safely be promoted again: they use stable fact IDs, graph
        edge logical keys, temporal event IDs, and fact/entity association
        keys.  Deliberately omit the other best-effort enrichers here; they
        have no operation-scoped idempotency contract.
        """
        from superlocalmemory.core.store_pipeline import run_store

        # Consolidation may replace a submitted projection with an existing
        # canonical fact from another memory.  The operation checkpoint is the
        # authoritative recovery set in that case; falling back to the source
        # memory is only for a fault before the checkpoint captured final IDs.
        if operation.final_fact_ids:
            facts = engine._db.get_facts_by_ids(
                list(operation.final_fact_ids), operation.profile_id, include_quarantined=True,
            )
            if _unaccounted(engine._db, operation.profile_id,
                            operation.final_fact_ids, facts):
                return MaterializationResult(
                    operation.final_fact_ids,
                    dict(operation.derivation_state),
                    "checkpointed relational facts are missing",
                )
        else:
            facts = engine._db.get_facts_by_memory_id(
                memory_id, operation.profile_id,
            )
        fact_ids = tuple(fact.fact_id for fact in facts)
        if not fact_ids:
            return MaterializationResult(
                (),
                dict(operation.derivation_state),
                "no committed facts available for relational recovery",
            )

        class _CommittedFactsExtractor:
            @staticmethod
            def extract_facts(**_kwargs):
                return []

        pipeline_state: dict[str, bool] = {}
        progress: dict[str, object] = {}

        def checkpoint_materialization(
            _phase: str,
            checkpoint_fact_ids: tuple[str, ...],
            state: dict[str, bool],
        ) -> None:
            checkpoint_with_lineage(
                repository, operation,
                final_fact_ids=checkpoint_fact_ids,
                derivation_version=_DERIVATION_VERSION,
                derivation_state=state,
                lease_owner=operation.lease_owner,
                lease_seconds=900.0,
            )

        recovered_ids = run_store(
            operation.raw_content,
            operation.profile_id,
            session_id=operation.session_id,
            session_date=operation.session_date or None,
            speaker=operation.speaker,
            role=operation.role,
            metadata=dict(operation.metadata),
            scope=operation.scope,
            shared_with=list(operation.shared_with) or None,
            config=engine._config,
            db=engine._db,
            embedder=engine._embedder,
            fact_extractor=_CommittedFactsExtractor(),
            entity_resolver=engine._entity_resolver,
            temporal_parser=engine._temporal_parser,
            type_router=None,
            graph_builder=engine._graph_builder,
            consolidator=None,
            observation_builder=None,
            scene_builder=None,
            entropy_gate=engine._entropy_gate,
            ann_index=None,
            sheaf_checker=None,
            retrieval_engine=None,
            provenance=engine._provenance,
            hooks=engine._hooks,
            vector_store=None,
            context_generator=None,
            temporal_validator=engine._temporal_validator,
            auto_linker=None,
            consolidation_engine=None,
            existing_memory_id=memory_id,
            queryable_fact_ids=fact_ids,
            trusted_actor_id=operation.trusted_actor_id,
            pre_authorized=True,
            ingestion_source_type=operation.source_type,
            kind_classifier=getattr(engine, "_kind_classifier", None),
            ingestion_operation_id=operation.operation_id,
            derivation_report=pipeline_state,
            precompleted_derivation_stages=frozenset({
                "extraction", "consolidation",
            }),
            materialization_progress=progress,
            materialization_checkpoint=checkpoint_materialization,
        )
        state = {
            "pipeline_started": True,
            "relational_started": True,
            "pipeline": True,
            "post_hooks": True,
            "relational": True,
            **pipeline_state,
        }
        return MaterializationResult(tuple(recovered_ids), state)

    def materialize(operation: IngestionOperation) -> MaterializationResult:
        # A checkpointed relational result is an at-most-once boundary.  The
        # extraction/consolidation pipeline mutates evidence/access counters,
        # so replaying it is not a valid repair strategy.  Idempotent external
        # projections are resumed by IngestionCommand after every relational
        # stage is complete; otherwise the durable failure remains inspectable.
        if operation.final_fact_ids and operation.derivation_state.get("pipeline", False):
            return resume_checkpoint(operation)

        facts = engine._db.get_facts_by_ids(
            list(operation.queryable_fact_ids),
            operation.profile_id,
        )
        if len(facts) != len(operation.queryable_fact_ids):
            if _nothing_left_live(engine._db, operation):
                from superlocalmemory.core.materialization_control import (
                    MaterializationSuperseded,
                )
                raise MaterializationSuperseded(operation.operation_id)
            raise ValueError("queryable fact profile mismatch or missing fact")
        memory_ids = {fact.memory_id for fact in facts}
        if len(memory_ids) != 1:
            raise ValueError("queryable facts do not share one source memory")
        memory_id = next(iter(memory_ids))

        from superlocalmemory.core.store_pipeline import run_store

        is_prebuilt = isinstance(operation.metadata.get(_PREBUILT_FACT_KEY), dict)
        if (
            operation.derivation_state.get("pipeline_started", False)
            and not operation.derivation_state.get("pipeline", False)
            and operation.derivation_state.get("relational_started", False)
        ):
            return resume_partial_relational(operation, memory_id)
        repository.checkpoint_enriching(
            operation.operation_id,
            final_fact_ids=(),
            derivation_version=_DERIVATION_VERSION,
            derivation_state={"pipeline_started": True, "pipeline": False},
            lease_owner=operation.lease_owner,
            lease_seconds=900.0,
        )

        class _QueryableProjectionExtractor:
            @staticmethod
            def extract_facts(**_kwargs):
                return []

        pipeline_state: dict[str, bool] = {}
        progress: dict[str, object] = {}

        def checkpoint_materialization(
            _phase: str,
            fact_ids: tuple[str, ...],
            state: dict[str, bool],
        ) -> None:
            checkpoint_with_lineage(
                repository, operation,
                final_fact_ids=fact_ids,
                derivation_version=_DERIVATION_VERSION,
                derivation_state=state,
                lease_owner=operation.lease_owner,
                lease_seconds=900.0,
            )

        try:
            fact_ids = run_store(
                operation.raw_content,
                operation.profile_id,
                session_id=operation.session_id,
                session_date=operation.session_date or None,
                speaker=operation.speaker,
                role=operation.role,
                metadata=dict(operation.metadata),
                scope=operation.scope,
                shared_with=list(operation.shared_with) or None,
                config=engine._config,
                db=engine._db,
                embedder=engine._embedder,
                fact_extractor=(
                    _QueryableProjectionExtractor()
                    if is_prebuilt else engine._fact_extractor
                ),
                entity_resolver=engine._entity_resolver,
                temporal_parser=engine._temporal_parser,
                type_router=None if is_prebuilt else engine._type_router,
                graph_builder=engine._graph_builder,
                consolidator=None if is_prebuilt else engine._consolidator,
                observation_builder=engine._observation_builder,
                scene_builder=engine._scene_builder,
                entropy_gate=engine._entropy_gate,
                # External indexes are projected only after the relational unit
                # of work commits; sqlite-vec uses a separate connection.
                ann_index=None,
                sheaf_checker=engine._sheaf_checker,
                retrieval_engine=None,
                provenance=engine._provenance,
                hooks=engine._hooks,
                vector_store=None,
                context_generator=engine._context_generator,
                temporal_validator=engine._temporal_validator,
                auto_linker=engine._auto_linker,
                consolidation_engine=engine._consolidation_engine,
                existing_memory_id=memory_id,
                queryable_fact_ids=operation.queryable_fact_ids,
                trusted_actor_id=operation.trusted_actor_id,
                pre_authorized=True,
                ingestion_source_type=operation.source_type,
                kind_classifier=getattr(engine, "_kind_classifier", None),
                ingestion_operation_id=operation.operation_id,
                derivation_report=pipeline_state,
                precompleted_derivation_stages=(
                    frozenset({"extraction", "consolidation"})
                    if is_prebuilt else frozenset()
                ),
                materialization_progress=progress,
                materialization_checkpoint=checkpoint_materialization,
            )
        except Exception as exc:
            from superlocalmemory.core.materialization_control import (
                MaterializationDeferred,
            )
            if isinstance(exc, MaterializationDeferred):
                raise
            # ``run_store`` checkpoints the completed relational pipeline
            # immediately before post-hooks run.  Prefer that durable ledger
            # over rebuilding state from local variables: a one-time hook
            # failure must not make committed extraction/consolidation look
            # incomplete and trigger a destructive pipeline replay on retry.
            checkpoint = repository.get(operation.operation_id)
            partial_ids = tuple(checkpoint.final_fact_ids)
            failed_state = dict(checkpoint.derivation_state)
            if not partial_ids:
                partial_ids = tuple(progress.get("fact_ids") or ())
            if not partial_ids:
                partial_ids = tuple(
                    fact.fact_id
                    for fact in engine._db.get_facts_by_memory_id(
                        memory_id, operation.profile_id
                    )
                )
            if not failed_state:
                relational_complete = bool(
                    progress.get("relational_complete", False)
                )
                failed_state = {
                    **{
                        name: bool(pipeline_state.get(name, False))
                        for name in (
                            "extraction",
                            "canonicalization",
                            "consolidation",
                            "graph",
                            "temporal",
                            "provenance",
                        )
                    },
                    "pipeline_started": True,
                    "relational_started": bool(
                        progress.get("relational_started", False)
                    ),
                    "pipeline": relational_complete,
                    "post_hooks": False,
                }
            # Reaching this exception handler means hooks did not complete.
            # Keep this false even if a future hook implementation mutates the
            # in-memory progress map before raising.
            failed_state["post_hooks"] = False
            return MaterializationResult(partial_ids, failed_state, str(exc))
        if not fact_ids:
            return MaterializationResult((), {"relational": False})

        placeholders = ",".join("?" for _ in fact_ids)
        relational_count = engine._db.execute(
            f"SELECT COUNT(*) AS count FROM atomic_facts "
            f"WHERE fact_id IN ({placeholders}) AND profile_id=?",
            (*fact_ids, operation.profile_id),
        )
        fts_count = engine._db.execute(
            f"SELECT COUNT(*) AS count FROM atomic_facts_fts "
            f"WHERE fact_id IN ({placeholders})",
            tuple(fact_ids),
        )
        provenance_count = engine._db.execute(
            f"SELECT COUNT(DISTINCT fact_id) AS count FROM provenance "
            f"WHERE fact_id IN ({placeholders}) AND profile_id=? "
            "AND source_type=? AND source_id=? AND created_by=?",
            (
                *fact_ids,
                operation.profile_id,
                operation.source_type,
                operation.operation_id,
                operation.trusted_actor_id,
            ),
        )
        temporal_required = engine._temporal_validator is not None
        temporal_complete = True
        if temporal_required:
            temporal_count = engine._db.execute(
                f"SELECT COUNT(DISTINCT fact_id) AS count FROM fact_temporal_validity "
                f"WHERE fact_id IN ({placeholders}) AND profile_id=?",
                (*fact_ids, operation.profile_id),
            )
            temporal_complete = int(dict(temporal_count[0])["count"]) == len(fact_ids)

        embeddings_complete = True
        if engine._embedder is not None:
            embedding_count = engine._db.execute(
                f"SELECT COUNT(*) AS count FROM atomic_facts "
                f"WHERE fact_id IN ({placeholders}) AND {_fv.col_expr(engine._db, 'embedding')} IS NOT NULL",
                tuple(fact_ids),
            )
            embeddings_complete = (
                int(dict(embedding_count[0])["count"]) == len(fact_ids)
            )
            # Each new fact's hub baseline, now, so recall can read it from the
            # first query (retrieval/hub_baseline.py). Fail-open and outside
            # the derivation state: the background pass covers anything missed.
            from superlocalmemory.retrieval.hub_baseline import compute_for_facts
            compute_for_facts(engine._db, engine._embedder, list(fact_ids))

        derivation_state = {
            "pipeline_started": True,
            "relational_started": True,
            "pipeline": True,
            "post_hooks": True,
            "relational": int(dict(relational_count[0])["count"]) == len(fact_ids),
            "fts": int(dict(fts_count[0])["count"]) == len(fact_ids),
            "extraction": pipeline_state.get("extraction", False),
            "canonicalization": pipeline_state.get("canonicalization", False),
            "consolidation": pipeline_state.get("consolidation", False),
            "graph": pipeline_state.get("graph", False),
            "temporal": (
                temporal_complete and pipeline_state.get("temporal", False)
            ),
            "provenance": (
                int(dict(provenance_count[0])["count"]) == len(fact_ids)
                and pipeline_state.get("provenance", False)
            ),
            "trust_policy": bool(operation.trusted_actor_id),
            "embeddings": embeddings_complete,
        }
        return MaterializationResult(tuple(fact_ids), derivation_state)

    def project(operation: IngestionOperation) -> dict[str, bool]:
        facts = engine._db.get_facts_by_ids(
            list(operation.final_fact_ids),
            operation.profile_id, include_quarantined=True,  # a withheld fact is still indexed
        )
        # Archived or erased facts need no projection (#325); only unaccounted ones fail.
        if _unaccounted(engine._db, operation.profile_id, operation.final_fact_ids, facts):
            raise RuntimeError("external projection facts are missing")

        # Mode A remains fully materializable without a model. Empty vector
        # indexes do not make optional embedding projections mandatory.
        has_embedder = engine._embedder is not None
        ann_required = has_embedder and engine._ann_index is not None
        vector_store = engine._vector_store
        vector_required = bool(
            has_embedder and vector_store is not None
            and getattr(vector_store, "available", False)
        )
        ann_complete = True
        vector_complete = True
        bm25_complete = True
        bm25 = getattr(engine._retrieval_engine, "_bm25", None)
        for fact in facts:
            if not fact.embedding:
                if ann_required:
                    ann_complete = False
                if vector_required:
                    vector_complete = False
            if fact.embedding and ann_required:
                try:
                    engine._ann_index.add(fact.fact_id, fact.embedding)
                except Exception:
                    ann_complete = False
            if fact.embedding and vector_required:
                if not vector_store.upsert(
                    fact_id=fact.fact_id,
                    profile_id=operation.profile_id,
                    embedding=fact.embedding,
                ):
                    vector_complete = False
            if bm25 is not None:
                try:
                    bm25.add(fact.fact_id, fact.content, operation.profile_id)
                except Exception:
                    bm25_complete = False
        return {
            "ann": ann_complete,
            "vector": vector_complete,
            "bm25": bm25_complete,
        }

    return IngestionCommand(
        repository,
        write_queryable=write_queryable,
        materialize=materialize,
        validate_admission=validate_admission,
        project=project,
        derivation_version=_DERIVATION_VERSION,
    )


__all__ = [
    "build_immediate_admission_handler",
    "build_engine_ingestion_command",
    "canonical_store",
    "canonical_store_fn",
    "local_trusted_actor_id",
]
