# Copyright (c) 2026 Varun Pratap Bhardwaj / Qualixar
# Licensed under AGPL-3.0-or-later
"""Project-scoped session startup, with bounded context assembly stages."""

from __future__ import annotations

import asyncio
import uuid
from datetime import UTC, datetime

from superlocalmemory.core.injection import (
    InjectableMemory,
    is_low_quality,
    render_context,
    sanitize_untrusted_content,
)
from superlocalmemory.mcp import tools_active as shared


async def _recall(query, project_path, named, pid, max_results, max_age_days, drop_channel=None):
    from superlocalmemory.core.answer_check_scope import context_load
    from superlocalmemory.mcp._pool_adapter import pool_recall

    kwargs = {"prefer_project": project_path.strip()} if project_path.strip() else {}
    # session_init records its own delivery (path session_init, with what it
    # actually shows); the daemon must not record this fetch as a second one.
    kwargs["via"] = "internal"
    if drop_channel:  # W3-3 (D-44): this delivery's channel arm, drawn before the fetch
        kwargs["drop_channel"] = drop_channel
    if named:
        kwargs["profile_id"] = named
    try:
        with context_load():
            response = await asyncio.to_thread(
                pool_recall, query, limit=max_results, fast=None, **kwargs
            )
        return response, False
    except Exception as exc:
        shared.logger.warning("session_init recall failed (%s); using emergency FTS5", exc)
        return shared._emergency_or_nothing(query, max_results, pid, max_age_days), True


def _relevant(response, recall_cfg, max_age_days, query=""):
    """The results that are about the prompt: relevance (cosine, else term overlap) above the
    floor of its kind and within the window of the best of that kind (gate maths B2); an old
    memory also needs ``floor + AGE_BYPASS_EXTRA`` (B9). Each kept result carries ``rel``/``rel_kind``."""
    from superlocalmemory.core import relevance as rv

    now = datetime.now(UTC)
    floors = rv.floors_from(recall_cfg if isinstance(recall_cfg, dict) else {})
    q = rv.terms(query)

    def age(value):
        if not value:
            return 0.0
        try:
            created = datetime.fromisoformat(value.replace("Z", "+00:00"))
            if created.tzinfo is None:
                created = created.replace(tzinfo=UTC)
            return max(0.0, (now - created).total_seconds() / 86400.0)
        except (ValueError, TypeError):
            return 0.0

    scored = []
    for r in response.results:
        rel = rv.result_relevance(r, q)
        object.__setattr__(r, "rel", rel.rel)  # results may be frozen; this is a label
        object.__setattr__(r, "rel_kind", rel.kind)
        scored.append((r, rel, float(getattr(r.fact, "importance", 0.0) or 0.0)))
    kept = rv.gate(scored, key=lambda r: str(r.fact.fact_id), floors=floors)
    return [
        r for r in kept
        if max_age_days <= 0 or age(r.fact.created_at) <= max_age_days
        or r.rel >= floors[r.rel_kind] + rv.AGE_BYPASS_EXTRA
    ]


def _recall_relevance(response) -> dict[str, float]:
    """Memory id -> best raw cosine this session's recall measured for any of its facts
    (4.2.42: a real relevance, not the rank score): which standing rules matter to this session."""
    scores: dict[str, float] = {}
    for result in getattr(response, "results", None) or []:
        memory_id = str(getattr(result.fact, "memory_id", "") or "")
        cos = (getattr(result, "evidence", None) or {}).get("cosine")
        if memory_id and isinstance(cos, (int, float)):
            scores[memory_id] = max(scores.get(memory_id, 0.0), float(cos))
    return scores


def _priority_facts(engine, pid, project_path, response=None, query=""):
    from superlocalmemory.core import standing_rules
    from superlocalmemory.mcp import remote_visibility

    try:
        pins = engine.db.get_pinned(pid)
    except Exception:
        pins = []
    pins = _firewalled(engine, pins)  # WS-5: a pin is an instruction
    standing = []
    try:
        if standing_rules.enabled(getattr(engine, "config", None)):
            standing = list(
                standing_rules.standing_facts(
                    engine.db, pid, frozenset(f.fact_id for f in pins), project_path=project_path,
                    relevance=_recall_relevance(response), query=query,
                )
            )
    except Exception as exc:
        shared.logger.debug("session standing rules unavailable: %s", exc)
    upcoming = shared._upcoming_scheduled_facts(engine, datetime.now(UTC), pid)
    if remote_visibility.current_view():
        hidden = remote_visibility.hidden_fact_ids(
            engine._db,
            pid,
            [f.fact_id for f in pins]
            + [f.fact_id for f in standing]
            + [e["fact_id"] for e in upcoming],
        )
        pins = [f for f in pins if f.fact_id not in hidden]
        standing = [f for f in standing if f.fact_id not in hidden]
        upcoming = [e for e in upcoming if e["fact_id"] not in hidden]
    return pins, standing, upcoming


def _firewalled(engine, pins):
    """Pins whose taint is at least ``system``; every pin while the firewall is not acting."""
    from superlocalmemory.trust import firewall

    if not pins or not firewall.active():
        return pins
    try:
        held = firewall.withheld(engine.db, [f.fact_id for f in pins])
    except Exception as exc:  # fail closed: a pin that cannot be vouched for is not shown
        shared.logger.debug("pin firewall unavailable (%s): no pins", type(exc).__name__)
        return []
    return [f for f in pins if f.fact_id not in held]


def _jev_ordered(engine, query, relevant):
    from superlocalmemory.core.session_jev import jev_order

    retrieval = getattr(getattr(engine, "config", None), "retrieval", None)
    return jev_order(query, relevant, lambda result: result.fact.content, retrieval)


def _injectable(pins, standing, relevant, max_results):
    memories, seen = [], set()
    for fact in pins[:20]:
        memories.append(_item(fact, pinned=True, source="pinned-fact"))
        seen.add(fact.fact_id)
    for fact in standing:
        if fact.fact_id not in seen:
            memories.append(_item(fact, pinned=True, source=f"standing-{fact.kind}"))
            seen.add(fact.fact_id)
    for result in relevant[:max_results]:
        if result.fact.fact_id not in seen:
            memories.append(_item(result.fact, score=round(result.score, 3), source="recall",
                                  tier=getattr(result, "tier", "") or "",
                                  rel=float(getattr(result, "rel", 0.0) or 0.0),
                                  rel_kind=getattr(result, "rel_kind", "importance")))
    return memories


def _item(fact, *, pinned=False, source, score=0.0, tier="", rel=0.0, rel_kind="importance"):
    return InjectableMemory(
        content=fact.content,
        score=score,
        fact_id=fact.fact_id,
        importance=getattr(fact, "importance", 0.0) or 0.0,
        access_count=getattr(fact, "access_count", 0) or 0,
        pinned=pinned,
        source_type=source,
        support_tier=str(tier),
        created_at=str(getattr(fact, "created_at", "") or ""),
        rel=rel,
        score_kind=rel_kind,
    )


#: 4.2.42 (B5): session_init sends at most INIT_CAP_BYTES (6000) in context + rows. The context
#: block gets 4000; the memory rows at most INIT_MAX_ROWS rows and 1920 bytes.
INIT_CONTEXT_CAP_BYTES = 4000
INIT_ROWS_CAP_BYTES = 1920


def _context(engine, named, response, memories, cfg, handoff=()):
    try:
        # WS-4: each unit says how far to trust it (disputes, changed sources).
        from superlocalmemory.core.context_packer import annotate
        from superlocalmemory.outcomes.receipts import engine_paths

        home, db_path = engine_paths(engine)
        memories = annotate(memories, db_path, named, slm_home=home)
    except Exception as exc:  # presentation only: never fail a session start
        shared.logger.debug("session_init standing skipped: %s", exc)
    memories = _stamped(engine, memories)
    from superlocalmemory.core import relevance as rv

    soft = ""
    try:
        soft = rv.cut_words(str(shared._soft_prompt_for(engine, named) or ""), 400)
    except Exception as exc:
        shared.logger.warning("session_init soft-prompt injection failed: %s", exc)
    check = shared._answer_check_prefix(response)
    check = check if isinstance(check, str) else ""
    spent = sum(len(x.encode("utf-8")) + 2 for x in (soft, check) if x)
    try:
        context = render_context(
            memories, mode=str(getattr(engine, "mode", "B")).upper(), cfg=cfg, wrap=True,
            cap_bytes=max(600, INIT_CONTEXT_CAP_BYTES - spent), mem_max_chars=400,
            handoff=handoff,
        )
    except Exception:
        context = ""
    if soft:
        context = f"{soft}\n\n{context}" if context else soft
    return f"{check}\n\n{context}" if check and context else check or context


def _stamped(engine, memories):
    """Each memory's taint, so the renderer can keep an untrusted one out of core (WS-5)."""
    from superlocalmemory.trust import firewall

    if not firewall.active():
        return memories
    try:
        return firewall.stamp(memories, engine.db)
    except Exception:  # noqa: BLE001 - unstamped means not core-eligible: closed
        return memories


def _memory_rows(memories, relevant, max_results, cfg, context=""):
    """Rows for what the context carries (4.2.42, B5): at most INIT_MAX_ROWS, each the fact id and a
    160-character preview cut at a word. A fact whose text is already in ``context`` is its id only
    (its text is never sent twice). Pins and standing rules keep their place in front of recall."""
    import json

    from superlocalmemory.core import relevance as rv

    contracts = {r.fact.fact_id: r for r in relevant[:max_results]}
    priority = [m for m in memories if m.source_type != "recall"]
    recalled = [m for m in memories if m.source_type == "recall"][:max_results]
    # Recall keeps up to three rows even when pins and standing rules are many (4.2.14 rule).
    priority = priority[: max(0, rv.INIT_MAX_ROWS - min(len(recalled), 3))]
    rows = []
    for position, memory in enumerate(priority + recalled, start=1):
        if len(rows) >= rv.INIT_MAX_ROWS:
            break
        if is_low_quality(memory.content):
            continue
        contract = contracts.get(memory.fact_id)
        text = sanitize_untrusted_content(memory.content)
        row = {
            "fact_id": memory.fact_id,
            "rank_position": getattr(contract, "rank_position", position),
            "is_core": memory.is_core,
            "source_type": memory.source_type,
            "untrusted": True,
        }
        if memory.score_kind in ("sem", "lex"):
            row["rel"] = round(memory.rel, 2)
        if text[:48] not in context:
            row["preview"] = rv.cut_words(text, rv.INIT_PREVIEW_CHARS)
        rows.append(row)
    while rows and len(json.dumps(rows, separators=(",", ":")).encode("utf-8")) > INIT_ROWS_CAP_BYTES:
        rows.pop()
    return rows


def _feedback_count(pid):
    count = shared._canonical_feedback_count(pid)
    if count is None:
        shared.logger.warning("session_init signal count unavailable for profile %s", pid)
    return count or 0


def _envelope(
    engine,
    pid,
    named,
    session_id,
    agent_id,
    context,
    memories,
    response,
    degraded,
    relevant,
    upcoming,
):
    from superlocalmemory.mcp._recall_metadata import forward_recall_metadata

    count = _feedback_count(pid)
    sid = session_id.strip() or f"slm-{datetime.now(UTC):%Y%m%d}-{uuid.uuid4().hex[:8]}"
    if not named:
        engine._last_session_id = sid
    contract = {
        key: getattr(response, key, default)
        for key, default in (
            ("score_contract_version", "2"),
            ("calibration_status", "uncalibrated"),
            ("calibration_id", None),
            ("answer_confidence", None),
            ("abstained", not bool(relevant)),
            ("abstention_reason", None),
        )
    }
    return {
        "success": True,
        "session_id": sid,
        "agent_id": agent_id.strip() or shared._get_agent_id(),
        "context": context,
        "memories": memories,
        "memory_count": len(memories),
        "core_memory": [m["preview"] for m in memories if m.get("is_core") and m.get("preview")],
        "degraded_mode": degraded,
        "retrieval_mode": "emergency_fts5_bm25" if degraded else "hybrid_candidate_fusion",
        **forward_recall_metadata(response),
        **contract,
        "learning": {
            "feedback_signals": count,
            "phase": shared._phase_for_signal_count(count),
            **shared._learning_evidence(engine, pid),
        },
        **({"upcoming_events": upcoming} if upcoming else {}),
    }


async def session_init(
    get_engine,
    project_path="",
    query="",
    max_results=10,
    max_age_days=30,
    session_id="",
    agent_id="",
    profile_id="",
):
    from superlocalmemory.core.project_identity import session_context_query
    from superlocalmemory.mcp.tools_mesh import bind_local_project

    try:
        engine = get_engine()
        named, pid, rules, refused = _start_inputs(engine, profile_id)
        if refused:
            return refused
        the_query = query or session_context_query(project_path)
        sid = session_id.strip() or f"slm-{datetime.now(UTC):%Y%m%d}-{uuid.uuid4().hex[:8]}"
        client = agent_id.strip() or shared._get_agent_id()
        # An app with no hooks of its own learns here what the last session in this project did.
        handoff = await asyncio.to_thread(_last_session, project_path, pid, session_id)
        begun = _begin(engine)
        channel = begun.treatment.channel if begun is not None else None

        async def fetch_and_deliver(drop, begun_):
            response, degraded = await _recall(the_query, project_path, named, pid,
                                               max_results, max_age_days, drop_channel=drop)
            relevant = _relevant(response, rules.get_recall_config(), max_age_days, the_query)
            # 4.2.17: Jev orders them when the person chose Jev reordering
            # (core/session_jev: order only, 1.5 s budget, never hides anything).
            relevant = await asyncio.to_thread(_jev_ordered, engine, the_query, relevant)
            pins, standing, upcoming = _priority_facts(engine, pid, project_path, response, the_query)
            rendered, stored = await asyncio.to_thread(
                _deliver_session, engine, named, pid, sid, the_query, response, pins,
                standing, relevant, max_results, client, begun_, handoff=handoff)
            return response, degraded, relevant, upcoming, rendered, stored

        response, degraded, relevant, upcoming, (context, rows), stored = await fetch_and_deliver(
            channel, begun)
        if channel and not stored:
            # No treatment without its receipt: the dropped channel changed this fetch
            # and nothing recorded it, so fetch again with every channel, record nothing.
            response, degraded, relevant, upcoming, (context, rows), _ = await fetch_and_deliver(
                None, False)
        await asyncio.to_thread(bind_local_project, project_path)
        return _envelope(
            engine,
            pid,
            named,
            sid,
            agent_id,
            context,
            rows,
            response,
            degraded,
            relevant,
            upcoming,
        )
    except Exception as exc:
        shared.logger.exception("session_init failed")
        return {"success": False, "error": str(exc)}


def _last_session(project_path, pid, session_id):
    from superlocalmemory.hooks.handoff import last_here

    return last_here(project_path.strip(), profile=pid, session_id=session_id.strip(),
                     stopped_only=True) if project_path.strip() else ()


def _start_inputs(engine, profile_id):
    from superlocalmemory.hooks.rules_engine import RulesEngine
    from superlocalmemory.mcp.request_profile import requested_profile, tool_profile

    named = requested_profile(profile_id)
    pid, refused = tool_profile(engine, named)
    rules = RulesEngine(config_path=shared.state_path("config.json"))
    if not refused and not rules.should_recall("session_start"):
        refused = {
            "success": True,
            "context": "",
            "memories": [],
            "message": "Auto-recall disabled",
        }
    return named, pid, rules, refused


def _render_session(engine, named, response, pins, standing, relevant, limit, handoff=()):
    from superlocalmemory.core.config import InjectionConfig

    cfg = getattr(getattr(engine, "config", None), "injection", None)
    cfg = cfg if isinstance(cfg, InjectionConfig) else None
    memories = _injectable(pins, standing, relevant, limit)
    context = _context(engine, named, response, memories, cfg, handoff)
    return context, _memory_rows(memories, relevant, limit, cfg, context)


def _outcome_paths(engine):
    """(SLM home, memory.db) of a real engine, or (None, None)."""
    from superlocalmemory.outcomes.receipts import engine_paths

    return engine_paths(engine)


def _begin(engine):
    """This delivery's treatment, drawn before its fetch (W3-3, D-44), or None."""
    from superlocalmemory.outcomes import receipts

    home, _db = _outcome_paths(engine)
    return receipts.begin(slm_home=home, path="session_init") if home is not None else None


def _deliver_session(engine, named, pid, sid, query, response, pins, standing, relevant, limit,
                     client=None, begun=None, handoff=()):
    """Render the session context through the injection receipts (D-22, D-33):
    a recall row may be withheld at random and on record; a pinned fact or a
    standing rule never is, however it arrived (the store decides, W0-01)."""
    from superlocalmemory.outcomes import receipts
    from superlocalmemory.outcomes.randomiser import Candidate

    shown_rows = relevant[:limit]
    home, db_path = _outcome_paths(engine)
    plan = None
    if home is not None and begun is not False:  # False: re-render, record nothing
        plan = receipts.plan(
            slm_home=home, db_path=db_path, profile_id=pid, session_id=sid,
            path="session_init", query=query, client=client,
            candidates=[Candidate(f.fact_id, "pinned") for f in pins]
            + [Candidate(f.fact_id, "standing") for f in standing]
            + [Candidate(r.fact.fact_id, "recall", float(r.score or 0.0)) for r in shown_rows],
            begun=begun or None,
        )
    return receipts.deliver_recorded(
        plan, db_path, shown_rows,
        fact_id=lambda r: r.fact.fact_id,
        render=lambda kept: _render_session(engine, named, response, pins, standing, kept, limit,
                                            handoff),
        shown=_shown_ids,
    )


def _shown_ids(rendered):
    from superlocalmemory.outcomes.receipts import shown_in_text

    context, rows = rendered
    return shown_in_text(context) | {row["fact_id"] for row in rows if row.get("fact_id")}
