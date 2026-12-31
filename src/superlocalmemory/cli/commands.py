# Copyright (c) 2026 Varun Pratap Bhardwaj / Qualixar
# Licensed under AGPL-3.0-or-later - see LICENSE file
# Part of SuperLocalMemory V3 | https://qualixar.com | https://varunpratap.com

"""CLI command implementations.

Each function handles one CLI command. Dispatch routes by name.
All data-returning commands support --json for agent-native output.

Part of Qualixar | Author: Varun Pratap Bhardwaj
"""

from __future__ import annotations

import logging
import os
import sys
from argparse import Namespace
from pathlib import Path

from superlocalmemory.storage import fact_vectors as _fv

logger = logging.getLogger(__name__)


def _kill_switch_now() -> dict:
    """The kill switch state for ``slm status`` (D-23): on or off, where from, in words."""
    from superlocalmemory.core import kill_switch

    return kill_switch.current()


def _cli_projection_queue_depth(db_path: object) -> int:
    """Facts queued for the graph and vector projections, read straight from disk.

    The no-daemon branch of ``slm status`` has no engine, so it opens the store
    read-only rather than building one. A store that predates the queue reports
    zero, which is the truth for it.
    """
    import sqlite3

    from superlocalmemory.core.status_contract import projection_queue_depth

    try:
        conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    except sqlite3.Error:
        return 0
    try:
        return projection_queue_depth(conn)
    finally:
        conn.close()


def _daemon_unavailable(command: str, use_json: bool) -> None:
    """Exit a mutation client without opening a process-local writer.

    The bare "owned daemon is unavailable" of earlier releases described a
    stopped daemon, a recycled PID, an unreachable port and an identity
    mismatch identically, which gave issue #104's reporter nothing to act on.
    The diagnosis names the evidence and the next command to run.
    """
    from superlocalmemory.cli.daemon import describe_daemon_unavailability

    diagnosis = describe_daemon_unavailability()
    error = {
        "code": "DAEMON_UNAVAILABLE",
        "reason": diagnosis["reason"],
        "message": f"Owned daemon is unavailable: {diagnosis['message']}",
        "hint": diagnosis["hint"],
        # Retrying never clears a store that needs recovery; it does end a restore.
        "retryable": diagnosis["reason"] != "recovery_needed",
    }
    if use_json:
        from superlocalmemory.cli.json_output import json_print

        json_print(command, error=error)
    else:
        print(
            f"DAEMON_UNAVAILABLE ({diagnosis['reason']}): "
            f"{diagnosis['message']} {diagnosis['hint']}",
            file=sys.stderr,
        )
    raise SystemExit(1)


def _memory_not_found(command: str, fact_id: str, use_json: bool) -> None:
    """Exit for an id the running daemon does not know.

    A live daemon answering 404 is an answer, not an outage. Reporting it as
    DAEMON_UNAVAILABLE sent people to restart a daemon that was working.
    """
    message = f"No memory with id {fact_id}"
    hint = "Run `slm list` to see memory ids."
    if command == "delete":
        hint += " A memory in another profile needs `--profile <name>`."
    if use_json:
        from superlocalmemory.cli.json_output import json_print

        json_print(command, error={
            "code": "NOT_FOUND",
            "message": message,
            "hint": hint,
            "retryable": False,
        })
    else:
        print(f"{message}. {hint}", file=sys.stderr)
    raise SystemExit(1)


def _cmd_db_dispatch(args: Namespace) -> None:
    """Route ``slm db ...`` subcommands. LLD-06 §7.2."""
    sub = getattr(args, "db_command", None)
    if sub == "migrate":
        from superlocalmemory.cli.db_migrate import cmd_db_migrate
        rc = cmd_db_migrate(args)
        if rc:
            sys.exit(rc)
        return
    if sub == "scale":
        from superlocalmemory.cli.scale_engine_cmd import cmd_db_scale
        rc = cmd_db_scale(args)
        if rc:
            sys.exit(rc)
        return
    if sub == "reembed":
        _cmd_db_reembed(args)
        return
    if sub == "regraph":
        _cmd_db_regraph(args)
        return
    if sub == "compact":
        rc = _cmd_db_compact(args)
        if rc:
            sys.exit(rc)
        return
    if sub in ("restore-points", "restore", "prepare-downgrade", "restore-inline-vectors", "fidelity",
               "integrity", "repair", "repair-entities", "size", "vacuum", "prune-lineage", "backfill-lineage"):
        from superlocalmemory.cli import compaction_cmd, fidelity_cmd, integrity_cmd, upgrade_cmd
        handler = {"size": compaction_cmd.cmd_db_size, "vacuum": compaction_cmd.cmd_db_vacuum,
                   "prune-lineage": compaction_cmd.cmd_db_prune_lineage,
                   "backfill-lineage": compaction_cmd.cmd_db_backfill_lineage,
                   "restore-points": upgrade_cmd.cmd_db_restore_points,
                   "restore": upgrade_cmd.cmd_db_restore, "fidelity": fidelity_cmd.cmd_db_fidelity,
                   "integrity": integrity_cmd.cmd_db_integrity, "repair": integrity_cmd.cmd_db_repair,
                   "repair-entities": integrity_cmd.cmd_db_repair_entities,
                   "prepare-downgrade": upgrade_cmd.cmd_db_prepare_downgrade,
                   "restore-inline-vectors": upgrade_cmd.cmd_db_restore_inline_vectors}[sub]
        rc = handler(args)
        if rc:
            sys.exit(rc)
        return
    print(
        "Usage: slm db migrate [--status] [--dry-run] "
        "| slm db scale <action> "
        "| slm db regraph [--check] [--profile NAME] "
        "| slm db reembed [--missing-only] [--all-profiles] [--limit N] "
        "| slm db compact [--offline] | slm db fidelity [--withhold|--release ID] "
        "| slm db integrity | slm db repair [--apply|--undo ID] --root PATH "
        "| slm db repair-entities [--apply|--undo ID] --root PATH"
    )
    sys.exit(2)


def _cmd_db_compact(args: Namespace) -> int:
    """Drop old LanceDB vector-store versions.

    The live path goes through the daemon's orchestrator and never sets
    delete_unverified — those files belong to in-flight writes. --offline
    refuses to run while the daemon is alive and then may delete them.
    """
    from datetime import timedelta

    from superlocalmemory.cli.daemon import owned_daemon_process_alive
    from superlocalmemory.infra.data_root import canonical_data_root

    offline = bool(getattr(args, "offline", False))
    if not offline:
        # The vector backends live in the daemon; compacting here, in the CLI
        # process, found none and always failed. Ask the daemon instead.
        from superlocalmemory.cli import daemon as _daemon

        if not _daemon.is_daemon_running():
            print(
                "slm db compact: the daemon is not running. Start it (`slm serve`), "
                "or, with SLM stopped, use `slm db compact --offline`.",
                file=sys.stderr,
            )
            return 1
        out = _daemon.daemon_request("POST", "/maintenance/compact", {})
        print(out)
        return 0 if isinstance(out, dict) and out.get("ok") else 1

    if owned_daemon_process_alive():
        print(
            "slm db compact --offline: daemon is running. "
            "Stop it first (`slm serve stop` / unload the LaunchAgent).",
            file=sys.stderr,
        )
        return 1

    lance = canonical_data_root() / "lance"
    from superlocalmemory.vector.lancedb_backend import LanceDBVectorBackend

    backend = LanceDBVectorBackend(str(lance))
    try:
        out = backend.compact(retention=timedelta(0), delete_unverified=True)
    finally:
        backend.close()
    print(out)
    return 0 if out.get("ok") else 1


_REGRAPH_CHECK_TIMEOUT = 300.0
_REGRAPH_TIMEOUT = 3600.0


def _cmd_db_regraph(args: Namespace) -> None:
    """Check the graph copy of your memories against the store; rebuild it if it drifted.

    Your memories live in one place; a second copy of the connections between
    them is kept in a graph store so that searching them is fast. A queue keeps
    the two in step, but a queue cannot repair what it never saw: an edge an
    older version failed to remove stays in the copy for good (#296: 4.3 M edges
    in the copy against 2.9 M in the store).

    ``--check`` reports the difference and changes nothing; without it, a copy
    that differs once the queue is drained is rebuilt from the store, which is
    the authoritative one. The daemon checks this by itself on every maintenance
    cycle; this is how you ask now. Only one process may open the graph copy, so
    with the daemon running this asks the daemon, and with SLM stopped it works
    here.
    """
    from superlocalmemory.cli import daemon as _daemon

    check = bool(getattr(args, "check", False))
    wanted = str(getattr(args, "profile", "") or "").strip()
    if _daemon.owned_daemon_process_alive():
        if not _daemon.is_daemon_running():
            print("[slm] the daemon is running but not answering; try again shortly.",
                  file=sys.stderr)
            sys.exit(1)
        # A rebuild re-imports every edge (378k on a real store took minutes), far
        # past daemon_request's 30 s default.
        out = _daemon.daemon_request(
            "POST", "/maintenance/regraph", {"check": check, "profile": wanted},
            timeout_seconds=_REGRAPH_CHECK_TIMEOUT if check else _REGRAPH_TIMEOUT,
        )
        if not isinstance(out, dict) or not isinstance(out.get("reports"), list):
            detail = out.get("error") if isinstance(out, dict) else ""
            print("[slm] no answer from the daemon about the graph copy"
                  f"{': ' + str(detail) if detail else ''}. A rebuild may still be running "
                  "there; see `slm db regraph --check` in a few minutes.", file=sys.stderr)
            sys.exit(1)
        reports = out["reports"]
    else:
        reports = _regraph_offline(check, wanted)
        if reports is None:
            print("[slm] no graph copy on this store; nothing to do.")
            return
    _print_regraph(reports, check)
    if any(r.get("error") for r in reports):
        sys.exit(1)


def _regraph_offline(check: bool, wanted: str) -> list[dict] | None:
    """``slm db regraph`` with SLM stopped; None when the store has no graph copy."""
    from superlocalmemory.core.backend_orchestrator import BackendOrchestrator
    from superlocalmemory.core.config import SLMConfig
    from superlocalmemory.core.graph_projection_check import regraph
    from superlocalmemory.storage.database import DatabaseManager

    config = SLMConfig.load()
    if not config.db_path.exists():
        return None
    db = DatabaseManager(config.db_path)
    orchestrator = BackendOrchestrator(config, db)
    try:
        if not orchestrator.open_graph_offline():
            return None
        return regraph(db, orchestrator, profile=wanted, heal=not check)
    finally:
        orchestrator.close_graph_offline()
        db.close()


def _print_regraph(reports: list[dict], check: bool) -> None:
    if not reports:
        print("[slm] no memories to check.")
        return
    for r in reports:
        line = (f"  {r['profile_id']}: {r['stored']} connections stored, {r['copied']} in "
                f"the graph copy, {r['pending']} waiting to be applied")
        if r.get("error"):
            line += f" -- failed: {r['error']}"
        elif r.get("rebuilt"):
            line += f" -- rebuilt from the store ({r['after']} now)"
        elif r.get("skipped"):
            line += f" -- {r['skipped']}"
        elif r.get("in_step"):
            line += " -- in step"
        elif r.get("pending"):
            line += " -- catching up; check again once nothing is waiting"
        elif check:
            line += " -- differs; run `slm db regraph` to rebuild it"
        else:
            line += " -- differed for a moment and caught up"
        print(line)


def _cmd_db_reembed(args: Namespace) -> None:
    """Backfill NULL embeddings on atomic_facts.

    Scans for atomic_facts rows with no embedding (facts stored while the
    embedder was unavailable) and embeds them now.  Safe to re-run — only
    NULL rows are processed.

    Usage:
        slm db reembed --missing-only                # backfill NULLs (default)
        slm db reembed --missing-only --limit 500    # cap per run
        slm db reembed --missing-only --all-profiles # cover every profile
    """
    import time

    from superlocalmemory.core.config import SLMConfig
    from superlocalmemory.core.engine import MemoryEngine
    from superlocalmemory.storage.embedding_migrator import backfill_missing_embeddings

    use_json = getattr(args, "json", False)
    missing_only = getattr(args, "missing_only", True)
    all_profiles = getattr(args, "all_profiles", False)
    limit = getattr(args, "limit", None)

    if not missing_only:
        if use_json:
            from superlocalmemory.cli.json_output import json_print
            json_print(
                "db-reembed",
                error={
                    "code": "NOT_IMPLEMENTED",
                    "message": "Only --missing-only is supported. "
                    "To re-embed with another model use 'slm embedder switch MODEL'.",
                },
            )
        else:
            print("Only --missing-only mode is supported. "
                  "To re-embed with another model use 'slm embedder switch MODEL'.")
        sys.exit(2)

    try:
        config = SLMConfig.load()
        engine = MemoryEngine(_without_answer_check(config))
        engine.initialize()
    except Exception as exc:
        if use_json:
            from superlocalmemory.cli.json_output import json_print
            json_print(
                "db-reembed",
                error={"code": "ENGINE_INIT_ERROR", "message": str(exc)},
            )
        else:
            print(f"Error initializing engine: {exc}", file=sys.stderr)
        sys.exit(1)

    embedder = getattr(engine, "_embedder", None)
    if embedder is None:
        if use_json:
            from superlocalmemory.cli.json_output import json_print
            json_print(
                "db-reembed",
                error={
                    "code": "NO_EMBEDDER",
                    "message": "Embedder is not available. "
                    "Start the daemon first or check embedding configuration.",
                },
            )
        else:
            print(
                "Embedder is not available. "
                "Start the daemon ('slm serve') or check embedding config.",
                file=sys.stderr,
            )
        engine.close()
        sys.exit(1)

    t0 = time.monotonic()
    try:
        result = backfill_missing_embeddings(
            config,
            engine._db,
            embedder,
            batch_size=50,
            limit=limit,
            all_profiles=all_profiles,
        )
    except Exception as exc:
        if use_json:
            from superlocalmemory.cli.json_output import json_print
            json_print(
                "db-reembed",
                error={"code": "BACKFILL_ERROR", "message": str(exc)},
            )
        else:
            print(f"Backfill error: {exc}", file=sys.stderr)
        engine.close()
        sys.exit(1)

    elapsed = time.monotonic() - t0
    engine.close()

    if use_json:
        from superlocalmemory.cli.json_output import json_print
        json_print(
            "db-reembed",
            data={
                "scanned": result["scanned"],
                "embedded": result["embedded"],
                "remaining_null": result["remaining_null"],
                "elapsed_s": round(elapsed, 2),
            },
        )
    else:
        print(
            f"Backfill complete — "
            f"scanned={result['scanned']} "
            f"embedded={result['embedded']} "
            f"remaining_null={result['remaining_null']} "
            f"elapsed={elapsed:.1f}s"
        )


def _cmd_mesh_dispatch(args: Namespace) -> None:
    """Route ``slm mesh ...`` inspection subcommands (M-03)."""
    from superlocalmemory.cli.mesh_cmd import cmd_mesh
    rc = cmd_mesh(args)
    if rc:
        sys.exit(rc)


def _cmd_escape_disable(args: Namespace) -> None:
    from superlocalmemory.cli.escape_hatch import cmd_disable
    cmd_disable(args)


def _cmd_escape_enable(args: Namespace) -> None:
    from superlocalmemory.cli.escape_hatch import cmd_enable
    cmd_enable(args)


def _cmd_escape_clear_cache(args: Namespace) -> None:
    from superlocalmemory.cli.escape_hatch import cmd_clear_cache
    cmd_clear_cache(args)


def _cmd_escape_reconfigure(args: Namespace) -> None:
    from superlocalmemory.cli.escape_hatch import cmd_reconfigure
    cmd_reconfigure(args)


def _cmd_escape_benchmark(args: Namespace) -> None:
    from superlocalmemory.cli.escape_hatch import cmd_benchmark
    cmd_benchmark(args)


def _cmd_remote(args: Namespace) -> None:
    from superlocalmemory.cli.remote_commands import cmd_remote
    cmd_remote(args)


def _cmd_escape_rotate_token(args: Namespace) -> None:
    """S-M07: rotate the install token."""
    from superlocalmemory.cli.escape_hatch import cmd_rotate_token
    cmd_rotate_token(args)


def _cmd_token(args: Namespace) -> None:
    """`slm token show`: print the key the dashboard asks for in strict mode."""
    from superlocalmemory.cli.escape_hatch import cmd_token
    cmd_token(args)


# ---- SLM v3.6 Optimize dispatch functions (additive) ----

def _cmd_optimize(args: Namespace) -> None:
    from superlocalmemory.cli.optimize_cmd import cmd_optimize
    cmd_optimize(args)


def _cmd_cache(args: Namespace) -> None:
    from superlocalmemory.cli.cache_cmd import cmd_cache
    cmd_cache(args)


def _cmd_compress(args: Namespace) -> None:
    from superlocalmemory.cli.compress_cmd import cmd_compress
    cmd_compress(args)


def _cmd_proxy(args: Namespace) -> None:
    from superlocalmemory.cli.proxy_cmd import cmd_proxy
    cmd_proxy(args)


def _cmd_help_optimize(args: Namespace) -> None:
    from superlocalmemory.cli.help_cmd import cmd_help_optimize
    cmd_help_optimize(args)


def _cmd_loop(args: Namespace) -> None:
    from superlocalmemory.cli.loop_cmd import cmd_loop
    cmd_loop(args)


def _cmd_ops(args: Namespace) -> None:
    """Operational recovery & admin remediation commands."""
    from superlocalmemory.cli.ops_cmd import cmd_ops
    cmd_ops(args)


def _cmd_backup_dispatch(args: Namespace) -> None:
    """4.1.19: cloud backup encryption (status, recovery key, decrypt)."""
    from superlocalmemory.cli.backup_cmd import cmd_backup
    cmd_backup(args)


def _cmd_gdpr_dispatch(args: Namespace) -> None:
    """V4.0.6: GDPR subject-rights CLI (Art.15/17/20)."""
    from superlocalmemory.cli.gdpr_cmd import cmd_gdpr
    cmd_gdpr(args)


def _cmd_summary_dispatch(args: Namespace) -> None:
    """V4.0.7: readable session/day/project summaries (issue #113)."""
    from superlocalmemory.cli.summary_cmd import cmd_summary
    cmd_summary(args)


def _cmd_team_dispatch(args: Namespace) -> None:
    """4.1.25: workspace login policy through the daemon (cli/team_cmd.py)."""
    from superlocalmemory.cli.team_cmd import cmd_team
    cmd_team(args)


def _cmd_kinds_dispatch(args: Namespace) -> None:
    """4.1.19: memory kinds through the daemon (cli/kinds_cmd.py)."""
    from superlocalmemory.cli.kinds_cmd import cmd_kinds
    cmd_kinds(args)


def _cmd_sources_dispatch(args: Namespace) -> None:
    """4.1.25: folder sources through the daemon (cli/sources_cmd.py)."""
    from superlocalmemory.cli.sources_cmd import cmd_sources
    rc = cmd_sources(args)
    if rc:
        sys.exit(rc)


def _cmd_media_dispatch(args: Namespace) -> None:
    """4.1.25: images and documents through the daemon (cli/media_cmd.py)."""
    from superlocalmemory.cli.media_cmd import cmd_media
    cmd_media(args)


def _cmd_features_dispatch(args: Namespace) -> None:
    from superlocalmemory.cli.features_cmd import cmd_features
    cmd_features(args)


def _cmd_outcome_dispatch(args: Namespace) -> None:
    """4.1.25: report an outcome through the shared writer (cli/outcome_cmd.py)."""
    from superlocalmemory.cli.outcome_cmd import run
    run(args)


def _cmd_hide_dispatch(args: Namespace) -> None:
    """4.2.17: keep memories out of answers, or show them again (cli/hide_cmd.py)."""
    from superlocalmemory.cli.hide_cmd import cmd_hide
    code = cmd_hide(args)
    if code:
        sys.exit(code)


def _cmd_corrections_dispatch(args: Namespace) -> None:
    """4.1.22: corrections a user action overtook (cli/corrections_cmd.py)."""
    from superlocalmemory.cli.corrections_cmd import run
    run(args)


def _cmd_audit_dispatch(args: Namespace) -> None:
    """4.2.30 W2: blind audit answers from a person (cli/audit_cmd.py)."""
    from superlocalmemory.cli.audit_cmd import run
    run(args)


def _cmd_proposals_dispatch(args: Namespace) -> None:
    """4.2.30 WS-6: proposed changes to memory, decided by a person (cli/proposals_cmd.py)."""
    from superlocalmemory.cli.proposals_cmd import run
    run(args)


def _cmd_import_dispatch(args: Namespace) -> None:
    """4.2.30 WS-9: bring memories in from other apps (cli/import_cmd.py)."""
    from superlocalmemory.cli.import_cmd import run
    run(args)


def _cmd_wiki_dispatch(args: Namespace) -> None:
    """4.2.30 WS-6: compiled pages and the Markdown wiki (cli/wiki_cmd.py)."""
    from superlocalmemory.cli.wiki_cmd import run
    run(args)


def _cmd_trust_dispatch(args: Namespace) -> None:
    """4.2.30 WS-5: memories waiting for a person's OK before they can be instructions."""
    from superlocalmemory.cli.trust_cmd import run
    run(args)


def _cmd_why_dispatch(args: Namespace) -> None:
    """4.2.30 WS-5: everything that explains one memory (cli/why_cmd.py)."""
    from superlocalmemory.cli.why_cmd import run
    run(args)


def _cmd_signing_dispatch(args: Namespace) -> None:
    """4.2.30 WS-5 (D-16): signed memories and the keyed audit chain (cli/signing_cmd.py)."""
    from superlocalmemory.cli.signing_cmd import run
    run(args)


def _cmd_consent_dispatch(args: Namespace) -> None:
    """4.2.30 W2: consents to send memory text off the machine (cli/consent_cmd.py)."""
    from superlocalmemory.cli.consent_cmd import run
    run(args)


def _cmd_lessons_dispatch(args: Namespace) -> None:
    from superlocalmemory.cli.lessons_cmd import run

    run(args)


def _cmd_cues_dispatch(args: Namespace) -> None:
    """4.2.30 W3-8: cues that bring memories back (cli/cues_cmd.py)."""
    from superlocalmemory.cli.cues_cmd import run
    run(args)


def _cmd_measurement_dispatch(args: Namespace) -> None:
    """4.2.30 D-28: what SLM measures and the switch to turn it off (cli/measurement_cmd.py)."""
    from superlocalmemory.cli.measurement_cmd import run
    run(args)


def _cmd_disputes_dispatch(args: Namespace) -> None:
    """4.2.30: disputed values and changed source files (cli/disputes_cmd.py)."""
    from superlocalmemory.cli.disputes_cmd import run
    run(args)


def _cmd_view_dispatch(args: Namespace) -> None:
    """4.1.21: saved views through the daemon (cli/view_cmd.py)."""
    from superlocalmemory.cli.view_cmd import cmd_view
    cmd_view(args)


def _cmd_models_dispatch(args: Namespace) -> None:
    """4.1.22: installed + recommended models, no daemon (cli/models_cmd.py)."""
    from superlocalmemory.cli.models_cmd import cmd_models
    cmd_models(args)


def _cmd_embedder_dispatch(args: Namespace) -> None:
    """4.1.22: switch the embedding model in the background (cli/embedder_cmd.py)."""
    from superlocalmemory.cli.embedder_cmd import cmd_embedder
    cmd_embedder(args)


# ---- end SLM v3.6 Optimize dispatch functions ----


def cmd_session(args: Namespace) -> None:
    """#49: Open/close a session locally via the daemon — no model roundtrip,
    so a shell hook (e.g. Claude session-start / /quit) can call it directly.
    """
    from superlocalmemory.cli.daemon import (
        daemon_request,
        ensure_daemon,
        is_daemon_running,
    )

    action = getattr(args, "session_command", None)
    if action not in ("open", "close"):
        print("Usage: slm session {open|close} "
              "[--session-id ID] [--project-path PATH] [--query Q]")
        return

    if not is_daemon_running():
        ensure_daemon()

    if action == "open":
        body = {
            "project_path": getattr(args, "project_path", "") or "",
            "query": getattr(args, "query", "") or "",
            "max_results": int(getattr(args, "max_results", 10) or 10),
        }
        resp = daemon_request("POST", "/session/open", body)
        if resp and resp.get("ok"):
            print(f"Session opened — warmed {resp.get('warmed', 0)} memories "
                  f"(query: {resp.get('query', '')})")
        else:
            print("Session open failed (daemon unreachable?)", file=sys.stderr)
            raise SystemExit(1)
        return

    # close
    body = {"session_id": getattr(args, "session_id", "") or ""}
    resp = daemon_request("POST", "/session/close", body)
    if resp and resp.get("ok"):
        sid = resp.get("session_id") or "(most recent)"
        print(f"Session closed: {sid} — "
              f"{resp.get('summary_events_created', 0)} summary event(s) created")
    else:
        print("Session close failed (daemon unreachable?)", file=sys.stderr)
        raise SystemExit(1)


def _cmd_upgrade_hosts(args: Namespace) -> None:
    """Run the consented host-integration refresh command."""
    from superlocalmemory.cli.host_upgrades import cmd_upgrade_hosts

    cmd_upgrade_hosts(args)


def _cmd_repair_speaker(args: Namespace) -> None:
    from superlocalmemory.cli.repair_speaker_cmd import cmd_repair_speaker
    cmd_repair_speaker(args)


def dispatch(args: Namespace) -> None:
    """Route CLI command to the appropriate handler."""
    handlers = {
        "init": cmd_init,
        "setup": cmd_setup,
        "mode": cmd_mode,
        "provider": cmd_provider,
        "connect": cmd_connect,
        "upgrade-hosts": _cmd_upgrade_hosts,
        "migrate": cmd_migrate,
        "list": cmd_list,
        "remember": cmd_remember,
        "recall": cmd_recall,
        # v3.6.12 (parity-3): MCP exposes a `search` verb; give the CLI parity
        # (recall is multi-channel incl. BM25/keyword).
        "search": cmd_recall,
        "forget": cmd_forget,
        "delete": cmd_delete,
        "update": cmd_update,
        "review-correction": cmd_review_correction,
        "status": cmd_status,
        "brain": cmd_brain,
        "health": cmd_health,
        "doctor": cmd_doctor,
        "repair-speaker": _cmd_repair_speaker,
        "trace": cmd_trace,
        "mcp": cmd_mcp,
        "tools": _cmd_tools,
        "tool": _cmd_tool,
        "flags": _cmd_flags,
        "warmup": cmd_warmup,
        "dashboard": cmd_dashboard,
        "profile": cmd_profile,
        "hooks": cmd_hooks,
        "codex": cmd_codex,
        "session-context": cmd_session_context,
        "run-log-relabel": cmd_run_log_relabel,
        "stale": cmd_stale,
        "session": cmd_session,  # #49: local session open/close for hooks
        "observe": cmd_observe,
        # V3.3 commands
        "decay": cmd_decay,
        "quantize": cmd_quantize,
        "enrich": cmd_enrich,
        "consolidate": cmd_consolidate,
        "soft-prompts": cmd_soft_prompts,
        "reap": cmd_reap,
        # V3.3.21 daemon
        "serve": cmd_serve,
        # V3.4.9 nuclear restart
        "restart": cmd_restart,
        # V3.4.3 ingestion adapters
        "adapters": cmd_adapters,
        # V3.4.8 external observation ingestion
        "ingest": cmd_ingest,
        # V3.4.11 skill evolution
        "config": cmd_config,
        "evolve": cmd_evolve,
        # V3.4.22 LLD-05 context pre-staging
        "context": _cmd_context_dispatch,
        # V3.4.22 LLD-06 additive schema migrations
        "db": _cmd_db_dispatch,
        # V3.7.9 M-03 — terminal mesh inspection
        "mesh": _cmd_mesh_dispatch,
        # V3.4.22 Stage 8 SB-5 — MASTER-PLAN §8 escape hatches.
        "disable": _cmd_escape_disable,
        "enable": _cmd_escape_enable,
        "clear-cache": _cmd_escape_clear_cache,
        "reconfigure": _cmd_escape_reconfigure,
        "benchmark": _cmd_escape_benchmark,
        "rotate-token": _cmd_escape_rotate_token,
        "token": _cmd_token,
        "remote": _cmd_remote,
        "evidence": _cmd_evidence,
        "diagnostics": _cmd_diagnostics,
        # LLD-06 — `slm wrap <agent> [args...]` activates the Optimize proxy.
        "wrap": _cmd_wrap,
        # V3.6 Optimize subcommands (additive)
        "optimize": _cmd_optimize,
        "cache": _cmd_cache,
        "compress": _cmd_compress,
        "proxy": _cmd_proxy,
        "help-optimize": _cmd_help_optimize,
        # V3.8.0 bounded loops (gate-verified agent loops, SLM-backed ledger)
        "loop": _cmd_loop,
        # V3.8.2 super-help — grouped overview of every command + topics
        "help": cmd_help,
        # Operational recovery & admin remediation
        "ops": _cmd_ops,
        # V4.0.6: GDPR subject-rights CLI (Art.15/17/20)
        "gdpr": _cmd_gdpr_dispatch,
        "backup": _cmd_backup_dispatch,
        "summary": _cmd_summary_dispatch,
        "kinds": _cmd_kinds_dispatch,
        "team": _cmd_team_dispatch,
        "sources": _cmd_sources_dispatch,
        "media": _cmd_media_dispatch,
        "features": _cmd_features_dispatch,
        "view": _cmd_view_dispatch,
        "corrections": _cmd_corrections_dispatch,
        "disputes": _cmd_disputes_dispatch,
        "audit": _cmd_audit_dispatch,
        "proposals": _cmd_proposals_dispatch,
        "wiki": _cmd_wiki_dispatch,
        "import": _cmd_import_dispatch,
        "trust": _cmd_trust_dispatch,
        "why": _cmd_why_dispatch,
        "signing": _cmd_signing_dispatch,
        "consent": _cmd_consent_dispatch,
        "measurement": _cmd_measurement_dispatch,
        "cues": _cmd_cues_dispatch,
        "lessons": _cmd_lessons_dispatch,
        "outcome": _cmd_outcome_dispatch,
        "hide": _cmd_hide_dispatch,
        "models": _cmd_models_dispatch,
        "embedder": _cmd_embedder_dispatch,
    }
    handler = handlers.get(args.command)
    if handler and getattr(args, "json", False):
        # Wizards, servers and launchers have their own JSON form (json_commands).
        from superlocalmemory.cli.json_commands import handler_for

        handler = handler_for(args) or handler
    if handler:
        from superlocalmemory.cli.daemon import DaemonRefused

        try:
            handler(args)
        except DaemonRefused as refusal:
            # One place, because a command added next year will not remember to
            # do this. A refusal is an answer: say so and stop, rather than
            # printing a traceback or -- worse -- letting a command fall back to
            # writing locally what the workspace has just declined.
            message = (
                f"[slm] {refusal}. This workspace requires authentication; "
                "set SLM_USER_SESSION or log in, then try again."
            )
            # L3-14: this handler answers for every command, so a command run
            # with --json must still get a JSON error body here, not the
            # plain-text message every non-JSON caller gets.
            if getattr(args, "json", False):
                from superlocalmemory.cli.json_output import json_print
                json_print(str(args.command), error={"code": "NOT_AUTHORIZED",
                                                      "message": message})
            else:
                print(message, flush=True)
            sys.exit(1)
    else:
        print(f"Unknown command: {args.command}")
        sys.exit(1)


def _cmd_evidence(args: Namespace) -> None:
    """Lazy-load the evidence/rebuild command surface."""
    from superlocalmemory.cli.evidence_cmd import cmd_evidence

    cmd_evidence(args)


def _cmd_diagnostics(args: Namespace) -> None:
    """Lazy-load the local aggregate diagnostics export surface."""
    from superlocalmemory.cli.diagnostics_cmd import cmd_diagnostics

    cmd_diagnostics(args)


def _cmd_wrap(args: Namespace) -> None:
    """LLD-06 §6.6 — `slm wrap <agent> [args...]` activates the Optimize proxy.

    Routes the Optimize layer's per-agent launch/activation. See
    optimize.adapters._agent_registry for the full agent table.
    """
    if getattr(args, "list", False):
        from superlocalmemory.optimize.adapters._agent_registry import AGENT_REGISTRY
        from superlocalmemory.optimize.adapters.wrap import list_agents
        print("Registered agents for `slm wrap`:")
        for key in list_agents():
            spec = AGENT_REGISTRY.get(key, {})
            mech = spec.get("mechanism", "unknown")
            print(f"  {key:20s}  mechanism={mech}")
        return

    agent = getattr(args, "agent", None)
    if not agent:
        print("Usage: slm wrap <agent> [args...]\n"
              "       slm wrap --list\n"
              "       slm wrap --help")
        sys.exit(2)

    agent_args = list(getattr(args, "agent_args", []) or [])
    persistent = bool(getattr(args, "persistent", False))
    dry_run = bool(getattr(args, "dry_run", False))

    from superlocalmemory.optimize.adapters.wrap import wrap_agent
    rc = wrap_agent(agent, agent_args, persistent=persistent, dry_run=dry_run)
    if rc:
        sys.exit(rc)


# -- Daemon serve mode (V3.3.21) ------------------------------------------

def cmd_serve(args: Namespace) -> None:
    """Start/stop the SLM daemon for instant CLI response."""
    from superlocalmemory.cli.daemon import (
        _descriptor_process_is_alive,
        ensure_daemon,
        is_daemon_running,
        owned_daemon_process_alive,
        read_descriptor,
        stop_daemon,
    )

    action = getattr(args, 'action', 'start')

    if action == 'stop':
        from superlocalmemory.cli.daemon_startup import stop_wait_budget

        def _starting_and_alive(descriptor):
            return (
                descriptor is not None
                and getattr(descriptor, "state", "") == "starting"
                and _descriptor_process_is_alive(descriptor)
            )

        before = read_descriptor()
        if _starting_and_alive(before):
            # 4.1.22 polish: this used to wait silently -- say what for, and
            # the wait is bounded (SLM_DAEMON_STOP_WAIT_S), never forever.
            print(
                f"Daemon (pid {before.pid}) is still starting; waiting up to "
                f"{int(stop_wait_budget())}s for it to finish before stopping..."
            )
        if stop_daemon():
            print("Daemon stopped.")
        elif _starting_and_alive(read_descriptor()):
            # Truthful, not "was not running": the process is alive and
            # never left "starting" in time to take /stop.
            print(
                "Daemon is still starting and did not respond to stop in "
                "time; it may still be running. Run `slm serve stop` again, "
                "or `slm doctor`."
            )
        elif owned_daemon_process_alive():
            # Q10 (2026-10-06): stop_daemon() returning False here does NOT
            # mean there was no daemon -- owned_daemon_process_alive() just
            # proved the opposite (PID/start-token liveness, no HTTP
            # involved). Reproduced live: a write burst exhausted the
            # loopback rate-limit budget, and the very next POST /stop got
            # HTTP 429 too (daemon_request() has no 429 handling, so it
            # looks exactly like "no response"); the daemon itself never
            # stopped. A dropped stop request must never be reported as
            # "was not running" (see g02-final-measurements.md §1b).
            print(
                "Daemon is running but did not stop; the request may have "
                "been dropped. Run `slm serve stop` again, or `slm doctor`."
            )
        else:
            print("Daemon was not running.")
        return

    if action == 'status':
        if is_daemon_running():
            from superlocalmemory.cli.daemon import daemon_request
            status = daemon_request("GET", "/status")
            if status and status.get("details_hidden"):
                print(f"Daemon: RUNNING (PID {status.get('pid', '?')}). "
                      "Sign in to see more (set SLM_USER_SESSION).")
            elif status:
                print(f"Daemon: RUNNING (PID {status['pid']}, "
                      f"mode={status['mode']}, facts={status['fact_count']}, "
                      f"uptime={status['uptime_s']}s, idle={status['idle_s']}s)")
            else:
                print("Daemon: RUNNING (could not get status)")
        else:
            print("Daemon: NOT RUNNING")
        # Also show OS service status
        try:
            from superlocalmemory.cli.service_installer import service_status
            svc = service_status()
            installed = svc.get("installed", False)
            print(f"OS Service: {'INSTALLED' if installed else 'NOT INSTALLED'} "
                  f"({svc.get('service_type', svc.get('platform', '?'))})")
        except Exception:
            pass
        return

    if action == 'install':
        # Install OS-level service for auto-start on boot/login
        from superlocalmemory.cli.service_installer import install_service
        print("Installing SLM as OS service (auto-start on login)...")
        if install_service():
            print("Service installed \u2713 — SLM will auto-start on login.")
            print("  slm serve status    — check service status")
            print("  slm serve uninstall — remove auto-start")
        else:
            # Issue #319: a failed install exited 0, so scripts read it as done.
            print("Failed to install service (the reason is printed above).",
                  file=sys.stderr)
            sys.exit(1)
        return

    if action == 'uninstall':
        from superlocalmemory.cli.service_installer import uninstall_service
        if uninstall_service():
            print("OS service removed \u2713 — SLM will no longer auto-start.")
        else:
            print("Failed to remove service.", file=sys.stderr)
            sys.exit(1)
        return

    # Default: start
    if is_daemon_running():
        print("Daemon already running.")
        return

    print("Starting SLM daemon (engine warming up)...")
    from superlocalmemory.cli.daemon import _recovery_block

    blocked = _recovery_block()
    if blocked:
        print(blocked)
        sys.exit(1)
    if ensure_daemon():
        print("Daemon started \u2713 — CLI commands are now instant.")
        print("  slm serve status  — check daemon status")
        print("  slm serve stop    — stop daemon and free RAM")
    else:
        from superlocalmemory.infra.data_root import state_path
        print(f"Failed to start daemon. Check {state_path('logs', 'daemon.log')}")
        # INT-H-02: exit non-zero so callers can detect the failure. The plugin
        # launcher (plugin/scripts/slm-launch) guards on this exit code and
        # refuses to open a direct MCP writer against a broken daemon; without
        # the non-zero exit that guard was a dead no-op.
        sys.exit(1)


# -- Ingestion Adapters (V3.4.3) ------------------------------------------


def _write_restart_record(started_at: float, steps: list[dict]) -> None:
    """Leave ``logs/restart-last.json`` behind, atomically, on every exit path.

    A restart can be started by something with no terminal (the dashboard
    button); this file is how anyone finds out afterwards what happened.
    """
    import json
    import os
    import time

    from superlocalmemory.infra.daemon_identity import canonical_data_root

    try:
        logs = canonical_data_root() / "logs"
        logs.mkdir(parents=True, exist_ok=True)
        payload = {
            "started_at": started_at,
            "finished_at": time.time(),
            "success": bool(steps) and all(s["status"] == "ok" for s in steps),
            "steps": steps,
        }
        tmp = logs / f".restart-last.{os.getpid()}.tmp"
        tmp.unlink(missing_ok=True)
        try:
            fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
            with os.fdopen(fd, "w", encoding="utf-8") as stream:
                stream.write(json.dumps(payload))
            os.replace(tmp, logs / "restart-last.json")
        finally:
            tmp.unlink(missing_ok=True)
    except Exception:  # noqa: BLE001 - a record must never fail the restart
        pass


_RESTART_STEPS: list[dict] = []


def _begin_restart_steps() -> list[dict]:
    """The step log of the restart now running (read by the record writer)."""
    _RESTART_STEPS.clear()
    return _RESTART_STEPS


def _records_restart_outcome(func):
    """Write ``restart-last.json`` however the restart ends, even by exception."""
    import functools
    import time

    @functools.wraps(func)
    def wrapper(args: Namespace) -> None:
        started_at = time.time()
        _RESTART_STEPS.clear()
        try:
            func(args)
        finally:
            _write_restart_record(started_at, list(_RESTART_STEPS))

    return wrapper


@_records_restart_outcome
def cmd_restart(args: Namespace) -> None:
    """Restart the one daemon owned by the current SLM data namespace.

    5-step pipeline:
      1. Capability-stop the owned daemon and its children
      2. Acquire the namespace start lock
      3. Start fresh daemon
      4. Wait for engine warmup + verify health
      5. Optionally open dashboard
    """
    import time

    from superlocalmemory.infra.daemon_identity import canonical_data_root

    use_json = getattr(args, "json", False)
    open_dashboard = getattr(args, "dashboard", False)
    slm_dir = canonical_data_root()
    steps = _begin_restart_steps()

    def _log(step: int, name: str, status: str, detail: str = ""):
        entry = {"step": step, "name": name, "status": status, "detail": detail}
        steps.append(entry)
        if not use_json:
            icon = {"ok": "+", "warn": "!", "fail": "x"}.get(status, " ")
            print(f"  [{icon}] Step {step}: {name}" + (f" — {detail}" if detail else ""))

    if not use_json:
        print()
        print("  SLM Full System Restart")
        print("  " + "=" * 40)
        print()

    # Acquire the namespace lock before requesting shutdown.  Otherwise an
    # auto-starting hook can observe the brief offline window and start a
    # second daemon while this command is still waiting for the old process.
    _LOCK_FILE = slm_dir / "daemon.lock"
    _LOCK_FILE.parent.mkdir(parents=True, exist_ok=True)
    restart_lock_fd = None
    try:
        restart_lock_fd = open(_LOCK_FILE, "w", encoding="utf-8")
        if sys.platform != "win32":
            import fcntl
            fcntl.flock(restart_lock_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except Exception:
        pass  # Best-effort — don't block restart if lock fails

    # Step 1: stop only the descriptor-owned daemon. Its graceful shutdown
    # owns worker termination; process-name-wide scans are forbidden.
    from superlocalmemory.cli.daemon import (
        owned_daemon_process_alive,
        read_descriptor,
        stop_daemon,
        wait_for_owned_daemon_shutdown,
    )

    # v4.1.4: process liveness, not HTTP health-readiness, decides whether a
    # stop is owed. is_daemon_running() additionally requires a live /health
    # response, which a daemon busy inside /maintenance/run or
    # /consolidate/cognitive cannot give for the duration of that call even
    # though it is fully alive and holding the port — see stop_daemon()'s
    # docstring for the reproduced failure this fixes.
    was_running = owned_daemon_process_alive()
    owned_descriptor = read_descriptor() if was_running else None
    stopped = stop_daemon() if was_running else True
    if stopped and was_running:
        stopped = wait_for_owned_daemon_shutdown(owned_descriptor)
    killed = 1 if was_running and stopped else 0
    _log(
        1,
        "Stop owned SLM daemon",
        "ok" if stopped else "fail",
        "owned daemon stopped" if killed else (
            "already stopped" if stopped else "owned daemon did not stop"
        ),
    )
    if not stopped:
        if restart_lock_fd:
            restart_lock_fd.close()
        if use_json:
            from superlocalmemory.cli.json_output import json_print
            json_print(
                "restart",
                data={"steps": steps, "success": False},
                next_actions=[{
                    "command": "slm doctor",
                    "description": "Diagnose the owned daemon",
                }],
            )
        else:
            print("\n  Restart FAILED at step 1. The owned daemon was not stopped.")
        return

    # Step 1b: the old daemon is gone from view, but the data folder is free
    # only once the operating system has dropped its instance lock.
    from superlocalmemory.infra import instance_lock as _instance_lock

    if _instance_lock.wait_until_instance_lock_free(timeout_s=30):
        _log("1b", "Wait for the data-folder lock", "ok")
    else:
        _log("1b", "Wait for the data-folder lock", "fail",
             "the previous daemon still holds the data folder")
        if restart_lock_fd:
            restart_lock_fd.close()
        if use_json:
            from superlocalmemory.cli.json_output import json_print
            json_print(
                "restart",
                data={"steps": steps, "success": False},
                next_actions=[{
                    "command": "slm doctor",
                    "description": "Diagnose the owned daemon",
                }],
            )
        else:
            print("\n  Restart FAILED at step 1b. The previous daemon still holds "
                  "the data folder.")
        return

    # Step 2: the namespace lock was acquired before shutdown so hooks cannot
    # auto-start another daemon inside the offline transition.
    _log(2, "Acquire namespace start lock", "ok", str(_LOCK_FILE))

    # Step 3: Start fresh daemon (lock still held — no races)
    # v3.4.42: Call _start_daemon_subprocess() directly instead of
    # ensure_daemon(). The latter tries to acquire daemon.lock itself,
    # which the SAME PROCESS holds via restart_lock_fd above — BSD-style
    # flock blocks per-fd even within one process, so ensure_daemon would
    # fall into its lock-fail branch and time out after 60s while the
    # actual daemon never gets started. Calling the helper directly
    # bypasses that self-deadlock and starts the daemon as intended.
    # 4.1.14 audit: restart on the OWNED port — spawning the default
    # after stopping a custom-port daemon serves elsewhere than stopped.
    from superlocalmemory.cli.daemon import _get_port, _start_daemon_subprocess
    _restart_port = getattr(owned_descriptor, "port", None) or _get_port()
    started = _start_daemon_subprocess(port=_restart_port)

    # Release restart lock — daemon is now running with its own lock
    if restart_lock_fd:
        try:
            restart_lock_fd.close()
        except Exception:
            pass
    _log(3, "Start fresh daemon", "ok" if started else "fail",
         "daemon started" if started else "failed to start — check slm doctor")

    if not started:
        if use_json:
            from superlocalmemory.cli.json_output import json_print
            json_print("restart", data={"steps": steps, "success": False},
                       next_actions=[{"command": "slm doctor", "description": "Diagnose issues"}])
        else:
            print("\n  Restart FAILED at step 3. Run: slm doctor")
        return

    # Step 4: Wait for warmup + verify health
    if not use_json:
        print("  [ ] Step 4: Waiting for engine warmup (up to 30s)...", end="", flush=True)

    health = None
    engine_ok = False
    for attempt in range(15):
        time.sleep(2)
        try:
            from superlocalmemory.cli.daemon import daemon_request
            health = daemon_request("GET", "/health")
            if health and health.get("engine") == "initialized":
                engine_ok = True
                break
        except Exception:
            pass

    if not use_json:
        print("\r", end="")  # Clear the waiting line

    if engine_ok:
        version = health.get("version", "?")
        pid = health.get("pid", "?")
        _log(4, "Engine health verified", "ok", f"v{version}, PID {pid}, engine=initialized")
    else:
        engine_state = health.get("engine", "unknown") if health else "unreachable"
        _log(4, "Engine health check", "warn",
             f"engine={engine_state} — may still be warming up. Try again in 30s.")

    # Step 5: Database integrity check
    try:
        from superlocalmemory.storage.integrity_diagnosis import restart_report

        db_path = slm_dir / "memory.db"
        if db_path.exists():
            status, detail = restart_report(db_path, slm_dir)
            _log(5, "Database integrity", status, detail)
        else:
            _log(5, "Database check", "warn", "no database yet — will create on first use")
    except Exception as exc:
        _log(5, "Database check", "warn", str(exc))

    # Step 6 (optional): Open dashboard
    if open_dashboard:
        try:
            import webbrowser

            from superlocalmemory.cli.daemon import _get_port
            port = _get_port()
            url = f"http://localhost:{port}"
            webbrowser.open(url)
            _log(6, "Dashboard opened", "ok", url)
        except Exception as exc:
            _log(6, "Dashboard open", "fail", str(exc))

    # Summary
    all_ok = all(s["status"] == "ok" for s in steps)

    if use_json:
        from superlocalmemory.cli.json_output import json_print
        json_print("restart", data={
            "steps": steps, "success": all_ok,
            "processes_killed": killed,
            "version": health.get("version") if health else None,
        }, next_actions=[
            {"command": "slm serve status", "description": "Check daemon status"},
            {"command": "slm dashboard", "description": "Open dashboard"},
        ])
        return

    print()
    if all_ok:
        print("  All systems operational.")
    else:
        warnings = [s for s in steps if s["status"] != "ok"]
        print(f"  {len(warnings)} issue(s) — check details above.")
    print()


def cmd_ingest(args: Namespace) -> None:
    """Import external observations into SLM learning pipeline."""
    from superlocalmemory.cli.ingest_cmd import cmd_ingest as _ingest
    _ingest(args)


# -- Config & Evolution (V3.4.11) -----------------------------------------------


def cmd_config(args: Namespace) -> None:
    """Get or set config values (dot-notation).

    Usage:
      slm config set evolution.enabled true
      slm config set evolution.backend auto
      slm config get evolution.enabled
      slm config get evolution.backend
    """
    import json

    from superlocalmemory.infra.data_root import state_path

    use_json = getattr(args, "json", False)
    action = getattr(args, "action", "get")
    key = getattr(args, "key", "")
    value = getattr(args, "value", None)

    config_path = state_path("config.json")

    # Read existing config
    cfg: dict = {}
    if config_path.exists():
        try:
            cfg = json.loads(config_path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            pass

    if action == "get":
        # Parse dot-notation key (e.g. "evolution.enabled")
        parts = key.split(".") if key else []
        node = cfg
        for part in parts:
            if isinstance(node, dict) and part in node:
                node = node[part]
            else:
                node = None
                break

        if use_json:
            from superlocalmemory.cli.json_output import json_print
            json_print("config", data={"key": key, "value": node})
        else:
            if node is None:
                print(f"{key}: (not set)")
            else:
                print(f"{key}: {node}")

    elif action == "set":
        _ALLOWED_CONFIG_KEYS = {
            "evolution.enabled", "evolution.backend", "evolution.max_evolutions_per_cycle",
            "evolution.mutation_model", "evolution.verify_model",
            "evolution.confirm_model",
            "mesh_enabled", "daemon_idle_timeout", "entity_compilation_enabled",
            "graph_backend", "vector_backend",
            # scale_engine_state is deliberately NOT settable. It is a record of
            # what has been done to the store, not a preference: writing
            # "promoted" by hand makes the daemon skip projecting a store that
            # was never projected, and writing "local_core" onto a promoted one
            # makes it project again over live backends. A real installation was
            # found declaring two backends it had never built.
            "scope.default_scope", "scope.recall_include_global",
            "scope.recall_include_shared",
            # #297: the documented switches for automatic context. injection.enabled off means
            # SLM adds no memories to an agent's context on its own; auto_invoke.enabled off
            # stops the auto-invoke engine. Explicit recall and search keep working.
            "injection.enabled", "auto_invoke.enabled",
            # #309: Mode B/C model calls per stored fact (defaults = 4.2.13's).
            "temporal_validator.max_llm_checks", "encoding.context_generation_llm",
        }
        if key not in _ALLOWED_CONFIG_KEYS:
            if use_json:
                from superlocalmemory.cli.json_output import json_print
                json_print("config", error={
                    "code": "DISALLOWED_KEY",
                    "message": f"'{key}' is not a configurable key. Allowed: {', '.join(sorted(_ALLOWED_CONFIG_KEYS))}",
                })
            else:
                print(f"Error: '{key}' is not a configurable key. Allowed: {', '.join(sorted(_ALLOWED_CONFIG_KEYS))}")
            sys.exit(1)

        if not key or value is None:
            if use_json:
                from superlocalmemory.cli.json_output import json_print
                json_print("config", error={
                    "code": "INVALID_INPUT",
                    "message": "Usage: slm config set <key> <value>",
                })
            else:
                print("Usage: slm config set <key> <value>")
            sys.exit(1)

        # Parse value: booleans, numbers, strings
        parsed_value: object
        if value.lower() in ("true", "yes", "on"):
            parsed_value = True
        elif value.lower() in ("false", "no", "off"):
            parsed_value = False
        else:
            try:
                parsed_value = int(value)
            except ValueError:
                try:
                    parsed_value = float(value)
                except ValueError:
                    parsed_value = value

        if key == "scope.default_scope" and parsed_value not in {
            "personal", "shared", "global",
        }:
            message = "scope.default_scope must be personal, shared, or global"
            if use_json:
                from superlocalmemory.cli.json_output import json_print
                json_print("config", error={
                    "code": "INVALID_VALUE", "message": message,
                })
            else:
                print(f"Error: {message}")
            sys.exit(1)
        if key == "temporal_validator.max_llm_checks" and not (
                isinstance(parsed_value, int) and not isinstance(parsed_value, bool)
                and parsed_value >= 0):
            message = f"{key} must be a whole number, 0 or more (0 = no model checks)"
            if use_json:
                from superlocalmemory.cli.json_output import json_print
                json_print("config", error={"code": "INVALID_VALUE", "message": message})
            else:
                print(f"Error: {message}")
            sys.exit(1)
        if key in {
            "scope.recall_include_global", "scope.recall_include_shared",
            "injection.enabled", "auto_invoke.enabled", "encoding.context_generation_llm",
        } and not isinstance(parsed_value, bool):
            message = f"{key} must be true or false"
            if use_json:
                from superlocalmemory.cli.json_output import json_print
                json_print("config", error={
                    "code": "INVALID_VALUE", "message": message,
                })
            else:
                print(f"Error: {message}")
            sys.exit(1)

        _MODEL_KEYS = {
            "evolution.mutation_model", "evolution.verify_model",
            "evolution.confirm_model",
        }
        if key in _MODEL_KEYS:
            from superlocalmemory.evolution.model_selection import _MODEL_ALIASES

            accepted = set(_MODEL_ALIASES) | {"", "auto"}
            sval = str(parsed_value)
            if sval not in accepted:
                allowed = ", ".join(["auto", *sorted(_MODEL_ALIASES)])
                message = f"{key} must be one of: {allowed}"
                if use_json:
                    from superlocalmemory.cli.json_output import json_print
                    json_print("config", error={
                        "code": "INVALID_VALUE", "message": message,
                    })
                else:
                    print(f"Error: {message}")
                sys.exit(1)
            # Normalise the "auto" sentinel to the empty string the
            # resolver treats as "pick the cheapest for the backend".
            if sval == "auto":
                parsed_value = ""

        if key.startswith("scope."):
            from superlocalmemory.cli.daemon import daemon_request, is_daemon_running

            if is_daemon_running():
                field = key.split(".", 1)[1]
                result = daemon_request(
                    "PUT", "/api/v3/scope/config", {field: parsed_value},
                )
                if not isinstance(result, dict) or result.get("success") is not True:
                    message = "resident daemon rejected the scope configuration"
                    if use_json:
                        from superlocalmemory.cli.json_output import json_print
                        json_print("config", error={
                            "code": "CONFIG_APPLY_FAILED", "message": message,
                        })
                    else:
                        print(f"Error: {message}")
                    sys.exit(1)
                old_value = None
                if use_json:
                    from superlocalmemory.cli.json_output import json_print
                    json_print("config", data={
                        "key": key, "old_value": old_value,
                        "new_value": result.get(field), "runtime": "daemon",
                    })
                else:
                    print(f"{key}: applied to resident daemon -> {result.get(field)}")
                return

        # Set via dot-notation (e.g. "evolution.enabled" -> cfg["evolution"]["enabled"]).
        # 4.2.14: under the config file lock, re-read and replaced atomically, so
        # a crash mid-write or a daemon saving at the same moment loses nothing.
        from superlocalmemory.server.config_file import update_config

        parts = key.split(".")
        previous: dict = {}

        def _apply(data: dict) -> None:
            node = data
            for part in parts[:-1]:
                if part not in node or not isinstance(node.get(part), dict):
                    node[part] = {}
                node = node[part]
            previous["value"] = node.get(parts[-1])
            node[parts[-1]] = parsed_value

        try:
            update_config(config_path, _apply)
        except (ValueError, OSError) as exc:  # JSONDecodeError is a ValueError
            message = (f"{config_path} could not be read ({type(exc).__name__}); "
                       "nothing was changed. Fix or restore that file, then try again.")
            if use_json:
                from superlocalmemory.cli.json_output import json_print
                json_print("config", error={"code": "CONFIG_UNREADABLE", "message": message})
            else:
                print(f"Error: {message}")
            sys.exit(1)
        old_value = previous.get("value")

        # Built when the daemon starts: auto-invoke and the #309 cost settings.
        # Hooks read injection on each run.
        restart_required = key in {"auto_invoke.enabled", "temporal_validator.max_llm_checks",
                                   "encoding.context_generation_llm"}
        if use_json:
            from superlocalmemory.cli.json_output import json_print
            json_print("config", data={
                "key": key, "old_value": old_value, "new_value": parsed_value,
                **({"restart_required": True} if restart_required else {}),
            })
        else:
            print(f"{key}: {old_value} -> {parsed_value}")
            if restart_required:
                print("Run `slm restart` to apply it.")
            if key == "evolution.enabled" and parsed_value is True:
                print(
                    "\n⚠  Skill evolution is now ON. It makes background "
                    "LLM calls during consolidation\n"
                    "   (capped at 10 calls/cycle, 3 cycles/day). It defaults "
                    "to the lowest-cost model\n"
                    "   for your backend (Claude → Haiku, Ollama → "
                    "local/free).\n"
                    "   Pick models: slm config set evolution.mutation_model "
                    "<auto|haiku|sonnet|ollama>\n"
                    "   Turn off:    slm config set evolution.enabled false"
                )

    else:
        if use_json:
            from superlocalmemory.cli.json_output import json_print
            json_print("config", error={
                "code": "UNKNOWN_ACTION",
                "message": f"Unknown action: {action}. Use 'get' or 'set'.",
            })
        else:
            print(f"Unknown config action: {action}. Use 'get' or 'set'.")
        sys.exit(1)


def cmd_evolve(args: Namespace) -> None:
    """Run skill evolution for a session (called from Stop hook).

    Reads config.json to check if evolution is enabled.
    If enabled, imports SkillEvolver and runs run_post_session().
    If disabled, exits silently (zero output for fire-and-forget).
    """
    import json

    from superlocalmemory.infra.data_root import state_path

    session_id = getattr(args, "session", "") or ""
    profile = getattr(args, "profile", "default") or "default"

    if not session_id:
        return  # Silent exit — nothing to do without a session

    from superlocalmemory.core.admission import gate_cli_mutation
    from superlocalmemory.core.operation_request import OperationKind
    gate_cli_mutation(OperationKind.EVOLVE_SKILL)

    # Check if evolution is enabled via config.json
    config_path = state_path("config.json")
    try:
        cfg = json.loads(config_path.read_text(encoding="utf-8")) if config_path.exists() else {}
    except (json.JSONDecodeError, OSError):
        return  # Config unreadable — silent exit

    evolution_cfg = cfg.get("evolution", {})
    if not evolution_cfg.get("enabled", False):
        return  # Disabled — silent exit

    # Heavy imports only if enabled (this runs as a Popen child)
    try:
        from superlocalmemory.evolution.skill_evolver import SkillEvolver

        db_path = state_path("memory.db")
        if not db_path.exists():
            return

        evolver = SkillEvolver(db_path)
        evolver.run_post_session(session_id, profile)
    except Exception:
        pass  # Best-effort — don't crash the Stop hook


def cmd_adapters(args: Namespace) -> None:
    """Manage ingestion adapters (Gmail, Calendar, Transcript).

    Usage:
      slm adapters list                — show all adapters
      slm adapters enable <name>       — enable an adapter
      slm adapters disable <name>      — disable and stop
      slm adapters start <name>        — start running
      slm adapters stop <name>         — stop running
      slm adapters status              — detailed status
    """
    from superlocalmemory.ingestion.adapter_manager import handle_adapters_cli
    # args.rest contains everything after "adapters"
    rest = getattr(args, 'rest', []) or []
    handle_adapters_cli(rest)


# -- Setup & Config (no --json — interactive commands) ---------------------


def cmd_setup(args: Namespace) -> None:
    """Run the interactive setup wizard."""
    from superlocalmemory.cli.setup_wizard import run_wizard

    run_wizard(auto=getattr(args, "auto", False), no_laya=getattr(args, "no_laya", False))
    from superlocalmemory.cli.measurement_cmd import announce_if_pending
    announce_if_pending()  # 4.2.30 D-28: the measurement notice, once, no prompt
    sys.exit(0)  # Force clean exit (background threads from imports may linger)


def cmd_mode(args: Namespace) -> None:
    """Get or set the operating mode.

    v3.4.43 behavior change: switching modes via this CLI now PRESERVES the
    user's existing embedding, retrieval, evolution, forgetting, and math
    settings. Previously the CLI called ``SLMConfig.for_mode(...)`` which
    re-derived every field from mode defaults — silently clobbering user
    customizations (e.g. a tuned cross-encoder model, a custom embedding
    endpoint, or custom forgetting half-lives). The v3.4.34 ``mode_change=True``
    guard only protected the ``mode`` field itself; everything else was lost.

    New rules:
      - Only ``config.mode`` changes.
      - If the user has NO LLM provider configured AND is switching to a mode
        that typically needs one (B or C), mode-appropriate LLM defaults are
        populated to avoid the daemon coming up dead. Existing LLM config
        is preserved as-is.
      - Embedding / retrieval / evolution / forgetting / math: untouched.
    """
    from superlocalmemory.core.config import SLMConfig

    config = SLMConfig.load()

    if args.value:
        from superlocalmemory.core.admission import gate_cli_mutation
        from superlocalmemory.core.operation_request import OperationKind
        gate_cli_mutation(OperationKind.MODE_CHANGE)

    if getattr(args, 'json', False):
        from superlocalmemory.cli.json_output import json_print
        if args.value:
            old_mode = config.mode.value.upper()
            updated = SLMConfig.switch_mode(args.value)
            json_print("mode", data={
                "previous_mode": old_mode, "current_mode": args.value.upper(),
            }, next_actions=[
                {"command": "slm status --json", "description": "Check system status"},
            ])
        else:
            json_print("mode", data={"current_mode": config.mode.value.upper()},
                       next_actions=[
                           {"command": "slm mode a --json", "description": "Switch to zero-cloud mode"},
                           {"command": "slm mode c --json", "description": "Switch to full-power mode"},
                       ])
        return

    if args.value:
        updated = SLMConfig.switch_mode(args.value)
        print(f"Mode set to: {args.value.upper()}")
        print(f"  Embedding: {updated.embedding.provider}/{updated.embedding.model_name}")
        if args.value.lower() != "a":
            print(f"  LLM: {updated.llm.provider}/{updated.llm.model}")
        print("  Reranker: ONNX cross-encoder (enabled)")

        # V3.3.4: Warn if Mode C has neither a cloud key nor a configured
        # custom endpoint (#112). A keyless custom endpoint — llama.cpp,
        # vLLM, LM Studio, any other OpenAI-compatible server — is a
        # working Mode C setup; only a genuinely bare config needs this.
        if args.value == "c" and not updated.llm.api_key and not updated.llm.has_custom_endpoint:
            print(
                "  ⚠ Mode C needs a cloud API key, or a configured custom endpoint. "
                "Run: slm provider set"
            )
        print("  ℹ Run `slm restart` to apply the new mode.")
    else:
        print(f"Current mode: {config.mode.value.upper()}")


def cmd_provider(args: Namespace) -> None:
    """Get or set the LLM provider."""
    from superlocalmemory.core.config import SLMConfig

    config = SLMConfig.load()

    if args.action == "set":
        from superlocalmemory.cli.setup_wizard import configure_provider

        configure_provider(
            config,
            provider_name=getattr(args, "provider", None),
            endpoint=getattr(args, "endpoint", None),
            api_key=getattr(args, "api_key", None),
            model=getattr(args, "model", None),
            target_mode=getattr(args, "mode", None),
        )
    else:
        print(f"Provider: {config.llm.provider or 'none (Mode A)'}")
        if config.llm.model:
            print(f"Model: {config.llm.model}")


def _cmd_context_dispatch(args: Namespace) -> None:
    """V3.4.22 LLD-05: ``slm context prestage``."""
    from superlocalmemory.cli.context_commands import cmd_context
    cmd_context(args)


def _agents_md_source_factory():
    """Return a callable that reads the bundled AGENTS.md content, or None on failure.

    Source: plugin-src/rules/AGENTS.md (relative to package root).
    Gracefully skips if absent — never fails the MCP write.
    """
    import sysconfig
    from pathlib import Path

    # Resolve relative to the package root (src/superlocalmemory/../../)
    _pkg_root = Path(__file__).resolve().parents[3]
    _candidates = (
        _pkg_root / "plugin-src" / "rules" / "AGENTS.md",
        Path(sysconfig.get_path("data")) / "share" / "superlocalmemory"
        / "portable-kit" / "rules" / "AGENTS.md",
    )

    def _read() -> str | None:
        for candidate in _candidates:
            if candidate.exists():
                return candidate.read_text(encoding="utf-8")
        logger.warning(
            "AGENTS.md is not bundled in this distribution — skipping AGENTS.md write"
        )
        return None

    return _read


def cmd_connect(args: Namespace) -> None:
    """Configure/discover hosts through the canonical portable registry."""
    from superlocalmemory.cli.connect_cmd import cmd_connect as connect

    connect(args)


def _without_answer_check(config):
    """The config for a command that never recalls: it builds no answer check.

    Nothing will be judged, so detecting the on-device install, probing its
    interpreter or preparing the hosted client would be work for nothing.
    """
    from dataclasses import is_dataclass, replace

    retrieval = getattr(config, "retrieval", None)
    if is_dataclass(retrieval) and not isinstance(retrieval, type):
        config.retrieval = replace(retrieval, sufficiency_judge="off")
    elif retrieval is not None:  # a stand-in config (tests, plugins)
        retrieval.sufficiency_judge = "off"
    return config


def cmd_migrate(args: Namespace) -> None:
    """Run V2 to V3 migration."""
    from superlocalmemory.cli.migrate_cmd import cmd_migrate as _migrate

    _migrate(args)


# -- Memory Operations (all support --json) --------------------------------


def _kind_display(fields: dict) -> str:
    """The memory kind as a person reads it: "Decision", "Rule (suggested)".

    The same label the dashboard and ``--json`` report; the old text view
    printed the internal fact type ("semantic") instead.
    """
    label = fields.get("memory_kind_label") or "Untyped"
    if fields.get("memory_kind_state") == "suggested":
        return f"{label} (suggested)"
    return str(label)


def _tags_qs(args: Namespace) -> str:
    """``--tag`` / ``--tags-match`` as recall query parameters (4.1.22).

    Each ``--tag`` is its own ``tags=`` so the daemon keeps them as separate
    labels; a single one may also be comma-separated ("a,b" is two tags).
    """
    from urllib.parse import quote

    tags = [t.strip() for t in (getattr(args, "tags", None) or []) if (t or "").strip()]
    if not tags:
        return ""
    match = getattr(args, "tags_match", "all") or "all"
    return "".join(f"&tags={quote(t)}" for t in tags) + (
        "&tags_match=any" if match == "any" else "")


def cmd_list(args: Namespace) -> None:
    """List recent memories chronologically."""
    from superlocalmemory.core import tag_query
    from superlocalmemory.core.config import CANONICAL_LIST_LIMIT, SLMConfig
    from superlocalmemory.core.engine import MemoryEngine
    from superlocalmemory.core.kind_query import (
        InvalidKind,
        engine_display_min_confidence,
        list_recent_facts,
        resolve_kind,
    )

    use_json = getattr(args, 'json', False)
    # 4.1.19 WP8: refused before any engine is even built.
    try:
        parsed_kind = resolve_kind(getattr(args, "kind", ""))
    except InvalidKind as exc:
        if use_json:
            from superlocalmemory.cli.json_output import json_print
            json_print("list", error={"code": "INVALID_KIND", "message": str(exc)})
        else:
            print(str(exc), file=sys.stderr)
        sys.exit(2)
    try:
        config = SLMConfig.load()
        engine = MemoryEngine(_without_answer_check(config))
        engine.initialize()

        limit = getattr(args, "limit", CANONICAL_LIST_LIMIT)
        # Read once, used for BOTH the --kind filter above and labelling each
        # item below — a fact must not pass the filter at one threshold and
        # be labelled (confirmed/suggested/legacy) at another.
        _display_min_confidence = engine_display_min_confidence(engine)
        # The query already returns newest-first; pushing the bound into SQL
        # keeps this from deserializing the whole table to show twenty rows.
        _truncated: list[bool] = []
        _tags = tag_query.TagFilter.of(getattr(args, "tags", None) or None,
                                       getattr(args, "tags_match", "all"))
        facts = list_recent_facts(
            engine._db, engine.profile_id, limit, parsed_kind,
            display_min_confidence=_display_min_confidence,
            truncated=_truncated, tag_filter=_tags,
        )
        kind_filter_truncated = bool(_truncated and _truncated[0])
        _tag_note = tag_query.with_report({"count": len(facts)}, engine._db,
                                          engine.profile_id, _tags).get("tag_scope")
    except Exception as exc:
        if use_json:
            from superlocalmemory.cli.json_output import json_print
            json_print("list", error={"code": "ENGINE_ERROR", "message": str(exc)})
            sys.exit(1)
        raise

    if use_json:
        from superlocalmemory.cli.json_output import json_print
        from superlocalmemory.storage.memory_kinds import kind_fields
        items = []
        for f in facts:
            ftype_raw = getattr(f, "fact_type", "")
            ftype = ftype_raw.value if hasattr(ftype_raw, "value") else str(ftype_raw)
            items.append({
                "fact_id": f.fact_id, "content": f.content,
                "fact_type": ftype, "created_at": (f.created_at or "")[:19],
                "stub": bool(getattr(f, "non_answer", False)),
                **kind_fields(f, display_min_confidence=_display_min_confidence),
            })
        _data = {"results": items, "count": len(items),
                 **({"tag_scope": _tag_note} if _tag_note else {})}
        # 4.1.19 L2-13/M2: say so rather than returning a silent short answer
        # when the kind filter's windowed fetch hit its hard cap.
        if kind_filter_truncated:
            _data["kind_filter_truncated"] = True
        json_print("list", data=_data,
                   next_actions=[
                       {"command": "slm recall '<query>' --json", "description": "Search memories"},
                       {"command": "slm delete <fact_id> --json --yes", "description": "Delete a memory"},
                   ])
        return

    if not facts:
        print((_tag_note or {}).get("note") or "No memories stored yet.")
    else:
        from superlocalmemory.storage.memory_kinds import kind_fields

        print(f"Recent memories ({len(facts)}):\n")
        for i, f in enumerate(facts, 1):
            date = (f.created_at or "")[:19]
            content = f.content[:100] + ("..." if len(f.content) > 100 else "")
            fields = kind_fields(f, display_min_confidence=_display_min_confidence)
            # A stored stub is kept and listed, never used as an answer.
            stub = " (stub)" if getattr(f, "non_answer", False) else ""
            print(f"  {i:3d}. [{date}] {_kind_display(fields)}{stub}: {content}")
            print(f"       id: {f.fact_id}")
        print("\nChange one with: slm update <id> \"new text\"   "
              "Remove one with: slm delete <id>")
    if kind_filter_truncated:
        print(
            "\nNote: the kind filter stopped at its search cap before "
            "--limit was filled; more matches may exist.",
        )

    # V3.3.21: Show pending memories (store-first pattern)
    try:
        from superlocalmemory.cli.pending_store import get_pending
        pending = get_pending(limit=10)
        if pending:
            print(f"\nPending (processing in background): {len(pending)}")
            for p in pending:
                content = p["content"][:80] + ("..." if len(p["content"]) > 80 else "")
                print(f"  \u23f3 [{p['created_at'][:19]}] {content}")
    except Exception:
        pass


def _cli_remember_idempotency_key(body: dict) -> str:
    """The same ``slm remember`` command always carries the same key.

    Re-running a command is the only resend a CLI user has, so it must be
    recognised as the same request: the daemon then answers with the first
    receipt instead of storing the memory again. Anything that makes it a
    different request (wording, tags, scope, kind, replaces, slot) gives a
    different key. Keys are scoped per profile by the daemon.
    """
    import hashlib
    import json as _json

    material = _json.dumps(body, sort_keys=True, ensure_ascii=False, default=str)
    return "cli:" + hashlib.sha256(material.encode("utf-8")).hexdigest()


def cmd_remember(args: Namespace) -> None:
    """Store a memory through the owned daemon."""

    use_json = getattr(args, 'json', False)
    sync_mode = getattr(args, 'sync_mode', False)
    # v3.6.15 multi-scope: scope=None means "not specified" → resolve to the
    # configured default_scope (personal) at the daemon / engine boundary.
    # Shared memory is opt-in, so an unset --scope always stays private.
    scope = getattr(args, 'scope', None)
    # v3.6.15: --shared-with is a comma-separated string on the CLI, but the
    # daemon (RememberRequest) and engine expect list[str]. Parse here so an
    # explicit `--shared-with a,b` doesn't 422 at the daemon and silently fall
    # back to a personal write.
    _sw_raw = getattr(args, 'shared_with', None)
    shared_with = (
        [s.strip() for s in _sw_raw.split(",") if s.strip()]
        if isinstance(_sw_raw, str) and _sw_raw.strip() else _sw_raw
    )

    try:
        from superlocalmemory.cli.daemon import (
            DaemonServerError,
            DaemonUnprocessable,
            daemon_request,
            ensure_daemon,
            is_daemon_running,
        )
        kind = (getattr(args, "kind", "") or "").strip()
        if kind:
            from superlocalmemory.storage.memory_kinds import MemoryKind, parse_kind

            if parse_kind(kind) is None:
                message = ("Unknown memory kind. Use one of: "
                          + ", ".join(k.value for k in MemoryKind))
                # L3-14: every --json path prints valid JSON, on success AND
                # on error -- this one printed nothing to stdout before.
                if use_json:
                    from superlocalmemory.cli.json_output import json_print
                    json_print("remember", error={"code": "INVALID_KIND", "message": message})
                else:
                    print(message, file=sys.stderr)
                sys.exit(2)
        replaces = getattr(args, "replaces", None)
        if replaces is not None:
            from superlocalmemory.core.replaces_input import (
                ReplacesRejected,
                normalize_replaces,
            )

            try:
                replaces = normalize_replaces(replaces)
            except ReplacesRejected as exc:
                if use_json:
                    from superlocalmemory.cli.json_output import json_print
                    json_print("remember", error={"code": exc.code, "message": exc.message})
                else:
                    print(exc.message, file=sys.stderr)
                sys.exit(2)
        from superlocalmemory.truth.slot_keys import SlotSpecError, parse_spec

        try:  # D-36: refused before the daemon is asked, as a bad kind is
            slot_claim = parse_spec(getattr(args, "slot", None), getattr(args, "slot_value", None))
        except SlotSpecError as exc:
            if use_json:
                from superlocalmemory.cli.json_output import json_print
                json_print("remember", error={"code": "INVALID_SLOT", "message": str(exc)})
            else:
                print(str(exc), file=sys.stderr)
            sys.exit(2)
        from superlocalmemory.core.cue_triggers import CueError, parse_cues

        try:  # W3-8: a bad cue is refused before the daemon is asked
            cue_specs = [c.spec for c in parse_cues(getattr(args, "cues", None))]
        except CueError as exc:
            if use_json:
                from superlocalmemory.cli.json_output import json_print
                json_print("remember", error={"code": "INVALID_CUE", "message": str(exc)})
            else:
                print(str(exc), file=sys.stderr)
            sys.exit(2)
        if not (is_daemon_running() or ensure_daemon()):
            _daemon_unavailable("remember", use_json)
        path = "/remember?wait=true" if sync_mode else "/remember"
        body = {
            "content": args.content,
            "tags": args.tags or "",
            "scope": scope,
            "shared_with": shared_with,
            "kind": kind,
        }
        # A 422 is a refusal of this request, printed as such, not "daemon
        # unavailable" (an idempotency conflict never heals by retrying).
        extra = {"preserve_unprocessable": True, "preserve_server_error": sync_mode}
        if replaces is not None:
            body["replaces"] = replaces
        if (getattr(args, "project", "") or "").strip():
            body["metadata"] = {"project": args.project.strip()}
        if (getattr(args, "speaker", "") or "").strip():
            body["speaker"] = args.speaker.strip()
        if slot_claim is not None:  # sent only when set, so a plain command keeps its key
            body["slot"] = slot_claim[0]
            if slot_claim[1]:
                body["slot_value"] = slot_claim[1]
        if getattr(args, "source_file", None):  # D-38: made absolute here, checked by the daemon
            body["source_file"] = str(Path(args.source_file).expanduser().resolve())
        if cue_specs:
            body["cues"] = cue_specs
        body["idempotency_key"] = _cli_remember_idempotency_key(body)
        try:
            result = daemon_request("POST", path, body,
                                    timeout_seconds=300 if sync_mode else 30, **extra)
        except (DaemonUnprocessable, DaemonServerError) as exc:
            if use_json:
                from superlocalmemory.cli.json_output import json_print
                json_print("remember", error={"code": exc.code, "message": exc.message})
            else:
                print(exc.message, file=sys.stderr)
            sys.exit(1 if isinstance(exc, DaemonServerError) else 2)
        if result and "fact_ids" in result:
            if sync_mode:
                from superlocalmemory.cli.save_completion import require_completed_receipt
                require_completed_receipt(result, use_json)
            if use_json:
                from superlocalmemory.cli.json_output import json_print
                json_print("remember", data=result)
            else:
                from superlocalmemory.cli.recall_text import remember_receipt_text
                print(remember_receipt_text(result))
                replaced = result.get("replaced")
                if isinstance(replaced, dict) and replaced.get("ok"):
                    from superlocalmemory.cli.recall_text import replaced_text
                    print(replaced_text(replaced))
                elif isinstance(replaced, dict) and replaced.get("pending"):
                    print(f"{replaced.get('replaces')} will be replaced as soon as the "
                          "new memory is indexed (within seconds).")
                elif isinstance(replaced, dict):
                    print(f"Saved, but {replaced.get('replaces')} was NOT replaced: "
                          f"{replaced.get('reason')}", file=sys.stderr)
            return
    except SystemExit:
        raise
    except Exception as exc:
        logger.warning("owned daemon remember request failed: %s", exc)
    _daemon_unavailable("remember", use_json)


def _answer_check_line(result: dict) -> str:
    """One plain text line summarizing the answer-check judge verdict.

    Returns "" when no judge is configured (``calibration_status ==
    "uncalibrated"``) so plain-text output is byte-identical to before this
    existed — that is the overwhelming majority of installs today.

    Results are never removed from the printed list; this is an extra line, not
    a filter: abstention is a signal for the reader, never a reason to hide results.
    """
    if result.get("calibration_status", "uncalibrated") == "uncalibrated":
        return _not_checked_line(result)
    confidence = result.get("answer_confidence")
    confidence = float(confidence) if confidence is not None else 0.0
    if result.get("abstention_reason") == "judged_insufficient":
        return (
            "Answer check: none of these memories answers the question "
            f"(confidence {confidence:.2f}). Say you don't have it, or ask "
            "— don't present these as the answer."
        )
    from superlocalmemory.core.answer_check_notice import answered_line, is_supported
    if not result.get("abstained", False) and is_supported(result):  # a checked answer only
        return answered_line(result.get, confidence)  # by the model, or by a stated rule
    return ""


def _not_checked_line(result: dict) -> str:
    """4.1.20: say so when a configured check gave no verdict on this recall.

    Silent when no check is configured ("off") and when the reason is unknown
    (an older daemon, the keyword fallback), so output without a check is
    byte-identical to before.
    """
    status = result.get("answer_check_status")
    reason = result.get("answer_check_reason", "")
    if status in ("busy", "warming", "unavailable") or (status == "skipped" and reason):
        from superlocalmemory.retrieval.answer_check_status import answer_check_note
        return answer_check_note(status, reason)
    return ""


#: Recall's time filters: (Namespace attribute, flag as typed).
_RECALL_TIME_FLAGS = (
    ("window", "--window"),
    ("as_of", "--as-of"),
    ("known_as_of", "--known-as-of"),
    ("valid_at", "--valid-at"),
)


def _invalid_recall_time_filter(args: Namespace) -> tuple[str, str] | None:
    """Return ``(flag, value)`` for the first time filter that cannot be read.

    The same check MCP, HTTP and the engine use (``retrieval.time_filter``).
    """
    from superlocalmemory.retrieval.time_filter import first_invalid

    bad = first_invalid({attr: getattr(args, attr, "") or ""
                         for attr, _flag in _RECALL_TIME_FLAGS})
    if bad is None:
        return None
    return dict(_RECALL_TIME_FLAGS)[bad.field], bad.raw


def _refuse_bad_recall_time_filter(args: Namespace, use_json: bool) -> None:
    """Exit 1 on an unreadable time filter, in the output format asked for."""
    bad = _invalid_recall_time_filter(args)
    if bad is None:
        return
    flag, raw = bad
    expected = (
        "Expected a relative span (24h, 7d, 30d, 1y) or a range "
        "(2026-07-01..2026-07-31)."
        if flag == "--window"
        else "Expected ISO 8601 UTC datetime, e.g. '2024-01-01T00:00:00Z'."
    )
    if use_json:
        from superlocalmemory.cli.json_output import json_print
        json_print("recall", error={
            "code": "INVALID_TIME_FILTER",
            "flag": flag,
            "message": f"invalid {flag} value: {raw!r}. {expected}",
        })
    else:
        sys.stderr.write(f"Error: invalid {flag} value: {raw!r}\n{expected}\n")
    sys.exit(1)


def cmd_recall(args: Namespace) -> None:
    """Search memories through the owned daemon without a local engine."""
    use_json = getattr(args, 'json', False)
    # 4.1.19 WP8: refused before the daemon is even probed — a request that
    # will be rejected every time is not a reason to retry anything.
    from superlocalmemory.core.kind_query import InvalidKind, resolve_kind
    try:
        _kind = resolve_kind(getattr(args, "kind", ""))
    except InvalidKind as exc:
        # L3-14: --json must still print valid JSON on this (refused-before-
        # any-request) error path.
        if use_json:
            from superlocalmemory.cli.json_output import json_print
            json_print("recall", error={"code": "INVALID_KIND", "message": str(exc)})
        else:
            print(str(exc), file=sys.stderr)
        sys.exit(2)
    # 4.1.20: every time filter is checked here, before the daemon is probed,
    # so a bad value is answered in the format asked for (JSON under --json)
    # and a bad --window is refused instead of silently running unfiltered.
    _refuse_bad_recall_time_filter(args, use_json)
    # v3.6.15: None = "not specified" → daemon/engine resolves the configured
    # default (shared-off). Only an explicit --include-global / --no-global
    # produces True/False here.
    include_global = getattr(args, 'include_global', None)
    include_shared = getattr(args, 'include_shared', None)
    # Phase-1/D2: clamp cross-profile scope flags before forwarding to daemon.
    from superlocalmemory.core.admission import enforce_read_scope
    include_global, include_shared = enforce_read_scope(include_global, include_shared)

    # V3.3.21: Route through daemon for instant response (no cold start).
    # S9-DASH-02: pass a stable session_id derived from the shell's
    # parent PID so a sequence of CLI recalls in one terminal can be
    # grouped. The Stop hook on session end won't fire for CLI, so
    # these outcomes are closed by the reaper (TTL → neutral reward).
    try:
        from superlocalmemory.cli.daemon import daemon_request, ensure_daemon, is_daemon_running
        if is_daemon_running() or ensure_daemon():
            from urllib.parse import quote
            session_id = f"cli:{os.getppid()}"
            fast_qs = "&fast=true" if getattr(args, "fast", False) else ""
            # Only send scope flags when the user set them explicitly; absent =
            # let the daemon resolve the configured default. (Never emit
            # "none" — that would parse as a missing/false value.)
            scope_qs = ""
            if include_global is not None:
                scope_qs += f"&include_global={str(include_global).lower()}"
            if include_shared is not None:
                scope_qs += f"&include_shared={str(include_shared).lower()}"
            _window = getattr(args, "window", "") or ""
            window_qs = f"&window={quote(_window)}" if _window else ""
            _as_of = getattr(args, "as_of", "") or ""
            if _as_of:
                from superlocalmemory.retrieval.temporal_utils import normalize_as_of
                _as_of_norm = normalize_as_of(_as_of)
                if _as_of_norm is None:
                    import sys as _sys
                    _sys.stderr.write(
                        f"Error: invalid --as-of value: {_as_of!r}\n"
                        "Expected ISO 8601 UTC datetime, e.g. '2024-01-01T00:00:00Z'.\n"
                    )
                    _sys.exit(1)
                _as_of = _as_of_norm
            as_of_qs = f"&as_of={quote(_as_of)}" if _as_of else ""
            def _strict_time_qs(attr: str, parameter: str) -> str:
                raw = getattr(args, attr, "") or ""
                if not raw:
                    return ""
                from superlocalmemory.retrieval.temporal_utils import normalize_as_of
                normalized = normalize_as_of(raw)
                if normalized is None:
                    import sys as _sys
                    _sys.stderr.write(
                        f"Error: invalid --{attr.replace('_', '-')} value: {raw!r}\n"
                    )
                    _sys.exit(1)
                return f"&{parameter}={quote(normalized)}"
            known_as_of_qs = _strict_time_qs("known_as_of", "known_as_of")
            valid_at_qs = _strict_time_qs("valid_at", "valid_at")
            unknown_qs = "&include_unknown=true" if getattr(args, "include_unknown", False) else ""
            if getattr(args, "show_weak", False):
                unknown_qs += "&show_weak=true"
            # A person searching: close memories of a real question are shown,
            # labelled related (agents opt in instead).
            unknown_qs += "&include_related=true"
            _depth = getattr(args, "depth", 1)
            if isinstance(_depth, int) and _depth != 1:
                unknown_qs += f"&depth={_depth}"
            _max_tokens = getattr(args, "max_tokens", 0)
            if isinstance(_max_tokens, int) and _max_tokens > 0:
                unknown_qs += f"&max_tokens={_max_tokens}"
            facet_qs = "".join(
                f"&{name}={quote(str(value).strip())}"
                for name, value in (("project", getattr(args, "project", "")),
                                    ("saved_by", getattr(args, "saved_by", "")),
                                    ("about", getattr(args, "about", "")),
                                    ("prefer_project", getattr(args, "prefer_project", "")))
                if (value or "").strip()
            )
            if getattr(args, "project_strict", False) and (getattr(args, "project", "") or "").strip():
                facet_qs += "&project_strict=true"
            facet_qs += _tags_qs(args)
            kind_qs = f"&kind={quote(_kind)}" if _kind else ""
            from superlocalmemory.cli.daemon_errors import DaemonServerError
            try:
                result = daemon_request(
                    "GET",
                    f"/recall?q={quote(args.query)}&limit={args.limit}"
                    f"&session_id={quote(session_id)}{fast_qs}{scope_qs}{window_qs}{as_of_qs}"
                    f"{known_as_of_qs}{valid_at_qs}{unknown_qs}{facet_qs}{kind_qs}"
                    "&via=cli",  # W3-1: names the injection receipt's path
                    preserve_server_error=True,
                )
            except DaemonServerError as busy_exc:
                if busy_exc.code != "RECALL_BUSY":
                    raise
                # The daemon is running and every slot is taken: say so, and do
                # not start a second engine on this machine to compete with it.
                print(busy_exc.message, file=sys.stderr)
                sys.exit(75)
            if result and "results" in result:
                # Format daemon response same as engine response
                if use_json:
                    from superlocalmemory.cli.json_output import json_print
                    json_print("recall", data=result, next_actions=[
                        {"command": "slm list --json", "description": "List recent memories"},
                    ])
                    return
                from superlocalmemory.cli.recall_text import (
                    context_lines,
                    empty_result_line,
                    fidelity_line,
                    incomplete_line,
                    project_line,
                    result_line,
                    status_line,
                    tag_line,
                    truth_lines,
                )
                incomplete = incomplete_line(result)
                if not result["results"]:
                    return print("\n".join(filter(None, [
                        empty_result_line(result), incomplete, project_line(result),
                        tag_line(result), fidelity_line(result)])))
                # Text output.
                # PR #101: ``dict.get(k, 0)`` returns the DEFAULT only when the
                # key is ABSENT — a present-but-null value still reaches the
                # format spec and raises "unsupported format string passed to
                # NoneType.__format__". ``or 0`` covers both. Same for score,
                # which the keyword-fallback path returns as None.
                elapsed_ms = result.get('retrieval_time_ms') or 0
                # Timing is diagnostics; stdout carries only the results.
                logger.debug("recall completed via daemon (%.0fms)", elapsed_ms)
                if result.get("abstention_note"):  # weak matches shown on request
                    print(result["abstention_note"])
                if status_line(result):
                    print(status_line(result))
                for i, r in enumerate(result["results"], 1):
                    print(result_line(i, r))
                    for line in (*context_lines(r), *truth_lines(r)):
                        print(line)
                for note in filter(None, (incomplete, project_line(result), fidelity_line(result),
                                          _answer_check_line(result))):
                    print(f"\n{note}")
                from superlocalmemory.cli.star_prompt import maybe_print_first_recall_ask
                maybe_print_first_recall_ask(args, len(result["results"]))
                return
    except Exception as _exc:  # noqa: BLE001
        logger.warning(
            "owned daemon recall request failed: %s", _exc
        )

    _daemon_unavailable("recall", use_json)


def _cli_record_signals(config, query, results):
    """Record learning signals from CLI recall (no MCP dependency)."""
    from pathlib import Path

    from superlocalmemory.learning.feedback import FeedbackCollector
    from superlocalmemory.learning.signals import LearningSignals
    configured_root = getattr(config, "base_dir", None)
    if configured_root is not None:
        slm_dir = Path(configured_root)
    else:
        from superlocalmemory.infra.data_root import canonical_data_root
        slm_dir = canonical_data_root()
    pid = config.active_profile
    fact_ids = [r.fact.fact_id for r in results[:10]]
    if not fact_ids:
        return
    FeedbackCollector(slm_dir / "learning.db").record_implicit(
        profile_id=pid, query=query,
        fact_ids_returned=fact_ids, fact_ids_available=fact_ids,
    )
    signals = LearningSignals(slm_dir / "learning.db")
    signals.record_co_retrieval(pid, fact_ids)
    for fid in fact_ids[:5]:
        LearningSignals.boost_confidence(str(slm_dir / "memory.db"), fid)


def cmd_forget(args: Namespace) -> None:
    """Delete daemon-queried memories matching a query."""
    from superlocalmemory.core.admission import gate_cli_mutation
    from superlocalmemory.core.operation_request import OperationKind
    gate_cli_mutation(OperationKind.FORGET)

    import urllib.parse

    from superlocalmemory.cli.daemon import (
        daemon_request,
        ensure_daemon,
        is_daemon_running,
    )

    use_json = getattr(args, 'json', False)
    dry_run = getattr(args, 'dry_run', False)
    raw_query = getattr(args, 'query', None)

    # F3: `query` is optional so `slm forget --dry-run` can preview every memory.
    # Deletion ALWAYS requires an explicit query — a bare `slm forget` must never
    # mass-delete. In dry-run mode a missing query means "match all" (preview).
    if raw_query is None and not dry_run:
        msg = (
            "A query is required to delete. Preview everything with "
            "'slm forget --dry-run', or delete matches with 'slm forget <query>'."
        )
        if use_json:
            from superlocalmemory.cli.json_output import json_print
            json_print("forget", error={"code": "QUERY_REQUIRED", "message": msg})
        else:
            print(msg)
        sys.exit(2)

    query_lower = "" if raw_query is None else raw_query.lower()
    query_label = raw_query if raw_query is not None else "*all*"

    if not (is_daemon_running() or ensure_daemon()):
        _daemon_unavailable("forget", use_json)

    memories: list[dict[str, object]] = []
    offset = 0
    while True:
        page = daemon_request("GET", f"/api/memories?limit=200&offset={offset}")
        rows = page.get("memories") if isinstance(page, dict) else None
        if not isinstance(rows, list):
            _daemon_unavailable("forget", use_json)
        memories.extend(row for row in rows if isinstance(row, dict))
        if not page.get("has_more"):
            break
        offset += len(rows)
        if not rows:
            _daemon_unavailable("forget", use_json)

    matches = [
        fact for fact in memories
        if query_lower in str(fact.get("content", "")).lower()
    ]

    def delete_from_daemon(fact_id: str) -> None:
        result = daemon_request(
            "DELETE",
            "/api/memories/" + urllib.parse.quote(fact_id, safe=""),
        )
        if not isinstance(result, dict) or not result.get("success"):
            _daemon_unavailable("forget", use_json)

    if use_json:
        from superlocalmemory.cli.json_output import json_print
        if not matches:
            json_print("forget", data={"matched_count": 0, "deleted_count": 0, "matches": []})
            return
        match_items = [
            {"fact_id": f["id"], "content": str(f.get("content", ""))[:120]}
            for f in matches[:20]
        ]
        if dry_run:
            json_print("forget", data={
                "matched_count": len(matches), "deleted_count": 0,
                "dry_run": True, "matches": match_items,
            })
            return
        if getattr(args, 'yes', False):
            for f in matches:
                delete_from_daemon(str(f["id"]))
            json_print("forget", data={
                "matched_count": len(matches), "deleted_count": len(matches),
                "deleted": [f["id"] for f in matches],
            }, next_actions=[
                {"command": "slm list --json", "description": "Verify remaining memories"},
            ])
        else:
            json_print("forget", data={
                "matched_count": len(matches), "deleted_count": 0,
                "matches": match_items,
                "hint": "Add --yes to confirm deletion",
            }, next_actions=[
                {
                    "command": f"slm forget '{query_label}' --json --yes",
                    "description": "Confirm deletion",
                },
            ])
        return

    if not matches:
        print(f"No memories matching '{query_label}'")
        return
    print(f"Found {len(matches)} matching memories:")
    for f in matches[:10]:
        print(f"  - {str(f['id'])[:8]}... {str(f.get('content', ''))[:80]}")
    if dry_run:
        print(f"(dry run — {len(matches)} would be deleted)")
        return
    if getattr(args, 'yes', False):
        for f in matches:
            delete_from_daemon(str(f["id"]))
        print(f"Deleted {len(matches)} memories.")
        return
    confirm = input(f"Delete {len(matches)} memories? [y/N] ").strip().lower()
    if confirm in ("y", "yes"):
        for f in matches:
            delete_from_daemon(str(f["id"]))
        print(f"Deleted {len(matches)} memories.")
    else:
        print("Cancelled.")


def cmd_delete(args: Namespace) -> None:
    """Delete a specific memory by exact fact ID."""
    from superlocalmemory.core.admission import gate_cli_mutation
    from superlocalmemory.core.operation_request import OperationKind
    gate_cli_mutation(OperationKind.FORGET)

    import urllib.parse

    from superlocalmemory.cli.daemon import (
        DaemonConflict,
        DaemonNotFound,
        daemon_request,
        ensure_daemon,
        is_daemon_running,
    )
    from superlocalmemory.cli.mutation_conflict import exit_conflict

    use_json = getattr(args, 'json', False)
    fact_id = args.fact_id.strip()
    # A memory in another profile is named, not reached by switching: the
    # daemon routes both requests to ``profile_id`` and authorizes on it.
    profile = (getattr(args, "profile", "") or "").strip()
    query = "?profile_id=" + urllib.parse.quote(profile, safe="") if profile else ""
    if is_daemon_running() or ensure_daemon():
        path = "/api/memories/" + urllib.parse.quote(fact_id, safe="") + query
        confirmed = getattr(args, "yes", False)
        content = ""
        if not confirmed:
            try:
                detail = daemon_request(
                    "GET",
                    "/api/facts/" + urllib.parse.quote(fact_id, safe="") + query,
                    preserve_not_found=True,
                )
            except DaemonNotFound:
                _memory_not_found("delete", fact_id, use_json)
            if not isinstance(detail, dict):
                _daemon_unavailable("delete", use_json)
            content = str(detail.get("content") or "")
            if use_json:
                from superlocalmemory.cli.json_output import json_print
                again = f" --profile {profile}" if profile else ""
                json_print("delete", data={
                    "fact_id": fact_id,
                    "content": content[:120],
                    "deleted": False,
                    "hint": "Add --yes to confirm deletion",
                    **({"profile": profile} if profile else {}),
                }, next_actions=[
                    {
                        "command": f"slm delete {fact_id}{again} --json --yes",
                        "description": "Confirm deletion",
                    },
                ])
                return
            print(f"Memory: {content[:120]}")
            confirmed = input("Delete this memory? [y/N] ").strip().lower() in (
                "y", "yes",
            )
            if not confirmed:
                print("Cancelled.")
                return

        try:
            result = daemon_request("DELETE", path, preserve_not_found=True,
                                    preserve_conflict=True)
        except DaemonNotFound:
            _memory_not_found("delete", fact_id, use_json)
        except DaemonConflict as exc:
            exit_conflict("delete", exc.detail, use_json)
        if not isinstance(result, dict) or not result.get("success"):
            _daemon_unavailable("delete", use_json)
        if use_json:
            from superlocalmemory.cli.json_output import json_print
            json_print(
                "delete",
                data={"deleted": fact_id, "content": content[:120],
                      **({"profile": profile} if profile else {})},
                next_actions=[
                    {
                        "command": "slm list --json",
                        "description": "Verify remaining memories",
                    },
                ],
            )
        else:
            print(f"Deleted: {fact_id}" + (f" (profile {profile})" if profile else ""))
        return
    _daemon_unavailable("delete", use_json)


def cmd_update(args: Namespace) -> None:
    """Update the content of a specific memory by exact fact ID."""
    from superlocalmemory.core.admission import gate_cli_mutation
    from superlocalmemory.core.operation_request import OperationKind
    gate_cli_mutation(OperationKind.CORRECT)

    import urllib.parse

    from superlocalmemory.cli.daemon import (
        DaemonConflict,
        DaemonNotFound,
        daemon_request,
        ensure_daemon,
        is_daemon_running,
    )

    use_json = getattr(args, 'json', False)
    fact_id = args.fact_id.strip()
    new_content = args.content.strip()

    if not new_content:
        if use_json:
            from superlocalmemory.cli.json_output import json_print
            json_print("update", error={"code": "INVALID_INPUT", "message": "content cannot be empty"})
            sys.exit(1)
        print("Error: content cannot be empty")
        return

    if is_daemon_running() or ensure_daemon():
        path = "/api/memories/" + urllib.parse.quote(fact_id, safe="")
        try:
            body = {"content": new_content}
            result = daemon_request("PATCH", path, body, preserve_not_found=True,
                                    preserve_conflict=True)
        except DaemonNotFound:
            _memory_not_found("update", fact_id, use_json)
        except DaemonConflict as exc:
            from superlocalmemory.cli.mutation_conflict import exit_conflict
            exit_conflict("update", exc.detail, use_json)
        if not isinstance(result, dict) or not result.get("success"):
            _daemon_unavailable("update", use_json)
        if use_json:
            from superlocalmemory.cli.json_output import json_print
            json_print("update", data={
                "predecessor_fact_id": result.get("predecessor_fact_id", fact_id),
                "successor_fact_id": result.get("successor_fact_id"),
                "correction_case": result.get("correction_case"),
                "review_required": bool(result.get("review_required", False)),
            }, next_actions=[
                {
                    "command": "slm brain --json",
                    "description": "Inspect the observation-only brain status",
                },
            ])
        else:
            if result.get("review_required"):
                case = result.get("correction_case", {})
                print(f"Correction proposed: {case.get('case_id', 'unknown')}")
                print(f"Predecessor remains current until review: {fact_id}")
            else:
                print(f"Unchanged: {fact_id}")
        return
    _daemon_unavailable("update", use_json)


def cmd_review_correction(args: Namespace) -> None:
    """Apply, reject, or roll back an explicitly reviewed correction case."""
    from superlocalmemory.core.admission import gate_cli_mutation
    from superlocalmemory.core.operation_request import OperationKind

    gate_cli_mutation(OperationKind.CORRECT)
    import urllib.parse

    from superlocalmemory.cli.daemon import daemon_request, ensure_daemon, is_daemon_running

    use_json = getattr(args, "json", False)
    action = str(args.action).strip().lower()
    if action not in {"apply", "reject", "rollback"}:
        raise ValueError("action must be apply, reject, or rollback")
    if not isinstance(args.expected_version, int) or args.expected_version < 0:
        raise ValueError("expected_version must be a non-negative integer")
    if not (is_daemon_running() or ensure_daemon()):
        _daemon_unavailable("correction review", use_json)
        return
    payload: dict[str, object] = {"expected_version": args.expected_version}
    if getattr(args, "event_valid_until", None):
        payload["event_valid_until"] = args.event_valid_until
    path = "/api/corrections/" + urllib.parse.quote(args.case_id, safe="") + "/" + action
    result = daemon_request("POST", path, payload)
    if not isinstance(result, dict) or not result.get("success"):
        _daemon_unavailable("correction review", use_json)
        return
    if use_json:
        from superlocalmemory.cli.json_output import json_print

        json_print("review-correction", data=result)
    else:
        case = result.get("correction_case", {})
        print(f"Correction {action}: {case.get('case_id', args.case_id)}")
        print(f"State: {case.get('status', 'unknown')}")


# -- Diagnostics (all support --json) -------------------------------------


def _admission_status_text(daemon_status: dict) -> str:
    """Lines for saves still being indexed and saves set aside; "" when none."""
    lines = ""
    waiting = int(daemon_status.get("saves_waiting", 0) or 0)
    unreadable = int(daemon_status.get("unreadable_saves", 0) or 0)
    if waiting > 0:
        lines += f"  Saves being indexed: {waiting} (searchable within seconds)\n"
    if unreadable > 0:
        lines += (
            f"  Saves set aside: {unreadable} could not be read back by this "
            "machine's key and were kept unchanged in the admission journal. "
            "See the daemon log for their ids.\n"
        )
    elif unreadable < 0:
        lines += "  Saves set aside: unknown (the admission journal did not answer)\n"
    return lines


def cmd_status(args: Namespace) -> None:
    """Show system status."""
    from superlocalmemory.core.config import SLMConfig

    # Same source the other two status surfaces read, so all three cannot
    # disagree about which version answered.
    from superlocalmemory.server.routes.helpers import SLM_VERSION

    config = SLMConfig.load()
    daemon_status = None
    try:
        from superlocalmemory.cli.daemon import (
            daemon_request,
            is_daemon_running,
        )

        if is_daemon_running():
            candidate = daemon_request("GET", "/status")
            if isinstance(candidate, dict) and candidate.get("profile"):
                daemon_status = candidate
    except Exception:
        logger.debug(
            "cmd_status: daemon runtime status unavailable; using offline view",
            exc_info=True,
        )

    if getattr(args, 'json', False):
        from superlocalmemory.cli.json_output import json_print

        if daemon_status is not None:
            data = {
                # Lowercase is what the daemon, the HTTP surface and MCP all
                # report. Uppercasing it here made one field disagree across
                # surfaces for anyone comparing the two answers.
                "mode": str(daemon_status.get("mode", "unknown")),
                "provider": daemon_status.get("provider", "none"),
                "profile": daemon_status["profile"],
                "base_dir": daemon_status.get("base_dir", str(config.base_dir)),
                "db_path": daemon_status.get("db_path", str(config.db_path)),
                "db_size_mb": float(daemon_status.get("db_size_mb", 0.0)),
                "fact_count": int(daemon_status.get("fact_count", 0)),
                "entity_count": int(daemon_status.get("entity_count", 0)),
                "edge_count": int(daemon_status.get("edge_count", 0)),
                "profile_generation": int(
                    daemon_status.get("profile_generation", 0)
                ),
                "version": SLM_VERSION,
                "projection_queue_depth": int(
                    daemon_status.get("projection_queue_depth", 0)
                ),
                "kill_switch": _kill_switch_now(),
                "saves_waiting": int(daemon_status.get("saves_waiting", 0)),
                "unreadable_saves": int(daemon_status.get("unreadable_saves", 0)),
            }
            json_print("status", data=data, next_actions=[
                {"command": "slm health --json", "description": "Check math layer health"},
                {"command": "slm list --json", "description": "List recent memories"},
            ])
            return

        # canonical key set — db_size_mb always present (0.0 if absent).
        db_size_mb = 0.0
        if config.db_path.exists():
            db_size_mb = round(config.db_path.stat().st_size / 1024 / 1024, 2)

        # Open engine for counts (json branch only — LLD Decision B).
        # Fail-open to 0 on any error; status must never crash.
        # Guard on db existence: `slm status --json` must stay observational —
        # opening the engine on a fresh install would create + migrate the db
        # (MemoryEngine.initialize → DatabaseManager mkdir/connect/DDL). A
        # previously read-only command must not acquire a write side-effect.
        fact_count = 0
        entity_count = 0
        edge_count = 0
        eng = None
        if config.db_path.exists():
            try:
                from superlocalmemory.core.engine import MemoryEngine
                from superlocalmemory.core.engine_capabilities import Capabilities
                eng = MemoryEngine(config, capabilities=Capabilities.LIGHT)
                eng.initialize()
                pid = config.active_profile
                fact_count = eng._db.get_fact_count(pid)
                rows = eng._db.execute(
                    "SELECT COUNT(*) AS c FROM canonical_entities WHERE profile_id = ?",
                    (pid,),
                )
                entity_count = int(dict(rows[0])["c"]) if rows else 0
                rows2 = eng._db.execute(
                    "SELECT COUNT(*) AS c FROM graph_edges WHERE profile_id = ?",
                    (pid,),
                )
                edge_count = int(dict(rows2[0])["c"]) if rows2 else 0
            except Exception:
                logger.debug("cmd_status: engine count query failed; using 0s", exc_info=True)
            finally:
                if eng is not None:
                    try:
                        eng.close()
                    except Exception:
                        pass

        data = {
            "mode": config.mode.value,
            "provider": config.llm.provider or "none",
            "profile": config.active_profile,
            "base_dir": str(config.base_dir),
            "db_path": str(config.db_path),
            "db_size_mb": db_size_mb,
            "fact_count": fact_count,
            "entity_count": entity_count,
            "edge_count": edge_count,
            "profile_generation": 0,
            "version": SLM_VERSION,
            "projection_queue_depth": _cli_projection_queue_depth(config.db_path),
            "kill_switch": _kill_switch_now(),
        }
        json_print("status", data=data, next_actions=[
            {"command": "slm health --json", "description": "Check math layer health"},
            {"command": "slm list --json", "description": "List recent memories"},
        ])
        return

    print("SuperLocalMemory V4")
    print(f"  Mode: {config.mode.value.upper()}")
    print(f"  Provider: {config.llm.provider or 'none'}")
    print(
        f"  Profile: "
        f"{daemon_status.get('profile') if daemon_status else config.active_profile}"
    )
    print(f"  Base dir: {config.base_dir}")
    print(f"  Database: {config.db_path}")
    if config.db_path.exists():
        size_mb = round(config.db_path.stat().st_size / 1024 / 1024, 2)
        print(f"  DB size: {size_mb} MB")
    if daemon_status:
        print(_admission_status_text(daemon_status), end="")
        print(__import__("superlocalmemory.cli.embedder_cmd", fromlist=["x"]).status_line(), end="")
    else:
        print(__import__("superlocalmemory.cli.embedder_cmd", fromlist=["x"]).text_provider_note(config), end="")

    # S9-UX-07 / S9-UX-13: --verbose surfaces the disabled marker,
    # last-version marker, and daemon port so users who are debugging
    # "slm seems broken" get the signal without opening three files.
    if getattr(args, "verbose", False):
        home = config.base_dir
        disabled_path = home / ".disabled"
        version_path = home / ".last_version"
        print()
        print("  --verbose --")
        print(
            f"  Disabled marker: "
            f"{'YES (slm enable to reactivate)' if disabled_path.exists() else 'no'}",
        )
        if version_path.exists():
            try:
                last_ver = version_path.read_text(encoding="utf-8").strip()
            except OSError:
                last_ver = "(unreadable)"
            print(f"  Last booted version: {last_ver}")
        else:
            print("  Last booted version: (never booted)")
        port = os.environ.get("SLM_DAEMON_PORT") or "8765"
        print(f"  Daemon port: {port}")


def cmd_health(args: Namespace) -> None:
    """Show math layer health status (``--memory``: the Memory Health report)."""
    if getattr(args, "memory", False):
        from superlocalmemory.cli.health_memory import cmd_health_memory

        cmd_health_memory(args)
        return
    from superlocalmemory.core.config import SLMConfig

    use_json = getattr(args, 'json', False)
    try:
        config = SLMConfig.load()
        from superlocalmemory.cli.daemon import is_daemon_running
        if is_daemon_running():
            # A running daemon owns the writable SQLite connections. Opening a
            # second MemoryEngine re-runs schema initialization and can lock
            # the user's database. Health only needs aggregate counts, so use
            # a read-only snapshot connection instead.
            from superlocalmemory.storage.memory_write import memory_read

            db_path = config.db_path
            with memory_read(db_path) as conn:
                row = conn.execute(
                    "SELECT COUNT(*), "
                    f"SUM(CASE WHEN {_fv.col_expr(conn, 'fisher_mean')} IS NOT NULL THEN 1 ELSE 0 END), "
                    "SUM(CASE WHEN langevin_position IS NOT NULL THEN 1 ELSE 0 END) "
                    "FROM atomic_facts WHERE profile_id = ?",
                    (config.active_profile,),
                ).fetchone()
                total_facts, fisher_count, langevin_count = row or (0, 0, 0)
            facts = [None] * int(total_facts or 0)
            fisher_count = int(fisher_count or 0)
            langevin_count = int(langevin_count or 0)
        else:
            from superlocalmemory.core.engine import MemoryEngine
            engine = MemoryEngine(_without_answer_check(config))
            engine.initialize()
            facts = engine._db.get_all_facts(engine.profile_id)
            fisher_count = sum(1 for f in facts if f.fisher_mean is not None)
            langevin_count = sum(1 for f in facts if f.langevin_position is not None)
    except Exception as exc:
        if use_json:
            from superlocalmemory.cli.json_output import json_print
            json_print("health", error={"code": "ENGINE_ERROR", "message": str(exc)})
            sys.exit(1)
        raise

    if use_json:
        from superlocalmemory.cli.json_output import json_print
        json_print("health", data={
            "total_facts": len(facts),
            "similarity_indexed": fisher_count,
            "lifecycle_positioned": langevin_count,
            "mode": config.mode.value,
        }, next_actions=[
            {"command": "slm status --json", "description": "Check system status"},
            {"command": "slm recall '<query>' --json", "description": "Test retrieval"},
        ])
        return

    print("Math Layer Health:")
    print(f"  Total facts: {len(facts)}")
    print(f"  Math layer indexed: {fisher_count}/{len(facts)}")
    print(f"  Lifecycle positioned: {langevin_count}/{len(facts)}")
    print(f"  Mode: {config.mode.value.upper()}")


def _gather_optimize_surface_b() -> dict:
    """Gather Surface-B health data for slm doctor.

    Pure data-gather — never raises, never prints, never starts the
    ConfigStore watchdog thread. Reads daemon-persisted metrics only
    (CacheDB.metrics_load), never the in-process KV counters.

    Returns a dict with keys:
        enabled, cache_enabled, compress_enabled, proxy_enabled,
        compress_runs, tokens_saved, cache_hits, cache_misses,
        db_present, error
    """
    from superlocalmemory.infra.data_root import state_path
    from superlocalmemory.optimize.storage.db import CacheDB

    result: dict = {
        "enabled": False,
        "cache_enabled": False,
        "compress_enabled": False,
        "proxy_enabled": False,
        "compress_runs": 0,
        "tokens_saved": 0,
        "cache_hits": 0,
        "cache_misses": 0,
        "db_present": False,
        "error": "",
    }

    # Step 1: read optimize config — NO watchdog start.
    try:
        from superlocalmemory.optimize.config.store import ConfigStore
        cfg = ConfigStore().get()
        result["enabled"] = cfg.enabled
        result["cache_enabled"] = cfg.cache_enabled
        result["compress_enabled"] = cfg.compress_enabled
        result["proxy_enabled"] = cfg.proxy_enabled
    except Exception as exc:  # noqa: BLE001
        result["error"] = str(exc)
        # enabled stays False — safe default

    # Step 2: read persisted metrics from llmcache.db (daemon-flushed, ≤60s stale).
    try:
        db_path = state_path("llmcache.db")
        result["db_present"] = db_path.exists()
        if result["db_present"]:
            snap = CacheDB.get_default().metrics_load()
            result["compress_runs"] = snap.compress_runs
            result["tokens_saved"] = snap.tokens_saved_compress
            result["cache_hits"] = snap.hits
            result["cache_misses"] = snap.misses
    except Exception:  # noqa: BLE001
        prior = result["error"]
        result["error"] = (prior + "; " if prior else "") + "metrics read failed"

    return result


def _readline_with_timeout(
    stream, timeout_sec: float,
) -> tuple[str | None, Exception | None]:
    """Read one line from a pipe-like stream with a deadline.

    Prefer a selector poll of the stream's file descriptor on POSIX so a
    timeout never abandons a thread blocked in readline() (thread + FD leak).
    Windows select() only accepts sockets, not subprocess pipes — fall back
    to a bounded helper thread there and for streams without a usable fileno.
    """
    import selectors
    import threading

    timeout_sec = max(0.0, float(timeout_sec))
    fd: int | None
    try:
        raw_fd = stream.fileno()
        fd = raw_fd if isinstance(raw_fd, int) else None
    except (AttributeError, OSError, ValueError, TypeError):
        fd = None

    if fd is not None and sys.platform != "win32":
        try:
            with selectors.DefaultSelector() as sel:
                sel.register(fd, selectors.EVENT_READ)
                events = sel.select(timeout=timeout_sec)
            if not events:
                return None, None
            line = stream.readline()
            return (line if isinstance(line, str) else None), None
        except (OSError, ValueError) as exc:
            return None, exc

    result: dict[str, object] = {}

    def _read() -> None:
        try:
            result["line"] = stream.readline()
        except Exception as exc:  # noqa: BLE001 - returned as probe failure
            result["exc"] = exc

    reader = threading.Thread(target=_read, daemon=True)
    reader.start()
    reader.join(timeout_sec)
    if reader.is_alive():
        return None, None
    line = result.get("line")
    exc = result.get("exc")
    return (
        line if isinstance(line, str) else None,
        exc if isinstance(exc, Exception) else None,
    )


# ---------------------------------------------------------------------------
# Super-help (v3.8.2) — one place a non-technical user sees EVERYTHING.
# Grouped so `slm help` is scannable; a drift test asserts every top-level
# command in the parser appears here (see test_super_help).
# ---------------------------------------------------------------------------

_COMMAND_GROUPS: list[tuple[str, list[tuple[str, str]]]] = [
    ("Getting started", [
        ("setup", "Guided first-time setup (models, mode, IDEs) — start here"),
        ("init", "Set up + wire Claude Code hooks + connect IDEs"),
        ("reconfigure", "Re-run setup / pick a performance profile"),
        ("mode", "Switch memory mode: a (local) / b (a local model) / c (your endpoint or cloud)"),
        ("provider", "Configure the LLM provider + API key (Mode C)"),
        ("connect", "Auto-configure detected IDEs (Cursor, VS Code, …)"),
        ("upgrade-hosts", "Preview or explicitly refresh existing SLM host integrations"),
        ("hooks", "Install/inspect Claude Code hooks"),
        ("codex", "Configure the Codex / OpenAI integration"),
    ]),
    ("Store & recall memories", [
        ("remember", "Store a memory (--tags to label)"),
        ("recall", "Semantic + keyword search across memories"),
        ("search", "Exact keyword / full-text search"),
        ("list", "Show recent memories (-n N)"),
        ("update", "Propose an immutable correction by id"),
        ("review-correction", "Apply, reject, or roll back a correction case"),
        ("repair-speaker", "Re-derive facts where an agent's \"I\" was saved as the user"),
        ("delete", "Delete a memory by id"),
        ("forget", "Run the decay cycle (preview first)"),
        ("trace", "Recall with a per-channel score breakdown"),
        ("ingest", "Ingest external observations / documents"),
        ("summary", "Readable summaries: session, day, or project"),
        ("view", "Saved views: named recall queries you can re-run"),
        ("kinds", "Memory kinds: status, settings, classify (undoable)"),
        ("team", "Workspace login policy: status, require-login on/off (owner's way back in)"),
        ("sources", "Connect folders and notes vaults: add, list, report, rescan, remove, forget-empty"),
        ("embedder", "Switch the embedding model in the background"),
        ("models", "Installed Ollama models, recommendations, hosted catalogue"),
        ("corrections", "Corrections your own delete, replace or edit closed"),
        ("disputes", "What needs your answer: disputed values, changed source files"),
        ("audit", "Give blind labels so SuperLocalMemory's judges can earn trust (any caller; recorded)"),
        ("proposals", "Changes proposed to your memory: review, apply, decline, undo"),
        ("wiki", "Your memories as Markdown pages; your edits become proposals: status, diff, build, sync"),
        ("import", "Bring memories in from ChatGPT, Claude, Mem0, Letta, OKF or Markdown: preview, run, undo"),
        ("trust", "Memories held back from being rules or pins until promoted: pending, promote, withdraw"),
        ("why", "Everything that explains one memory: where it came from, why it was shown"),
        ("signing", "Signed memories and the keyed audit chain: status, resign"),
        ("outcome", "Report whether recalled memories helped (trains ranking)"),
        ("hide", "Keep memories out of answers and session starts (--undo to show again)"),
        ("cues", "List the cues that bring memories back at the right step (slm cues list)"),
        ("lessons", "What you taught your agents about their actions (slm lessons --help)"),
    ]),
    ("Privacy & compliance", [
        # gdpr shipped in 4.0.6 but was never listed here, so `slm help` did not
        # mention it at all. The drift test caught it; the omission is the thing
        # that test exists to prevent.
        ("gdpr", "Subject rights: status, export, erase, verify"),
        ("consent", "What may leave this computer: list, give (at a terminal), withdraw"),
        ("backup", "Cloud backup encryption: recovery key, decrypt a download"),
    ]),
    ("Run SLM (daemon & dashboard)", [
        ("serve", "Start/stop the background daemon"),
        ("restart", "Restart the daemon (applies restart-only settings)"),
        ("dashboard", "Open the web dashboard on the configured daemon port"),
        ("mcp", "Start the MCP server (used by IDEs)"),
        ("tools", "Show or choose how many MCP tools your apps see"),
        ("tool", "List, describe or call any MCP tool from a shell (slm tool list)"),
        ("remote", "Let other computers use this SLM over HTTPS with revocable keys"),
        ("warmup", "Pre-load models so the first recall is fast"),
        ("status", "Show daemon status + memory counts"),
    ]),
    ("Health & self-healing", [
        ("doctor", "Full pre-flight check (add --fix to auto-repair)"),
        ("enrich", "Memory health: describe older memories, suggest and fix repairs, undo"),
        ("health", "Quick math/retrieval layer status"),
        ("ops", "List/resolve stuck, dead-lettered, or degraded operations (admin)"),
        ("diagnostics", "Export a local diagnostics bundle"),
        ("evidence", "Build/inspect evidence bundles"),
        ("rotate-token", "Rotate the local dashboard install token"),
        ("token", "Show the key the dashboard asks for when a key is required (slm token show)"),
    ]),
    ("Configuration", [
        ("config", "View/set configuration (see: slm help config)"),
        ("enable", "Enable a feature/escape hatch"),
        ("disable", "Disable a feature/escape hatch"),
        ("clear-cache", "Clear caches"),
    ]),
    ("Profiles & sessions", [
        ("profile", "Manage workspaces/profiles (add, switch, list)"),
        ("session", "Open/close a work session"),
        ("session-context", "Pre-stage session context for hooks"),
        ("run-log-relabel", "Mark agent-run log memories as run_log (so they are never injected)"),
        ("stale", "List source files whose saved memories may be out of date"),
    ]),
    ("Multi-device mesh", [
        ("mesh", "Inspect/manage the cross-device memory mesh"),
    ]),
    ("Token optimization", [
        ("optimize", "Configure the Optimize surface (cache/compress/proxy)"),
        ("cache", "Manage the LLM response cache"),
        ("compress", "Manage prose compression"),
        ("proxy", "Manage the optimizing LLM proxy"),
        ("wrap", "Run an agent (claude, codex, …) through the proxy"),
        ("help-optimize", "Detailed help for the Optimize surface"),
    ]),
    ("Learning & maintenance", [
        ("evolve", "Skill-evolution controls"),
        ("observe", "External observation / telemetry ingestion"),
        ("brain", "Show profile-scoped Living Brain evidence"),
        ("decay", "Run a forgetting/decay pass"),
        ("consolidate", "Merge/consolidate related memories"),
        ("quantize", "Quantize embeddings to save space"),
        ("soft-prompts", "Manage learned soft prompts"),
        ("reap", "Clean up stale/dead records"),
        ("adapters", "Manage ingestion adapters"),
        ("benchmark", "Run local benchmarks"),
    ]),
    ("Data & migration", [
        ("db", "Low-level database operations"),
        ("migrate", "Migrate the data store to the current version"),
    ]),
    ("Automation", [
        ("loop", "Run gate-verified bounded agent loops"),
    ]),
    ("Images, documents & bots", [
        ("features", "See what is on: images & documents, bot mesh"),
        ("media", "Images & documents: enable | disable | status"),
    ]),
    ("Learning switches", [
        ("flags", "What SLM learns from: slm flags | set <flag> on|shadow|off | kill on|off | "
                 "rollback-retirements [--dry-run]"),
        ("measurement", "What SLM measures, and the off switch: slm measurement status|on|off"),
    ]),
    ("Help", [
        ("help", "This overview. Try: slm help config | modes | self-heal"),
    ]),
]

_HELP_TOPICS: dict[str, str] = {
    "modes": """\
Operating modes — named by what you get, not by a vendor
  a  Local Guardian — no AI language model runs; all data stays on this
                       device. Fastest and most private.
  b  Smart Local     — a model on this machine improves recall quality;
                       all data stays on this device. Ollama by default,
                       but any local OpenAI-compatible server works.
  c  Full Power      — your own endpoint, or a cloud provider (OpenAI,
                       Anthropic, …), for the best recall quality; queries
                       leave this device. A key is needed for a cloud
                       provider, but not for a keyless custom endpoint.

  Switch any time:  slm mode a   (or b / c)
""",
    "config": """\
Configuration
  slm config                 Show current configuration
  slm config get <key>       Read one setting
  slm config set <key> <val> Change a setting

  Most day-to-day settings are editable live in the dashboard
  (Settings tab) and apply without a restart. Settings that need a
  restart show a one-click "apply & restart" banner.

  Common runtime settings: recall depth (top_k), memory injection on/off,
  stale-memory suppression, idle consolidation, PII redaction, reranker.
""",
    "self-heal": """\
Self-healing (v3.8.2)
  SLM repairs itself. On every start the daemon checks that all models
  and dependencies are present and re-downloads/installs the fixable ones
  in the background — you don't run anything.

  See what's present/missing:
    slm doctor                 Full report with fix commands
    slm doctor --fix           Auto-repair everything fixable, then report
    Dashboard → Help → System Health   Live "what's missing" report

  Big or opt-in pieces (the local LLM 'Ollama', the large compression
  model, PyTorch) are never installed without you — SLM shows the exact
  command instead.
""",
}
# Aliases so common phrasings resolve to a topic.
_HELP_TOPICS["health"] = _HELP_TOPICS["self-heal"]
_HELP_TOPICS["selfheal"] = _HELP_TOPICS["self-heal"]
_HELP_TOPICS["mode"] = _HELP_TOPICS["modes"]


def all_help_commands() -> set[str]:
    """Every command name listed in the super-help (drift-test hook)."""
    return {cmd for _title, rows in _COMMAND_GROUPS for cmd, _desc in rows}


def cmd_help(args: Namespace) -> None:
    """Super-help: a grouped overview of every command, plus focused topics.

    `slm help`            → grouped command overview
    `slm help <topic>`    → modes | config | self-heal
    """
    topic = getattr(args, "topic", None)
    if topic:
        key = topic.strip().lower()
        text = _HELP_TOPICS.get(key)
        if text:
            print(text)
        else:
            print(f"No help topic '{topic}'. Available topics: "
                  + ", ".join(sorted(set(_HELP_TOPICS))))
        return

    from superlocalmemory.cli.json_output import _get_version
    print(f"SuperLocalMemory V4 ({_get_version()}) — command overview")
    print("=" * 58)
    print("Run any command with -h for its options, e.g.  slm recall -h\n")
    for title, rows in _COMMAND_GROUPS:
        print(f"{title}:")
        for cmd, desc in rows:
            print(f"  {cmd:<16} {desc}")
        print()
    print("Health at a glance:  slm doctor   (auto-repair: slm doctor --fix)")
    print("Topics:              slm help modes | slm help config | "
          "slm help self-heal")
    print("Docs:                https://superlocalmemory.com")
    from superlocalmemory.cli.star_prompt import print_help_footer
    print_help_footer()


def _migration_error_logs() -> list:
    """Return a sorted list of migration-error log files in the SLM home dir.

    Returns an empty list when none exist or when the directory is not readable.
    """
    try:
        from superlocalmemory.core.config import SLMConfig
        from superlocalmemory.infra.data_root import canonical_data_root
        from superlocalmemory.storage.models import Mode

        # The daemon writes this log beside the memory database it was actually
        # configured with, which is not necessarily the canonical data root —
        # any of SLM_DATA_DIR / SL_MEMORY_PATH / SLM_HOME can move it. Globbing
        # only the canonical root reported "clean" while the log sat unread in
        # the real directory. Search both, de-duplicated.
        roots = {canonical_data_root()}
        try:
            cfg = SLMConfig.for_mode(Mode.A)
            db = getattr(cfg, "memory_db_path", None) or getattr(cfg, "db_path", None)
            if db:
                roots.add(Path(db).parent)
        except Exception as exc:  # noqa: BLE001 — the canonical root is still searched
            logger.debug("doctor: configured database folder not searched: %s",
                         type(exc).__name__)

        found: list = []
        for root in roots:
            try:
                found.extend(root.glob("migration-error-*.log"))
            except OSError:
                continue
        return sorted(set(found))
    except Exception:
        return []


def _slm_version() -> str:
    """The installed package version, or "unknown"."""
    try:
        from importlib.metadata import version
        return version("superlocalmemory")
    except Exception:  # noqa: BLE001
        return "unknown"


def _installed_plugin_versions() -> dict:
    """Version of each editor plugin found on this machine, by install name.

    The skills, agents and commands live in the editor's plugin channel rather
    than in the Python package, so upgrading with pip leaves them exactly where
    they were. This looks for them where each editor puts them, and returns an
    empty mapping when none is installed -- which is itself the answer worth
    reporting, because it means pip is the only thing being upgraded.

    Best effort by design: an editor this does not know about should produce
    "not detected", never an error.
    """
    from superlocalmemory.cli.doctor_hosts import installed_plugin_versions

    return installed_plugin_versions()


def _detect_all_installs() -> list:
    """Thin shim so cmd_doctor can be tested without importing install_detector."""
    try:
        from superlocalmemory.core.install_detector import (
            _detect_all_installs as _real,
        )
        return _real()
    except Exception:
        return []


# One wall-clock budget for the whole doctor run. --deep reads every database
# page and --fix may download models, so they get a larger budget.
DOCTOR_TIMEOUT = 180.0
DOCTOR_DEEP_TIMEOUT = 900.0


def cmd_doctor(args: Namespace) -> None:
    """Run doctor under one overall deadline; exit 1 on any failed check.

    The checks run on a worker thread so a hung probe cannot hang the command.
    When the budget runs out, the report so far is printed together with a
    failing "Doctor deadline" row that names the check that did not finish.
    Doctor still never starts a daemon.
    """
    import threading

    if getattr(args, "truth", False):  # R-27: its own read-only mode, no daemon, no engine
        from superlocalmemory.cli.doctor_truth import cmd_doctor_truth

        cmd_doctor_truth(args)
        return
    use_json = getattr(args, "json", False)
    deep = bool(getattr(args, "deep", False) or getattr(args, "fix", False))
    budget = DOCTOR_DEEP_TIMEOUT if deep else DOCTOR_TIMEOUT
    state = {"checks": [], "stage": "startup", "closed": False,
             "lock": threading.Lock(), "exit": None, "error": None}

    def _run() -> None:
        try:
            _cmd_doctor_checks(args, state)
        except SystemExit as exc:
            state["exit"] = exc.code
        except BaseException as exc:  # noqa: BLE001 - re-raised on the caller's thread
            state["error"] = exc

    worker = threading.Thread(target=_run, name="slm-doctor", daemon=True)
    worker.start()
    worker.join(budget)
    if not worker.is_alive():
        if state["error"] is not None:
            raise state["error"]
        if state["exit"] not in (None, 0):
            sys.exit(state["exit"])
        return
    with state["lock"]:
        state["closed"] = True
        checks = list(state["checks"])
        stage = state["stage"]
    detail = (f"Check '{stage}' did not finish within the {budget:g}s overall doctor "
              "deadline; the checks after it were not run")
    checks.append({"name": "Doctor deadline", "status": "FAIL", "detail": detail,
                   "fix": "Re-run `slm doctor --quick`, or investigate the named check"})
    if not use_json:
        print(f"  [FAIL] Doctor deadline: {detail}")
    _doctor_summary(checks, use_json, None, None)
    sys.exit(1)


def _doctor_summary(checks: list[dict], use_json: bool, memory_health_data, refile_data) -> int:
    """Print the closing report for ``checks``; return how many failed."""
    passed = sum(c["status"] == "PASS" for c in checks)
    warned = sum(c["status"] == "WARN" for c in checks)
    failed = len(checks) - passed - warned
    if use_json:
        from superlocalmemory.cli.json_output import json_print
        next_actions = [{"command": c["fix"], "description": f"Fix {c['name']}"}
                        for c in checks if c["fix"]]
        json_print("doctor", data={
            "checks": checks,
            "summary": {"passed": passed, "warned": warned, "failed": failed},
            "memory_health": memory_health_data,
            "refile_hidden": refile_data,
        }, next_actions=next_actions)
    else:
        print(f"\nSummary: {passed} passed, {warned} warnings, {failed} failed")
        if failed > 0:
            print("Run the suggested fix commands above, then re-run: slm doctor")
    return failed


def _cmd_doctor_checks(args: Namespace, state: dict) -> None:
    """Comprehensive pre-flight check — verify everything works.

    S9-UX-10: ``--quick`` skips the slow probes (embedding worker
    subprocess, Ollama roundtrip) so first-run installer hooks can
    surface a sub-second PASS/FAIL line before letting the user go.
    Full doctor remains the default for ``slm doctor`` with no flag.
    """
    import shutil
    from pathlib import Path

    use_json = getattr(args, "json", False)
    quick = getattr(args, "quick", False)
    checks: list[dict] = state["checks"]

    def _stage(name: str) -> None:
        state["stage"] = name

    def _check(name: str, status: str, detail: str, fix: str = ""):
        with state["lock"]:
            if state["closed"]:  # the overall deadline already printed the report
                return
            checks.append({"name": name, "status": status, "detail": detail, "fix": fix})
            if not use_json:
                tag = {"PASS": "[PASS]", "WARN": "[WARN]", "FAIL": "[FAIL]"}[status]
                line = f"  {tag} {name}: {detail}"
                if fix:
                    line += f"\n         Fix: {fix}"
                print(line)

    if not use_json:
        print("SuperLocalMemory V4 — Doctor (Pre-flight Check)")
        print("=" * 50)
        print()

    _stage("Daemon")
    # Always check the daemon, including --quick. This never starts it and
    # never waits for boot; other diagnostics reuse the proven identity.
    from superlocalmemory.cli.doctor_daemon import check_daemon

    daemon_check = check_daemon()
    _check("Daemon", daemon_check.status, daemon_check.detail, daemon_check.fix)
    from superlocalmemory.cli.doctor_supervisor import check_supervisor_ownership

    owner_check = check_supervisor_ownership()
    if owner_check is not None:  # only when a service is installed and a daemon runs
        _check("Daemon service owner", owner_check.status, owner_check.detail, owner_check.fix)
    if daemon_check.feature_warning:
        # Optional probe trouble is its own line; it never rewrites the daemon verdict.
        # Slowness alone is never a reason to restart the daemon.
        _check("Daemon features", "WARN", daemon_check.feature_warning,
               "run slm doctor again; if it keeps timing out, check 'slm status'")
    elif daemon_check.feature_note:
        # A daemon that only just started: nothing is wrong, so no restart advice.
        _check("Daemon features", "PASS", daemon_check.feature_note)

    _stage("Auto-repair (--fix)")
    # v3.8.2 `--fix`: run the component healer (the SAME repair the daemon
    # self-heal performs) BEFORE the checks, so the report below reflects the
    # healed state. Re-downloads missing models / installs sqlite-vec; big or
    # opt-in items are left as manual fixes. Fail-open — never blocks doctor.
    if getattr(args, "fix", False):
        try:
            from superlocalmemory.core import component_healer
            from superlocalmemory.core.config import SLMConfig as _FixCfg
            try:
                _fcfg = _FixCfg.load()
            except Exception:
                _fcfg = None
            if not use_json:
                print("Auto-repair (--fix): repairing fixable components…")
            _fix_res = component_healer.heal_missing(
                _fcfg,
                on_progress=(None if use_json
                             else (lambda k, m: print(f"  [{k}] {m}"))),
            )
            if not use_json:
                print(
                    f"  repaired {_fix_res['healed']}/{_fix_res['attempted']} "
                    f"(failed {_fix_res['failed']})\n"
                )
        except Exception as _fix_exc:
            if not use_json:
                print(f"  auto-repair error: {_fix_exc}\n")

        # 4.2.8: index rows of memories that no longer exist (a delete that failed
        # partway). The daemon removes them by itself on its first start of this
        # version and in its routine pass; this is the same removal, on demand.
        try:
            from superlocalmemory.infra.data_root import canonical_data_root
            from superlocalmemory.storage.vector_residue import repair_orphan_index_rows

            _orphans = repair_orphan_index_rows(canonical_data_root() / "memory.db")
            if not use_json:
                print(f"  Removed {_orphans.total} search-index row(s) of memories "
                      "that no longer exist." if _orphans.total
                      else "  No leftover search-index rows found.")
        except Exception as _orphan_exc:
            if not use_json:
                print(f"  search-index cleanup skipped: {_orphan_exc}")

        # H5 — stale-artifact reap (additive; runs after component healer).
        # Removes provably-dead lock/PID files so the doctor report below
        # reflects the healed state.  Fail-open — never blocks doctor.
        try:
            from superlocalmemory.infra.data_root import canonical_data_root
            from superlocalmemory.infra.self_heal import reap_stale_artifacts

            _sh_report = reap_stale_artifacts(canonical_data_root())
            if not use_json:
                if _sh_report["removed"]:
                    print(
                        f"  Cleaned {len(_sh_report['removed'])} stale"
                        " lock/pid file(s):"
                    )
                    for _item in _sh_report["removed"]:
                        print(
                            f"    - {Path(_item['path']).name}"
                            f" ({_item['reason']})"
                        )
                else:
                    print("  No stale lock/pid files found.")
                print()
        except Exception as _sh_exc:
            if not use_json:
                print(f"  stale-artifact cleanup skipped: {_sh_exc}\n")

    _stage("Python")
    # 1. Python version
    v = sys.version_info
    if v >= (3, 12):
        _check("Python", "PASS", f"{v.major}.{v.minor}.{v.micro} (>= 3.12)")
    else:
        _check("Python", "FAIL", f"{v.major}.{v.minor}.{v.micro} (need >= 3.12)",
               "Install Python 3.12+ from https://python.org/downloads/")

    _stage("Version integrity")
    # 1b. Version integrity (issue #107). Doctor is what a user runs when
    # something seems wrong, so it is exactly where "the code you are running
    # is not the code you installed" has to appear. Reported as WARN rather
    # than FAIL: the installation is sound, it is this *process* that is
    # behind, and `slm doctor` itself is short-lived so it is rarely the
    # stale one -- it is reporting on behalf of the long-lived servers.
    try:
        from superlocalmemory.infra.version_integrity import check_version_integrity

        _vi = check_version_integrity()
        if _vi.is_stale:
            _check("Version integrity", "WARN", _vi.detail, _vi.hint)
        elif _vi.state == "mismatch":
            _check("Version integrity", "WARN", _vi.detail, _vi.hint)
        elif _vi.state == "unknown":
            _check("Version integrity", "WARN", _vi.detail,
                   "Reinstall so distribution metadata is readable.")
        else:
            _check("Version integrity", "PASS", _vi.detail)
    except Exception as _vi_exc:  # noqa: BLE001 - never break doctor
        _check("Version integrity", "WARN", f"could not verify: {_vi_exc}")

    _stage("Core deps")
    # 2. Core deps
    core_modules = {
        "numpy": "numpy", "scipy": "scipy", "networkx": "networkx",
        "httpx": "httpx", "dateutil": "python-dateutil",
        "rank_bm25": "rank-bm25", "vaderSentiment": "vadersentiment",
        "einops": "einops",
    }
    core_ok, core_versions = [], []
    for mod, pkg in core_modules.items():
        try:
            m = __import__(mod)
            ver = getattr(m, "__version__", "?")
            core_ok.append(mod)
            core_versions.append(f"{mod} {ver}")
        except Exception:  # dependency import may fail after module discovery
            pass
    if len(core_ok) == len(core_modules):
        _check("Core deps", "PASS", ", ".join(core_versions[:4]) + "...")
    else:
        missing = set(core_modules) - set(core_ok)
        _check("Core deps", "FAIL", f"Missing: {', '.join(missing)}",
               "pip install " + " ".join(core_modules[m] for m in missing))

    _stage("Search deps")
    # 3. Search deps
    #
    # Presence only. Importing these executes torch, which cost ~4 s of every
    # doctor run — a quarter of the whole command — to learn something the
    # embedding-worker check below already proves by actually running them.
    # find_spec answers "is it installed" without executing a line of it.
    # A package that is present but broken on import is caught by check 7,
    # which spawns the worker and waits for it to answer.
    search_mods = {"sentence_transformers": "sentence-transformers", "torch": "torch",
                   "sklearn": "scikit-learn"}
    search_ok = []
    for mod, pkg in search_mods.items():
        try:
            import importlib.util as _ilu
            if _ilu.find_spec(mod) is not None:
                search_ok.append(mod)
        except Exception:  # a broken meta-path finder must not fail the check
            pass
    if len(search_ok) == len(search_mods):
        _check("Search deps", "PASS", "sentence-transformers, torch, sklearn")
    else:
        missing = set(search_mods) - set(search_ok)
        _check("Search deps", "WARN", f"Missing: {', '.join(missing)}",
               "pip install 'superlocalmemory[search]'")

    _stage("Dashboard deps")
    # 4. Dashboard deps
    dash_ok = True
    for mod in ["fastapi", "uvicorn", "websockets"]:
        try:
            __import__(mod)
        except Exception:  # dependency import may fail after module discovery
            dash_ok = False
            break
    if dash_ok:
        _check("Dashboard deps", "PASS", "fastapi, uvicorn, websockets")
    else:
        _check("Dashboard deps", "WARN", "Missing dashboard deps",
               "pip install 'fastapi[all]' uvicorn websockets")

    _stage("Learning deps")
    # 5. Learning deps
    try:
        import lightgbm
        _check("Learning deps", "PASS", f"lightgbm {lightgbm.__version__}")
    except Exception:  # dependency import may fail after module discovery
        _check("Learning deps", "WARN", "lightgbm not installed",
               "pip install lightgbm")
    except OSError as exc:
        _check("Learning deps", "WARN", f"lightgbm installed but broken: {exc}",
               "brew install libomp && pip install --force-reinstall lightgbm")

    _stage("Embedding worker")
    # 7. Embedding worker functional test — skipped under --quick.
    if quick:
        _check("Embedding worker", "PASS", "skipped (--quick)")
    else:
        try:
            import json as _json
            import subprocess as _sp

            env = {
                **__import__("os").environ,
                "CUDA_VISIBLE_DEVICES": "",
                "PYTORCH_MPS_HIGH_WATERMARK_RATIO": "0.0",
                "TOKENIZERS_PARALLELISM": "false",
                "TORCH_DEVICE": "cpu",
            }
            proc = _sp.Popen(
                [sys.executable, "-m",
                 "superlocalmemory.core.embedding_worker"],
                stdin=_sp.PIPE, stdout=_sp.PIPE, stderr=_sp.DEVNULL,
                text=True, bufsize=1, env=env,
            )
            proc.stdin.write(_json.dumps({"cmd": "ping"}) + "\n")
            proc.stdin.flush()

            line, read_exc = _readline_with_timeout(proc.stdout, 30)
            if read_exc is not None:
                _check("Embedding worker", "FAIL", str(read_exc), "slm warmup")
            elif line is not None:
                resp = _json.loads(line or "{}")
                if resp.get("ok"):
                    _check(
                        "Embedding worker", "PASS",
                        f"responsive (PID {proc.pid}, "
                        f"Python {sys.executable})",
                    )
                else:
                    _check(
                        "Embedding worker", "FAIL",
                        f"error: {resp.get('error', 'unknown')}",
                        "pip install sentence-transformers einops torch",
                    )
            else:
                _check("Embedding worker", "FAIL", "timed out (30s)",
                       "slm warmup")
            proc.stdin.write(_json.dumps({"cmd": "quit"}) + "\n")
            proc.stdin.flush()
            proc.wait(timeout=5)
        except FileNotFoundError:
            _check(
                "Embedding worker", "FAIL",
                "embedding_worker module not found",
                "Reinstall: npm install -g superlocalmemory",
            )
        except Exception as exc:
            _check("Embedding worker", "FAIL", str(exc), "slm warmup")

    _stage("Ollama / API key")
    # 8. Ollama connectivity (Mode B only) — skipped under --quick.
    if quick:
        _check("Ollama / API key", "PASS", "skipped (--quick)")
    else:
        try:
            from superlocalmemory.core.config import SLMConfig
            config = SLMConfig.load()
            if config.mode.value == "b":
                import httpx
                try:
                    resp = httpx.get(
                        f"{config.llm.api_base}/api/tags", timeout=5.0,
                    )
                    if resp.status_code == 200:
                        from superlocalmemory.cli.doctor_models import local_model_finding
                        models = [m["name"] for m in resp.json().get("models", [])]
                        _check("Ollama extraction model", *local_model_finding(config, models))
                    else:
                        _check(
                            "Ollama", "WARN",
                            f"HTTP {resp.status_code}",
                            "brew services start ollama",
                        )
                except Exception:
                    _check(
                        "Ollama", "WARN",
                        "not reachable at " + config.llm.api_base,
                        "brew services start ollama",
                    )
            elif config.mode.value == "c":
                if config.llm.api_key:
                    _check(
                        "API key", "PASS",
                        f"provider={config.llm.provider}, "
                        f"key=***{config.llm.api_key[-4:]}",
                    )
                else:
                    _check(
                        "API key", "WARN", "no API key configured",
                        "slm provider set",
                    )
        except Exception:
            pass  # Config load failed — already caught above

    _stage("Disk space")
    # 9. Disk space
    from superlocalmemory.infra.data_root import canonical_data_root
    slm_home = canonical_data_root()
    try:
        usage = shutil.disk_usage(slm_home if slm_home.exists() else Path.home())
        free_gb = usage.free / (1024 ** 3)
        if free_gb >= 2.0:
            _check("Disk space", "PASS", f"{free_gb:.1f} GB free")
        else:
            _check("Disk space", "WARN", f"{free_gb:.1f} GB free (< 2 GB)",
                   "Free up disk space")
    except Exception:
        pass

    _stage("Database")
    # 10. Database integrity
    db_path = slm_home / "memory.db"
    if db_path.exists():
        try:
            from superlocalmemory.storage.memory_write import memory_read

            # integrity_check reads every page. On a 610 MB store that is
            # 10-15 s — over half of this command — and it ran on every
            # invocation, including the ones a user makes twice in a row while
            # fixing something else. quick_check walks the same B-trees and
            # catches structural damage; what it skips is page-level checksum
            # work that only finds hardware bit rot, which surfaces as read
            # errors long before anyone runs a doctor.
            #
            # The trade is named rather than hidden: the output says which
            # check ran, and --deep runs the exhaustive one.
            deep = bool(getattr(args, "deep", False))
            pragma = "integrity_check" if deep else "quick_check"
            from superlocalmemory.storage.integrity_diagnosis import check_database

            # The finding's own text, never the sqlite3.Row it arrives in
            # (GitHub #204); a damaged keyword index points at its own rebuild.
            with memory_read(db_path) as conn:
                result = check_database(conn, deep=deep, root=slm_home)
            if result.ok:
                size_mb = db_path.stat().st_size / (1024 * 1024)
                detail = f"OK ({size_mb:.2f} MB, {pragma})"
                if not deep:
                    detail += " — run `slm doctor --deep` for a full page scan"
                _check("Database", "PASS", detail)
            else:
                _check("Database", "FAIL", f"{pragma}: {result.summary()}", result.fix)
        except Exception as exc:
            _check("Database", "FAIL", str(exc))
    else:
        _check("Database", "PASS", "not yet created (will initialize on first use)")

    _stage("Projection queue")
    # 10b. Projection queue. The graph and the vectors live in other storage
    # engines, and a queue that stops draining is the one failure that produces
    # no error at all: the memory is safely in SQLite, nothing raises, and
    # recall quietly stops finding it. Depth alone cannot distinguish a busy
    # queue from a wedged one, so the check keys on attempts — a row that has
    # been tried and refused is a defect with a fact id attached.
    if db_path.exists():
        try:
            from superlocalmemory.storage.memory_write import memory_read
            from superlocalmemory.storage.projection_outbox import DEPTH_SQL

            with memory_read(db_path) as conn:
                depth = int(conn.execute(DEPTH_SQL).fetchone()[0])
                stalled = [
                    row[0] for row in conn.execute(
                        "SELECT fact_id FROM projection_outbox "
                        "WHERE attempts >= 3 ORDER BY attempts DESC LIMIT 5"
                    )
                ]
            if stalled:
                _check(
                    "Projection queue", "FAIL",
                    f"{len(stalled)}+ memories refused by the graph or vector "
                    f"store (e.g. {', '.join(f[:12] for f in stalled)})",
                    "Check logs/daemon.log in the SLM data folder for the "
                    "projection error, then run `slm restart` to retry",
                )
            elif depth:
                _check(
                    "Projection queue", "PASS",
                    f"{depth} memory/memories queued for the graph/vector "
                    "projections — drained in the background once one is open "
                    "(until then they are the catch-up record for a promotion)",
                )
            else:
                _check("Projection queue", "PASS", "empty (graph is up to date)")
        except Exception:
            # No table means a store that predates the queue. Nothing is
            # pending on it by definition, so this is not a finding.
            _check("Projection queue", "PASS", "not applicable to this store")

    _stage("Mesh store")
    # 10b'. mesh.db, the agent mesh's own file (4.2.8). Read-only; the daemon
    # builds, migrates and repairs it at start.
    try:
        from superlocalmemory.cli.doctor_mesh import mesh_finding

        _check("Mesh store", *mesh_finding(db_path.parent))
    except Exception as _mesh_exc:  # noqa: BLE001 - never break doctor
        _check("Mesh store", "WARN", f"could not read mesh.db: {_mesh_exc}")

    _stage("Data repairs")
    # 10b''. What the automatic 4.2.8 data repairs (M065 made-up dates, M066
    # wrongly archived memories) did on their one run. Read-only.
    if db_path.exists():
        try:
            from superlocalmemory.cli.doctor_repairs import data_repairs_finding

            _check("Data repairs", *data_repairs_finding(db_path))
        except Exception as _dr_exc:  # noqa: BLE001 - never break doctor
            _check("Data repairs", "WARN", f"could not read the repair record: {_dr_exc}")

    _stage("Failed saves")
    # 10c. Failed saves. `slm ops status` reports dead-lettered saves, degraded
    # operations and exhausted retries; doctor said nothing about them and read
    # 0 failures on a store where 60 saves had been given up on.
    # Same counts, same source, so the two commands cannot disagree.
    if db_path.exists():
        try:
            from superlocalmemory.cli.doctor_ops import failed_saves_finding

            _check("Failed saves", *failed_saves_finding(db_path))
        except Exception as _fs_exc:  # noqa: BLE001 - never break doctor
            _check("Failed saves", "WARN", f"could not read the failed-save counts: {_fs_exc}",
                   "Run `slm ops status`")

    _stage("Stored JSON values")
    # 10c'. JSON text columns holding binary values. One that was not UTF-8
    # used to fail every save that read its row ("'utf-8' codec can't decode
    # ..."); readers now treat it as empty. Read-only count per column.
    if db_path.exists():
        try:
            from superlocalmemory.cli.doctor_stored_values import binary_json_values_finding

            _check("Stored JSON values", *binary_json_values_finding(db_path))
        except Exception as _sv_exc:  # noqa: BLE001 - never break doctor
            _check("Stored JSON values", "WARN",
                   f"could not count binary JSON values: {_sv_exc}")

    _stage("Hook events")
    # 10d. Hook events (4.2.8). Hooks hand tool events and reward signals to the
    # daemon's single writer or spool them; a full spool is the one place one
    # can be lost, and this row is where that count is shown. Read-only.
    try:
        from superlocalmemory.cli.doctor_hook_spool import hook_spool_finding
        from superlocalmemory.infra.data_root import canonical_data_root

        _check("Hook events", *hook_spool_finding(canonical_data_root()))
    except Exception as _hs_exc:  # noqa: BLE001 - never break doctor
        _check("Hook events", "WARN", f"could not read the hook event spool: {_hs_exc}")

    if db_path.exists():
        try:
            from superlocalmemory.cli.doctor_quantization import qjl_finding

            _check("QJL sketches", *qjl_finding(db_path))
        except Exception as exc:  # noqa: BLE001 - report unavailable diagnostics
            _check("QJL sketches", "WARN", f"could not inspect QJL sketches: {exc}",
                   "Run `slm quantize --dry-run --json`")

    if db_path.exists():
        try:
            from superlocalmemory.cli.doctor_storage import space_finding

            _check("Storage space", *space_finding(db_path))
        except Exception as exc:  # noqa: BLE001 - report unavailable diagnostics
            _check("Storage space", "WARN", f"could not measure the memory store: {exc}")

    try:
        from superlocalmemory.cli.doctor_background import current_finding

        row = current_finding()
        if row is not None:
            _check("Background worker", *row)
    except Exception as exc:  # noqa: BLE001 - report unavailable diagnostics
        _check("Background worker", "WARN", f"could not ask the daemon: {exc}")

    _stage("PEP 668 / Install method")
    # 11. PEP 668 advisory (only for the system Python; a venv is exempt)
    #     and whether this Python can load SQLite extensions at all.
    try:
        from superlocalmemory.cli import doctor_hosts as _dh

        _check("PEP 668 / Install method", *_dh.install_method_finding())
        _check("SQLite extensions (vector search)", *_dh.sqlite_extension_finding())
    except Exception:
        pass  # advisory only — never fail doctor on this check

    _stage("Images & documents")
    # 11b. Images & documents: a read-only line, "off" until someone turns it on.
    try:
        from superlocalmemory.runtimes import media_feature_status
        from superlocalmemory.runtimes.features import media_requested

        _mf = media_feature_status()
        # Captured under the same deadline as daemon health; no second IO wait.
        _live = daemon_check.media_status
        if not _mf["enabled"]:
            _check("Images & documents", "PASS",
                   "requested by the installer, starts with the daemon" if media_requested() else "off")
        elif _live.get("restart_required"):
            _check("Images & documents", "WARN", "on and ready - run `slm restart` to start using it")
        elif _mf["env"]["state"] == "ready":
            _check("Images & documents", "PASS", "on")
        else:
            _check("Images & documents", "WARN", f"on, but not ready ({_mf['env']['state']})")
    except Exception:
        pass  # advisory only — never fail doctor on this check

    _stage("Component registry")
    # 12a. Component registry (v3.8.2) — models + optional vector/graph/
    #      compression backends the older checks above did NOT cover
    #      (embedder/reranker/compressor cache presence, sqlite-vec, lancedb,
    #      cozo, llmlingua). Single source of truth shared with the daemon
    #      self-heal and the dashboard "what's missing" report. Missing items
    #      are advisory (WARN), never FAIL — the self-heal thread and
    #      `slm doctor --fix` repair the auto-fixable ones. Runs BEFORE the
    #      Optimize check so that check stays last (its ordering is pinned by
    #      test_doctor_optimize).
    try:
        from superlocalmemory.core import component_registry as _cr
        try:
            from superlocalmemory.core.config import SLMConfig as _Cfg
            _dcfg = _Cfg.load()
        except Exception:
            _dcfg = None
        _already = {"python", "search_deps", "ollama"}
        for _c in _cr.probe_all(_dcfg):
            if _c.key in _already:
                continue  # covered by checks 1/3/8 above — avoid duplicates
            _status = "PASS" if _c.status == _cr.STATUS_OK else "WARN"
            _detail = _c.detail or _c.status
            if _c.auto_fixable:
                _detail += " (auto-heals on daemon start)"
            _check(f"Component: {_c.label}", _status, _detail, _c.fix_cmd)
    except Exception as _cr_exc:
        _check("Component registry", "WARN", f"probe failed: {_cr_exc}")

    _stage("install_versions")
    # 13. Install version convergence — detect all copies of SLM on this machine
    #     and warn when they are at different versions. Silent divergence is the
    #     most common source of unexpected behaviour after an upgrade.
    try:
        _installs = _detect_all_installs()  # shim defined above cmd_doctor
        _versions = {i["version"] for i in _installs}
        if not _installs:
            _check(
                "install_versions",
                "PASS",
                "No additional SLM installs detected on this machine",
            )
        elif len(_versions) > 1:
            _parts = []
            for i in _installs:
                _label = f"{i['type']}={i['version']}"
                if i.get("resolved"):
                    _label += f" [{i['resolved']}]"
                _parts.append(_label)
            _detail = "Version divergence: " + ", ".join(_parts)
            _check(
                "install_versions",
                "WARN",
                _detail,
                fix="Upgrade all installs: "
                    "pipx upgrade superlocalmemory  |  "
                    "npm rebuild superlocalmemory (refreshes its pinned wheel; "
                    "never pip-install inside an npm-owned .slm-venv by hand)  |  "
                    "standalone ~/.slm-venv: activate it, then "
                    "pip install -U superlocalmemory",
            )
        else:
            _unified = next(iter(_versions))
            _types = ", ".join(i["type"] for i in _installs)
            _check(
                "install_versions",
                "PASS",
                f"All installs at {_unified} ({_types})",
            )
        # 4.1.14 single-source (#134): the npm wrapper version must agree
        # with the wheel actually installed in its package-owned venv. A
        # stale venv under a fresh wrapper is the Bug-2 hazard persisting
        # past an upgrade without rebuild. Compared canonically so
        # npm-semver and PEP 440 spellings of one release agree.
        from superlocalmemory.core.install_detector import (
            canonicalize_version as _canon_ver,
        )
        for i in _installs:
            if i.get("type") != "npm":
                continue
            _wheel_version = i.get("wheel_version")
            if _wheel_version is None:
                continue  # venv not yet installed; postinstall covers it
            if _canon_ver(_wheel_version) != _canon_ver(i.get("version")):
                _check(
                    "install_versions",
                    "WARN",
                    f"npm wrapper is {i.get('version')} but its private venv "
                    f"still holds wheel {_wheel_version} "
                    f"({i.get('resolved') or 'unresolved path'})",
                    fix="npm rebuild superlocalmemory "
                        "(refreshes the pinned wheel; never pip-install "
                        "inside an npm-owned .slm-venv by hand)",
                )
    except Exception as _inst_exc:  # noqa: BLE001 — never break doctor
        _check("install_versions", "WARN", f"could not probe installs: {_inst_exc}")

    _stage("plugin_skills")
    # 14. The skills, agents and commands are NOT in the Python package.
    #     They ship through the editor's own plugin channel -- `plugin/` in the
    #     repository -- so `pip install --upgrade` cannot move them, and until now
    #     nothing said so. 4.1 changed 76 files across those trees; a user who
    #     upgraded the package and read a clean `slm doctor` had every reason to
    #     believe they had all of it, and no way to find out otherwise.
    try:
        from superlocalmemory.cli import doctor_hosts as _dh_plugins

        _pkg_version = _slm_version()
        _pl = _installed_plugin_versions()
        if not _pl:
            _check(
                "plugin_skills",
                "WARN",
                f"package is {_pkg_version}; no editor plugin detected, so the "
                f"skills, agents and commands are not installed or updated by "
                f"pip",
                fix="Claude Code:  claude plugin marketplace add "
                    "qualixar/superlocalmemory  &&  claude plugin install "
                    "superlocalmemory@qualixar     "
                    "Codex:  slm connect codex  &&  slm codex install     "
                    "VS Code / Copilot:  slm connect copilot     "
                    "Hermes, Antigravity and the others: docs/ide-setup.md; the npm "
                    "package also carries every adapter folder",
            )
        else:
            _stale = {n: v for n, v in _pl.items() if v != _pkg_version}
            if _stale:
                _check(
                    "plugin_skills",
                    "WARN",
                    "package is %s; plugin content still at %s" % (
                        _pkg_version,
                        ", ".join(f"{n}={v}" for n, v in sorted(_stale.items())),
                    ),
                    fix=_dh_plugins.update_command_for(_stale),
                )
            else:
                _note = _dh_plugins.codex_cache_note(_pl)
                _check(
                    "plugin_skills",
                    "PASS",
                    f"plugin content matches the package ({_pkg_version}): "
                    + ", ".join(sorted(_pl)) + " (found on disk; not proof "
                    "that the host runs its hooks)"
                    + (f". Note: {_note}" if _note else ""),
                )
    except Exception as _pl_exc:  # noqa: BLE001 — never break doctor
        _check("plugin_skills", "WARN", f"could not probe plugins: {_pl_exc}")

    _stage("migration_errors")
    # 14. Migration error logs — surface any unresolved failure from a previous
    #     upgrade attempt. The daemon writes these and they persist until the
    #     user takes action; doctor is the right place to surface them.
    try:
        _err_logs = _migration_error_logs()
        if _err_logs:
            _latest = _err_logs[-1]
            _check(
                "migration_errors",
                "FAIL",
                f"Unresolved migration failure: {_latest.name}",
                # `--fix` heals models, sqlite-vec and stale locks. It does NOT
                # re-run a migration or restore a snapshot, so pointing here at
                # `--fix` sent the user round a loop that could never clear this
                # check. The log itself carries the restore command.
                fix=(
                    f"Read {_latest} — it names what failed and, if a snapshot "
                    f"was taken, the exact command to restore it. Restart the "
                    f"daemon to retry the upgrade. Delete the log once resolved."
                ),
            )
        else:
            # Reporting nothing when clean made "no failures" and "the check
            # never ran" look identical in the output.
            _check("migration_errors", "PASS", "no unresolved migration failures")
    except Exception as _mel_exc:  # noqa: BLE001 — never break doctor
        _check("migration_errors", "WARN", f"could not check error logs: {_mel_exc}")

    _stage("Optimize (Surface B)")
    # 12. Optimize (Surface B) — reads daemon-persisted metrics (≤60s stale).
    info = _gather_optimize_surface_b()
    _enabled = info["enabled"]
    _error = info.get("error", "")
    if not _enabled:
        _check(
            "Optimize (Surface B)",
            "WARN",
            "disabled (optimize.json enabled=false) — caching/compression not active"
            + (f" [{_error}]" if _error else ""),
            fix="Enable via dashboard Optimize tab or set enabled=true"
            f" in {slm_home / 'optimize.json'}",
        )
    else:
        _surfaces = []
        if info["cache_enabled"]:
            _surfaces.append("cache")
        if info["compress_enabled"]:
            _surfaces.append("compress")
        if info["proxy_enabled"]:
            _surfaces.append("proxy")
        _stats = (
            f"compress_runs={info['compress_runs']}"
            f" tokens_saved={info['tokens_saved']}"
            f" cache_hits={info['cache_hits']}"
            f" cache_misses={info['cache_misses']}"
        )
        _surface_str = ",".join(_surfaces) if _surfaces else "(none)"
        if not _surfaces:
            _check(
                "Optimize (Surface B)",
                "WARN",
                f"enabled [{_surface_str}] but no surface active"
                + (f" [{_error}]" if _error else ""),
            )
        elif not info["db_present"]:
            _check(
                "Optimize (Surface B)",
                "WARN",
                f"enabled [{_surface_str}] {_stats}"
                " but no metrics yet (llmcache.db not created)"
                + (f" [{_error}]" if _error else ""),
                fix="slm serve start",
            )
        elif _error:
            _check(
                "Optimize (Surface B)",
                "WARN",
                f"enabled [{_surface_str}] {_stats} (partial: {_error})",
            )
        else:
            _check(
                "Optimize (Surface B)",
                "PASS",
                f"enabled [{_surface_str}] {_stats}",
            )

    _stage("Answer check fit")
    # The text model this store runs on must be one recall's answer check was
    # fitted for (core/support_fit_guard.py). "Upgrade memory engine" (4.1.25 to
    # 4.2.1) moved text to the managed model; such a store refuses answers it has.
    try:
        from superlocalmemory.cli.doctor_models import answer_check_fit_finding
        _check("Answer check fit", *answer_check_fit_finding(slm_home / "memory.db"))
    except Exception as exc:  # noqa: BLE001 - one check never stops the doctor
        _check("Answer check fit", "WARN", f"could not read: {type(exc).__name__}")

    _stage("Memory answer-ability")
    # Memory answer-ability.
    #
    # Every other check here asks whether a component is installed. None of
    # them asked the only question that matters to the owner: can my memories
    # actually be found? One machine ran for months with 43.7% of its store
    # unreachable while doctor reported everything green, because the reachable
    # share was never counted.
    memory_health_data: dict | None = None
    try:
        from superlocalmemory.core.config import SLMConfig as _HealthCfg
        from superlocalmemory.core.memory_health import classify, describe, measure
        _h = measure(_HealthCfg.load().db_path)
        memory_health_data = {
            "live_facts": _h.live_facts,
            "findable_by_meaning": _h.findable_by_meaning,
            "missing_vector": _h.missing_vector,
            "withheld_summaries": _h.withheld_summaries,
            "display_summaries": _h.display_summaries,
            "hidden_by_forgetting": _h.hidden_by_forgetting,
            "inconsistently_hidden": _h.inconsistently_hidden,
            "missing_projection": _h.missing_projection,
            "indexing": _h.indexing,
            "index_verified": _h.index_verified,
            "reachability": round(_h.reachability, 4),
            "healthy": _h.healthy,
            "unavailable": list(_h.unavailable),
            "summary": describe(_h),
        }
        from superlocalmemory.core.metadata_health import from_path as _metadata_report
        _metadata = _metadata_report(_HealthCfg.load().db_path)
        memory_health_data["metadata"] = _metadata
        from superlocalmemory.core.metadata_health import doctor_checks as _doctor_checks
        for _row in _doctor_checks(_metadata):
            _check(*_row)
        _detail = " ".join(describe(_h))
        if _h.healthy:
            _check("Memory answer-ability", "PASS", _detail)
        else:
            _st, _fix = classify(_h)
            _check("Memory answer-ability", _st, _detail, fix=_fix)
    except Exception as _mh_exc:  # noqa: BLE001 — a report must not break doctor
        _check(
            "Memory answer-ability", "WARN",
            f"could not be measured: {_mh_exc}",
        )

    try:  # 4.2.30: are SLM's own hooks current in the host files SLM maintains?
        from superlocalmemory.cli.host_upgrades import (
            claude_assets_finding,
            host_hooks_finding,
            plugin_hosts_finding,
        )
        _check("Host hooks", *host_hooks_finding())
        _ca = claude_assets_finding()
        if _ca is not None:
            _check("Host assets", *_ca)
        _ph = plugin_hosts_finding()
        if _ph is not None:
            _check("Plugin hosts", *_ph)
    except Exception as _hh_exc:  # noqa: BLE001 — a report must not break doctor
        _check("Host hooks", "WARN", f"could not be checked: {_hh_exc}")

    from superlocalmemory.cli.doctor_mcp import connected_apps_finding
    _check("Connected MCP apps", *connected_apps_finding())

    try:  # 4.2.6: a Hermes without the grant runs the SLM plugin inert
        from superlocalmemory.cli.host_upgrades import hermes_plugin_finding
        _hermes = hermes_plugin_finding()
        if _hermes is not None:
            _check("Hermes plugin access", _hermes[0], _hermes[1], fix=_hermes[2])
    except Exception as _hp_exc:  # noqa: BLE001 — a report must not break doctor
        _check("Hermes plugin access", "WARN", f"could not be checked: {_hp_exc}")

    refile_data = None
    if getattr(args, "refile_hidden", False):
        from superlocalmemory.cli.doctor_refile import run_refile
        refile_data = run_refile(args, use_json)

    # Summary
    with state["lock"]:
        if state["closed"]:
            return
        state["closed"] = True
        failed = _doctor_summary(checks, use_json, memory_health_data, refile_data)

    if failed > 0:
        sys.exit(1)


def cmd_trace(args: Namespace) -> None:
    """Recall with per-channel score breakdown."""
    use_json = getattr(args, 'json', False)
    limit = getattr(args, 'limit', 10)

    # Trace must use the same daemon-owned engine as recall. A direct CLI
    # engine cannot attach to the machine-wide embedding worker already owned
    # by the daemon; it then silently loses semantic, Hopfield, and spreading
    # activation channels. The daemon trace route keeps the loaded model,
    # graph, and retrieval state intact while returning the same score detail.
    try:
        from superlocalmemory.cli.daemon import (
            daemon_request,
            ensure_daemon,
            is_daemon_running,
        )
        if is_daemon_running() or ensure_daemon():
            result = daemon_request(
                "POST", "/api/v3/recall/trace",
                {"query": args.query, "limit": limit},
            )
            if result and "results" in result:
                if use_json:
                    from superlocalmemory.cli.json_output import json_print
                    json_print("trace", data={
                        "query": result.get("query", args.query),
                        "query_type": result.get("query_type", "unknown"),
                        "retrieval_time_ms": round(
                            float(result.get("retrieval_time_ms", 0)), 1,
                        ),
                        "results": result["results"],
                        "count": len(result["results"]),
                        "no_confident_match": bool(
                            result.get("no_confident_match", False),
                        ),
                        "score_contract_version": result.get(
                            "score_contract_version", "2",
                        ),
                        "calibration_status": result.get(
                            "calibration_status", "uncalibrated",
                        ),
                        "calibration_id": result.get("calibration_id"),
                        "answer_confidence": result.get("answer_confidence"),
                        "abstained": bool(result.get("abstained", False)),
                        "abstention_reason": result.get("abstention_reason"),
                        **{k: result[k] for k in (
                            "answer_check_status", "answer_check_ran",
                            "answer_check_reason", "answer_check_note", "answerability",
                            "source_fidelity_status", "source_fidelity_note",
                            "answerability_reason") if k in result},
                    }, next_actions=[
                        {
                            "command": "slm recall '<query>' --json",
                            "description": "Standard recall",
                        },
                    ])
                    return
                print(f"Query: {result.get('query', args.query)}")
                print(
                    f"Type: {result.get('query_type', 'unknown')} | Time: "
                    f"{float(result.get('retrieval_time_ms', 0)):.0f}ms"
                )
                print(f"Results: {len(result['results'])}")
                from superlocalmemory.cli.recall_text import empty_result_line, fidelity_line
                if not result["results"]:
                    print(empty_result_line(result))
                if fidelity_line(result):
                    print(fidelity_line(result))
                for i, item in enumerate(result["results"], 1):
                    print(
                        f"\n  {i}. [relevance "
                        f"{float(item.get('relevance_score', item.get('score', 0))):.3f}] "
                        f"{str(item.get('content', ''))[:100]}"
                    )
                    if item.get("ranking_score") is not None:
                        print(
                            "       ranking utility: "
                            f"{float(item['ranking_score']):.6f}"
                        )
                    for channel, score in (item.get("channel_scores") or {}).items():
                        print(f"       {channel}: {float(score):.3f}")
                answer_check = _answer_check_line(result)
                if answer_check:
                    print(f"\n{answer_check}")
                return
    except Exception:
        # The direct path remains the offline escape hatch when a daemon is
        # unavailable or a local transport error occurs.
        pass

    from superlocalmemory.core.config import SLMConfig
    from superlocalmemory.core.engine import MemoryEngine
    try:
        config = SLMConfig.load()
        engine = MemoryEngine(config)
        engine.initialize()
        response = engine.recall(args.query, limit=limit)
    except Exception as exc:
        if use_json:
            from superlocalmemory.cli.json_output import json_print
            json_print("trace", error={"code": "ENGINE_ERROR", "message": str(exc)})
            sys.exit(1)
        raise

    if use_json:
        from superlocalmemory.cli.json_output import json_print
        from superlocalmemory.core.kind_query import engine_display_min_confidence
        from superlocalmemory.server.recall_serializer import (
            recall_response_metadata,
            serialize_recall_response,
        )
        items, no_confident_match = serialize_recall_response(
            response,
            limit=limit,
            per_fact_max=200,
            total_max=max(200, limit * 200),
            display_min_confidence=engine_display_min_confidence(engine),
        )
        json_print("trace", data={
            "query": args.query,
            "query_type": getattr(response, "query_type", "unknown"),
            "retrieval_time_ms": round(getattr(response, "retrieval_time_ms", 0), 1),
            "results": items, "count": len(items),
            "no_confident_match": no_confident_match,
            **recall_response_metadata(response),
        }, next_actions=[
            {"command": "slm recall '<query>' --json", "description": "Standard recall"},
        ])
        return

    print(f"Query: {args.query}")
    print(f"Type: {response.query_type} | Time: {response.retrieval_time_ms:.0f}ms")
    print(f"Results: {len(response.results)}")
    for i, r in enumerate(response.results, 1):
        print(f"\n  {i}. [relevance {r.relevance_score:.3f}] {r.fact.content[:100]}")
        if r.ranking_score is not None:
            print(f"       ranking utility: {r.ranking_score:.6f}")
        if hasattr(r, "channel_scores") and r.channel_scores:
            for ch, sc in r.channel_scores.items():
                print(f"       {ch}: {sc:.3f}")
    from superlocalmemory.cli.recall_text import empty_result_line, fidelity_line
    from superlocalmemory.server.recall_serializer import recall_response_metadata
    metadata = recall_response_metadata(response)
    if not response.results:
        print(empty_result_line(metadata))
    if fidelity_line(metadata):
        print(fidelity_line(metadata))
    answer_check = _answer_check_line(metadata)
    if answer_check:
        print(f"\n{answer_check}")


# -- Services (no --json — these start long-running processes) -------------


def _cmd_flags(args: Namespace) -> None:
    from superlocalmemory.cli.flags_cmd import cmd_flags

    code = cmd_flags(args)
    if code:
        raise SystemExit(code)


def _cmd_tools(args: Namespace) -> None:
    from superlocalmemory.cli.tools_cmd import cmd_tools
    cmd_tools(args)


def _cmd_tool(args: Namespace) -> None:
    from superlocalmemory.cli.tool_cmd import cmd_tool
    cmd_tool(args)


def cmd_mcp(_args: Namespace) -> None:
    """Start the V3 MCP server (stdio transport for IDE integration)."""
    from superlocalmemory.mcp.profile_names import exit_on_unknown_profile
    exit_on_unknown_profile()  # before anything else runs; stderr only
    # SINGLETON GUARD (v3.5.8): Reap fresh orphans before binding stdio.
    # Root cause: every IDE session spawns a new `slm mcp`; dead sessions'
    # processes survive indefinitely (~400 MB each) because the reaper's
    # 1-hour age gate misses them. Fix: run find_orphans with age_threshold=0
    # so any `slm mcp` whose parent IDE/Claude process has died is killed
    # immediately. Only orphans (dead parent) are killed — live sessions safe.
    # CRITICAL: No stdout anywhere below — MCP stdio transport, any print
    # corrupts the JSON-RPC protocol.
    try:
        from superlocalmemory.infra.process_reaper import (
            ReaperConfig,
            find_orphans,
            is_mcp_server_process,
            kill_orphan,
        )
        _reaper_cfg = ReaperConfig(orphan_age_threshold_hours=0.0)
        _orphans = (
            [] if os.environ.get("SLM_DISABLE_WARMUP_SIDE_EFFECTS") == "1"
            else find_orphans(_reaper_cfg)
        )
        for _orphan in _orphans:
            # A unified daemon is expected to be detached from the launching
            # shell and can therefore have PPID 1.  The MCP reaper must never
            # treat that healthy shared daemon as an orphaned stdio server.
            if is_mcp_server_process(_orphan):
                kill_orphan(_orphan.pid, graceful_timeout_seconds=1.0)
    except Exception:
        pass  # Never block MCP startup on cleanup failure

    # Version integrity (issue #107). The reaper above only kills *orphans* —
    # servers whose parent died. A server whose IDE is still alive is never an
    # orphan, so it survives upgrades indefinitely and keeps serving the code
    # it imported at startup. That is how eighteen `slm mcp` processes spanning
    # four days and two releases stayed alive on one machine, and how a stale
    # one made issue #106 look unfixed across two debugging sessions.
    #
    # This runs at startup, so a server launched *after* an upgrade is correct
    # by construction and stays silent. It fires for a server that started
    # before its own package was upgraded — which is possible when the client
    # respawns it from an old cached path.
    #
    # CRITICAL: logging only, never stdout — MCP speaks JSON-RPC over stdio and
    # any print corrupts the protocol. The logger writes to stderr.
    try:
        from superlocalmemory.infra.version_integrity import check_version_integrity

        _vi = check_version_integrity()
        if _vi.is_stale:
            logger.warning("MCP server version drift: %s. %s", _vi.detail, _vi.hint)
        elif _vi.differs:
            logger.info("MCP server version note: %s", _vi.detail)
    except Exception:
        pass  # A diagnostic must never prevent the server from starting.

    from superlocalmemory.mcp.server import server

    server.run(transport="stdio")


def cmd_warmup(_args: Namespace) -> None:
    """Pre-download the embedding model so first use is instant.

    v3.4.42: daemon-aware. The embedding worker is a machine-wide
    singleton (`_is_embedding_worker_alive` + PID file), so when the
    unified daemon is running it OWNS the worker. A fresh
    `EmbeddingService` started here would see the singleton, set
    `_available = False`, return None from `_subprocess_embed`, and
    print "embedding verification failed" — even though the daemon's
    worker is already happily serving the same model. The fix: detect
    the daemon, verify via its health endpoint, and skip the local
    spawn. Only fall through to the original local-worker path when
    the daemon is genuinely unreachable.
    """
    import superlocalmemory.core.embeddings as _emb_mod

    print("SuperLocalMemory V4 — Embedding Model Warmup")
    print("=" * 50)
    print(f"  Python: {sys.executable}")
    print("  Model:  nomic-ai/nomic-embed-text-v1.5 (~500MB)")
    print()

    # v3.4.42 — daemon-aware path. When the daemon is up it owns the
    # machine-wide embedding worker; a local one would be refused anyway.
    try:
        from superlocalmemory.cli.daemon import (
            daemon_request,
            is_daemon_running,
        )
        daemon_up = is_daemon_running()
    except Exception:
        # Any failure in the daemon probe falls through to local warmup --
        # better to spawn a local worker than block warmup entirely.
        daemon_up = False
    if daemon_up:
        _warmup_via_daemon(daemon_request, _args)
        return

    # Local-warmup fallback path: daemon is unreachable, so it's safe
    # to spawn our own embedding worker (no singleton conflict).
    # Increase timeout for first-time download.
    original_timeout = _emb_mod._SUBPROCESS_RESPONSE_TIMEOUT
    _emb_mod._SUBPROCESS_RESPONSE_TIMEOUT = 180  # 3 min for cold start
    failed = False
    try:
        from superlocalmemory.core.config import EmbeddingConfig
        from superlocalmemory.core.embeddings import EmbeddingService

        config = EmbeddingConfig()

        print("Step 1/3: Spawning embedding worker subprocess...")
        svc = EmbeddingService(config)

        if not svc.is_available:
            print("\n[FAIL] Embedding service not available.")
            _warmup_diagnose()
            failed = True
        else:
            print("Step 2/3: Loading model (may download ~500MB on first run)...")
            emb = svc.embed("warmup test")
            if emb and len(emb) == config.dimension:
                print("Step 3/3: Verifying embedding output...")
                print(f"\n[PASS] Model ready: {config.model_name} ({config.dimension}-dim)")
                print("Semantic search is fully operational.")
            else:
                print("\n[FAIL] Model loaded but embedding verification failed.")
                _warmup_diagnose()
                failed = True

    except ImportError as exc:
        print(f"\n[FAIL] Missing dependency: {exc}")
        print("Fix: pip install sentence-transformers einops torch")
        failed = True
    except Exception as exc:
        print(f"\n[FAIL] Warmup failed: {exc}")
        _warmup_diagnose()
        failed = True
    finally:
        _emb_mod._SUBPROCESS_RESPONSE_TIMEOUT = original_timeout
    if failed:
        sys.exit(1)


def _warmup_via_daemon(daemon_request, args: Namespace) -> None:
    """Report warmup against a running daemon; exit non-zero unless ready.

    PASS requires the daemon to report ``ready`` AND ``embedding_warm``. An
    engine object alone is not enough -- the first recall after such a PASS
    still paid the whole model load. A starting daemon is waited on up to
    ``--timeout`` seconds; if it is still not ready, that is said plainly and
    the command exits 1 so a script does not mistake it for success.
    """
    from superlocalmemory.cli.warmup_readiness import (
        DEFAULT_WAIT_SECONDS,
        wait_until_warm,
    )

    timeout = getattr(args, "timeout", None)
    timeout = DEFAULT_WAIT_SECONDS if timeout is None else max(0.0, float(timeout))

    def _fetch():
        try:
            return daemon_request("GET", "/health")
        except Exception:
            return None

    def _announce_wait() -> None:
        print(f"Daemon is running; waiting up to {int(timeout)} s for it to be ready...")

    verdict = wait_until_warm(_fetch, timeout, on_first_wait=_announce_wait)

    if verdict.ready:
        from superlocalmemory.core.config import EmbeddingConfig
        cfg = EmbeddingConfig()
        print("[PASS] Daemon is ready and the embedding model is loaded.")
        print(f"       Model: {cfg.model_name} ({cfg.dimension}-dim)")
        print("Semantic search is fully operational.")
        return
    if not verdict.reachable:
        print("[FAIL] The daemon stopped answering while warmup waited.")
        print("       Run: slm status   (or: slm doctor)")
        sys.exit(1)
    print(f"[INFO] The daemon is running but not ready yet: {verdict.detail}.")
    print(f"       Waited {int(round(verdict.waited_seconds))} s. "
          "Run `slm warmup` again in a minute, or `slm warmup --timeout 300` "
          "to wait longer. If it stays like this, run: slm doctor")
    sys.exit(1)


def _warmup_diagnose() -> None:
    """Diagnostic helper when warmup fails."""
    print("\nDiagnosing...")
    print(f"  Python executable: {sys.executable}")
    os.environ["ORT_DISABLE_COREML"] = "1"
    try:
        from sentence_transformers import SentenceTransformer
        print("  sentence-transformers: importable")
        m = SentenceTransformer(
            "nomic-ai/nomic-embed-text-v1.5", trust_remote_code=True, device="cpu",
        )
        v = m.encode(["test"], normalize_embeddings=True)
        print(f"  Direct embed: OK (dim={v.shape[1]})")
        print("\n  Issue: Subprocess worker failed but direct import works.")
        print("  This is likely a Python path mismatch between Node.js wrapper")
        print("  and your current shell. Run: slm doctor")
    except ImportError as ie:
        print(f"  sentence-transformers: NOT importable ({ie})")
        print("  Fix: pip install sentence-transformers einops torch")
    except Exception as de:
        print(f"  Direct embed failed: {de}")
        print("  Run: slm doctor")


def cmd_dashboard(args: Namespace) -> None:
    """Open the web dashboard in the browser.

    v3.4.3: Dashboard is now served by the unified daemon. This command
    ensures the daemon is running and opens the browser. It does NOT
    start a separate server (saves ~500MB RAM from duplicate engine).
    """
    from superlocalmemory.cli.daemon import ensure_daemon
    from superlocalmemory.cli.deployment import runtime_port

    port = getattr(args, "port", None) or runtime_port()

    print("  SuperLocalMemory V4 — Web Dashboard")
    print("  Starting daemon if needed...")

    if not ensure_daemon(port=port):
        print("  ✗ Could not start daemon. Run `slm doctor` to diagnose.")
        sys.exit(1)

    url = f"http://localhost:{port}"
    print("  ✓ Daemon running")
    print(f"  Dashboard: {url}")
    print(f"  API Docs:  {url}/docs")

    # Open browser
    import webbrowser
    webbrowser.open(url)
    print("\n  Dashboard opened in browser. Daemon continues running in background.")


# -- Profiles (supports --json) -------------------------------------------


def _switch_profile_runtime(config, profile_name: str) -> dict:
    """Switch through the resident daemon, or persist an offline fallback."""
    from superlocalmemory.cli.daemon_paths import validate_daemon_id

    # Issue #148, same bug class: profile_name is interpolated straight into
    # a daemon URL path below. The daemon's own validate_profile_name
    # (server/routes/helpers.py) already restricts every profile it will
    # accept to ^[a-zA-Z0-9_-]+$; reject anything else here too, before it
    # is interpolated into a path, rather than letting http.client discover
    # the problem.
    validate_daemon_id(profile_name, label="profile name")

    from superlocalmemory.cli.daemon import daemon_request, is_daemon_running

    if is_daemon_running():
        result = daemon_request(
            "POST",
            f"/api/profiles/{profile_name}/switch",
        )
        if not result or not result.get("success"):
            raise RuntimeError(
                "resident daemon did not acknowledge the profile switch"
            )
        acknowledged = str(result.get("active_profile", ""))
        if acknowledged != profile_name:
            raise RuntimeError(
                "resident daemon acknowledged a different active profile"
            )
        return {
            "action": "switched",
            "profile": acknowledged,
            "generation": int(result.get("generation", 0)),
            "runtime": "daemon",
        }

    from superlocalmemory.server.profile_runtime import persist_active_profile

    persist_active_profile(profile_name)
    config.active_profile = profile_name
    return {
        "action": "switched",
        "profile": profile_name,
        "runtime": "offline",
    }


def cmd_profile(args: Namespace) -> None:
    """Profile management (list, switch, create).

    Writes to BOTH SQLite and profiles.json so CLI, Dashboard, and
    MCP all see the same profiles.
    """
    action = getattr(args, "action", "list")
    if action in ("switch", "create"):
        from superlocalmemory.core.admission import gate_cli_mutation
        from superlocalmemory.core.operation_request import OperationKind
        # The role that decides this is the one held on the workspace being
        # switched to or created, not on whichever one happens to be active.
        gate_cli_mutation(
            OperationKind.PROFILE_SWITCH,
            profile=str(getattr(args, "name", "") or ""),
        )

    from superlocalmemory.core.config import SLMConfig
    from superlocalmemory.server.routes.helpers import (
        ensure_profile_in_json,
    )
    from superlocalmemory.storage import schema
    from superlocalmemory.storage.database import DatabaseManager

    config = SLMConfig.load()
    db = DatabaseManager(config.db_path)
    db.initialize(schema)

    if getattr(args, 'json', False):
        from superlocalmemory.cli.json_output import json_print
        if args.action == "list":
            rows = db.execute("SELECT profile_id, name FROM profiles")
            profiles = [
                {"profile_id": dict(r)["profile_id"], "name": dict(r).get("name", "")}
                for r in rows
            ]
            json_print("profile", data={"profiles": profiles, "count": len(profiles)},
                       next_actions=[
                           {"command": "slm profile switch <name> --json", "description": "Switch profile"},
                       ])
        elif args.action == "switch":
            rows = db.execute(
                "SELECT 1 FROM profiles WHERE profile_id = ?",
                (args.name,),
            )
            if not rows:
                json_print("profile", error={
                    "code": "PROFILE_NOT_FOUND",
                    "message": f"Profile '{args.name}' does not exist.",
                })
                sys.exit(1)
            try:
                result = _switch_profile_runtime(config, args.name)
            except Exception as exc:
                json_print("profile", error={
                    "code": "PROFILE_SWITCH_FAILED",
                    "message": str(exc),
                })
                sys.exit(1)
            json_print("profile", data=result)
        elif args.action == "create":
            db.execute(
                "INSERT OR IGNORE INTO profiles (profile_id, name) VALUES (?, ?)",
                (args.name, args.name),
            )
            ensure_profile_in_json(args.name)
            json_print("profile", data={"action": "created", "profile": args.name},
                       next_actions=[
                           {"command": f"slm profile switch {args.name} --json",
                            "description": "Switch to new profile"},
                       ])
        return

    if args.action == "list":
        rows = db.execute("SELECT profile_id, name FROM profiles")
        print("Profiles:")
        for r in rows:
            d = dict(r)
            print(f"  - {d['profile_id']}: {d.get('name', '')}")
    elif args.action == "switch":
        rows = db.execute(
            "SELECT 1 FROM profiles WHERE profile_id = ?",
            (args.name,),
        )
        if not rows:
            print(f"Profile '{args.name}' does not exist.", file=sys.stderr)
            sys.exit(1)
        try:
            result = _switch_profile_runtime(config, args.name)
        except Exception as exc:
            print(f"Profile switch failed: {exc}", file=sys.stderr)
            sys.exit(1)
        generation = result.get("generation")
        suffix = f" (generation {generation})" if generation is not None else ""
        print(f"Switched to profile: {args.name}{suffix}")
    elif args.action == "create":
        db.execute(
            "INSERT OR IGNORE INTO profiles (profile_id, name) VALUES (?, ?)",
            (args.name, args.name),
        )
        ensure_profile_in_json(args.name)
        print(f"Created profile: {args.name}")


# -- Active Memory commands (V3.1) ------------------------------------------


def _cmd_init_auto(
    args: Namespace,
    slm_data_dir: "Path",
    config_exists: bool,
    force: bool,
) -> None:
    """Non-interactive --auto branch for slm init.

    Best-effort at every step; only exits non-zero when config save fails.
    No TTY required.  Does NOT run IDE connect (AC6).
    """
    from pathlib import Path

    from superlocalmemory.core.config import SLMConfig
    from superlocalmemory.storage.models import Mode

    # Step 1: write mode-A config (create-if-absent or --force).
    # Pass slm_data_dir explicitly so env-overridden paths are respected even
    # when DEFAULT_BASE_DIR was evaluated before the env var was set (e.g. tests).
    if force or not config_exists:
        try:
            cfg = SLMConfig.for_mode(Mode.A, base_dir=slm_data_dir)
            cfg.save(mode_change=True)
        except Exception as exc:
            print(f"[ERROR] slm init --auto: config save failed: {exc}", file=sys.stderr)
            sys.exit(1)

    # Step 2: mark complete (write .setup-complete sentinel).
    # Write the sentinel directly using the already-selected namespace.
    try:
        import platform
        import time as _time
        sentinel = slm_data_dir / ".setup-complete"
        slm_data_dir.mkdir(parents=True, exist_ok=True)
        sentinel.write_text(
            f"setup_completed={_time.strftime('%Y-%m-%dT%H:%M:%S')}\n"
            f"python={sys.executable}\n"
            f"platform={platform.system()}\n"
            f"version={platform.python_version()}\n",
            encoding="utf-8",
        )
    except Exception:
        pass  # best-effort — sentinel is advisory only

    # Step 3: install hooks if ~/.claude exists.
    try:
        claude_dir = Path.home() / ".claude"
        if claude_dir.exists():
            from superlocalmemory.hooks.claude_code_hooks import install_hooks
            install_hooks(include_gate=getattr(args, "gate", False))
    except Exception:
        pass  # best-effort

    # Step 4: warmup best-effort (don't block if models not present).
    # Skipped in --auto to keep startup fast for CI; user can run slm warmup.

    print("[OK] slm init --auto: setup complete (mode A, non-interactive)", file=sys.stderr)


def cmd_init(args: Namespace) -> None:
    """One-command setup: mode + hooks + IDE connect + warmup."""
    from superlocalmemory.cli._lazy_init import slm_home
    from superlocalmemory.core.config import SLMConfig

    force = getattr(args, "force", False)
    auto = getattr(args, "auto", False)

    slm_data_dir = slm_home()
    config_exists = (slm_data_dir / "config.json").exists()

    # --auto branch — fully non-interactive, no TTY required.
    if auto:
        os.environ["SLM_NON_INTERACTIVE"] = "1"
        _cmd_init_auto(args, slm_data_dir, config_exists, force)
        return

    print()
    print("SuperLocalMemory — One-Time Setup")
    print("=" * 40)

    # Step 1: Mode selection (interactive)
    if force or not config_exists:
        print()
        from superlocalmemory.cli.setup_wizard import run_wizard
        run_wizard()
    else:
        config = SLMConfig.load()
        print(f"\n  Already configured: Mode {config.mode.value.upper()}")
        print(f"  Profile: {config.active_profile}")

    # Step 2: Install hooks (gate always OFF by default)
    print()
    print("Installing Claude Code hooks...")
    from superlocalmemory.hooks.claude_code_hooks import check_status, install_hooks

    status = check_status()

    if status["installed"] and not force:
        if status["needs_upgrade"]:
            from superlocalmemory.hooks.claude_code_hooks import upgrade_hooks
            result = upgrade_hooks()
            if result.get("upgraded"):
                print(f"  Hooks upgraded: {result['from_version']} -> {result['to_version']}")
            else:
                print(f"  Upgrade issue: {result.get('reason', result.get('errors', ''))}")
        else:
            print(f"  Hooks already installed (v{status['version']})")
    else:
        result = install_hooks(include_gate=False)
        if result["success"]:
            print(f"  Hooks installed: {', '.join(result['hooks_added'])}")
            print("  SLM: Hooks installed into Claude Code (slm hooks remove to undo)")
        else:
            print(f"  Hook install failed: {result['errors']}")

    # Step 3: IDE connection
    print()
    print("Detecting IDEs...")
    try:
        from superlocalmemory.hooks.ide_connector import IDEConnector
        connector = IDEConnector()
        results = connector.connect_all()
        for ide_id, ide_status in results.items():
            print(f"  {ide_id}: {ide_status}")
    except Exception as exc:
        print(f"  IDE detection skipped: {exc}")

    # Step 4: Warmup (embedding model)
    print()
    print("Checking embedding model...")
    try:
        from superlocalmemory.core.config import SLMConfig as _Cfg
        cfg = _Cfg.load()
        model_name = cfg.embedding.model_name
        print(f"  Model: {model_name}")
        # Quick check: try creating embedding service (auto-downloads if needed)
        from superlocalmemory.core.embeddings import EmbeddingService
        svc = EmbeddingService(cfg.embedding)
        test_result = svc.embed_text("test")
        if test_result is not None and len(test_result) > 0:
            print("  Status: ready")
        else:
            print("  Status: model not available (run: slm warmup)")
    except Exception as exc:
        print(f"  Warmup skipped: {exc}")
        print("  Run 'slm warmup' later to download the embedding model.")

    # Done
    print()
    print("=" * 40)
    print("SLM is active. Your AI now remembers you.")
    print()
    print("What happens next:")
    print("  - Open Claude Code in any project")
    print("  - SLM auto-injects your memory context")
    print("  - Decisions, bugs, preferences are captured automatically")
    print("  - Session summaries saved when you close")
    print()


def cmd_hooks(args: Namespace) -> None:
    """Manage additive Claude Code or Codex memory lifecycle hooks."""
    from superlocalmemory.hooks.claude_code_hooks import (
        check_status,
        install_hooks,
        remove_hooks,
    )

    action = getattr(args, "action", "status")
    agent = getattr(args, "agent", "claude")
    dry_run = getattr(args, "dry_run", False)
    if agent == "codex":
        from superlocalmemory.hooks.codex_hooks import (
            check_status as check_codex_hooks,
        )
        from superlocalmemory.hooks.codex_hooks import (
            install_hooks as install_codex_hooks,
        )
        from superlocalmemory.hooks.codex_hooks import (
            remove_hooks as remove_codex_hooks,
        )
        if action == "install":
            result = install_codex_hooks(dry_run=dry_run)
            if result["success"]:
                prefix = "would be installed" if dry_run else "installed"
                print(f"SLM hooks {prefix} in Codex: {result['path']}")
                if result.get("hooks_added"):
                    print(f"  Hook types: {', '.join(result['hooks_added'])}")
                print("  Review and trust the new hooks in Codex with /hooks.")
            else:
                print(f"Installation failed: {result['errors']}")
            return
        if action == "remove":
            result = remove_codex_hooks(dry_run=dry_run)
            if result["success"]:
                prefix = "would be removed" if dry_run else "removed"
                print(f"SLM hooks {prefix} from Codex: {result['path']}")
            else:
                print(f"Removal failed: {result['errors']}")
            return
        result = check_codex_hooks()
        if result["installed"] is None:
            print(f"SLM Codex hooks: INDETERMINATE ({result['error']})")
        elif result["installed"]:
            print("SLM Codex hooks: INSTALLED")
            print(f"  Hook types: {', '.join(result['hook_types'])}")
        else:
            print("SLM Codex hooks: NOT INSTALLED")
            print("  Run: slm hooks install --agent codex")
        return
    # Gate is OFF by default. --gate opts in (for brave users).
    include_gate = getattr(args, "gate", False)

    if action in ("install", "remove") and dry_run:
        result = (install_hooks(include_gate=include_gate, dry_run=True) if action == "install"
                  else remove_hooks(dry_run=True))
        if not result["success"]:
            print(f"Dry run failed: {result['errors']}")
            return
        verb = "installed in" if action == "install" else "removed from"
        change = "would change" if result.get("would_change") else "would not change"
        print(f"Dry run: SLM hooks would be {verb} Claude Code; {result['path']} {change}. "
              "Nothing was written.")
        return
    if action == "install":
        result = install_hooks(include_gate=include_gate)
        if result["success"]:
            print("SLM hooks installed in Claude Code.")
            print(f"  Hook types: {', '.join(result['hooks_added'])}")
            if include_gate:
                print("  Gate: ON (enforces session_init — experimental)")
            print("  SLM: Hooks installed into Claude Code (slm hooks remove to undo)")

        else:
            print(f"Installation failed: {result['errors']}")
    elif action == "remove":
        result = remove_hooks()
        if result["success"]:
            print("SLM hooks removed from Claude Code.")
        else:
            print(f"Removal failed: {result['errors']}")
    else:
        result = check_status()
        if result["installed"]:
            print(f"SLM hooks: INSTALLED (v{result['version']})")
            print(f"  Hook types: {', '.join(result['hook_types'])}")
            print(f"  Gate: {'ON' if result['gate_enabled'] else 'OFF'}")
            if result["needs_upgrade"]:
                print(f"  Update available: {result['version']} -> {result['latest_version']}")
                print("  Run: slm hooks install")
        else:
            print("SLM hooks: NOT INSTALLED")
            print("  Run: slm hooks install")
            print("  Or:  slm init  (full setup)")


def cmd_codex(args: Namespace) -> None:
    """Manage explicit, SLM-owned Codex skills, agents, and lifecycle hooks."""
    from superlocalmemory.hooks.codex_assets import (
        AGENTS,
        SKILLS,
        install_assets,
        remove_assets,
        status_assets,
    )
    from superlocalmemory.hooks.codex_hooks import check_status, install_hooks, remove_hooks

    action, dry_run = getattr(args, "action", "status"), getattr(args, "dry_run", False)
    if action == "install":
        assets, hooks = install_assets(dry_run=dry_run), install_hooks(dry_run=dry_run)
        if assets.get("success") and hooks.get("success"):
            skills = ("skills from the Codex plugin" if assets.get("skills_from_plugin")
                      else f"{len(SKILLS)} skills")
            print(f"SLM Codex add-ons {'would be installed' if dry_run else 'installed'}: "
                  f"{skills}, {len(AGENTS)} subagents, 4 lifecycle hooks.")
            print("MCP wiring remains explicit: run `slm connect codex` if it is not already configured.")
            print("Review and trust newly installed hooks in Codex with /hooks.")
        else:
            print(f"Codex integration failed: {assets.get('errors', []) + hooks.get('errors', [])}")
        return
    if action == "remove":
        assets, hooks = remove_assets(dry_run=dry_run), remove_hooks(dry_run=dry_run)
        if assets.get("success") and hooks.get("success"):
            print("SLM-owned Codex add-ons removed; your MCP and non-SLM settings were left intact.")
        else:
            print(f"Codex removal failed: {assets.get('errors', []) + hooks.get('errors', [])}")
        return
    assets, hooks = status_assets(), check_status()
    print(f"SLM Codex add-ons: {'INSTALLED' if assets['installed'] and hooks['installed'] else 'NOT INSTALLED'}")
    skills = ("supplied by the Codex plugin" if assets.get("skills_from_plugin")
              else f"{len(assets['skills'])}/{len(SKILLS)}")
    print(f"  Skills: {skills}; subagents: {len(assets['agents'])}/{len(AGENTS)}")
    print(f"  Hooks: {', '.join(hooks.get('hook_types', [])) or 'none'}")


def cmd_session_context(args: Namespace) -> None:
    """Print session context (for hook scripts and piping).

    Uses a FAST PATH that queries SQLite directly (no engine/Ollama needed).
    This ensures the SessionStart hook completes within its 15s timeout even
    when Ollama requires a 60s+ cold start.  The fast path returns:
      - Core Memory blocks (always-on context)
      - Recent high-importance memories (last N days)
      - Session summary from last session
    Falls back to the full engine path only if --full is passed explicitly.

    v3.4.65: uses shared injection formatter (render_context) for identical
    output across MCP and CLI surfaces. --json flag returns structured JSON.
    """
    import os
    import sqlite3

    from superlocalmemory.core.config import SLMConfig

    use_json = getattr(args, "json", False)
    use_full = getattr(args, "full", False)

    # The Claude and Codex SessionStart hooks both print this command's output into the agent's
    # context: ``injection.enabled`` / ``auto_recall.on_session_start`` off means nothing goes in.
    from superlocalmemory.hooks import rules_engine

    if not rules_engine.load().should_recall("session_start"):
        if use_json:
            from superlocalmemory.cli.json_output import json_print
            json_print("session-context", data={"context": "", "switched_off": True})
        return

    if use_full:
        # Full engine path (slow, requires Ollama) — for explicit CLI use
        try:
            from superlocalmemory.core.engine import MemoryEngine
            from superlocalmemory.hooks.auto_recall import AutoRecall
            config = SLMConfig.load()
            engine = MemoryEngine(config)
            engine.initialize()
            auto = AutoRecall(
                engine=engine,
                config={"enabled": True, "max_memories_injected": 10, "relevance_threshold": 0.3},
            )
            # Loading context, not answering a question: never judged.
            from superlocalmemory.core.answer_check_scope import skip_answer_check
            with skip_answer_check():
                context = auto.get_session_context(
                    query=getattr(args, "query", "") or "recent decisions and important context",
                )
            if context:
                if use_json:
                    from superlocalmemory.cli.json_output import json_print
                    json_print("session-context", data={"context": context}, next_actions=[
                        {"command": "slm recall --json <query>", "description": "Search memories"},
                    ])
                else:
                    print(context)
        except Exception as exc:
            logger.debug("session-context (full) failed: %s", exc)
        return

    # ── FAST PATH: direct SQLite, no engine, <500ms ──────────────
    try:
        from superlocalmemory.core.injection import InjectableMemory, render_context

        config = SLMConfig.load()
        db_path = config.base_dir / "memory.db"
        if not db_path.exists():
            return

        pid = config.active_profile
        from superlocalmemory.storage.memory_write import memory_read

        def _read_rows(query: str, params: tuple[object, ...]) -> list[sqlite3.Row]:
            with memory_read(db_path) as conn:
                return conn.execute(query, params).fetchall()

        # Collect facts for injection — same queries as pre-v3.4.65 but
        # mapped into InjectableMemory for the shared formatter. Core blocks
        # and soft prompts are not facts; the facts go through the injection
        # receipts (4.2.30 D-22, D-28) and may be withheld at random, on record.
        core_mems: list[InjectableMemory] = []
        fact_mems: list[tuple[str, InjectableMemory]] = []

        # Core Memory blocks (compiled high-value context)
        try:
            cm_rows = _core_block_rows(db_path, pid)
            for r in cm_rows:
                if r["block_type"] in _BLOCKS_NOT_FOR_SESSIONS:
                    continue
                content = f"[{r['block_type']}] {r['content']}"
                core_mems.append(InjectableMemory(
                    content=content, score=1.0, fact_id="",
                    importance=1.0, access_count=0,  # a compiled block: pinned by structure (B10)
                    pinned=True,
                ))
        except sqlite3.OperationalError:
            pass

        # 4.2.30 W3-7c: chosen for the project the agent is in (core/session_brief):
        # this project's memories and last sessions first, then the profile's
        # recent important memories (a new project still gets context).
        # Age gate on the profile-wide fill from --max-age-days (default 30).
        max_age = getattr(args, "max_age_days", 30)
        workspace, project_notes, picked = _session_project_part(args, db_path, pid)
        fact_mems.extend(picked)
        try:
            fact_mems.extend(_session_recent_fill(args, config, db_path, pid, max_age,
                                                  fact_mems, workspace))
        except sqlite3.OperationalError:
            pass
        # 4.2.42 B1/B2: only memories that are about the prompt (a real relevance, not a
        # rank); no usable prompt, no dynamic memories.
        fact_mems = _gate_session_facts(db_path, _session_query(args), fact_mems, config)

        # 4.2.47: what the last session here was doing. Chosen by place, so it needs no prompt;
        # a subagent's lite start carries on nothing.
        from superlocalmemory.hooks.handoff import last_here

        handoff = () if getattr(args, "lite", False) else last_here(
            _session_folder(args), profile=pid, session_id=os.environ.get("CLAUDE_SESSION_ID", ""))

        if not core_mems and not fact_mems and not handoff:
            return

        # V3.3 Soft prompts (auto-learned patterns) — append as high-importance
        soft_mems: list[InjectableMemory] = []
        try:
            from superlocalmemory.parameterization.soft_prompt_generator import (
                SESSION_EXCLUDED_CATEGORIES,
            )

            skip = tuple(sorted(SESSION_EXCLUDED_CATEGORIES))  # tool telemetry
            sp_rows = _read_rows(
                "SELECT category, content FROM soft_prompt_templates "
                "WHERE profile_id = ? AND active = 1 "
                f"AND category NOT IN ({','.join('?' for _ in skip)}) "
                "ORDER BY confidence DESC LIMIT 5",
                (pid, *skip),
            )
            for r in sp_rows:
                soft_mems.append(InjectableMemory(
                    content=f"[{r['category']}] {r['content']}",
                    score=0.7, fact_id="",
                    importance=0.7, access_count=5,
                ))
        except Exception:
            pass

        cfg_inj = getattr(config, "injection", None)
        mode = config.mode.value.upper()

        rendered = {"facts": len(fact_mems)}  # the facts the last rendering carried (W0-27)

        lite = bool(getattr(args, "lite", False))  # B15: a start moments after another one here

        def _render(kept: list[tuple[str, InjectableMemory]]) -> str:
            rendered["facts"] = len(kept)
            mems = ([] if lite else core_mems) + [m for _, m in kept] + ([] if lite else soft_mems)
            mems = _stamp_taint(mems, db_path)  # WS-5: the renderer keeps untrusted out of core
            from superlocalmemory.core import relevance as rv

            # 4.2.42 (B6): the hook block is at most 1500 bytes, 3 relevant memories, each cut
            # at a word boundary to 400 characters.
            return render_context(mems, mode=mode, cfg=cfg_inj, wrap=True,
                                  notes=() if lite else project_notes, handoff=handoff,
                                  cap_bytes=rv.LITE_CAP_BYTES if lite else (
                                      rv.HOOK_CAP_BYTES + (rv.HANDOFF_BYTES if handoff else 0)),
                                  max_dynamic=2 if lite else rv.HOOK_MAX_MEMS,
                                  mem_max_chars=rv.HOOK_MEM_MAX_CHARS)

        context = _session_context_delivery(
            config, db_path, pid, getattr(args, "query", "") or "", fact_mems, _render)
        if context:
            if use_json:
                from superlocalmemory.cli.json_output import json_print
                json_print("session-context", data={
                    "context": context,
                    # what was rendered, not what was withheld (W0-27)
                    "memory_count": len(core_mems) + rendered["facts"] + len(soft_mems),
                    "mode": config.mode.value,
                }, next_actions=[
                    {"command": "slm recall --json <query>", "description": "Search memories"},
                ])
            else:
                print(context)

    except Exception as exc:
        logger.debug("session-context (fast) failed: %s", exc)


def cmd_stale(args: Namespace) -> None:
    """List every source file in this project whose saved memories may be out of date (B15)."""
    import os

    from superlocalmemory.core import session_brief as sb
    from superlocalmemory.core.config import SLMConfig
    from superlocalmemory.storage.memory_write import memory_read
    from superlocalmemory.truth import leases

    root = (getattr(args, "project_dir", None) or os.environ.get("CLAUDE_PROJECT_DIR") or os.getcwd())
    ws = sb.read_workspace(root)
    config = SLMConfig.load()
    db_path = config.base_dir / "memory.db"
    if not ws.root or not db_path.exists():
        print("No project here, or no memory store.")
        return
    found = 0
    with memory_read(db_path) as conn:
        for item in leases.stale(conn, config.active_profile, limit=5000):
            rel = sb._inside(str(item.get("file") or item.get("locator") or ""), ws.root)
            if rel is not None:
                found += 1
                print(f"[source {item.get('state', 'changed')}] {rel}")
    print(f"{found} files." if found else "Nothing is out of date here.")


def cmd_run_log_relabel(args: Namespace) -> None:
    """Mark the memories an external agent run saved as ``run_log`` (4.2.42, B13); ``--down`` undoes.

    ``--dry-run`` only counts. The store is changed only by this command, never at startup."""
    from superlocalmemory.core.config import SLMConfig
    from superlocalmemory.storage.memory_write import memory_write
    from superlocalmemory.storage.migrations import M088_run_log_kind as m088

    db_path = SLMConfig.load().base_dir / "memory.db"
    if not db_path.exists():
        print("No memory store found.", file=sys.stderr)
        sys.exit(1)
    with memory_write(db_path) as conn:  # the sanctioned, serialised writer
        if getattr(args, "dry_run", False):
            n, text = m088.count_matches(conn), "facts would be marked run_log."
        elif getattr(args, "down", False):
            n, text = m088.down(conn), "facts restored."
        else:
            n, text = m088.up(conn), "facts marked run_log."
    if getattr(args, "json", False):
        from superlocalmemory.cli.json_output import json_print
        json_print("run-log-relabel", data={"facts": n, "result": text})
    else:
        print(f"{n} {text}")


def _session_query(args) -> str:
    """The cleaned prompt for the session start: from stdin with ``--query-stdin``, else the
    positional argument (old callers). "" when it is too short to search for."""
    from superlocalmemory.core.relevance import clean_query

    raw = getattr(args, "query", "") or ""
    if getattr(args, "query_stdin", False):
        try:
            import sys
            raw = sys.stdin.read()
        except Exception:  # noqa: BLE001 - no stdin means no query
            raw = ""
    return clean_query(raw)


def _gate_session_facts(db_path, query: str, fact_mems: list, config=None) -> list:
    """``fact_mems`` ``(role, InjectableMemory)`` kept by the relevance gate, each carrying its
    ``rel``; sorted by relevance. Empty when the query is empty or nothing is relevant."""
    import dataclasses

    from superlocalmemory.core.relevance import KIND_LEX, gate_rows
    from superlocalmemory.storage.memory_write import memory_read

    if not query or not fact_mems:
        return []
    rows = [{"fact_id": m.fact_id, "content": m.content, "importance": m.importance, "_i": i}
            for i, (_role, m) in enumerate(fact_mems)]
    try:
        with memory_read(db_path) as conn:
            kept = gate_rows(conn, query, rows)
    except Exception as exc:  # noqa: BLE001 - the start must never fail over this
        logger.debug("relevance gate skipped (%s)", type(exc).__name__)
        return []
    out = []
    for row, rel in kept:
        role, mem = fact_mems[int(row["_i"])]
        out.append((role, dataclasses.replace(mem, rel=rel.rel, score_kind=KIND_LEX)))
    # 4.2.17: Jev orders them when the person chose Jev reordering (order only, else unchanged).
    from superlocalmemory.core.session_jev import jev_order

    try:
        return list(jev_order(query, out, lambda item: item[1].content,
                              getattr(config, "retrieval", None)))
    except Exception:  # noqa: BLE001 - ordering must never fail the start
        return out


def _stamp_taint(mems: list, db_path: object) -> list:
    """The memories with their taint class (``trust.taint`` acting only; else unchanged)."""
    from superlocalmemory.trust import firewall

    if not firewall.active():
        return mems
    try:
        from superlocalmemory.storage.memory_write import memory_read

        with memory_read(db_path) as conn:
            return firewall.stamp(mems, conn)
    except Exception:  # noqa: BLE001 - unstamped is not core-eligible: closed
        return mems


def _session_folder(args) -> str:
    """The folder the session is in."""
    import os

    return (getattr(args, "project_dir", None) or os.environ.get("CLAUDE_PROJECT_DIR")
            or os.getcwd())


def _session_project_part(args, db_path, pid) -> tuple[object, tuple[str, ...], list]:
    """The workspace, its notes, and this project's memories and last sessions
    for the session start (4.2.30 W3-7c) as ``(role, InjectableMemory)``; empty
    when there is no project or anything fails."""

    from superlocalmemory.core import session_brief as sb
    from superlocalmemory.core.block_sources import current_filter, keep_sources, source_filter
    from superlocalmemory.storage.memory_write import memory_read

    root = _session_folder(args)
    ws = sb.Workspace()
    try:
        ws = sb.read_workspace(root)
        with memory_read(db_path) as conn:
            brief = sb.build(conn, pid, ws, source_filter(conn), current_filter(conn),
                             limit=10, keep=keep_sources)
    except Exception as exc:  # noqa: BLE001 - the start must never fail over this
        logger.debug("session brief skipped (%s)", type(exc).__name__)
        return ws, (), []
    return ws, brief.notes, [(role, _injectable_row(r)) for role, r in brief.facts]


def _injectable_row(r):
    from superlocalmemory.core.injection import InjectableMemory

    return InjectableMemory(content=r["content"], score=r["importance"] or 0.5,
                            fact_id=r["fact_id"], importance=r["importance"] or 0.0,
                            access_count=r["access_count"] or 0,
                            created_at=str(r["created_at"] or ""))


def _session_recent_fill(args, config, db_path, pid, max_age, have, ws) -> list:
    """The profile's recent important memories topping the start up to 10,
    never one saved under another project (4.2.14 prompts and bookkeeping and
    4.2.17 retired facts left out, as before)."""
    from superlocalmemory.core import session_brief as sb
    from superlocalmemory.core.block_sources import OVERSAMPLE, keep_sources, source_filter
    from superlocalmemory.storage.memory_write import memory_read

    room = 10 - sum(1 for role, _m in have if role == "recall")
    if room <= 0:
        return []
    age = (f"AND f.created_at >= datetime('now', '-{int(max_age)} days') "
           if max_age > 0 else "")
    with memory_read(db_path) as conn:
        not_prompt, not_prompt_params = source_filter(conn)
        rows = conn.execute(
            "SELECT f.fact_id, f.content, f.importance, f.access_count, f.created_at, "
            "CASE WHEN json_valid(m.metadata_json) "
            "THEN json_extract(m.metadata_json, '$.project') END AS project "
            "FROM atomic_facts f LEFT JOIN memories m ON m.memory_id = f.memory_id "
            f"WHERE f.profile_id = ? {age}AND f.lifecycle = 'active'" + not_prompt + " "
            "ORDER BY f.importance DESC, f.created_at DESC LIMIT ?",
            (pid, *not_prompt_params, 10 * OVERSAMPLE),
        ).fetchall()
    taken = {m.fact_id for _role, m in have}
    rows = [r for r in rows if r["fact_id"] not in taken
            and (not ws.keys or sb.relation(r["project"], ws) is not False)]
    # 4.2.17: Jev orders them when the person chose Jev reordering
    # (core/session_jev: order only, 1.5 s budget, else unchanged).
    rows = keep_sources(rows, room)  # Jev orders after the relevance gate (_gate_session_facts)
    return [("recent", _injectable_row(r)) for r in rows]


def _session_context_delivery(config, db_path, pid, query, fact_mems, render) -> str:
    """The SessionStart context through the injection receipts (4.2.30 D-22,
    D-33): one recent memory or session summary may be withheld at random and
    on record; a pinned fact or standing rule among them never is (the store
    decides, W0-01), and the core block is not a fact."""
    import os

    from superlocalmemory.outcomes import receipts
    from superlocalmemory.outcomes.randomiser import Candidate

    plan = receipts.plan(
        slm_home=config.base_dir, db_path=db_path, profile_id=pid,
        session_id=os.environ.get("CLAUDE_SESSION_ID") or None, path="session_context",
        query=query, client=os.environ.get("SLM_CLIENT") or None,
        candidates=[Candidate(m.fact_id, role, float(m.score or 0.0)) for role, m in fact_mems],
    )
    return receipts.deliver(plan, db_path, fact_mems, fact_id=lambda item: item[1].fact_id,
                            render=render, shown=receipts.shown_in_text)

def cmd_brain(args: Namespace) -> None:
    """Read the portable, profile-scoped Living Brain truth snapshot.

    This command deliberately opens no memory engine and starts no daemon.
    BrainTruth uses short read-only connections to keep the status view out of
    recall and writer domains.
    """
    from superlocalmemory.brain.truth import BrainTruthService
    from superlocalmemory.core.config import SLMConfig
    from superlocalmemory.infra.data_root import state_path

    config = SLMConfig.load()
    profile_id = config.active_profile
    data = BrainTruthService(
        memory_db_path=state_path("memory.db"),
        learning_db_path=state_path("learning.db"),
    ).snapshot(profile_id)
    if getattr(args, "json", False):
        from superlocalmemory.cli.json_output import json_print

        json_print("brain", data=data, next_actions=[
            {"command": "slm dashboard", "description": "Open the Living Brain dashboard"},
        ])
        return
    memory = data["memory_activity"]
    feedback = data["feedback"]
    evidence = data["agent_experience"]
    external = data["external_evidence"]
    corrections = data["correction_quality"]
    print("SuperLocalMemory Living Brain")
    print(f"  Profile: {profile_id}")
    print(f"  Stored facts: {memory['facts_total']}")
    print(f"  Feedback signals: {feedback['signals_total']}")
    print(f"  Claimed agent experiences: {evidence['claimed_experiences_total']}")
    print(
        "  Independently verified experiences: "
        f"{evidence['independently_verified_experiences_total']}"
    )
    print(f"  Cognitive turns: {evidence['cognitive_turns_total']}")
    if evidence["cognitive_turns_by_state"]:
        states = ", ".join(
            f"{state}: {count}"
            for state, count in sorted(evidence["cognitive_turns_by_state"].items())
        )
        print(f"  Turn states: {states}")
    print(f"  Bounded Loop observations: {external['receipts_total']}")
    print(f"  Correction cases: {corrections['cases_total']}")
    print(
        "  Retrieval control: observation only; does not change recall, "
        "ranking, or model routing"
    )


def cmd_observe(args: Namespace) -> None:
    """Evaluate and auto-capture content from stdin or argument.

    V3.3.28: Routes through daemon to prevent embedding worker memory blast.
    Previously each `slm observe` spawned its own MemoryEngine + embedding
    worker (~1.4 GB each). With 20 parallel edits = 28+ GB = system crash.
    Now uses the daemon's singleton engine (1 worker total).
    """
    import sys

    content = getattr(args, "content", "") or ""
    if not content and not sys.stdin.isatty():
        content = sys.stdin.read().strip()

    if not content:
        print("No content to observe.")
        return

    from superlocalmemory.core.admission import gate_cli_mutation
    from superlocalmemory.core.operation_request import OperationKind
    gate_cli_mutation(OperationKind.REMEMBER)

    # V3.3.28: Route through daemon (singleton engine, single embedding worker).
    # This is the P0 fix for the memory blast incident of April 7, 2026.
    from superlocalmemory.cli.daemon import DaemonRefused
    try:
        from superlocalmemory.cli.daemon import daemon_request, ensure_daemon, is_daemon_running
        if is_daemon_running() or ensure_daemon():
            result = daemon_request("POST", "/observe", {"content": content})
            if result is not None:
                if result.get("captured"):
                    cat = result.get("category", "unknown")
                    conf = result.get("confidence", 0)
                    print(f"Auto-captured: {cat} (confidence: {conf:.2f}) (via daemon)")
                else:
                    reason = result.get("reason", "no patterns matched")
                    print(f"Not captured: {reason}")
                return
    except DaemonRefused as refusal:
        # The workspace declined this write. The fallback below exists for a
        # daemon that is not running -- not for one that answered no.
        print(
            f"[slm] Not captured: {refusal}. "
            "This workspace requires authentication; set SLM_USER_SESSION or "
            "log in, then try again.",
            flush=True,
        )
        sys.exit(1)
    except Exception:
        pass  # Fall through to direct engine

    # Fallback: direct engine (only if daemon unavailable).
    # Acquires a system-wide file lock to prevent concurrent worker spawns.
    try:
        from superlocalmemory.core.config import SLMConfig
        from superlocalmemory.core.embeddings import acquire_embedding_lock
        from superlocalmemory.core.engine import MemoryEngine
        from superlocalmemory.hooks import rules_engine
        from superlocalmemory.hooks.auto_capture import AutoCapture

        if not acquire_embedding_lock():
            logger.debug("observe: another embedding worker active, skipping")
            print("Not captured: system busy (another embedding in progress)")
            return

        try:
            config = SLMConfig.load()
            engine = MemoryEngine(_without_answer_check(config))
            engine.initialize()

            from superlocalmemory.core.engine_ingestion import (
                canonical_store_fn,
                local_trusted_actor_id,
            )
            auto = AutoCapture(store_fn=canonical_store_fn(
                engine,
                source_type="cli-observe",
                trusted_actor_id=local_trusted_actor_id("cli"),
            ), config=rules_engine.load().get_capture_config())
            decision = auto.evaluate(content)

            if decision.capture:
                stored = auto.capture(decision.text or content, category=decision.category)
                if stored:
                    print(f"Auto-captured: {decision.category} (confidence: {decision.confidence:.2f})")
                else:
                    print(f"Detected {decision.category} but store failed.")
            else:
                print(f"Not captured: {decision.reason}")
        finally:
            from superlocalmemory.core.embeddings import release_embedding_lock
            release_embedding_lock()
    except Exception as exc:
        logger.debug("observe failed: %s", exc)


# -- V3.3 Commands -----------------------------------------------------------


def cmd_decay(args: Namespace) -> None:
    """Run Ebbinghaus forgetting decay cycle."""
    from superlocalmemory.core.admission import gate_cli_mutation
    from superlocalmemory.core.operation_request import OperationKind
    gate_cli_mutation(OperationKind.CONSOLIDATE)
    from superlocalmemory.core.config import SLMConfig
    from superlocalmemory.core.engine import MemoryEngine

    use_json = getattr(args, "json", False)
    dry_run = getattr(args, "dry_run", True)
    profile = getattr(args, "profile", "")

    try:
        config = SLMConfig.load()
        engine = MemoryEngine(_without_answer_check(config))
        engine.initialize()
        pid = profile or engine.profile_id

        from superlocalmemory.learning.forgetting_scheduler import (
            ForgettingScheduler,
        )
        from superlocalmemory.math.ebbinghaus import EbbinghausCurve

        ebbinghaus = EbbinghausCurve(config.forgetting)
        scheduler = ForgettingScheduler(
            engine._db, ebbinghaus, config.forgetting,
        )
        result = scheduler.run_decay_cycle(pid, force=True, dry_run=dry_run)
    except Exception as exc:
        if use_json:
            from superlocalmemory.cli.json_output import json_print
            json_print("decay", error={"code": "DECAY_ERROR", "message": str(exc)})
            sys.exit(1)
        raise

    if use_json:
        from superlocalmemory.cli.json_output import json_print
        json_print("decay", data={"dry_run": dry_run, **result},
                   next_actions=[
                       {"command": "slm decay --execute --json", "description": "Apply transitions"},
                       {"command": "slm status --json", "description": "Check system status"},
                   ])
        return

    if result.get("skipped"):
        print(f"Skipped: {result.get('reason', 'unknown')}")
        return

    total = result.get("total", 0)
    print(f"Decay cycle complete (dry_run={dry_run})")
    print(f"  Total facts:  {total}")
    print(f"  Active:       {result.get('active', 0)}")
    print(f"  Warm:         {result.get('warm', 0)}")
    print(f"  Cold:         {result.get('cold', 0)}")
    print(f"  Archive:      {result.get('archive', 0)}")
    print(f"  Forgotten:    {result.get('forgotten', 0)}")
    print(f"  Transitions:  {result.get('transitions', 0)}")


def cmd_enrich(args: Namespace) -> None:
    """slm enrich: the automatic background improvements (cli/enrich_cmd.py)."""
    from superlocalmemory.cli.enrich_cmd import cmd_enrich as _run

    _run(args)


def cmd_quantize(args: Namespace) -> None:
    """Run EAP embedding quantization cycle."""
    if getattr(args, "repair_sketches", False):
        from superlocalmemory.cli.quantize_repair import cmd_repair_sketches

        cmd_repair_sketches(args)
        return
    from dataclasses import replace

    from superlocalmemory.core.admission import gate_cli_mutation
    from superlocalmemory.core.operation_request import OperationKind
    gate_cli_mutation(OperationKind.CONSOLIDATE)
    from superlocalmemory.core.config import SLMConfig
    from superlocalmemory.core.engine import MemoryEngine

    use_json = getattr(args, "json", False)
    dry_run = getattr(args, "dry_run", True)
    profile = getattr(args, "profile", "")

    try:
        config = SLMConfig.load()
        engine = MemoryEngine(_without_answer_check(config))
        engine.initialize()
        pid = profile or engine.profile_id

        from superlocalmemory.dynamics.eap_scheduler import EAPScheduler
        from superlocalmemory.math.ebbinghaus import EbbinghausCurve
        from superlocalmemory.math.polar_quant import PolarQuantEncoder
        from superlocalmemory.math.qjl import QJLEncoder
        from superlocalmemory.storage.quantized_store import (
            QuantizedEmbeddingStore,
        )

        ebbinghaus = EbbinghausCurve(config.forgetting)
        polar = PolarQuantEncoder(replace(config.quantization.polar,
                                          dimension=config.embedding.dimension))
        qjl = QJLEncoder(config.quantization.qjl)
        qstore = QuantizedEmbeddingStore(
            engine._db, polar, qjl, config.quantization,
        )
        scheduler = EAPScheduler(
            engine._db, ebbinghaus, qstore, config.quantization,
        )
        plan = scheduler.run_eap_cycle(pid, dry_run=True) if not dry_run else None
        if plan is not None:
            from superlocalmemory.cli.quantize_repair import print_plan

            print_plan(plan, file=sys.stderr if use_json else None)
            if plan.get("errors") or plan.get("repair_errors"):
                raise RuntimeError(
                    "Quantization preview failed; nothing was applied. Run slm doctor.")
        result = scheduler.run_eap_cycle(pid, dry_run=dry_run)
    except Exception as exc:
        if use_json:
            from superlocalmemory.cli.json_output import json_print
            json_print("quantize", error={"code": "EAP_ERROR", "message": str(exc)})
            sys.exit(1)
        raise

    if use_json:
        from superlocalmemory.cli.json_output import json_print
        json_print("quantize", data={"dry_run": dry_run, "plan": plan, **result},
                   next_actions=[
                       {"command": "slm quantize --execute --json", "description": "Apply changes"},
                       {"command": "slm status --json", "description": "Check status"},
                   ])
        return

    print(f"EAP quantization cycle (dry_run={dry_run})")
    print(f"  Total:       {result.get('total', 0)}")
    print(f"  Downgrades:  {result.get('downgrades', 0)}")
    print(f"  Upgrades:    {result.get('upgrades', 0)}")
    print(f"  Skipped:     {result.get('skipped', 0)}")
    print(f"  Errors:      {result.get('errors', 0)}")

    print(f"  QJL repair needed: {result.get('repair_needed', 0)}")
    print(f"  QJL repaired:      {result.get('repaired', 0)}")
    print(f"  QJL repair errors: {result.get('repair_errors', 0)}")
    print(f"  Need re-embedding: {result.get('unrecoverable', 0)}")


def cmd_consolidate(args: Namespace) -> None:
    """Run cognitive consolidation pipeline."""
    from superlocalmemory.core.admission import gate_cli_mutation
    from superlocalmemory.core.operation_request import OperationKind
    gate_cli_mutation(OperationKind.CONSOLIDATE)

    from superlocalmemory.core.config import SLMConfig
    from superlocalmemory.core.engine import MemoryEngine

    use_json = getattr(args, "json", False)
    cognitive = getattr(args, "cognitive", False)
    dry_run = getattr(args, "dry_run", False)
    profile = getattr(args, "profile", "")

    if not cognitive:
        if use_json:
            from superlocalmemory.cli.json_output import json_print
            json_print("consolidate", error={
                "code": "MISSING_FLAG",
                "message": "Use --cognitive to run CCQ pipeline",
            })
            sys.exit(1)
        print("Use --cognitive to run CCQ consolidation pipeline.")
        print("  slm consolidate --cognitive")
        return

    try:
        config = SLMConfig.load()
        engine = MemoryEngine(_without_answer_check(config))
        engine.initialize()
        pid = profile or engine.profile_id

        from superlocalmemory.encoding.cognitive_consolidator import (
            CognitiveConsolidator,
        )

        consolidator = CognitiveConsolidator(db=engine._db)
        result = consolidator.run_pipeline(pid, dry_run=dry_run)
    except Exception as exc:
        if use_json:
            from superlocalmemory.cli.json_output import json_print
            json_print("consolidate", error={
                "code": "CCQ_ERROR", "message": str(exc),
            })
            sys.exit(1)
        raise

    if use_json:
        from superlocalmemory.cli.json_output import json_print
        json_print("consolidate", data={
            "clusters_processed": result.clusters_processed,
            "blocks_created": result.blocks_created,
            "facts_archived": result.facts_archived,
            "compression_ratio": round(result.compression_ratio, 3),
        }, next_actions=[
            {"command": "slm list --json", "description": "List recent memories"},
            {"command": "slm status --json", "description": "Check status"},
        ])
        return

    print("CCQ Cognitive Consolidation")
    print(f"  Clusters processed: {result.clusters_processed}")
    print(f"  Blocks created:     {result.blocks_created}")
    print(f"  Facts archived:     {result.facts_archived}")
    print(f"  Compression ratio:  {result.compression_ratio:.3f}")


def cmd_soft_prompts(args: Namespace) -> None:
    """List active soft prompts (auto-learned user patterns)."""
    from superlocalmemory.core.config import SLMConfig
    from superlocalmemory.core.engine import MemoryEngine

    use_json = getattr(args, "json", False)
    profile = getattr(args, "profile", "")

    try:
        config = SLMConfig.load()
        engine = MemoryEngine(_without_answer_check(config))
        engine.initialize()
        pid = profile or engine.profile_id

        rows = engine._db.execute(
            "SELECT prompt_id, category, content, confidence, "
            "  effectiveness, token_count, version, created_at "
            "FROM soft_prompt_templates "
            "WHERE profile_id = ? AND active = 1 "
            "ORDER BY confidence DESC",
            (pid,),
        )
        prompts = []
        for row in rows:
            r = dict(row)
            prompts.append({
                "prompt_id": r["prompt_id"],
                "category": r["category"],
                "content": r["content"],
                "confidence": round(float(r["confidence"]), 3),
                "effectiveness": round(float(r["effectiveness"]), 3),
                "token_count": int(r["token_count"]),
                "version": int(r["version"]),
                "created_at": r["created_at"],
            })
    except Exception as exc:
        if use_json:
            from superlocalmemory.cli.json_output import json_print
            json_print("soft-prompts", error={
                "code": "QUERY_ERROR", "message": str(exc),
            })
            sys.exit(1)
        raise

    if use_json:
        from superlocalmemory.cli.json_output import json_print
        json_print("soft-prompts", data={
            "prompts": prompts, "count": len(prompts), "profile": pid,
        }, next_actions=[
            {"command": "slm status --json", "description": "Check status"},
        ])
        return

    if not prompts:
        print("No active soft prompts.")
        return

    print(f"Active soft prompts ({len(prompts)}):\n")
    for i, p in enumerate(prompts, 1):
        print(f"  {i}. [{p['category']}] (conf={p['confidence']:.2f})")
        content_preview = p["content"][:100]
        if len(p["content"]) > 100:
            content_preview += "..."
        print(f"     {content_preview}")


def cmd_reap(args: Namespace) -> None:
    """Find and kill orphaned SLM processes."""
    use_json = getattr(args, "json", False)
    dry_run = not getattr(args, "force", False)
    # V3.5.9: --all bypasses orphan detection and kills every slm mcp process
    # except the current one. Use after switching IDEs to clear stale sessions.
    use_force_all = getattr(args, "all", False)
    if use_force_all:
        dry_run = False  # --all always kills; --force is implied

    try:
        from superlocalmemory.infra.process_reaper import (
            ReaperConfig,
            cleanup_all_orphans,
        )

        config = ReaperConfig()
        result = cleanup_all_orphans(config, dry_run=dry_run, force=use_force_all)
    except Exception as exc:
        if use_json:
            from superlocalmemory.cli.json_output import json_print
            json_print("reap", error={
                "code": "REAP_ERROR", "message": str(exc),
            })
            sys.exit(1)
        raise

    if use_json:
        from superlocalmemory.cli.json_output import json_print
        json_print("reap", data={
            "dry_run": dry_run,
            "total_found": result.get("total_found", 0),
            "orphans_found": result.get("orphans_found", 0),
            "killed": result.get("killed", 0),
            "skipped": result.get("skipped", 0),
        }, next_actions=[
            {"command": "slm reap --force --json", "description": "Kill orphan processes"},
            {"command": "slm reap --all --json", "description": "Kill ALL slm mcp sessions (IDE switch)"},
            {"command": "slm status --json", "description": "Check status"},
        ])
        return

    total = result.get("total_found", 0)
    orphans = result.get("orphans_found", 0)
    killed = result.get("killed", 0)
    skipped = result.get("skipped", 0)

    if dry_run:
        print("Process reaper (dry run)")
    else:
        print("Process reaper")
    print(f"  Total SLM processes: {total}")
    print(f"  Orphans found:       {orphans}")
    print(f"  Killed:              {killed}")
    print(f"  Skipped:             {skipped}")
    if dry_run and orphans > 0:
        print("\n  Use --force to kill orphaned processes.")
        print("  Use --all to kill ALL slm mcp sessions (after IDE switch).")


#: 4.2.14: compiled for the dashboard and soft prompts, never put in a session:
#: "time_of_day: hour_21", "query_type: general" are telemetry, not memory.
#: ``project_context`` is not here for a session: it is compiled for one project at a time (4.2.42,
#: B11) and the stored block has no project to compare with the session's, so it is not shown.
_BLOCKS_NOT_FOR_SESSIONS = frozenset({"behavioral_patterns", "project_context"})


def _jev_session_order(args: Namespace, config: object, rows: list) -> list:
    """The session start's memories in Jev's order for this project, or unchanged."""
    import os

    from superlocalmemory.core.project_identity import session_context_query
    from superlocalmemory.core.session_jev import jev_order

    # The Claude and Codex hooks pass the project's folder name ("general" when
    # there is none); a real question has spaces and is used as it is.
    given = (getattr(args, "query", "") or "").strip()
    if not given or (" " not in given and given != "general"):
        query = session_context_query(given or os.environ.get("CLAUDE_PROJECT_DIR") or os.getcwd())
    elif given == "general":
        query = session_context_query(os.environ.get("CLAUDE_PROJECT_DIR") or os.getcwd())
    else:
        query = given
    return jev_order(query, rows, lambda row: row["content"], getattr(config, "retrieval", None))


def _core_block_rows(db_path: object, profile_id: str) -> list:
    """Core-memory blocks for context injection, minus any that quote a fact
    whose erasure has started (projection_tombstones), and (4.2.14) minus any
    still built from a captured prompt or a hook marker: a block compiled
    before 4.2.14 waits for its next daily recompile (core/block_sources)."""
    import json as _json

    from superlocalmemory.core.block_sources import not_sources
    from superlocalmemory.storage.erasure_visibility import aggregate_erasure_clause
    from superlocalmemory.storage.memory_write import memory_read

    with memory_read(db_path) as conn:
        rows = conn.execute(
            "SELECT block_type, content, source_fact_ids FROM core_memory_blocks "
            "WHERE profile_id = ?"
            + aggregate_erasure_clause(conn, "core_memory_blocks", column="source_fact_ids")
            + " ORDER BY block_type",
            (profile_id,),
        ).fetchall()
        kept = []
        for row in rows:
            try:
                ids = _json.loads(row["source_fact_ids"] or "[]")
            except (TypeError, ValueError):
                ids = []
            if not not_sources(conn, ids if isinstance(ids, list) else [], core=True):
                kept.append(row)
        return kept
