# Copyright (c) 2026 Varun Pratap Bhardwaj / Qualixar
# Licensed under AGPL-3.0-or-later - see LICENSE file
# Part of SuperLocalMemory V3 | https://qualixar.com | https://varunpratap.com

"""SuperLocalMemory V3 — CLI entry point.

Usage: slm <command> [options]

Part of Qualixar | Author: Varun Pratap Bhardwaj
"""

from __future__ import annotations

# CRITICAL: Set BEFORE any torch/transformers import to prevent Metal/MPS
# GPU memory reservation on Apple Silicon. Without this, macOS Activity
# Monitor shows 3-6 GB for what is actually a 40 MB process.
import os as _os

_os.environ.setdefault('PYTORCH_MPS_HIGH_WATERMARK_RATIO', '0.0')
_os.environ.setdefault('PYTORCH_MPS_MEM_LIMIT', '0')
_os.environ.setdefault('PYTORCH_ENABLE_MPS_FALLBACK', '1')
_os.environ.setdefault('TOKENIZERS_PARALLELISM', 'false')
_os.environ.setdefault('TORCH_DEVICE', 'cpu')

import argparse
import contextlib
import sys

from superlocalmemory.cli.json_mode import add_json_flag
from superlocalmemory.core.config import (
    CANONICAL_LIST_LIMIT,
    CANONICAL_RECALL_LIMIT,
)

_HELP_EPILOG = """\
operating modes:
  Mode A  Local Guardian — No model-provider call in the core memory path.
          Optional integrations, backup, and downloads have separate network
          behavior; assess the complete deployment for privacy requirements.

  Mode B  Smart Local — Uses a model running on this machine for summarization
          and enrichment: Ollama by default, but any local OpenAI-compatible
          server works. The configured endpoint and enabled integrations
          determine the data path. Requires: a local model server running
          with a model pulled.

  Mode C  Full Power — Uses your own endpoint, or a cloud provider (OpenAI,
          Anthropic, etc.), for provider-assisted enrichment and retrieval
          behavior. A key is required for a cloud provider, but not for a
          keyless custom endpoint.

quick start:
  slm setup                   Interactive first-time setup
  slm remember "some fact"    Store a memory
  slm recall "search query"   Semantic search across memories
  slm list -n 20              Show 20 most recent memories
  slm dashboard               Open web dashboard on the configured daemon port

ide integration:
  slm mcp                     Start MCP server (used by IDEs)
  slm connect                 Auto-configure all detected IDEs
  slm connect cursor           Configure a specific IDE

examples:
  slm remember "Project X uses PostgreSQL 16" --tags "project-x,db"
  slm recall "which database does project X use"
  slm list -n 50
  slm mode a                  Switch to zero-LLM mode
  slm trace "auth flow"       Recall with per-channel score breakdown
  slm health                  Check math layer status
  slm dashboard --port 9000   Dashboard on custom port
  slm recall "query" --json   Agent-native JSON output (for scripts, CI/CD)

json for agents (every command):
  slm --json <command> ...    Same as --json on the command; SLM_JSON=1 does it too
  slm help --json             The whole command tree: paths, options, types, defaults
  stdout holds one JSON object ({"success", "command", "version", "data"|"error"});
  exit 0 success, 1 failed, 2 bad usage. Nothing prompts: a question becomes
  error.code confirmation_required (names the flag) or input_required.
  SLM_JSON does not apply to `slm mcp`, `slm session`, `slm session-context` or `slm hook`
  (their output is a protocol or a hook's control channel); pass --json to them explicitly.

documentation:
  Website:    https://superlocalmemory.com
  GitHub:     https://github.com/qualixar/superlocalmemory
  Paper:      https://arxiv.org/abs/2608.08253
"""


_NO_DAEMON_COMMANDS = {
    "setup", "mode", "provider", "connect", "upgrade-hosts", "migrate", "mcp", "tools", "warmup", "hooks", "codex",
    # `slm tool` starts the daemon itself, only for a call (list/describe never need it).
    "tool",
    "flags", "measurement", "cues",
    "config", "evolve", "db",
    # v3.4.22 escape hatches — never auto-start the daemon on these.
    "disable", "enable", "clear-cache", "reconfigure", "benchmark",
    "rotate-token", "token",
    # 4.1.20: remote access settings, keys and certificates are files only.
    "remote",
    "evidence",
    # v4.0.2 receipt summary is a direct read-only learning.db query.
    "brain",
    "diagnostics",
    # Doctor must observe a stopped/crashed daemon without recovering it first.
    "doctor",
    # LLD-06 — agents launched through wrap start the daemon on demand.
    "wrap",
    # V3.6 Optimize commands that are config read/write only.
    "optimize", "cache", "compress", "help-optimize",
    # Bounded loops use an in-process engine store, not the daemon.
    "loop",
    # v3.8.2 super-help is pure text — never touch the daemon.
    "help",
    # Lifecycle orchestration must run before any global auto-start hook.
    "serve", "restart",
    # V4.0.6: GDPR CLI accesses the DB directly; no daemon required.
    "gdpr",
    # V4.0.7: summaries read memory.db directly and are extractive by default,
    # so they need neither the daemon nor a language model.
    "summary",
    # 4.1.19: backup encryption reads the credential store and files only.
    "backup",
    # 4.1.22: `slm models` is a read-only catalogue + Ollama /api/tags report.
    "models",
    # Images & documents: the daemon runs the install; these only ask it, and say
    # so when it is down instead of starting one.
    "media", "features",
}


def _add_tag_args(parser: argparse.ArgumentParser) -> None:
    """``--tag`` (repeatable) and ``--tags-match`` for recall and list (4.1.22)."""
    parser.add_argument("--tag", dest="tags", action="append", default=None,
                        metavar="LABEL",
                        help="Only memories saved with this tag. Repeat for more tags; "
                             "case and spacing do not matter.")
    parser.add_argument("--tags-match", dest="tags_match", choices=("all", "any"),
                        default="all",
                        help="With several --tag: 'all' (default) needs every tag, "
                             "'any' needs at least one.")


def _command_requires_daemon(args: argparse.Namespace) -> bool:
    """Return whether global dispatch should ensure the daemon first.

    All ``serve`` actions and ``restart`` own daemon inspection or mutation;
    global dispatch must not race or duplicate those handlers.
    """
    if args.command in _NO_DAEMON_COMMANDS:
        return False
    # `slm dashboard --json` reports where the dashboard is and whether it is up;
    # it starts nothing.
    if args.command == "dashboard" and getattr(args, "json", False):
        return False
    return True


def build_parser(_ver: str | None = None) -> argparse.ArgumentParser:
    """Build the full ``slm`` argument parser (no side effects).

    Importable so tests and ``slm help --json`` can walk the command tree.
    """
    if _ver is None:
        from superlocalmemory.cli.json_output import _get_version
        _ver = _get_version()
    parser = argparse.ArgumentParser(
        prog="slm",
        description=f"SuperLocalMemory V4 ({_ver}) — AI agent memory with mathematical foundations",
        epilog=_HELP_EPILOG,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "-v", "--version", action="version", version=f"superlocalmemory {_ver}",
    )
    sub = parser.add_subparsers(dest="command", title="commands")

    # -- Setup & Config ------------------------------------------------
    init_p = sub.add_parser("init", help="One-command setup: mode + hooks + IDE + warmup")
    init_p.add_argument(
        "--force", action="store_true", help="Re-run full setup even if already configured",
    )
    init_p.add_argument(
        "--gate", action="store_true",
        help="Enable PreToolUse gate (experimental — blocks tools until session_init)",
    )
    # non-interactive auto setup (pip post-install, CI, scripts).
    init_p.add_argument(
        "--auto", action="store_true",
        help="Non-interactive setup: mode A + hooks (no TTY required, for CI/scripts)",
    )
    add_json_flag(init_p, "Output structured JSON; needs --auto (JSON never runs the wizard)")

    setup_p = sub.add_parser("setup", help="Interactive first-time setup wizard")
    setup_p.add_argument(
        "--auto", action="store_true",
        help="Non-interactive mode: use defaults (for CI/scripts)",
    )
    setup_p.add_argument(
        "--no-laya", action="store_true",
        help="Don't install the local answer check (installed by default on Apple Silicon)",
    )
    add_json_flag(setup_p, "Output structured JSON; needs --auto (JSON never runs the wizard)")

    mode_p = sub.add_parser("mode", help="Get or set operating mode (a/b/c)")
    mode_p.add_argument(
        "value", nargs="?", choices=["a", "b", "c", "A", "B", "C"], help="Mode to set",
    )
    mode_p.add_argument("--json", action="store_true", help="Output structured JSON (agent-native)")

    provider_p = sub.add_parser("provider", help="Get or set LLM provider for Mode B/C")
    provider_p.add_argument(
        "action", nargs="?", choices=["set"], help="Action",
    )
    provider_p.add_argument(
        "provider", nargs="?",
        choices=["openai", "anthropic", "azure", "ollama", "openrouter", "custom"],
        help=(
            "Provider to configure; omit to use the interactive selector. "
            "'custom' points at your own OpenAI-compatible endpoint "
            "(llama.cpp, vLLM, LM Studio, …) — no key required."
        ),
    )
    provider_p.add_argument(
        "--endpoint", metavar="URL", default=None,
        help="Endpoint URL for provider=custom (e.g. http://192.168.1.50:8041/v1)",
    )
    provider_p.add_argument(
        "--key", dest="api_key", metavar="KEY", default=None,
        help="API key for provider=custom; omit for a keyless local server",
    )
    provider_p.add_argument(
        "--model", metavar="NAME", default=None,
        help="Model name for provider=custom",
    )
    provider_p.add_argument(
        "--mode", choices=["b", "c"], default=None,
        help=(
            "Target mode for provider=custom: 'b' (a local model on this "
            "machine) or 'c' (your own endpoint). Default: c"
        ),
    )
    add_json_flag(
        provider_p,
        "Output structured JSON; `set` needs the provider (and --key/--model "
        "when it would ask): input_required otherwise",
    )

    connect_p = sub.add_parser("connect", help="Auto-configure a supported IDE integration")
    connect_p.add_argument("ide", nargs="?", help="Specific IDE to configure (e.g. cursor, codex, continue)")
    connect_p.add_argument(
        "--list", action="store_true", help="List all supported IDEs",
    )
    connect_p.add_argument("--json", action="store_true", help="Output structured JSON (agent-native)")
    # declare missing flags so cmd_connect can read them without getattr fallback
    connect_p.add_argument(
        "--here", action="store_true", default=False,
        help="Write config relative to current working directory (project scope)",
    )
    connect_p.add_argument(
        "--cross-platform", action="store_true", dest="cross_platform", default=False,
        help="Use LLD-05 cross-platform adapter orchestrator",
    )
    connect_p.add_argument(
        "--disable", metavar="ADAPTER", default=None,
        help="Disable a specific cross-platform adapter by name",
    )
    connect_p.add_argument(
        "--profile", metavar="PROFILE", default=None,
        help="Inject SLM_MCP_PROFILE env var into the MCP server block (named profile selection)",
    )
    connect_p.add_argument(
        "--dry-run", action="store_true", dest="dry_run", default=False,
        help="Show what would be written without making changes",
    )
    # Workstream C — transport flexibility (3.8.4)
    connect_p.add_argument(
        "--transport",
        choices=["stdio", "http", "http-mcp-remote"],
        default="stdio",
        dest="transport",
        help=(
            "MCP transport to write into the IDE config. "
            "stdio (default, zero regression) | "
            "http (native Streamable-HTTP, requires SLM daemon) | "
            "http-mcp-remote (stdio bridge via mcp-remote for stdio-only clients)"
        ),
    )
    connect_p.add_argument(
        "--port",
        type=int,
        default=None,
        dest="daemon_port",
        help="SLM daemon port for http/http-mcp-remote transport (default: configured instance)",
    )
    connect_p.add_argument(
        "--verify",
        action="store_true",
        default=False,
        dest="verify",
        help=(
            "After writing the config, probe the daemon health endpoint to confirm "
            "the transport is reachable (only meaningful for --transport http)"
        ),
    )

    upgrade_p = sub.add_parser(
        "upgrade-hosts",
        help="Preview or explicitly refresh installed SLM host integrations",
    )
    upgrade_p.add_argument(
        "--host", action="append", dest="hosts", default=[],
        help="Explicit host to refresh (repeatable; for example: codex, cursor)",
    )
    upgrade_p.add_argument(
        "--all-detected", action="store_true", default=False,
        help="Target only hosts that already contain an SLM integration",
    )
    upgrade_p.add_argument(
        "--apply", action="store_true", default=False,
        help="Apply the previewed changes; default is read-only preview",
    )
    add_json_flag(upgrade_p, "Output structured JSON (the preview or the result)")

    migrate_p = sub.add_parser("migrate", help="Migrate data from V2 to V3 schema")
    migrate_p.add_argument(
        "--rollback", action="store_true", help="Rollback migration",
    )
    migrate_p.add_argument(
        "--yes", action="store_true", help="Migrate without asking (required with --json)",
    )
    add_json_flag(
        migrate_p,
        "Output structured JSON; without --yes the answer is "
        "confirmation_required",
    )

    # LLD-06 §7.2 — `slm db migrate` wraps LLD-07's additive schema migrations.
    db_p = sub.add_parser("db", help="Database maintenance commands (v3.4.22)")
    db_sub = db_p.add_subparsers(dest="db_command", title="db subcommands")
    db_mig_p = db_sub.add_parser(
        "migrate",
        help="Apply additive schema migrations (LLD-07)",
    )
    db_mig_p.add_argument(
        "--status", action="store_true",
        help="Print migration status from migration_log; no writes",
    )
    db_mig_p.add_argument(
        "--dry-run", action="store_true",
        help="Report what would change without applying",
    )
    add_json_flag(
        db_mig_p,
        "Output structured JSON (per-migration status, or "
        "applied/skipped/failed)",
    )
    db_scale_p = db_sub.add_parser(
        "scale",
        help="Safely stage and promote optional CozoDB/LanceDB projections",
    )
    db_scale_p.add_argument(
        "scale_action",
        choices=("status", "adopt", "prepare", "verify", "promote", "rollback"),
        help=("Lifecycle action. Adopt confirms a detected legacy projection; "
              "prepare and verify never mutate active paths."),
    )
    db_scale_p.add_argument("--stage-id", help="Stage identifier required by verify/promote")
    db_scale_p.add_argument("--backup-id", help="Backup identifier required by rollback")
    add_json_flag(db_scale_p, "Output structured JSON")

    db_regraph_p = db_sub.add_parser(
        "regraph",
        help="Re-derive the graph copy of your memories from the store",
    )
    db_regraph_p.add_argument(
        "--check", action="store_true",
        help="Report how far the graph copy has drifted; change nothing",
    )
    db_regraph_p.add_argument(
        "--profile", default="",
        help="Workspace to re-derive. Default: all of them",
    )
    add_json_flag(db_regraph_p, "Output structured JSON (the report is wrapped in the envelope)")
    from superlocalmemory.cli.fidelity_cmd import register_db_fidelity_parser
    register_db_fidelity_parser(db_sub)  # 4.1.22: facts that changed their memory
    from superlocalmemory.cli.integrity_cmd import register_db_integrity_parsers
    register_db_integrity_parsers(db_sub)  # 4.1.22: store health and receipted repair

    db_reembed_p = db_sub.add_parser(
        "reembed",
        help="Backfill NULL embeddings (facts never embedded)",
    )
    db_reembed_p.add_argument(
        "--missing-only",
        action="store_true",
        default=True,
        dest="missing_only",
        help="Only embed facts with NULL embedding (default and only mode)",
    )
    db_reembed_p.add_argument(
        "--all-profiles",
        action="store_true",
        default=False,
        dest="all_profiles",
        help="Process all profiles (default: active profile only)",
    )
    db_reembed_p.add_argument(
        "--limit",
        type=int,
        default=None,
        metavar="N",
        help="Maximum facts to embed per run (default: no limit)",
    )
    db_reembed_p.add_argument(
        "--json",
        action="store_true",
        help="Output structured JSON",
    )

    db_compact_p = db_sub.add_parser(
        "compact",
        help="Drop old LanceDB vector-store versions",
    )
    db_compact_p.add_argument(
        "--offline",
        action="store_true",
        help="Daemon must be stopped. Allows delete_unverified. Use for a leaked store.",
    )
    add_json_flag(db_compact_p, "Output structured JSON")
    db_points_p = db_sub.add_parser(
        "restore-points", help="List the copies of your memories you can go back to",
    )
    db_points_p.add_argument("--json", action="store_true", help="Output JSON")
    db_restore_p = db_sub.add_parser(
        "restore", help="Go back to a restore point (applied when SLM next starts)",
    )
    db_restore_p.add_argument("point_id", nargs="?", default=None,
                              help="Restore point id from `slm db restore-points`")
    db_restore_p.add_argument("--yes", action="store_true", help="Confirm without asking")
    db_restore_p.add_argument("--cancel", action="store_true",
                              help="Cancel a restore that has not run yet")
    db_restore_p.add_argument("--no-reimport", dest="no_reimport", action="store_true",
                              help="Do not re-add memories saved after the restore point")
    db_restore_p.add_argument("--json", action="store_true", help="Output JSON")
    db_downgrade_p = db_sub.add_parser(
        "prepare-downgrade",
        help="Get your memories ready to run on the previous SLM version",
    )
    db_downgrade_p.add_argument("--yes", action="store_true", help="Confirm without asking")
    db_downgrade_p.add_argument("--cancel", action="store_true",
                                help="Cancel a prepared downgrade")
    db_downgrade_p.add_argument("--json", action="store_true", help="Output JSON")
    db_size_p = db_sub.add_parser(
        "size", help="Where the space in your memory store goes, table by table, and what is growing",
    )
    db_size_p.add_argument("--json", action="store_true", help="Output JSON")
    db_vacuum_p = db_sub.add_parser(
        "vacuum",
        help="Rewrite the memory store once so unused space is returned (SLM must be stopped)",
    )
    db_vacuum_p.add_argument("--yes", action="store_true", help="Confirm without asking")
    db_vacuum_p.add_argument("--json", action="store_true", help="Output JSON")
    db_prune_lin_p = db_sub.add_parser(
        "prune-lineage",
        help="Remove provenance rows that are worked out on demand (kept in full at diagnostics.level=full)",
    )
    db_prune_lin_p.add_argument("--dry-run", action="store_true", help="Count only, change nothing")
    db_prune_lin_p.add_argument("--yes", action="store_true", help="Confirm without asking")
    db_prune_lin_p.add_argument("--json", action="store_true", help="Output JSON")
    db_backfill_lin_p = db_sub.add_parser(
        "backfill-lineage",
        help="Write back the provenance rows prune-lineage removed (run before going back a version)",
    )
    db_backfill_lin_p.add_argument("--json", action="store_true", help="Output JSON")
    db_restore_vec_p = db_sub.add_parser(
        "restore-inline-vectors",
        help="Put every memory's vectors back where the previous SLM version reads them "
             "(needed once before `prepare-downgrade`)",
    )
    db_restore_vec_p.add_argument("--yes", action="store_true", help="Confirm without asking")
    db_restore_vec_p.add_argument("--json", action="store_true", help="Output JSON")

    # -- Mesh inspection (v3.7.9, M-03) --------------------------------
    mesh_p = sub.add_parser("mesh", help="Inspect the local agent mesh (status/peers)")
    mesh_p.add_argument(
        "mesh_action",
        choices=("status", "peers"),
        help="status: broker health + stats; peers: active peer sessions",
    )
    add_json_flag(mesh_p, "Output structured JSON (the broker's own answer under data)")

    # -- Memory Operations ---------------------------------------------
    remember_p = sub.add_parser("remember", help="Store a memory (extracts facts, builds graph)")
    remember_p.add_argument("content", help="Content to remember")
    remember_p.add_argument("--tags", default="", help="Comma-separated tags")
    remember_p.add_argument(
        "--speaker", default="",
        help='Who "I" means in the text (default: you). E.g. --speaker Ava for an agent\'s words',
    )
    remember_p.add_argument(
        "--kind", default="",
        help="What sort of memory this is: rule, decision, status, procedure, "
             "prospective (plan/to-do), opinion, correction, episodic or semantic. "
             "Rules and decisions saved this way load at the start of later sessions.",
    )
    remember_p.add_argument(
        "--project", default="",
        help="The project this memory belongs to (saved in its metadata, as the session start reads it).",
    )
    remember_p.add_argument(
        "--replaces", default=None,
        help="Id of an earlier memory this one replaces (a fact_id or memory_id "
             "from remember or recall). The old one stops being returned; undo "
             "with review_correction.",
    )
    remember_p.add_argument(
        "--slot", default=None,
        help="The one thing this memory states the current value of, as "
             "subject/relation or subject/relation/qualifier (e.g. 'SLM/release cadence')",
    )
    remember_p.add_argument(
        "--source-file", dest="source_file", default=None,
        help="The file this memory was learned from; recall then says when that file "
             "changed or went missing, so the memory is checked again",
    )
    remember_p.add_argument(
        "--cue", dest="cues", action="append", default=None, metavar="KIND:PATTERN",
        help="Bring this memory back at the right step; repeatable. Kinds: path "
             "(path:src/**/schema.py), tool (tool:Bash:git push), error "
             "(error:database is locked), repo (repo:superlocalmemory), date "
             "(date:2026-11-20). Shown when the delivery.cues setting is on.",
    )
    remember_p.add_argument(
        "--slot-value", dest="slot_value", default=None,
        help="That value in a few words (e.g. 'monthly'). The same value later is a "
             "restatement; a different one is checked before the older memory is retired.",
    )
    remember_p.add_argument("--json", action="store_true", help="Output structured JSON (agent-native)")
    remember_p.add_argument(
        "--sync", dest="sync_mode", action="store_true",
        help="Wait for completion (default: async background processing)",
    )
    remember_p.add_argument(
        "--scope", default=None, choices=("personal", "shared", "global"),
        help="Memory scope: personal, shared, or global. Unset uses the "
             "configured default_scope (personal). Shared memory is opt-in.",
    )
    remember_p.add_argument(
        "--shared-with", default=None,
        help="Comma-separated profile IDs for shared scope",
    )

    # v3.6.12 (parity-3): `search` is an alias of `recall` so the CLI has the
    # same search verb the MCP exposes (handlers dict maps both to cmd_recall).
    recall_p = sub.add_parser("recall", aliases=["search"], help="Multi-channel memory retrieval")
    recall_p.add_argument("query", help="Search query")
    recall_p.add_argument(
        "--limit", type=int, default=CANONICAL_RECALL_LIMIT,
        help=f"Max results (default {CANONICAL_RECALL_LIMIT})",
    )
    recall_p.add_argument("--json", action="store_true", help="Output structured JSON (agent-native)")
    recall_p.add_argument(
        "--window", default="",
        help="Restrict results to an event-time range: a relative span "
             "(24h, 7d, 30d, 1y) or an explicit range (2026-07-01..2026-07-31). "
             "Default: no time filter.",
    )
    recall_p.add_argument("--project", default="",
                          help="Only memories saved under this project (a name or a path). "
                               "If none of the memories found were, the results are not "
                               "narrowed and recall says so.")
    recall_p.add_argument("--project-strict", dest="project_strict", action="store_true",
                          help="With --project: only that project's memories, even if none.")
    recall_p.add_argument("--prefer-project", dest="prefer_project", default="",
                          help="Rank memories saved under this project above others of "
                               "similar relevance; removes nothing.")
    recall_p.add_argument("--saved-by", dest="saved_by", default="",
                          help="Only memories saved by this agent (e.g. claude-desktop).")
    recall_p.add_argument("--about", default="",
                          help="Only memories that mention this name (a person, project or tool).")
    recall_p.add_argument("--kind", default="",
                          help="Only memories of this kind (e.g. decision, rule, status). "
                               "See 'slm remember --help' for the full list.")
    _add_tag_args(recall_p)
    recall_p.add_argument(
        "--as-of", dest="as_of", default="",
        help="Point-in-time recall: an ISO-8601 timestamp "
             "(2026-01-01T00:00:00+00:00) that pins retrieval to a temporal "
             "snapshot. Default: current-state recall.",
    )
    recall_p.add_argument(
        "--known-as-of", dest="known_as_of", default="",
        help="Strict transaction-time boundary: return only facts SLM knew by this ISO-8601 time.",
    )
    recall_p.add_argument(
        "--valid-at", dest="valid_at", default="",
        help="Strict event-time boundary: return only facts valid at this ISO-8601 time.",
    )
    recall_p.add_argument(
        "--depth", type=int, choices=(0, 1, 2), default=1,
        help="0 glance (ids and one-line previews), 1 recall (full facts, default), "
             "2 context (+ source memory, same-session neighbours, facts about the same "
             "entities, the correction that replaced it).",
    )
    recall_p.add_argument(
        "--max-tokens", dest="max_tokens", type=int, default=0,
        help="Cap the returned results at this many (estimated) tokens; never exceeded.",
    )
    recall_p.add_argument(
        "--show-weak", dest="show_weak", action="store_true",
        help="When nothing in memory supports the question, show the closest weak "
             "matches (labelled [weak]) instead of nothing.",
    )
    recall_p.add_argument(
        "--include-unknown", action="store_true",
        help="Include pre-4.0.2 facts with unknown temporal provenance in strict time-travel.",
    )
    recall_p.add_argument(
        "--fast", action="store_true",
        help="Force-skip the internal agentic verification round (all six retrieval "
             "channels + reranker still run). This is already the default (client-driven "
             "agentic): SLM returns fast local results + confidence signals and lets the "
             "calling LLM re-query on low confidence. Pass --fast to guarantee the fast "
             "path even where the server is configured for internal agentic.",
    )
    # v3.6.15: shared memory is opt-in. Unset (None) → resolve the configured
    # default (recall_include_global/shared, both False by default). Explicit
    # flags override per-call. default=None on BOTH members of each pair so the
    # store_false's implicit default=True can't sneak back in.
    recall_p.add_argument(
        "--include-global", dest="include_global", action="store_true", default=None,
        help="Include global-scope facts in retrieval (opt-in; default off)",
    )
    recall_p.add_argument(
        "--no-global", dest="include_global", action="store_false", default=None,
        help="Exclude global-scope facts from retrieval",
    )
    recall_p.add_argument(
        "--include-shared", dest="include_shared", action="store_true", default=None,
        help="Include facts shared with this profile (opt-in; default off)",
    )
    recall_p.add_argument(
        "--no-shared", dest="include_shared", action="store_false", default=None,
        help="Exclude shared-scope facts from retrieval",
    )
    # v3.8.2 client-driven agentic: agents parsing --json should ACT on the
    # confidence signals rather than expect a server-side LLM to reformulate.
    recall_p.epilog = (
        "AGENT GUIDANCE (--json): recall returns fast local results plus "
        "confidence signals. If 'no_confident_match' is true or "
        "'answer_confidence' is low, rewrite the query into 1-3 more specific "
        "sub-queries and call recall again before concluding nothing was found. "
        "Confident match -> use it directly."
    )

    forget_p = sub.add_parser("forget", help="Delete memories matching a query (fuzzy)")
    forget_p.add_argument("query", nargs="?", default=None,
                          help="Query to match for deletion. Optional with --dry-run (previews all memories).")
    forget_p.add_argument("--dry-run", action="store_true", default=False,
                          help="Preview matches without deleting. With no query, previews every memory.")
    forget_p.add_argument("--yes", "-y", action="store_true", help="Skip confirmation prompt")
    forget_p.add_argument("--json", action="store_true", help="Output structured JSON (agent-native)")

    delete_p = sub.add_parser("delete", help="Delete a specific memory by ID (precise)")
    delete_p.add_argument("fact_id", help="Exact fact ID to delete")
    delete_p.add_argument("--yes", "-y", action="store_true", help="Skip confirmation")
    delete_p.add_argument(
        "--profile", default="", metavar="PROFILE",
        help="Profile the memory lives in (default: the active one). "
             "The active profile is not switched.",
    )
    delete_p.add_argument("--json", action="store_true", help="Output structured JSON (agent-native)")

    update_p = sub.add_parser("update", help="Edit the content of a specific memory by ID")
    update_p.add_argument("fact_id", help="Exact fact ID to update")
    update_p.add_argument("content", help="New content for the memory")
    update_p.add_argument("--json", action="store_true", help="Output structured JSON (agent-native)")

    correction_p = sub.add_parser(
        "review-correction", help="Apply, reject, or roll back a reviewed correction case"
    )
    correction_p.add_argument("case_id", help="Correction case ID returned by slm update")
    correction_p.add_argument("action", choices=("apply", "reject", "rollback"))
    correction_p.add_argument("expected_version", type=int, help="Current case version (CAS guard)")
    correction_p.add_argument(
        "--event-valid-until",
        help="Optional reviewer-approved RFC3339 event-time boundary (apply only)",
    )
    correction_p.add_argument("--json", action="store_true", help="Output structured JSON (agent-native)")

    _list_help = ("List recent memories, newest first, with each one's kind and the "
                  "ID that slm update and slm delete take")
    list_p = sub.add_parser("list", help=_list_help, description=_list_help)
    list_p.add_argument(
        "--limit", "-n", type=int, default=CANONICAL_LIST_LIMIT,
        help=f"Number of entries (default {CANONICAL_LIST_LIMIT})",
    )
    list_p.add_argument("--kind", default="",
                       help="Only memories of this kind (e.g. decision, rule, status).")
    _add_tag_args(list_p)
    list_p.add_argument("--json", action="store_true", help="Output structured JSON (agent-native)")

    # -- Diagnostics ---------------------------------------------------
    status_p = sub.add_parser("status", help="System status (mode, profile, DB size)")
    status_p.add_argument("--json", action="store_true", help="Output structured JSON (agent-native)")
    status_p.add_argument(
        "--verbose", "-v", action="store_true",
        help="Show extended status: migration log, daemon port, disabled marker, last version",
    )

    health_p = sub.add_parser("health", help="Math layer health (scoring, consistency, and lifecycle layers)")
    health_p.add_argument("--json", action="store_true", help="Output structured JSON (agent-native)")
    health_p.add_argument(
        "--memory", action="store_true",
        help="What memory did for you: deliveries, use rates and randomised effects with "
             "intervals, judge certificates and second opinions (read-only)")
    health_p.add_argument("--db", help="With --memory: read this store file (e.g. a copy)")
    health_p.add_argument("--profile", help="With --memory: the profile to report")

    models_p = sub.add_parser(
        "models", help="Installed Ollama models + recommendations, and the hosted catalogue",
    )
    models_p.add_argument("--json", action="store_true", help="Output structured JSON (agent-native)")

    trace_p = sub.add_parser("trace", help="Recall with per-channel score breakdown")
    trace_p.add_argument("query", help="Search query")
    trace_p.add_argument("--limit", type=int, default=10, help="Max results (default 10)")
    trace_p.add_argument("--json", action="store_true", help="Output structured JSON (agent-native)")

    # -- Diagnostics (continued) ----------------------------------------
    doctor_p = sub.add_parser(
        "doctor", help="Pre-flight check: deps, embedding worker, connectivity",
        description="Check dependencies, configuration and daemon health. "
        "Exit codes: 0 for passes or warnings only; 1 if any check fails.",
    )
    doctor_p.add_argument("--json", action="store_true", help="Output structured JSON (agent-native)")
    doctor_p.add_argument(
        "--quick", action="store_true",
        help="Run fast checks, including daemon health; skip embedding worker and Ollama probes",
    )
    doctor_p.add_argument(
        "--deep", action="store_true",
        help="Read every database page (PRAGMA integrity_check) instead of the "
             "structural check; slow on a large store",
    )
    doctor_p.add_argument(
        "--fix", action="store_true",
        help="Auto-repair fixable components (re-download missing models, "
             "install sqlite-vec) before checking, then report",
    )
    doctor_p.add_argument(
        "--refile-hidden", action="store_true",
        help="Show the memories hidden even though they are scored to keep "
             "(dry run); with --yes, re-file exactly those",
    )
    doctor_p.add_argument(
        "--yes", action="store_true",
        help="Apply --refile-hidden instead of only showing what it would do",
    )
    doctor_p.add_argument(
        "--truth", action="store_true",
        help="Check the truth layer's invariants (slots, disputes, validity) read-only; "
             "use --db to point it at a copy of the store",
    )
    doctor_p.add_argument("--db", default=None, help="Store file for --truth (default: yours)")
    doctor_p.add_argument(
        "--signatures-all", action="store_true",
        help="With --truth: verify every signed memory, not a sample of 500",
    )

    repair_speaker_p = sub.add_parser(
        "repair-speaker",
        help="Re-derive facts where an agent's own \"I\" was saved as the user (dry run; --yes applies)",
    )
    repair_speaker_p.add_argument("--yes", action="store_true", help="Apply the repair")
    repair_speaker_p.add_argument("--json", action="store_true", help="JSON output")

    # v3.8.2 super-help — grouped overview of every command + focused topics.
    help_p = sub.add_parser(
        "help",
        help="Grouped overview of all commands + topics (modes, config, self-heal)",
    )
    help_p.add_argument(
        "topic", nargs="?",
        help="Optional topic: modes | config | self-heal",
    )
    add_json_flag(
        help_p,
        "The whole command tree as JSON: every command path, its summary, and "
        "its options with type, required and default",
    )

    # LLD-06 §6.6 — `slm wrap <agent> [args...]` activates the Optimize
    # proxy for a specific agent. Supported agents: claude, claude-settings,
    # codex, aider, cline, generic, etc. See optimize.adapters._agent_registry.
    wrap_p = sub.add_parser(
        "wrap",
        help="Activate Optimize proxy for a specific agent (claude, codex, aider, ...)",
    )
    wrap_p.add_argument(
        "--list", action="store_true",
        help="List all registered agents and their mechanisms",
    )
    wrap_p.add_argument(
        "--persistent", action="store_true",
        help="Persist env vars to the agent's config file (~/.claude/settings.json) instead of launching",
    )
    wrap_p.add_argument(
        "--dry-run", action="store_true",
        help="Print the action that would be taken without executing it",
    )
    add_json_flag(
        wrap_p,
        "Output structured JSON (put it before the agent). Lists agents with "
        "--list; otherwise reports the planned action and never launches the "
        "agent",
    )
    wrap_p.add_argument("agent", nargs="?", default=None, help="Agent key (run `slm wrap --list` to see all)")
    wrap_p.add_argument("agent_args", nargs=argparse.REMAINDER, help="Args passed to the agent binary")

    # -- Services ------------------------------------------------------
    mcp_p = sub.add_parser("mcp", help="Start MCP server (stdio transport for IDE integration)")
    add_json_flag(
        mcp_p,
        "Do not start the server: print how to connect (stdio command, HTTP "
        "URL, daemon state) as JSON and exit 0. SLM_JSON does not apply to mcp",
    )
    tools_p = sub.add_parser(
        "tools", help="Show or choose how many MCP tools every connected app sees")
    tools_p.add_argument("action", nargs="?", choices=["set"], default=None)
    tools_p.add_argument("name", nargs="?", default=None,
                         help="core, code, full (default), power, mesh, whole, or default")
    tools_p.add_argument("--json", action="store_true", help="Output structured JSON")
    from superlocalmemory.cli.tool_cmd import add_tool_parser
    add_tool_parser(sub)  # `slm tool list|describe|NAME`: every MCP tool from a shell
    flags_p = sub.add_parser(
        "flags", help="Show or set the 4.2.30 subsystem flags and the kill switch")
    flags_sub = flags_p.add_subparsers(dest="action")
    flags_set = flags_sub.add_parser("set", help="Set one flag: on, shadow or off")
    flags_set.add_argument("flag")
    flags_set.add_argument("value", choices=["on", "shadow", "off"])
    flags_kill = flags_sub.add_parser(
        "kill", help="on: every 4.2.30 subsystem off at once; off: back to the flags")
    flags_kill.add_argument("value", choices=["on", "off"])
    flags_back = flags_sub.add_parser(
        "rollback-retirements",
        help="Bring back memories 4.2.30 retired (says how many first; the kill switch "
             "does not undo retirements)")
    flags_back.add_argument("--dry-run", action="store_true",
                            help="Only say how many would come back")
    flags_back.add_argument("--profile", default="", help="Profile (default: the active one)")
    flags_back.add_argument("--db", default=None, help="Store file (default: yours)")
    for _fp in (flags_set, flags_kill, flags_back):
        add_json_flag(_fp, "Output structured JSON (same as `slm flags --json ...`)", inherit=True)
    flags_p.add_argument("--json", action="store_true", help="Output structured JSON")
    warmup_p = sub.add_parser(
        "warmup",
        help="Load the embedding model (~500MB download the first time) and "
             "confirm recall is ready; exits non-zero if it is not")
    warmup_p.add_argument(
        "--timeout", type=float, default=None, metavar="SECONDS",
        help="How long to wait for a starting daemon to become ready "
             "(default 120; 0 checks once without waiting)")
    add_json_flag(
        warmup_p,
        "One JSON object with ready, after the same wait; exit 1 when not ready",
    )

    dashboard_p = sub.add_parser("dashboard", help="Open web dashboard")
    dashboard_p.add_argument(
        "--port", type=int, default=None, help="Port (default: configured instance)",
    )
    add_json_flag(
        dashboard_p,
        "Print the URL, port and daemon state as JSON; starts nothing and opens"
        " no browser",
    )

    # V3.3.21: Daemon serve mode
    serve_p = sub.add_parser("serve", help="Start/stop daemon for instant CLI response (~600MB RAM)")
    serve_p.add_argument(
        "action", nargs="?", default="start",
        choices=["start", "stop", "status", "install", "uninstall"],
        help="start (default), stop, status, install (OS service), uninstall",
    )
    add_json_flag(
        serve_p,
        "Output structured JSON. The daemon runs in the background, so "
        "start/stop act and then report the state; status only reports",
    )

    # V3.4.9: Full system restart with health verification
    restart_p = sub.add_parser(
        "restart",
        help="Nuclear restart: kill orphans, clean state, start fresh, verify health",
    )
    restart_p.add_argument(
        "--dashboard", action="store_true",
        help="Open dashboard after restart",
    )
    restart_p.add_argument("--json", action="store_true", help="Output structured JSON")

    # -- Profiles ------------------------------------------------------
    profile_p = sub.add_parser("profile", help="Profile management (list/switch/create)")
    profile_p.add_argument(
        "action", choices=["list", "switch", "create"], help="Action",
    )
    profile_p.add_argument("name", nargs="?", help="Profile name")
    profile_p.add_argument("--json", action="store_true", help="Output structured JSON (agent-native)")

    # -- Active Memory (V3.1) ------------------------------------------
    hooks_p = sub.add_parser("hooks", help="Manage additive Claude Code or Codex hooks")
    hooks_p.add_argument(
        "action", nargs="?", default="status",
        choices=["install", "remove", "status"], help="Action (default: status)",
    )
    hooks_p.add_argument(
        "--gate", action="store_true",
        help="Enable PreToolUse gate (experimental — blocks tools until session_init)",
    )
    hooks_p.add_argument(
        "--agent", choices=["claude", "codex"], default="claude",
        help="Target agent (default: claude)",
    )
    hooks_p.add_argument(
        "--dry-run", action="store_true",
        help="Show whether the additive change is valid without writing files",
    )
    add_json_flag(hooks_p, "Output structured JSON (the install/remove/status result)")

    codex_p = sub.add_parser("codex", help="Install or inspect explicit Codex SLM add-ons")
    codex_p.add_argument("action", nargs="?", default="status", choices=["install", "remove", "status"])
    codex_p.add_argument("--dry-run", action="store_true", help="Validate without writing user files")
    add_json_flag(codex_p, "Output structured JSON (assets and hooks)")

    stale_p = sub.add_parser("stale", help="List the source files whose saved memories may be out of date")
    stale_p.add_argument("--project-dir", default=None, help="The project folder (default: here)")
    add_json_flag(stale_p, "Output structured JSON")

    rl_p = sub.add_parser("run-log-relabel", help="Mark agent-run log memories as run_log")
    rl_p.add_argument("--dry-run", dest="dry_run", action="store_true", help="Only count")
    rl_p.add_argument("--down", action="store_true", help="Undo: restore the earlier kinds")
    add_json_flag(rl_p, "Output structured JSON")

    ctx_p = sub.add_parser("session-context", help="Print session context (for hooks)")
    ctx_p.add_argument("query", nargs="?", default="", help="Optional context query")
    ctx_p.add_argument(
        "--max-age-days", type=int, default=30,
        help="Suppress memories older than N days unless score ≥ 0.7 (default: 30). "
             "Set 0 to disable age filter.",
    )
    ctx_p.add_argument(
        "--full", action="store_true",
        help="Use full engine path (slower, requires Ollama). Default is fast SQLite path.",
    )
    ctx_p.add_argument(
        "--lite", action="store_true",
        help="A short start: two relevant memories, no profile summary (a second start in the "
             "same folder moments after a full one, e.g. a subagent).",
    )
    ctx_p.add_argument(
        "--query-stdin", action="store_true",
        help="Read the prompt from stdin (never from argv: argv is visible in `ps`).",
    )
    ctx_p.add_argument("--json", action="store_true", help="Output structured JSON (agent-native)")
    ctx_p.add_argument(
        "--project-dir", default=None,
        help="The project folder the session is in (default: $CLAUDE_PROJECT_DIR, else the "
             "current folder); picks that project's memories, last session and open issues.",
    )

    # #49: local session open/close (for hooks; no model roundtrip)
    session_p = sub.add_parser(
        "session", help="Open/close a session locally (for hooks; no model roundtrip)"
    )
    session_sub = session_p.add_subparsers(dest="session_command", title="session actions")
    sopen_p = session_sub.add_parser("open", help="Warm session context")
    sopen_p.add_argument("--project-path", default="", help="Project path to derive the warm query")
    sopen_p.add_argument("--query", default="", help="Explicit warm query")
    sopen_p.add_argument("--max-results", type=int, default=10, help="Max memories to warm (default 10)")
    add_json_flag(sopen_p, "Output structured JSON (the daemon's answer)")
    sclose_p = session_sub.add_parser(
        "close", help="Close session, create temporal summaries"
    )
    sclose_p.add_argument(
        "--session-id", default="", help="Session to close (default: most recent)"
    )
    add_json_flag(sclose_p, "Output structured JSON (the daemon's answer)")

    obs_p = sub.add_parser("observe", help="Auto-capture content (pipe or argument)")
    obs_p.add_argument("content", nargs="?", default="", help="Content to evaluate")
    add_json_flag(obs_p, "Output structured JSON (one object; observe does not stream)")

    brain_p = sub.add_parser(
        "brain", help="Show the local, profile-scoped Living Brain evidence summary"
    )
    brain_p.add_argument(
        "action", nargs="?", default="status", choices=["status"],
        help="Read-only Brain action (default: status)",
    )
    brain_p.add_argument("--json", action="store_true", help="Output structured JSON")

    # -- V3.3 Commands -------------------------------------------------
    decay_p = sub.add_parser("decay", help="Run Ebbinghaus forgetting decay cycle")
    decay_p.add_argument(
        "--dry-run", action="store_true", default=True,
        help="Preview without applying (default)",
    )
    decay_p.add_argument(
        "--execute", dest="dry_run", action="store_false",
        help="Apply zone transitions",
    )
    decay_p.add_argument("--profile", default="", help="Target profile")
    decay_p.add_argument("--json", action="store_true", help="Output structured JSON (agent-native)")

    quantize_p = sub.add_parser("quantize", help="Run EAP embedding quantization cycle")
    quantize_p.add_argument(
        "--dry-run", action="store_true", default=True,
        help="Preview without applying (default)",
    )
    quantize_p.add_argument(
        "--execute", dest="dry_run", action="store_false",
        help="Apply precision changes",
    )
    quantize_p.add_argument("--profile", default="", help="Target profile")
    quantize_p.add_argument("--repair-sketches", action="store_true",
                            help="Repair QJL sketches only; preserve embedding precision "
                                 "(preview by default)")
    quantize_p.add_argument("--json", action="store_true", help="Output structured JSON (agent-native)")

    consolidate_p = sub.add_parser("consolidate", help="Run memory consolidation pipeline")
    consolidate_p.add_argument(
        "--cognitive", action="store_true",
        help="Run CCQ cognitive consolidation",
    )
    consolidate_p.add_argument(
        "--dry-run", action="store_true", default=False,
        help="Preview without applying",
    )
    consolidate_p.add_argument("--profile", default="", help="Target profile")
    consolidate_p.add_argument("--json", action="store_true", help="Output structured JSON (agent-native)")

    sp_p = sub.add_parser("soft-prompts", help="List active soft prompts (auto-learned patterns)")
    sp_p.add_argument("--profile", default="", help="Target profile")
    sp_p.add_argument("--json", action="store_true", help="Output structured JSON (agent-native)")

    reap_p = sub.add_parser("reap", help="Find and kill orphaned SLM processes")
    reap_p.add_argument(
        "--force", action="store_true",
        help="Kill orphans (default: dry run only)",
    )
    reap_p.add_argument(
        "--all", action="store_true", dest="all",
        help="Kill ALL slm mcp processes regardless of orphan status (use after IDE switch)",
    )
    reap_p.add_argument("--json", action="store_true", help="Output structured JSON (agent-native)")

    # V3.4.3: Ingestion adapters
    adapters_p = sub.add_parser(
        "adapters",
        help="Manage ingestion adapters (Gmail, Calendar, Transcript)",
    )
    adapters_p.add_argument(
        "rest", nargs="*", default=[],
        help="Subcommand: list, enable, disable, start, stop, status [name]",
    )
    add_json_flag(
        adapters_p,
        "Output structured JSON (put it before the subcommand: slm adapters "
        "--json list)",
    )

    # V3.4.8: External observation ingestion
    ingest_p = sub.add_parser(
        "ingest",
        help="Import external observations (ECC, JSONL) into SLM learning",
    )
    ingest_p.add_argument(
        "--source", default="ecc",
        choices=["ecc", "jsonl"],
        help="Source type: ecc (Claude Code sessions), jsonl (generic)",
    )
    ingest_p.add_argument(
        "--file", default="",
        help="Specific file to ingest (auto-discovers if not set)",
    )
    ingest_p.add_argument(
        "--dry-run", action="store_true", default=False,
        help="Preview without writing",
    )
    ingest_p.add_argument("--json", action="store_true", help="Output structured JSON")

    # V3.4.11: Config get/set (dot-notation)
    config_p = sub.add_parser(
        "config",
        help="Get or set config values (e.g. slm config set evolution.enabled true)",
    )
    config_p.add_argument(
        "action", choices=["get", "set"], help="Action: get or set",
    )
    config_p.add_argument("key", help="Config key in dot notation (e.g. evolution.enabled)")
    config_p.add_argument("value", nargs="?", default=None, help="Value to set (for 'set' action)")
    config_p.add_argument("--json", action="store_true", help="Output structured JSON")

    # V3.4.11: Skill evolution (called from Stop hook, fire-and-forget)
    evolve_p = sub.add_parser(
        "evolve",
        help="Run post-session skill evolution (internal, called by Stop hook)",
    )
    evolve_p.add_argument("--session", default="", help="Session ID to process")
    evolve_p.add_argument("--profile", default="default", help="Profile ID")
    add_json_flag(
        evolve_p,
        "Output structured JSON (an empty data object when there was nothing to"
        " do)",
    )

    # v3.4.22 — MASTER-PLAN §8 escape hatches (Stage 8 SB-5).
    disable_p = sub.add_parser(
        "disable",
        help="Disable SLM globally (writes ~/.superlocalmemory/.disabled, stops daemon)",
    )
    disable_p.add_argument(
        "--reason", default="",
        help="Optional reason string written into the marker for audit",
    )
    add_json_flag(disable_p, "Output structured JSON")

    enable_p = sub.add_parser(
        "enable",
        help="Remove the .disabled marker; print command to start daemon",
    )
    add_json_flag(enable_p, "Output structured JSON")

    clear_p = sub.add_parser(
        "clear-cache",
        help="Wipe regenerable caches (memory.db + learning.db are preserved)",
    )
    add_json_flag(clear_p, "Output structured JSON (removed, absent and preserved files)")

    recon_p = sub.add_parser(
        "reconfigure",
        help="Re-run the interactive postinstall (changes profile/knobs)",
    )
    recon_p.add_argument(
        "extras", nargs="*", default=[],
        help="Extra flags passed to postinstall-interactive.js",
    )
    add_json_flag(
        recon_p,
        "Output structured JSON; needs the answers passed through (slm --json "
        "reconfigure -- --profile=NAME): input_required otherwise",
    )

    bench_p = sub.add_parser(
        "benchmark",
        help="Run evo-memory benchmark against an isolated tmp DB (never touches user data)",
    )
    bench_p.add_argument(
        "--json", action="store_true",
        help="Emit JSON result instead of human-readable summary",
    )

    evidence_p = sub.add_parser(
        "evidence",
        help="Export, verify, import, or rebuild versioned memory evidence",
    )
    evidence_sub = evidence_p.add_subparsers(
        dest="evidence_command", title="evidence subcommands",
    )
    evidence_export = evidence_sub.add_parser(
        "export", help="Write a deterministic checksummed JSONL bundle",
    )
    evidence_export.add_argument("destination")
    evidence_export.add_argument("--profile", default="default")
    evidence_export.add_argument("--json", action="store_true")
    evidence_verify = evidence_sub.add_parser(
        "verify", help="Verify checksums and source reconciliation",
    )
    evidence_verify.add_argument("bundle")
    evidence_verify.add_argument("--json", action="store_true")
    evidence_import = evidence_sub.add_parser(
        "import", help="Import relational truth (dry-run unless --execute)",
    )
    evidence_import.add_argument("bundle")
    evidence_import.add_argument("--profile", default="default")
    evidence_import.add_argument("--replace", action="store_true")
    evidence_import.add_argument(
        "--merge", action="store_true",
        help="Add the bundle to a profile that already has memories; "
             "existing rows are kept, never overwritten",
    )
    evidence_import.add_argument("--rollback-dir", default=None)
    evidence_import.add_argument("--execute", action="store_true")
    evidence_import.add_argument("--json", action="store_true")
    evidence_rebuild = evidence_sub.add_parser(
        "rebuild", help="Rebuild derived lexical state (dry-run unless --execute)",
    )
    evidence_rebuild.add_argument("--profile", default="default")
    evidence_rebuild.add_argument("--execute", action="store_true")
    evidence_rebuild.add_argument("--json", action="store_true")

    diagnostics_p = sub.add_parser(
        "diagnostics",
        help="Export bounded local operational aggregates (manual only)",
    )
    diagnostics_sub = diagnostics_p.add_subparsers(
        dest="diagnostics_command", title="diagnostics subcommands",
    )
    diagnostics_export = diagnostics_sub.add_parser(
        "export", help="Write a deterministic content-free JSON report",
    )
    diagnostics_export.add_argument("destination")
    diagnostics_reliability = diagnostics_sub.add_parser(
        "reliability",
        help=(
            "Ask whether wired mechanisms are actually effective: has each "
            "Bayesian learner moved off its prior, and has each schema-guarded "
            "path ever executed against this store"
        ),
    )
    diagnostics_reliability.add_argument(
        "--min-observations", type=int, default=None,
        help="Observation floor below which an unmoved posterior is not reported",
    )
    add_json_flag(diagnostics_reliability, "Output structured JSON")
    diagnostics_export.add_argument(
        "--json", action="store_true", help="Output structured JSON",
    )

    # S-M07: install-token rotation.
    rotate_p = sub.add_parser(
        "rotate-token",
        help="Rotate the SLM install token (run `slm restart` afterwards)",
    )
    add_json_flag(rotate_p, "Output structured JSON (only the last four characters of each token)")

    # `slm token show`: the key the dashboard asks for when a key is required.
    token_p = sub.add_parser(
        "token", help="Show the key the dashboard asks for when a key is required",
    )
    token_sub = token_p.add_subparsers(dest="token_command", title="token subcommands")
    token_show_p = token_sub.add_parser(
        "show", help="Print the SuperLocalMemory key (readable only by you)",
    )
    add_json_flag(token_show_p, "Output structured JSON; the key is in data.install_token")

    # 4.1.20: remote access for AI tools on other computers (TLS, named keys).
    from superlocalmemory.cli.remote_commands import add_parser as _add_remote_parser
    _add_remote_parser(sub)

    # ---- SLM v3.6 Optimize subcommands (additive, never modify above) ----

    # slm optimize status|on|off|savings
    opt_p = sub.add_parser("optimize", help="Optimize module control (cache + compress)")
    opt_sub = opt_p.add_subparsers(dest="opt_command", title="optimize subcommands")
    opt_sub.add_parser("status", help="Show Optimize status")
    opt_sub.add_parser("on", help="Enable cache + compress")
    opt_sub.add_parser("off", help="Disable cache + compress")
    savings_p = opt_sub.add_parser("savings", help="Token/cost savings report")
    savings_p.add_argument("--since", type=int, default=7, help="Days to look back (default 7)")
    savings_p.add_argument("--provider", default=None,
                           choices=["anthropic", "openai", "gemini"],
                           help="Filter by provider")
    for _sp in opt_sub.choices.values():
        if not any(a.option_strings == ["--json"] for a in _sp._actions):
            _sp.add_argument("--json", action="store_true",
                             help="Output structured JSON (agent-native)")

    # slm cache status|clear|invalidate|ttl|semantic
    cache_p = sub.add_parser("cache", help="Cache control (TTL, clear, invalidate, semantic)")
    cache_sub = cache_p.add_subparsers(dest="cache_command", title="cache subcommands")
    cache_sub.add_parser("status", help="Show cache state")
    cache_sub.add_parser("clear", help="Delete all entries for tenant")
    cache_inv_p = cache_sub.add_parser("invalidate", help="Delete entries by tag")
    cache_inv_p.add_argument("--tag", required=True, help="Tag string to match")
    cache_ttl_p = cache_sub.add_parser("ttl", help="Set cache TTL in seconds")
    cache_ttl_p.add_argument("--set", dest="ttl_set", type=int, default=None,
                             help="Exact-cache TTL (seconds, >0)")
    cache_ttl_p.add_argument("--semantic", dest="ttl_semantic", type=int, default=None,
                             help="Semantic-cache TTL (seconds, >0)")
    cache_sem_p = cache_sub.add_parser("semantic", help="Enable/disable semantic cache")
    cache_sem_p.add_argument("semantic_value", choices=["on", "off"], help="on or off")
    cache_ka_p = cache_sub.add_parser(
        "keepalive",
        help="Keep active cache warm for a 3h, 6h, or 9h work window",
    )
    cache_ka_p.add_argument(
        "window",
        nargs="?",
        default="status",
        choices=["3h", "6h", "9h", "3", "6", "9", "off", "status"],
        help="Work window preset: 3h, 6h, 9h, off, or status (default: status)",
    )
    cache_ka_p.add_argument(
        "--upstream-ping",
        action="store_true",
        dest="upstream_ping",
        default=False,
        help="Also send minimal 1-token prefix pings on proxy-routed Anthropic sessions",
    )
    for _sp in cache_sub.choices.values():
        if not any(a.option_strings == ["--json"] for a in _sp._actions):
            _sp.add_argument("--json", action="store_true",
                             help="Output structured JSON (agent-native)")
        if not any(a.option_strings == ["--tenant"] for a in _sp._actions):
            _sp.add_argument("--tenant", default="default", help="Tenant ID (default: 'default')")

    # slm compress status|mode|code|prose|ccr
    compress_p = sub.add_parser("compress", help="Compression control (mode, code, prose, CCR)")
    comp_sub = compress_p.add_subparsers(dest="compress_command", title="compress subcommands")
    comp_sub.add_parser("status", help="Show compression state")
    comp_mode_p = comp_sub.add_parser("mode", help="Set compression mode")
    comp_mode_p.add_argument("mode_value", choices=["safe", "aggressive"],
                             help="safe (default) or aggressive")
    comp_code_p = comp_sub.add_parser("code", help="Enable/disable code compression")
    comp_code_p.add_argument("code_value", choices=["on", "off"], help="on or off")
    comp_prose_p = comp_sub.add_parser("prose", help="Enable/disable prose compression")
    comp_prose_p.add_argument("prose_value", choices=["on", "off"], help="on or off")
    comp_ccr_p = comp_sub.add_parser("ccr", help="Enable/disable CCR")
    comp_ccr_p.add_argument("ccr_value", choices=["on", "off"], help="on or off")
    comp_align_p = comp_sub.add_parser("align", help="Enable/disable alignment compression")
    comp_align_p.add_argument("align_value", choices=["on", "off"], help="on or off")
    for _sp in comp_sub.choices.values():
        if not any(a.option_strings == ["--json"] for a in _sp._actions):
            _sp.add_argument("--json", action="store_true",
                             help="Output structured JSON (agent-native)")

    # slm proxy
    proxy_p = sub.add_parser("proxy", help="Start SLM optimization proxy (Anthropic + OpenAI)")
    proxy_p.add_argument("--port", type=int, default=8765, help="Port (default: 8765)")
    proxy_p.add_argument("--provider", default="anthropic",
                         choices=["anthropic", "openai", "gemini"],
                         help="Target provider (default: anthropic)")
    proxy_p.add_argument("--no-compress", action="store_true", dest="no_compress",
                         help="Disable compression for this session")
    proxy_p.add_argument("--semantic", action="store_true",
                         help="Enable semantic cache for this session")
    proxy_p.add_argument("--json", action="store_true",
                         help="Output structured JSON (agent-native)")

    # slm help-optimize
    help_opt_p = sub.add_parser(
        "help-optimize",
        help="Full Optimize reference: subcommands + agent recipes + safety notes",
    )
    help_opt_p.add_argument(
        "topic", nargs="?", default=None,
        choices=["cache", "compress", "optimize", "proxy", "agents", "safety"],
        help="Topic to display (default: all)",
    )
    help_opt_p.add_argument(
        "--no-pager", action="store_true", dest="no_pager", default=False,
        help="Print to stdout instead of piping through a pager",
    )
    add_json_flag(help_opt_p, "Output structured JSON (topic, topics, text); never pages")

    # ---- end SLM v3.6 Optimize subcommands ----

    # slm loop demo|history|show — bounded, gate-verified agent loops (v3.8.0)
    loop_p = sub.add_parser(
        "loop",
        help="Bounded loops: gate-verified agent loops with an SLM-backed ledger",
    )
    loop_sub = loop_p.add_subparsers(dest="loop_command", title="loop subcommands")
    loop_demo_p = loop_sub.add_parser(
        "demo", help="Run the keyless convergence demo (proves engine + ledger)")
    loop_demo_p.add_argument(
        "--iterations", type=int, default=10, help="Max iterations (default: 10)")
    loop_hist_p = loop_sub.add_parser("history", help="List recorded loop runs")
    loop_hist_p.add_argument(
        "--name", default=None, help="Loop name (default: convergence-demo)")
    loop_show_p = loop_sub.add_parser("show", help="Show every lap of one run")
    loop_show_p.add_argument("run_id", help="Run id (from history)")
    for _sp in loop_sub.choices.values():
        _sp.add_argument("--json", action="store_true",
                         help="Output structured JSON (agent-native)")

    # V4.0.7: the readable summary layer from issue #113. The generators shipped
    # in 4.0.6 with no caller; this is the surface that makes them reachable.
    from superlocalmemory.cli.summary_cmd import register_summary_parser
    register_summary_parser(sub)

    # 4.1.19: memory kinds (status, settings, undoable classification runs).
    from superlocalmemory.cli.kinds_cmd import register_kinds_parser
    register_kinds_parser(sub)
    from superlocalmemory.cli.enrich_cmd import register_enrich_parser
    register_enrich_parser(sub)
    # 4.1.25: the workspace login policy from the terminal (the owner's way back in).
    from superlocalmemory.cli.team_cmd import register_team_parser
    register_team_parser(sub)
    # 4.1.25: folder sources (add, list, report, rescan, remove) through the daemon.
    from superlocalmemory.cli.sources_cmd import register_sources_parser
    register_sources_parser(sub)

    # 4.1.25: turn images and documents on or off, see what is on.
    from superlocalmemory.cli.features_cmd import register_features_parser
    from superlocalmemory.cli.media_cmd import register_media_parser
    register_features_parser(sub)
    register_media_parser(sub)

    # 4.1.21: saved views — named, profile-scoped recall queries (issue #113).
    from superlocalmemory.cli.view_cmd import register_view_parser

    register_view_parser(sub)
    from superlocalmemory.cli.corrections_cmd import register_corrections_parsers
    register_corrections_parsers(sub)  # 4.1.22: corrections your own actions overtook
    from superlocalmemory.cli.disputes_cmd import register_disputes_parsers
    register_disputes_parsers(sub)  # 4.2.30: what needs your answer (D-37..D-39)
    from superlocalmemory.cli.audit_cmd import register_audit_parsers
    register_audit_parsers(sub)  # 4.2.30 W2: blind audit answers from a person (R-16)
    from superlocalmemory.cli.proposals_cmd import register_proposals_parsers
    register_proposals_parsers(sub)  # 4.2.30 WS-6: proposed changes, applied by a person (I-10)
    from superlocalmemory.cli.wiki_cmd import register_wiki_parsers
    register_wiki_parsers(sub)  # 4.2.30 WS-6: pages compiled from memory, Markdown both ways
    from superlocalmemory.cli.import_cmd import register_import_parsers
    register_import_parsers(sub)  # 4.2.30 WS-9: bring memories in from other apps (preview, run, undo)
    from superlocalmemory.cli.trust_cmd import register_trust_parsers
    register_trust_parsers(sub)  # 4.2.30 WS-5: memories held back until promoted (instruction firewall, D-49)
    from superlocalmemory.cli.why_cmd import register_why_parsers
    register_why_parsers(sub)  # 4.2.30 WS-5: everything that explains one memory
    from superlocalmemory.cli.signing_cmd import register_signing_parsers
    register_signing_parsers(sub)  # 4.2.30 WS-5 (D-16): signed memories, keyed audit chain
    from superlocalmemory.cli.consent_cmd import register_consent_parsers
    register_consent_parsers(sub)  # 4.2.30 W2: consents to send memory text off the machine
    from superlocalmemory.cli.measurement_cmd import register_measurement_parsers
    register_measurement_parsers(sub)  # 4.2.30 D-28: what SLM measures and the off switch
    from superlocalmemory.cli.cues_cmd import register_cue_parsers
    register_cue_parsers(sub)  # 4.2.30 W3-8: cues that bring memories back
    from superlocalmemory.cli.lessons_cmd import register_lesson_parsers
    register_lesson_parsers(sub)  # 4.2.46: what a person taught their agents
    from superlocalmemory.cli.outcome_cmd import register_outcome_parser
    register_outcome_parser(sub)  # 4.1.25: report whether recalled memories helped
    from superlocalmemory.cli.hide_cmd import register_hide_parser
    register_hide_parser(sub)  # 4.2.17: keep memories out of answers (--undo)
    from superlocalmemory.cli.embedder_cmd import register_embedder_parser
    register_embedder_parser(sub)

    from superlocalmemory.cli.backup_cmd import add_backup_parser
    add_backup_parser(sub)

    # V4.0.6: GDPR subject-rights CLI (Art.15/17/20)
    gdpr_p = sub.add_parser(
        "gdpr",
        help="GDPR subject rights: status, export (Art.15/20), erase (Art.17), verify",
    )
    gdpr_sub = gdpr_p.add_subparsers(dest="gdpr_command", title="gdpr subcommands")

    gdpr_status_p = gdpr_sub.add_parser(
        "status",
        help="Compliance posture: receipts, audit events, known gaps (read-only)",
    )
    gdpr_status_p.add_argument(
        "--profile", default=None, metavar="PROFILE",
        help="Scope to a specific profile (default: report all)",
    )
    gdpr_status_p.add_argument(
        "--json", action="store_true", help="Output structured JSON (agent-native)",
    )

    gdpr_export_p = gdpr_sub.add_parser(
        "export",
        help="Art.15/20 subject access / data portability export",
    )
    gdpr_export_p.add_argument(
        "--profile", required=True, metavar="PROFILE",
        help="Profile to export (required)",
    )
    gdpr_export_p.add_argument(
        "--output", default=None, metavar="FILE",
        help="Write export JSON to FILE (default: stdout)",
    )
    gdpr_export_p.add_argument(
        "--include-embeddings", action="store_true", dest="include_embeddings",
        help=("Include embeddings and other binary columns (base64). "
              "Omitted by default: they are derived numbers and make the file much larger"),
    )
    gdpr_export_p.add_argument(
        "--json", action="store_true", help="Output structured JSON envelope",
    )

    gdpr_erase_p = gdpr_sub.add_parser(
        "erase",
        help=(
            "Art.17 right to erasure — IRREVERSIBLE. "
            "Requires --profile PROFILE AND --yes."
        ),
    )
    gdpr_erase_p.add_argument(
        "--profile", default=None, metavar="PROFILE",
        help="Profile to erase (required for live erasure)",
    )
    gdpr_erase_p.add_argument(
        "--yes", action="store_true",
        help="Confirm irreversible erasure (required together with --profile)",
    )
    gdpr_erase_p.add_argument(
        "--dry-run", action="store_true", dest="dry_run",
        help="Preview what would be erased without deleting anything",
    )
    gdpr_erase_p.add_argument(
        "--json", action="store_true", help="Output structured JSON",
    )

    gdpr_verify_p = gdpr_sub.add_parser(
        "verify",
        help="Verify HMAC integrity of an erasure receipt (exit 0=ok, 1=tampered, 2=not-found)",
    )
    gdpr_verify_p.add_argument(
        "--receipt-id", dest="receipt_id", default=None, metavar="ID",
        help="Erasure receipt ID to verify",
    )
    gdpr_verify_p.add_argument(
        "--profile", default=None, metavar="PROFILE",
        help="Scope receipt lookup to a specific profile",
    )
    gdpr_verify_p.add_argument(
        "--json", action="store_true", help="Output structured JSON",
    )

    # Operational recovery & admin remediation
    ops_p = sub.add_parser(
        "ops",
        help="Operational recovery: list failures, resolve stuck ops, check status",
    )
    ops_sub = ops_p.add_subparsers(dest="ops_command", title="ops subcommands")
    ops_list_p = ops_sub.add_parser(
        "list", help="List all failed, stuck, or degraded operations (admin)")
    ops_list_p.add_argument(
        "--profile", default=None, metavar="PROFILE",
        help="Filter results to a specific profile (default: all)")
    ops_list_p.add_argument(
        "--json", action="store_true", help="Output structured JSON (agent-native)")
    ops_resolve_p = ops_sub.add_parser(
        "resolve", help="Admin action: retry / force-reconcile / cancel a stuck op")
    ops_resolve_p.add_argument("operation_id", help="Operation ID from slm ops list")
    ops_resolve_p.add_argument(
        "--action", required=True,
        choices=["retry", "force_reconcile", "cancel"],
        help="Remediation action to apply")
    ops_resolve_p.add_argument(
        "--json", action="store_true", help="Output structured JSON (agent-native)")
    ops_repair_p = ops_sub.add_parser(
        "repair-saves",
        help="Re-file saves dead-lettered on another memory (dry run unless --apply)")
    ops_repair_p.add_argument(
        "--apply", action="store_true", help="Back up memory.db, then repair")
    ops_repair_p.add_argument(
        "--json", action="store_true", help="Output structured JSON (agent-native)")
    ops_status_p = ops_sub.add_parser(
        "status", help="Quick failure count + writer stall overview")
    ops_status_p.add_argument(
        "--json", action="store_true", help="Output structured JSON (agent-native)")
    return parser


def main() -> None:
    """Parse CLI arguments and dispatch to command handlers."""
    # First, before anything prints: on a Windows pipe or file Python encodes
    # with the code page, which has no ✓ or ✗, and output would crash.
    from superlocalmemory.cli.stdio_encoding import make_stdio_safe
    make_stdio_safe()

    # JSON for every command: `slm --json X`, `SLM_JSON=1 slm X`, `slm X --json`.
    from superlocalmemory.cli import json_mode
    _argv, _global_json = json_mode.extract_global_json(sys.argv)
    sys.argv[:] = _argv
    _json_on = json_mode.wants_json(sys.argv, global_flag=_global_json)
    _force_json = _global_json or (
        json_mode.env_requests_json()
        and json_mode.command_word(sys.argv) not in json_mode.ENV_EXEMPT
    )

    # Fast path: hook invocations bypass argparse entirely (stdlib only, ~30ms)
    if len(sys.argv) >= 3 and sys.argv[1] == "hook":
        # A hook speaks its host's protocol, and so must the commands it runs:
        # SLM_JSON set for a whole harness never reaches them.
        _os.environ.pop(json_mode.ENV_VAR, None)
        from superlocalmemory.hooks.hook_handlers import handle_hook
        handle_hook(sys.argv[2])
        return

    # Metadata inspection is activation-free. Package managers, users, and CI
    # must be able to inspect a newly installed executable without creating an
    # SLM data root, config, version marker, daemon, hooks, or models.
    _is_metadata_cmd = (
        len(sys.argv) == 1
        or any(arg in {"-h", "--help"} for arg in sys.argv[1:])
        or (len(sys.argv) == 2 and sys.argv[1] in {"-v", "--version"})
    )
    if _json_on and _is_metadata_cmd:
        _emit_json_help()  # activation-free, like --help itself
    _is_connect_dry_run = (
        len(sys.argv) >= 2
        and sys.argv[1] == "connect"
        and "--dry-run" in sys.argv[2:]
    )
    _is_host_upgrade_preview = (
        len(sys.argv) >= 2
        and sys.argv[1] == "upgrade-hosts"
        and "--apply" not in sys.argv[2:]
    )

    # lazy first-run init — runs after hook/mcp fast-paths so stdout
    # is never polluted on those paths (CRIT-3, MCP JSON-RPC purity).
    # Guarded: any failure must not crash the CLI (AC4).
    _is_mcp_cmd = len(sys.argv) >= 2 and sys.argv[1] == "mcp"
    # Under JSON, everything printed before the command runs goes to stderr:
    # stdout carries the command's one JSON document and nothing else.
    _real_stdout = sys.stdout
    _quiet = json_mode.non_interactive() if _json_on else contextlib.nullcontext()
    if _json_on:
        sys.stdout = sys.stderr
    try:
        with _quiet:
            _ver = _prepare(_is_mcp_cmd, _is_metadata_cmd, _is_connect_dry_run,
                            _is_host_upgrade_preview, _json_on)
    finally:
        sys.stdout = _real_stdout

    parser = build_parser(_ver)
    if _json_on:
        json_mode.install_json_usage_errors(parser)

    args = parser.parse_args()
    if _force_json:
        args.json = True
    _as_json = bool(getattr(args, "json", False)) and bool(args.command)

    if not args.command:
        if _json_on:
            _emit_json_help()
        parser.print_help()
        sys.exit(0)

    if _as_json:
        sys.stdout = sys.stderr
    _quiet = json_mode.non_interactive() if _json_on else contextlib.nullcontext()
    try:
        with _quiet:
            _before_dispatch(args, interactive_ok=not _json_on)
    finally:
        sys.stdout = _real_stdout

    from superlocalmemory.cli.commands import dispatch

    if _as_json:
        from superlocalmemory.cli.help_tree import leaf_parser

        path = json_mode.command_path(parser, sys.argv[1:], args)
        if path in json_mode.STREAMS_OWN_JSON:
            json_mode.run_streaming(path, lambda: dispatch(args))
            return
        is_tool_call = args.command == "tool" and getattr(args, "target", "") not in (
            "list", "describe")
        json_mode.run_json(path, lambda: dispatch(args), leaf_parser(parser, sys.argv[1:]),
                           verbatim_success=is_tool_call)
        return
    dispatch(args)


def _emit_json_help() -> None:
    """``slm --json``, ``slm --json X --help``: the command tree instead of text."""
    from superlocalmemory.cli import help_tree
    from superlocalmemory.cli.json_output import _get_version, json_print

    argv = sys.argv[1:]
    if len(argv) == 1 and argv[0] in {"-v", "--version"}:
        json_print("version", data={"version": _get_version()})
        sys.exit(0)
    parser = build_parser()
    words = help_tree.resolve_words(parser, argv)
    json_print("help", data={
        "path": " ".join(words), "commands": help_tree.subtree(parser, words),
        "global_options": help_tree.global_options(),
    })
    sys.exit(0)


def _prepare(_is_mcp_cmd: bool, _is_metadata_cmd: bool, _is_connect_dry_run: bool,
             _is_host_upgrade_preview: bool, json_on: bool) -> str:
    """First-run init, the post-upgrade banner and notices; returns the version."""
    if not _is_mcp_cmd and not _is_metadata_cmd and not _is_connect_dry_run and not _is_host_upgrade_preview:
        try:
            from superlocalmemory.cli._lazy_init import _ensure_initialized
            _ensure_initialized()
        except Exception:
            pass

    from superlocalmemory.cli.json_output import _get_version
    _ver = _get_version()

    # v3.6.13 (CRITICAL): the `mcp` stdio transport requires stdout to carry
    # ONLY JSON-RPC. The post-upgrade banner + migration notice below must NEVER
    # run on that path, or the first post-upgrade `slm mcp` launch pollutes
    # stdout and the MCP client (Claude Desktop / Cursor) rejects the stream as
    # "not valid JSON". Skip the whole block for `mcp`; the next human `slm`
    # command emits the banner (to stderr) and writes the version marker.
    _is_mcp_stdio = len(sys.argv) >= 2 and sys.argv[1] == "mcp"

    # One-time post-upgrade banner — silent for fresh installs and
    # same-version runs. Guarded against I/O errors internally.
    if not _is_mcp_stdio and not _is_metadata_cmd and not _is_connect_dry_run and not _is_host_upgrade_preview:
        from superlocalmemory.cli.version_banner import check_and_emit_upgrade_banner
        if check_and_emit_upgrade_banner(_ver):
            # First post-upgrade invocation: apply the data-dir migration if
            # it's safe. When the previous-version daemon is still running
            # we defer — the next daemon start picks it up.
            try:
                import logging as _logging

                # route through slm_home() so all 3 env aliases are honoured.
                from superlocalmemory.cli._lazy_init import slm_home as _slm_home
                from superlocalmemory.migrations.v3_4_25_to_v3_4_26 import (
                    migrate_if_safe as _migrate_if_safe,
                )
                _data = _slm_home()
                _res = _migrate_if_safe(_data)
                if _res.get("status") == "deferred":
                    print(
                        "  note: data migration deferred — the running SLM "
                        "daemon will apply it on its next restart.",
                        file=sys.stderr,
                    )
            except Exception as _mig_exc:
                import logging as _logging
                _logging.getLogger(__name__).warning(
                    "v3.4.26 migrate_if_safe failed: %s — run `slm doctor`", _mig_exc,
                )
                print(
                    "  note: data migration check failed — run `slm doctor` to diagnose.",
                    file=sys.stderr,
                )
            # 4.1.25: offer the answer check the way setup does (setup and
            # init run their own step; the offer goes to stderr only).
            if len(sys.argv) < 2 or sys.argv[1] not in ("setup", "init"):
                from superlocalmemory.cli import laya_offer
                laya_offer.after_upgrade()

    # 4.2.30 D-28/D-49: the measurement notice, informational, on the first terminal run.
    if not _is_mcp_stdio and not _is_metadata_cmd and not _is_connect_dry_run and not json_on:
        from superlocalmemory.cli.measurement_cmd import announce_on_terminal
        announce_on_terminal(sys.argv)
    return _ver


def _before_dispatch(args: argparse.Namespace, *, interactive_ok: bool = True) -> None:
    """First-use setup and the daemon auto-start, before the command runs."""
    # V3.3.19: Auto-trigger setup wizard on first use (never under JSON: no prompts)
    if not (
        (args.command == "connect" and getattr(args, "dry_run", False))
        or (args.command == "upgrade-hosts" and not getattr(args, "apply", False))
    ):
        from superlocalmemory.cli.setup_wizard import check_first_use
        if interactive_ok:
            check_first_use(args.command)
        else:
            check_first_use(args.command, interactive=False)

    # V3.4.4: Auto-start daemon for all commands that need it.
    # SLM is always-on — close laptop, reboot, crash: daemon auto-recovers.
    # Cross-platform: macOS + Windows + Linux.
    if _command_requires_daemon(args):
        try:
            from superlocalmemory.cli.daemon import ensure_daemon
            ensure_daemon()  # Starts daemon if not running; no-op if already up
        except Exception:
            pass  # Don't block CLI if daemon start fails — commands have fallbacks


if __name__ == "__main__":
    main()
