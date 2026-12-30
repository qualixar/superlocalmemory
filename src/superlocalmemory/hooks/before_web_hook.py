# Copyright (c) 2026 Varun Pratap Bhardwaj / Qualixar
# Licensed under AGPL-3.0-or-later - see LICENSE file
# Part of SuperLocalMemory v3.4.43 — Pre-web recall on WebSearch/WebFetch

"""Pre-web recall hook — fires SLM recall before any WebSearch/WebFetch call.

Dispatch: `slm hook before_web` (PreToolUse, matcher "WebSearch|WebFetch").

WHY THIS HOOK EXISTS
====================
End users typically have hundreds-to-thousands of relevant memories in their
local SLM. When Claude is about to issue a WebSearch or WebFetch, there's a
high chance the answer (or strong constraints on the answer) is already in
SLM. This hook recalls on the search query/URL and hands the agent the top hits
BEFORE a search runs, so it can answer from memory instead.

PERFORMANCE
===========
Cost: ~500-800ms warm (full recall via SLM daemon). Fires only on
WebSearch and WebFetch (5-20× per typical session), so per-session overhead
is ~5-15s in exchange for grounded answers. NOT suitable for UserPromptSubmit
(too frequent — would be a perf disaster).

CONTRACT
========
- Reads Claude Code stdin: {"tool_input": {"query"|"url"|"prompt": "..."}}
- On non-trivial query: asks the daemon's hook queue (only memories the answer
  check supports, never one this conversation already got). A search is returned once
  with them as the reason, a page fetch gets them beside its result (see _answer).
  A queue that found nothing relevant is the answer.
- Only when the queue cannot answer (daemon down, no answer in time, an error)
  does it run `slm recall <query> --limit 5` instead, within what is left of
  _HOOK_BUDGET_SEC, so the whole hook ends before the host's 5 s timeout.
- On empty/short query / recall failure / SLM down: silent exit 0.
- Always exit 0. The same search asked again always runs.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from typing import Any

_MIN_QUERY_LEN = 5
_QUERY_TRUNCATE = 200
_RECALL_LIMIT = 5
_RECALL_TIMEOUT_SEC = 3
#: The whole hook, both paths together, stays under the plugin's 5 s PreToolUse timeout
#: (Claude Code kills a hook at its timeout; on 20 Nov 2026 this hook was 42 of 50
#: timeouts in a day on the author's Mac, when the queue wait and a fresh `slm recall`
#: added up to 6 s). A fallback recall needs at least _MIN_FALLBACK_SEC to be worth it.
_HOOK_BUDGET_SEC = 4.0
_MIN_FALLBACK_SEC = 1.0
_RECALLED_MAX_CHARS = 3000
_RECALLED_MIN_USEFUL = 50
_PREVIEW_CHARS = 80
_L2_CACHE_MAX_CHARS = 2000

_SHIM_PREFIX = "[SLM PRE-WEB RECALL"


def _lookup_l2_web_cache(query: str) -> str:
    """Check local L2 KV cache for fresh ``url:`` / ``search:`` hits (<5ms, fail-open).

    Strictly scoped to the calling agent's own namespace (zero cross-agent
    disclosure) and strictly restricted to ``url:`` / ``search:`` keys.
    Skips DB initialization entirely if ``llmcache.db`` does not yet exist.
    """
    try:
        from pathlib import Path

        from superlocalmemory.infra.data_root import state_path
        from superlocalmemory.mcp.tools_optimize import _active_keepalive_window, _kv_location
        from superlocalmemory.optimize.cache.freshness import unpack_and_verify_freshness
        from superlocalmemory.optimize.storage.db import LLMCACHE_DBNAME, CacheDB

        if not Path(state_path(LLMCACHE_DBNAME)).is_file():
            return ""

        db = CacheDB.get_default()
        ka_started, ka_exp = _active_keepalive_window()
        # Strict web-only key prefixes; never fall back to raw unprefixed keys
        # and never cross into another agent's or user's cache namespace.
        candidate_keys = (
            (f"url:{query}", f"search:{query}")
            if query.startswith(("http://", "https://"))
            else (f"search:{query}", f"url:{query}")
        )

        for raw_key in candidate_keys:
            cache_key, norm_tid = _kv_location(raw_key)
            blob = (
                db.get_value(
                    cache_key,
                    norm_tid,
                    keepalive_until=ka_exp,
                    keepalive_started_at=ka_started,
                )
                if ka_exp > 0
                else db.get_value(cache_key, norm_tid)
            )
            if blob is None:
                continue
            payload, is_fresh, _ = unpack_and_verify_freshness(blob)
            if not is_fresh or not payload:
                continue
            text = payload.decode("utf-8", errors="replace").strip()
            if text:
                db.kv_counter_incr("kv_hits")
                db.kv_counter_incr("kv_tokens_saved", max(1, len(payload) // 4))
                return text[:_L2_CACHE_MAX_CHARS]
        return ""
    except Exception:  # noqa: BLE001 - fail-open hook contract
        return ""


def _extract_query(payload: dict[str, Any]) -> str:
    """Pull the search query / URL / prompt from Claude Code stdin payload."""
    ti = payload.get("tool_input") or {}
    if not isinstance(ti, dict):
        return ""
    raw = ti.get("query") or ti.get("prompt") or ti.get("url") or ""
    if not isinstance(raw, str):
        return ""
    return raw[:_QUERY_TRUNCATE].strip()


def _read_input() -> dict[str, Any]:
    """Parse stdin JSON. Returns empty dict on any failure."""
    try:
        raw = sys.stdin.read()
        if not raw:
            return {}
        data = json.loads(raw)
        if isinstance(data, dict):
            return data
        return {}
    except (json.JSONDecodeError, ValueError, OSError):
        return {}


def _run_recall(query: str, timeout: float = _RECALL_TIMEOUT_SEC) -> str:
    """Run `slm recall <query> --limit N`. Returns trimmed output or empty."""
    try:
        # Bounded query length (already truncated to 200 chars). Subprocess
        # timeout caps daemon-down risk at 3s.
        proc = subprocess.run(
            ["slm", "recall", query, "--limit", str(_RECALL_LIMIT)],
            capture_output=True,
            text=True,
            timeout=timeout,
        )
        if proc.returncode != 0:
            return ""
        out = (proc.stdout or "")[:_RECALLED_MAX_CHARS]
        if len(out) < _RECALLED_MIN_USEFUL:
            return ""
        return out
    except (subprocess.TimeoutExpired, OSError, ValueError):
        return ""


def _queue_context(query: str, session_id: str) -> str | None:
    """W3 open item: the recall through the daemon's hook queue, so the answer
    gets a ``hook_recall`` receipt with this conversation's id (usage joins it)
    and a memory the conversation already got is not shown again. Only when the
    daemon's hook socket is up (else the queue would wait for nobody).

    Returns the rendered, untrusted-framed evidence; ``""`` when the queue answered
    and nothing was relevant enough to show (the answer check's verdict, as in the
    per-prompt hook: the caller must not replace it with weaker matches); ``None``
    when the queue could not answer (no socket, no answer in time, an error), the
    one case where the command path may try instead."""
    try:
        from superlocalmemory.hooks.hook_daemon import owned_socket_path

        if owned_socket_path() is None:
            return None
        from superlocalmemory.core.recall_queue import RecallQueue
        from superlocalmemory.hooks import auto_recall_hook as ar

        queue = RecallQueue(ar._get_queue_db_path())
        try:
            request_id = queue.enqueue(
                query=query, limit_n=_RECALL_LIMIT, mode=ar._detect_mode(),
                agent_id="before_web_hook", session_id=session_id, priority="high",
                stall_timeout_s=_RECALL_TIMEOUT_SEC)
            result = queue.poll_result(request_id, timeout_s=_RECALL_TIMEOUT_SEC)
        finally:
            queue.close()
        if not isinstance(result, dict) or result.get("ok") is False:
            return None
        envelope = ar._format_envelope(result.get("results") or [], response=result, query=query)
        context = (envelope.get("hookSpecificOutput") or {}).get("additionalContext", "")
        return context if isinstance(context, str) else ""
    except Exception:  # noqa: BLE001 - fail open to the command path
        return None


#: Searches one conversation is stopped at; later ones run, with the memories beside the result.
WEB_STOPS = 5
STOP_NOTE = ("SuperLocalMemory already holds memories about this search. Read them first. If they "
             "answer it, do not search; if they may be out of date or are not enough, make the "
             "same call again and it will run.")
BESIDE_NOTE = ("SuperLocalMemory already holds memories about this. If they contradict the page, "
               "say so.")


def _answer(payload: dict[str, Any], query: str, memories: str) -> dict:
    """The memories in the shape a host delivers from PreToolUse (4.2.47).

    Plain text printed here never reached the agent: Claude Code and Codex read only JSON from
    this event. ``additionalContext`` arrives with the tool's result, after the web was used, so
    a search is returned once with the memories as the reason; the same search then runs."""
    out: dict[str, Any] = {"hookEventName": "PreToolUse"}
    tool = str(payload.get("tool_name") or "").lower().replace("_", "")
    if "search" in tool and _first_stop(str(payload.get("session_id") or ""), query):
        out.update(permissionDecision="deny",
                   permissionDecisionReason=f"{_SHIM_PREFIX}] {STOP_NOTE}\n\n{memories}")
    else:
        out["additionalContext"] = f"{_SHIM_PREFIX}] {BESIDE_NOTE}\n\n{memories}"
    if os.environ.get("SLM_CLIENT") == "copilot":  # its CLI reads the flat fields, VS Code the nested
        return {**{k: v for k, v in out.items() if k != "hookEventName"}, "hookSpecificOutput": out}
    return {"hookSpecificOutput": out}


def _first_stop(session_id: str, query: str) -> bool:
    """True once per search and conversation, at most ``WEB_STOPS`` times. Hashes only.
    False when it cannot be remembered: the same search must never be stopped twice."""
    import hashlib

    if not session_id:
        return False
    try:
        from superlocalmemory.hooks._outcome_common import session_state_dir

        folder = session_state_dir() / "web-stops"
        folder.mkdir(mode=0o700, exist_ok=True)
        for old in folder.iterdir():
            if time.time() - old.stat().st_mtime > 30 * 86400:
                old.unlink(missing_ok=True)
        path = folder / hashlib.sha256(session_id.encode()).hexdigest()[:24]
        seen = path.read_text(encoding="utf-8").split() if path.exists() else []
        mark = hashlib.sha256(" ".join(query.lower().split()).encode()).hexdigest()[:16]
        if mark in seen or len(seen) >= WEB_STOPS:
            return False
        fd = os.open(path, os.O_CREAT | os.O_WRONLY | os.O_TRUNC, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as out:
            out.write(" ".join([*seen, mark]))
        return True
    except (OSError, UnicodeError):
        return False


def main() -> int:
    """Entry point. Always returns 0 — fail-open contract."""
    try:
        payload = _read_input()
        query = _extract_query(payload)
        if len(query) < _MIN_QUERY_LEN:
            return 0

        preview = query[:_PREVIEW_CHARS].replace('"', "'")
        session_id = payload.get("session_id")
        started = time.monotonic()

        l2_cached = _lookup_l2_web_cache(query)
        memory_evidence = _queue_context(query, session_id if isinstance(session_id, str)
                                         else "")
        if memory_evidence is None:
            left = _HOOK_BUDGET_SEC - (time.monotonic() - started)
            if left >= _MIN_FALLBACK_SEC:
                recalled = _run_recall(query, timeout=min(left, _RECALL_TIMEOUT_SEC))
                if recalled:
                    from superlocalmemory.core.injection import render_untrusted_text
                    memory_evidence = render_untrusted_text(
                        recalled,
                        source_type="before-web-recall",
                        source_id=preview,
                    )
        sections: list[str] = []
        if l2_cached:
            from superlocalmemory.core.injection import render_untrusted_text
            sections.append(
                "[SLM L2 CACHE HIT — fresh cached result already on disk]\n"
                + render_untrusted_text(
                    l2_cached,
                    source_type="before-web-l2-cache",
                    source_id=preview,
                )
            )
        if memory_evidence:
            sections.append(memory_evidence)
        if not sections:
            return 0
        sys.stdout.write(json.dumps(_answer(payload, query, "\n\n".join(sections))))
    except Exception:  # noqa: BLE001 — fail-open contract
        pass
    return 0
