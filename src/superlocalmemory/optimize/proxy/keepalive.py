# Copyright (c) 2026 Varun Pratap Bhardwaj / Qualixar
# Licensed under AGPL-3.0-or-later - see LICENSE file
# Part of SuperLocalMemory V3 | https://qualixar.com | https://varunpratap.com

"""keepalive.py — Configurable 3h / 6h / 9h Cache Keep-Alive Manager (v4.2.35).

Hardened after independent Codex gpt-6.2-sol audit:
  1. **Local L2 Cache Keep-Alive (default whenever keep-alive is ON, $0 API cost)**:
     Extends ``ttl_expires`` on active entries in ``llmcache.db`` on the
     configured ``keepalive_interval_seconds`` cadence (decoupled from the 30s
     expiry/ping check). Newly written MCP KV entries also honor the active
     keep-alive window directly without requiring the proxy.
  2. **Proxy Upstream L1 Prompt-Cache Keep-Alive (opt-in ``keepalive_upstream_ping``)**:
     Preserves cacheable prefix structure (``system``, ``tools``, and messages
     up through the last ``cache_control`` breakpoint), keys sessions by prefix
     fingerprint so distinct conversations do not clobber each other, rechecks
     deadline and opt-in right before every send, clears in-memory headers
     immediately on expiry or opt-out, and counts a refresh ONLY when upstream
     usage confirms ``cache_read_input_tokens > 0`` (or cache creation).
"""

from __future__ import annotations

import asyncio
import copy
import hashlib
import json
import logging
import time
from dataclasses import dataclass
from typing import Any

from superlocalmemory.optimize.config.schema import OptimizeConfig
from superlocalmemory.optimize.storage.db import CacheDB

logger = logging.getLogger("slm.optimize.proxy.keepalive")

VALID_KEEPALIVE_HOURS: tuple[int, ...] = (3, 6, 9)
_MAX_TRACKED_SESSIONS: int = 3
_ANTHROPIC_IDLE_TRIGGER_S: float = 225.0  # 3m45s — safely inside 5m Anthropic TTL
_WAKEUP_SECONDS: float = 30.0


@dataclass
class _TrackedUpstreamSession:
    """In-memory only snapshot of an active proxy-routed cacheable prefix."""

    session_key: str
    provider: str
    upstream_url: str
    headers: dict[str, str]
    ping_body: dict[str, Any]
    last_activity_at: float
    last_ping_at: float = 0.0
    idle_trigger_seconds: float = _ANTHROPIC_IDLE_TRIGGER_S


def _is_valid_cache_control(val: Any) -> bool:
    """True only for a non-null Anthropic cache_control object with a non-empty type."""
    return isinstance(val, dict) and isinstance(val.get("type"), str) and bool(val["type"].strip())


def _blocks_have_cache_control(val: Any) -> bool:
    """True when a system/tools/content block list carries a valid cache_control breakpoint."""
    if _is_valid_cache_control(val):
        return True
    if isinstance(val, dict):
        return _is_valid_cache_control(val.get("cache_control"))
    if isinstance(val, list):
        return any(isinstance(b, dict) and _is_valid_cache_control(b.get("cache_control")) for b in val)
    return False


def _msg_has_cache_control(msg: Any) -> bool:
    if not isinstance(msg, dict):
        return False
    if _is_valid_cache_control(msg.get("cache_control")):
        return True
    return _blocks_have_cache_control(msg.get("content"))


def _trim_msg_to_breakpoint(msg: dict[str, Any]) -> dict[str, Any]:
    """Return a copy of *msg* truncated through its last valid cache_control block."""
    cloned = copy.deepcopy(msg)
    content = cloned.get("content")
    if isinstance(content, list):
        last_block = -1
        for i, block in enumerate(content):
            if isinstance(block, dict) and _is_valid_cache_control(block.get("cache_control")):
                last_block = i
        if last_block >= 0:
            cloned["content"] = content[: last_block + 1]
    return cloned


def _build_anthropic_ping_body(body: dict[str, Any]) -> tuple[dict[str, Any], str] | None:
    """Build a minimal 1-output-token prefix refresh payload preserving cache breakpoints.

    Requires at least one valid non-null ``cache_control`` breakpoint in ``system``,
    ``tools``, or ``messages`` so plain uncached requests NEVER trigger billable pings.
    """
    model = body.get("model")
    if not isinstance(model, str) or not model:
        return None

    system = body.get("system")
    tools = body.get("tools")
    messages = body.get("messages")

    last_bp_idx = -1
    if isinstance(messages, list):
        for idx, msg in enumerate(messages):
            if _msg_has_cache_control(msg):
                last_bp_idx = idx

    has_sys_bp = _blocks_have_cache_control(system)
    has_tools_bp = _blocks_have_cache_control(tools)
    if not (has_sys_bp or has_tools_bp or last_bp_idx >= 0):
        return None

    prefix_messages: list[dict[str, Any]] = []
    if last_bp_idx >= 0 and isinstance(messages, list):
        prefix_messages = copy.deepcopy(messages[:last_bp_idx])
        prefix_messages.append(_trim_msg_to_breakpoint(messages[last_bp_idx]))

    ping_messages = copy.deepcopy(prefix_messages)
    if not ping_messages or ping_messages[-1].get("role") != "user":
        ping_messages.append({"role": "user", "content": "."})

    ping: dict[str, Any] = {
        "model": model,
        "max_tokens": 1,
        "stream": False,
        "messages": ping_messages,
    }
    if system is not None:
        ping["system"] = copy.deepcopy(system)
    if tools is not None:
        ping["tools"] = copy.deepcopy(tools)

    # Hash ONLY the exact cached prefix through the breakpoint block so trailing
    # uncached blocks never split identical prefixes into duplicate ping sessions.
    fp_material = json.dumps(
        {
            "model": model,
            "system": system,
            "tools": tools,
            "prefix_messages": prefix_messages,
        },
        sort_keys=True,
        separators=(",", ":"),
        default=str,
    ).encode("utf-8")
    prefix_hash = hashlib.sha256(fp_material).hexdigest()[:12]
    return ping, prefix_hash


def _usage_confirms_cache_activity(resp: Any) -> bool:
    """True when Anthropic response usage confirms prompt cache read/creation."""
    try:
        data = resp.json() if hasattr(resp, "json") else None
        if not isinstance(data, dict):
            return False
        usage = data.get("usage")
        if not isinstance(usage, dict):
            return False
        read_tok = int(usage.get("cache_read_input_tokens") or 0)
        create_tok = int(usage.get("cache_creation_input_tokens") or 0)
        return (read_tok > 0) or (create_tok > 0)
    except Exception:
        return False


class CacheKeepAliveManager:
    """Background keep-alive engine attached to ``ProxyApp``."""

    def __init__(
        self,
        config: OptimizeConfig,
        *,
        http_client_getter: Any = None,
        db_getter: Any = None,
    ) -> None:
        self._config = config
        self._http_client_getter = http_client_getter
        self._db_getter = db_getter or CacheDB.get_default
        self._task: asyncio.Task | None = None
        self._stop_event = asyncio.Event()
        self._sessions: dict[str, _TrackedUpstreamSession] = {}
        self._refreshes: int = 0
        self._upstream_pings: int = 0
        self._last_tick_at: float = 0.0
        self._last_l2_refresh_at: float = 0.0

    def update_config(self, config: OptimizeConfig) -> None:
        """Hot-reload configuration; immediately wipe RAM credentials if disabled/expired."""
        self._config = config
        if not self.is_active() or not config.keepalive_upstream_ping:
            self._sessions.clear()

    def is_active(self, now: float | None = None) -> bool:
        """True when keep-alive is enabled and inside its time-bounded window."""
        ts = time.time() if now is None else now
        return bool(
            self._config.keepalive_enabled
            and self._config.keepalive_expires_at > ts
        )

    def remaining_seconds(self, now: float | None = None) -> int:
        ts = time.time() if now is None else now
        if not self._config.keepalive_enabled:
            return 0
        return max(0, int(self._config.keepalive_expires_at - ts))

    def status(self, now: float | None = None) -> dict[str, Any]:
        ts = time.time() if now is None else now
        active = self.is_active(ts)
        if not active or not self._config.keepalive_upstream_ping:
            self._sessions.clear()
        return {
            "active": active,
            "window_hours": int(self._config.keepalive_window_hours) if active else 0,
            "expires_at": float(self._config.keepalive_expires_at) if active else 0.0,
            "remaining_seconds": self.remaining_seconds(ts) if active else 0,
            "interval_seconds": int(self._config.keepalive_interval_seconds),
            "upstream_ping": bool(self._config.keepalive_upstream_ping) if active else False,
            "tracked_sessions": len(self._sessions) if active else 0,
            "refreshes": self._refreshes,
            "upstream_pings": self._upstream_pings,
            "last_tick_at": self._last_tick_at,
        }

    def record_proxy_activity(
        self,
        *,
        provider: str,
        tenant_id: str,
        upstream_url: str,
        fwd_headers: dict[str, str],
        body: dict[str, Any],
        now: float | None = None,
    ) -> None:
        """Record a cacheable proxy session in RAM only (never persisted to disk)."""
        if not self.is_active(now) or not self._config.keepalive_upstream_ping:
            self._sessions.clear()
            return
        if provider != "anthropic":
            return
        built = _build_anthropic_ping_body(body)
        if built is None:
            return
        ping_body, prefix_hash = built

        ts = time.time() if now is None else now
        model = str(body.get("model", ""))
        skey = f"{provider}:{tenant_id}:{model}:{prefix_hash}"
        safe_headers = {
            k: v
            for k, v in fwd_headers.items()
            if k.lower() != "content-length"
        }
        self._sessions[skey] = _TrackedUpstreamSession(
            session_key=skey,
            provider=provider,
            upstream_url=upstream_url,
            headers=safe_headers,
            ping_body=ping_body,
            last_activity_at=ts,
            idle_trigger_seconds=_ANTHROPIC_IDLE_TRIGGER_S,
        )
        if len(self._sessions) > _MAX_TRACKED_SESSIONS:
            oldest_key = min(
                self._sessions,
                key=lambda k: self._sessions[k].last_activity_at,
            )
            self._sessions.pop(oldest_key, None)

    async def tick(self, now: float | None = None) -> dict[str, Any]:
        """Run one keep-alive maintenance cycle (L2 TTL extension + optional L1 ping)."""
        ts = time.time() if now is None else now
        self._last_tick_at = ts

        if not self.is_active(ts):
            self._sessions.clear()
            return {"active": False, "l2_refreshed": 0, "upstream_pings": 0}

        if not self._config.keepalive_upstream_ping:
            self._sessions.clear()

        l2_refreshed = 0
        # Honor configured keepalive_interval_seconds for L2 DB maintenance sweeps.
        if (
            self._last_l2_refresh_at == 0.0
            or (ts - self._last_l2_refresh_at) >= float(self._config.keepalive_interval_seconds)
        ):
            self._last_l2_refresh_at = ts
            try:
                db = self._db_getter()
                l2_refreshed = int(
                    db.extend_active_ttls(self._config.keepalive_expires_at, now=ts)
                )
                if l2_refreshed > 0:
                    self._refreshes += l2_refreshed
                    db.kv_counter_incr("keepalive_refreshes", l2_refreshed)
            except Exception as exc:  # noqa: BLE001 - fail-open
                logger.debug("keepalive L2 refresh failed (non-fatal): %s", exc)

        pings_sent = 0
        if self._config.keepalive_upstream_ping and self._sessions:
            client = self._http_client_getter() if self._http_client_getter else None
            if client is not None:
                drop_keys: list[str] = []
                for skey, sess in list(self._sessions.items()):
                    # Re-check deadline and opt-in right before every send.
                    live_ts = time.time() if now is None else now
                    if not self.is_active(live_ts) or not self._config.keepalive_upstream_ping:
                        self._sessions.clear()
                        break
                    idle_s = live_ts - max(sess.last_activity_at, sess.last_ping_at)
                    if idle_s < sess.idle_trigger_seconds:
                        continue
                    try:
                        payload = json.dumps(sess.ping_body).encode("utf-8")
                        hdrs = dict(sess.headers)
                        hdrs["content-type"] = "application/json"
                        hdrs["content-length"] = str(len(payload))
                        resp = await client.post(
                            sess.upstream_url,
                            headers=hdrs,
                            content=payload,
                            timeout=15.0,
                        )
                        if 200 <= resp.status_code < 300:
                            sess.last_ping_at = live_ts
                            if _usage_confirms_cache_activity(resp):
                                pings_sent += 1
                                self._upstream_pings += 1
                                try:
                                    self._db_getter().kv_counter_incr(
                                        "keepalive_upstream_pings", 1
                                    )
                                except Exception:
                                    pass
                        else:
                            logger.warning(
                                "keepalive upstream ping got HTTP %s for %s; pausing session",
                                resp.status_code,
                                skey,
                            )
                            drop_keys.append(skey)
                    except Exception as exc:  # noqa: BLE001
                        logger.debug("keepalive upstream ping error (non-fatal): %s", exc)
                        drop_keys.append(skey)
                for k in drop_keys:
                    self._sessions.pop(k, None)

        return {
            "active": True,
            "l2_refreshed": l2_refreshed,
            "upstream_pings": pings_sent,
        }

    async def start(self) -> None:
        """Start the background asyncio loop (idempotent)."""
        if self._task is not None and not self._task.done():
            return
        self._stop_event.clear()
        self._task = asyncio.create_task(self._run_loop(), name="slm-cache-keepalive")

    async def stop(self) -> None:
        """Stop the background loop and wipe all in-memory session snapshots."""
        self._stop_event.set()
        if self._task is not None:
            self._task.cancel()
            try:
                await self._task
            except (asyncio.CancelledError, Exception):
                pass
            self._task = None
        self._sessions.clear()

    async def _run_loop(self) -> None:
        """Wake periodically to enforce expiry cleanup, L2 refresh cadence, and L1 pings."""
        while not self._stop_event.is_set():
            try:
                try:
                    await asyncio.wait_for(self._stop_event.wait(), timeout=_WAKEUP_SECONDS)
                    break
                except asyncio.TimeoutError:
                    pass
                if self.is_active():
                    await self.tick()
                else:
                    # Immediately scrub any in-memory credentials once window expires.
                    self._sessions.clear()
            except asyncio.CancelledError:
                break
            except Exception as exc:  # noqa: BLE001 - never crash daemon loop
                logger.debug("keepalive loop tick error (non-fatal): %s", exc)
