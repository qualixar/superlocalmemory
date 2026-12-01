# Copyright (c) 2026 Varun Pratap Bhardwaj / Qualixar
# Licensed under AGPL-3.0-or-later - see LICENSE file
# Part of SuperLocalMemory V3 | https://qualixar.com | https://varunpratap.com

"""SLM v3.6.11 — Surface B: MCP Optimize Tools.

Five proxy-free tools exposing compression (reversible via CCR) and
routed-result caching WITHOUT touching ANTHROPIC_BASE_URL, so the full
1M context window is preserved on any Claude subscription.

Primary Claude conversation turns CANNOT be cached without a proxy.
These tools cache results the agent explicitly routes through SLM.

Fail-open: every tool body is wrapped in try/except Exception.
Any internal error returns the input unchanged with ok:False — never raises.
"""

from __future__ import annotations

import hashlib
import logging
import threading
import time

from superlocalmemory.core.admission import admits
from superlocalmemory.core.operation_request import OperationKind
from superlocalmemory.mcp.agent_context import get_current_agent_id
from superlocalmemory.mcp.remote_caller import current_remote_key_id
from superlocalmemory.mcp.tool_hints import ADDS, READ_ONLY, SETS
from superlocalmemory.optimize.cache.freshness import (
    SEMANTIC_ELIGIBLE_TAG,
    extract_file_path,
    is_file_backed_request,
    is_semantic_eligible_key,
    normalize_semantic_query,
    pack_file_envelope,
    unpack_and_verify_freshness,
)
from superlocalmemory.optimize.compress.ccr import _UUID4_RE, CCRStore
from superlocalmemory.optimize.compress.router import CompressRouter as CompressRouter
from superlocalmemory.optimize.compress.router import CompressTextResult as CompressTextResult
from superlocalmemory.optimize.storage.db import CacheDB, _normalize_tenant_id
from superlocalmemory.optimize.storage.provenance import active_profile_id

logger = logging.getLogger("slm.mcp.tools_optimize")

# ─── Size caps (CWE-400 guards) ───────────────────────────────────────────────

_MAX_COMPRESS_BYTES: int = 1_000_000
_MAX_KV_VALUE_BYTES: int = 1_000_000
_MAX_KV_KEY_CHARS: int = 512
_SEMANTIC_KV_MIN_FLOOR: float = 0.92

# ─── Exported tool name list (used by server.py + tests) ─────────────────────

_OPTIMIZE_TOOL_NAMES = (
    "slm_compress",
    "slm_retrieve",
    "slm_cache_set",
    "slm_cache_get",
    "slm_optimize_stats",
)

# ─── In-module KV counters (thread-safe; MetricsCollector is process-scoped) ─

_kv_lock = threading.Lock()
_kv_hits: int = 0
_kv_misses: int = 0
_kv_semantic_hits: int = 0
_kv_stale_evictions: int = 0
_kv_tokens_saved: int = 0
_kv_embedder: object | None = None
_kv_embedder_lock = threading.Lock()


def _estimate_tokens(text_bytes: bytes) -> int:
    """Fast deterministic token estimate (~4 bytes/token) for KV savings telemetry."""
    return max(1, len(text_bytes) // 4) if text_bytes else 0


def _semantic_config_enabled() -> bool:
    """True when OptimizeConfig enables semantic cache (fail-open False)."""
    try:
        from superlocalmemory.optimize.config.store import ConfigStore

        return bool(ConfigStore().get().semantic_enabled)
    except Exception:
        return False


def _embed_kv_text(text: str) -> bytes | None:
    """Embed *text* into float32 bytes for scoped semantic KV lookup. Fail-open."""
    global _kv_embedder
    if not text or len(text.strip()) < 4:
        return None
    try:
        import numpy as np

        with _kv_embedder_lock:
            if _kv_embedder is None:
                from superlocalmemory.optimize.cache.semantic_embedder import (
                    LazySemanticEmbedder,
                )

                _kv_embedder = LazySemanticEmbedder()
            embedder = _kv_embedder
        vec = embedder(text)
        if vec is None:
            return None
        arr = np.asarray(vec, dtype=np.float32)
        if arr.size == 0 or not np.all(np.isfinite(arr)):
            return None
        norm = float(np.linalg.norm(arr))
        if norm <= 0.0:
            return None
        return (arr / norm).astype(np.float32).tobytes()
    except Exception as exc:  # noqa: BLE001 - fail-open when embedder/numpy absent
        logger.debug("KV semantic embedding skipped (fail-open): %s", exc)
        return None


def _active_keepalive_window() -> tuple[float, float]:
    """Return ``(started_at, expires_at)`` for an active keep-alive window, else ``(0.0, 0.0)``."""
    try:
        from superlocalmemory.optimize.config.store import ConfigStore

        cfg = ConfigStore().get()
        now = time.time()
        if cfg.keepalive_enabled and cfg.keepalive_expires_at > now and cfg.keepalive_window_hours > 0:
            exp = float(cfg.keepalive_expires_at)
            started = max(0.0, exp - float(cfg.keepalive_window_hours) * 3600.0)
            return started, exp
        return 0.0, 0.0
    except Exception:
        return 0.0, 0.0


def _keepalive_summary() -> dict:
    """Return a compact, fail-open keep-alive status dict for slm_optimize_stats."""
    try:
        from superlocalmemory.optimize.config.store import ConfigStore

        cfg = ConfigStore().get()
        now = time.time()
        remaining = max(0, int(cfg.keepalive_expires_at - now)) if cfg.keepalive_enabled else 0
        active = bool(cfg.keepalive_enabled and remaining > 0)
        return {
            "active": active,
            "window_hours": int(cfg.keepalive_window_hours) if active else 0,
            "remaining_seconds": remaining,
            "upstream_ping": bool(cfg.keepalive_upstream_ping) if active else False,
        }
    except Exception:
        return {
            "active": False,
            "window_hours": 0,
            "remaining_seconds": 0,
            "upstream_ping": False,
        }


def _tenant() -> str:
    """Whose cache and reversible-compression store this request uses.

    On this computer that is the agent (``/mcp/<agent>``, else ``SLM_AGENT_ID``).
    A caller on another computer chooses its ``/mcp/<agent>`` segment freely, so
    its tenant is also keyed by the remote key that authenticated it: a remote
    key can never read or overwrite a local agent's entries, nor another key's.
    ``:`` never occurs in a URL-derived agent id, so no local agent can name
    this tenant from a URL either.
    """
    # get_current_agent_id() never returns ""; "mcp_client" is its stdio sentinel.
    agent = get_current_agent_id()
    key_id = current_remote_key_id()
    if key_id is None:
        user = _signed_in_user()
        # A signed-in person's entries are theirs: the agent segment is chosen
        # by the caller, so it alone must not open another person's cached
        # originals (4.1.25 audit OPS-08). No session: unchanged address.
        return f"user:{user}:{agent}" if user else agent
    return f"remote:{key_id}:{agent}"


def _signed_in_user() -> str:
    """The signed-in user's id when the caller is held to a user, else ``""``."""
    from superlocalmemory.core.actor_context import Transport
    from superlocalmemory.core.admission import caller_actor

    actor, mode = caller_actor(Transport.MCP)
    return actor.principal_id if mode == "company" and actor.is_authenticated else ""


def _kv_location(key: str) -> tuple[str, str]:
    """``(cache_key, normalized tenant)`` for a ``slm_cache_*`` entry.

    Local entries keep their pre-4.1.20 address, so existing caches still hit.
    Remote entries use their own prefix, so the hashed key cannot collide with
    a local agent's entry whatever the agent or key text.
    """
    tenant = _tenant()
    prefix = "mcpkv-remote" if current_remote_key_id() is not None else "mcpkv"
    cache_key = hashlib.sha256(f"{prefix}:{tenant}:{key}".encode()).hexdigest()
    return cache_key, _normalize_tenant_id(tenant)


# ─── Tool registration ────────────────────────────────────────────────────────


def register_optimize_tools(server) -> None:
    """Register the 5 Surface B optimize tools on *server*.

    *server* is duck-typed: must support @server.tool() decorator pattern.
    Compatible with FastMCP, _FilteredServer, and test _MockServer.
    """

    @server.tool(title="Compress Text", annotations=ADDS)
    @admits(OperationKind.CONSOLIDATE)
    async def slm_compress(
        content: str,
        mode: str = "auto",
        reversible: bool = True,
        ttl_seconds: int = 86400,
    ) -> dict:
        """Compress text with one tenant-scoped, TTL-bound recovery copy.

        mode: normalize, auto or aggressive (daemon configuration controls models).
        reversible keeps changed original bytes; ttl_seconds defaults to one day.
        Returned byte_exact distinguishes unchanged bytes from normalized prose.
        """
        from superlocalmemory.mcp.compression_service import CompressionContext, compress

        ctx = CompressionContext(
            CompressRouter,
            CompressTextResult,
            CCRStore,
            CacheDB,
            _tenant(),
            _MAX_COMPRESS_BYTES,
            active_profile_id(),
        )
        return compress(ctx, content, mode, reversible, ttl_seconds)

    @server.tool(title="Retrieve Compressed Text", annotations=READ_ONLY)
    async def slm_retrieve(ccr_id: str) -> dict:
        """Retrieve original text stored during a lossy slm_compress call.

        Do not log or share ccr_ids — they are unguessable session tokens, but
        if exposed they allow retrieval by anyone with the daemon's decryption key.

        Args:
            ccr_id: UUID4 returned by slm_compress when reversible=True.
        """
        try:
            if not ccr_id or not _UUID4_RE.match(ccr_id):
                return {
                    "ok": False,
                    "content": None,
                    "size_bytes": 0,
                    "error": "ccr_id must be a UUID4",
                }
            original = CCRStore.get_instance().retrieve(ccr_id, tenant_id=_tenant())
            if original is None:
                return {
                    "ok": False,
                    "content": None,
                    "size_bytes": 0,
                    "error": "not found (expired / never stored / wrong id)",
                }
            size = len(original)
            try:
                text = original.decode("utf-8")
            except UnicodeDecodeError:
                text = original.decode("latin-1")
            return {"ok": True, "content": text, "size_bytes": size, "error": None}

        except Exception as exc:
            logger.error("slm_retrieve failed (fail-open): %s", exc)
            return {
                "ok": False,
                "content": None,
                "size_bytes": 0,
                "error": f"internal error: {exc}",
            }

    @server.tool(title="Cache Value", annotations=SETS)
    @admits(OperationKind.REMEMBER)
    async def slm_cache_set(
        key: str,
        value: str,
        ttl_seconds: int = 86400,
        source_path: str | None = None,
        semantic_key: str | None = None,
        expected_mtime_ns: int | None = None,
    ) -> dict:
        """Cache a result you want to reuse (tool output, file read, search result).

        File-backed entries (``source_path`` or ``file:<abs_path>`` keys)
        automatically record ``(realpath, dev, ino, mtime_ns, size)`` and
        register a ``file:<path>`` tag so any edit evicts stale content
        immediately (zero quality degradation). Non-code entries in allowlisted
        prose namespaces (``search:``, ``url:``, ``query:``, ``web:``, ``doc:``)
        can also be indexed for scoped semantic L2 fallback when semantic
        caching is enabled or ``semantic_key`` is supplied.

        Do not cache secrets, credentials, or ccr_ids via this tool.

        Args:
            key: Cache key (max 512 chars). Namespaced per agent automatically.
            value: Value to store as string (max 1MB).
            ttl_seconds: Time-to-live in seconds (default 24h).
            source_path: Optional absolute file path for automatic mtime freshness verification.
            semantic_key: Optional prose query text to index for semantic fallback (never used for file/code keys).
            expected_mtime_ns: Optional mtime_ns captured at read time to reject TOCTOU stale writes.
        """
        try:
            if not key or len(key) > _MAX_KV_KEY_CHARS:
                return {
                    "ok": False,
                    "stored": False,
                    "note": f"key must be 1–{_MAX_KV_KEY_CHARS} chars",
                }
            if current_remote_key_id() is not None and is_file_backed_request(key, source_path):
                return {
                    "ok": False,
                    "stored": False,
                    "note": "file-backed cache guards are local-only and refused for remote callers",
                }
            value_bytes = value.encode("utf-8")
            if len(value_bytes) > _MAX_KV_VALUE_BYTES:
                return {"ok": False, "stored": False, "note": "value exceeds 1MB limit"}

            cache_key, norm_tid = _kv_location(key)
            now = time.time()
            ttl_exp = now + ttl_seconds

            stored_bytes, file_tag, reject_reason = pack_file_envelope(
                value_bytes,
                key,
                source_path,
                expected_mtime_ns=expected_mtime_ns,
            )
            if reject_reason is not None:
                return {
                    "ok": False,
                    "stored": False,
                    "file_guarded": False,
                    "semantic_indexed": False,
                    "note": f"refused to cache unverifiable/stale file ({reject_reason})",
                }

            explicit_sem = isinstance(semantic_key, str) and bool(semantic_key.strip())
            sem_eligible = is_semantic_eligible_key(key, source_path)
            will_index_sem = sem_eligible and (explicit_sem or _semantic_config_enabled())

            tags = ["mcp-kv"]
            if file_tag:
                tags.append(file_tag)
            if will_index_sem:
                tags.append(SEMANTIC_ELIGIBLE_TAG)

            db = CacheDB.get_default()
            # If overwriting an existing entry, clear any previous semantic vector
            # so a repurposed key can never surface stale semantic hits.
            prev_entry_id = db.get_entry_id(cache_key, norm_tid)
            if isinstance(prev_entry_id, str) and prev_entry_id:
                db.vec_delete(prev_entry_id)

            db.set(
                cache_key,
                norm_tid,
                stored_bytes,
                model="mcp-kv",
                ttl_expires=ttl_exp,
                tags=tags,
                profile_id=active_profile_id(),
            )
            # ``tag_json`` is descriptive only; tag invalidation joins the
            # normalized llmcache_tags index. Register in a single call.
            db.tag_register(cache_key, norm_tid, tags)

            semantic_indexed = False
            if will_index_sem:
                query_text = (
                    semantic_key.strip()
                    if explicit_sem and isinstance(semantic_key, str)
                    else normalize_semantic_query(key)
                )
                entry_id = db.get_entry_id(cache_key, norm_tid)
                if isinstance(entry_id, str) and entry_id:
                    vec_bytes = _embed_kv_text(query_text)
                    if vec_bytes is not None:
                        db.vec_add(
                            entry_id,
                            f"kvsem:{norm_tid}",
                            vec_bytes,
                            {"dim": len(vec_bytes) // 4, "model": "slm-kv-semantic"},
                        )
                        semantic_indexed = True

            return {
                "ok": True,
                "stored": True,
                "file_guarded": file_tag is not None,
                "semantic_indexed": semantic_indexed,
                "note": None,
            }

        except Exception as exc:
            logger.error("slm_cache_set failed (fail-open): %s", exc)
            return {"ok": False, "stored": False, "note": f"internal error: {exc}"}

    @server.tool(title="Get Cached Value", annotations=READ_ONLY)
    async def slm_cache_get(
        key: str,
        source_path: str | None = None,
        semantic_fallback: bool | None = None,
        min_similarity: float = _SEMANTIC_KV_MIN_FLOOR,
    ) -> dict:
        """Retrieve a previously cached result.

        Performs exact SHA-256 lookup first. For file-backed requests
        (``file:`` keys or ``source_path``), requires a valid freshness envelope
        and verifies live ``(realpath, dev, ino, mtime_ns, size)``, auto-evicting
        stale or unguarded entries. On exact miss for allowlisted prose
        namespaces, optionally checks scoped semantic L2 vectors at >= 0.92
        cosine similarity. Returns hit:False (never raises) on miss or error.
        """
        global _kv_hits, _kv_misses, _kv_semantic_hits, _kv_stale_evictions, _kv_tokens_saved
        try:
            if not key or len(key) > _MAX_KV_KEY_CHARS:
                return {
                    "ok": False,
                    "hit": False,
                    "value": None,
                    "note": f"key must be 1–{_MAX_KV_KEY_CHARS} chars",
                }
            cache_key, norm_tid = _kv_location(key)
            file_backed = is_file_backed_request(key, source_path)
            if current_remote_key_id() is not None and file_backed:
                return {
                    "ok": False,
                    "hit": False,
                    "value": None,
                    "note": "file-backed cache guards are local-only and refused for remote callers",
                }
            expected_path = extract_file_path(key, source_path) if file_backed else None

            db = CacheDB.get_default()
            ka_started, ka_exp = _active_keepalive_window()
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
            if blob is not None:
                payload, is_fresh, stale_reason = unpack_and_verify_freshness(
                    blob,
                    require_file_envelope=file_backed,
                    expected_path=expected_path,
                )
                if not is_fresh:
                    db.delete(cache_key, norm_tid)
                    with _kv_lock:
                        _kv_misses += 1
                        _kv_stale_evictions += 1
                    db.kv_counter_incr("kv_misses")
                    db.kv_counter_incr("kv_stale_evictions")
                    return {
                        "ok": True,
                        "hit": False,
                        "value": None,
                        "stale_evicted": True,
                        "note": f"stale file cache evicted ({stale_reason})",
                    }
                saved_tok = _estimate_tokens(payload)
                with _kv_lock:
                    _kv_hits += 1
                    _kv_tokens_saved += saved_tok
                db.kv_counter_incr("kv_hits")  # M2: durable across restarts
                if saved_tok > 0:
                    db.kv_counter_incr("kv_tokens_saved", saved_tok)
                return {
                    "ok": True,
                    "hit": True,
                    "value": payload.decode("utf-8"),
                    "cache_tier": "exact",
                    "note": None,
                }

            # Scoped semantic L2 fallback — strictly allowlisted prose namespaces only.
            allow_sem = (
                not file_backed
                and is_semantic_eligible_key(key, source_path)
                and (
                    semantic_fallback is True
                    or (semantic_fallback is None and _semantic_config_enabled())
                )
            )
            if allow_sem:
                threshold = max(_SEMANTIC_KV_MIN_FLOOR, min(1.0, float(min_similarity)))
                vec_bytes = _embed_kv_text(normalize_semantic_query(key))
                if vec_bytes is not None:
                    matches = db.vec_search(f"kvsem:{norm_tid}", vec_bytes, top_k=3)
                    now = time.time()
                    eff_cutoff = min(now, ka_started) if (ka_exp > now and ka_started > 0.0) else now
                    for entry_id, score in matches:
                        if score < threshold:
                            break
                        row = db.get_by_id(entry_id)
                        if row is None or row.tenant_id != norm_tid:
                            continue
                        if SEMANTIC_ELIGIBLE_TAG not in (row.tags or []):
                            continue
                        if row.ttl_expires is not None and row.ttl_expires <= eff_cutoff:
                            continue
                        payload, is_fresh, _ = unpack_and_verify_freshness(row.value)
                        if not is_fresh:
                            continue
                        saved_tok = _estimate_tokens(payload)
                        with _kv_lock:
                            _kv_hits += 1
                            _kv_semantic_hits += 1
                            _kv_tokens_saved += saved_tok
                        db.kv_counter_incr("kv_hits")
                        db.kv_counter_incr("kv_semantic_hits")
                        if saved_tok > 0:
                            db.kv_counter_incr("kv_tokens_saved", saved_tok)
                        return {
                            "ok": True,
                            "hit": True,
                            "value": payload.decode("utf-8"),
                            "cache_tier": "semantic",
                            "similarity": round(float(score), 4),
                            "note": None,
                        }

            with _kv_lock:
                _kv_misses += 1
            db.kv_counter_incr("kv_misses")  # M2: durable across restarts
            return {"ok": True, "hit": False, "value": None, "note": None}

        except Exception as exc:
            logger.error("slm_cache_get failed (fail-open): %s", exc)
            return {
                "ok": False,
                "hit": False,
                "value": None,
                "note": f"internal error: {exc}",
            }

    @server.tool(title="Get Optimization Stats", annotations=READ_ONLY)
    async def slm_optimize_stats() -> dict:
        """Return compression and cache statistics.

        Proxy/compress AND KV stats are daemon-persisted (accurate across
        restarts). KV counters fall back to this session's in-memory tally if
        the persisted counters can't be read.
        """
        try:
            db = CacheDB.get_default()
            from superlocalmemory.optimize.metrics.mcp_compression import snapshot_with_mcp

            snap = snapshot_with_mcp(db, db.metrics_load())
            # M2: prefer the durable KV counters; fall back to session counters.
            persisted = db.kv_counters_load()
            with _kv_lock:
                kv_h = persisted.get("kv_hits", _kv_hits)
                kv_m = persisted.get("kv_misses", _kv_misses)
                kv_sem = persisted.get("kv_semantic_hits", _kv_semantic_hits)
                kv_evict = persisted.get("kv_stale_evictions", _kv_stale_evictions)
                kv_tok = persisted.get("kv_tokens_saved", _kv_tokens_saved)
            ka = _keepalive_summary()
            ka["refreshes"] = int(persisted.get("keepalive_refreshes", 0))
            ka["upstream_pings"] = int(persisted.get("keepalive_upstream_pings", 0))
            return {
                "ok": True,
                "compress_runs": snap.compress_runs,
                "tokens_saved_compress": snap.tokens_saved_compress,
                "cache_proxy_hits": snap.hits,
                "cache_proxy_misses": snap.misses,
                "cache_kv_hits": kv_h,
                "cache_kv_misses": kv_m,
                "cache_kv_semantic_hits": kv_sem,
                "cache_kv_stale_evictions": kv_evict,
                "tokens_saved_kv": kv_tok,
                "keepalive": ka,
                "ccr_note": ("CCR entry count not tracked per-session; see daemon /api/v1/metrics"),
                "note": "proxy and kv stats are daemon-persisted across restarts",
            }
        except Exception as exc:
            logger.error("slm_optimize_stats failed (fail-open): %s", exc)
            return {
                "ok": False,
                "compress_runs": 0,
                "tokens_saved_compress": 0,
                "cache_proxy_hits": 0,
                "cache_proxy_misses": 0,
                "cache_kv_hits": 0,
                "cache_kv_misses": 0,
                "cache_kv_semantic_hits": 0,
                "cache_kv_stale_evictions": 0,
                "tokens_saved_kv": 0,
                "keepalive": {"active": False, "window_hours": 0, "remaining_seconds": 0},
                "ccr_note": None,
                "note": f"internal error: {exc}",
            }
