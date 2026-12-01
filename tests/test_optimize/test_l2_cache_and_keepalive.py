# Copyright (c) 2026 Varun Pratap Bhardwaj / Qualixar
# Licensed under AGPL-3.0-or-later - see LICENSE file
# Part of SuperLocalMemory v4.2.35 — L2 Cache Freshness, Semantic Fallback, Keep-Alive

"""Comprehensive tests for SuperLocalMemory v4.2.35 cross-IDE L2 cache upgrades.

Covers:
  1. File-freshness envelope: exact hit when unchanged; auto-evict + miss when
     modified or deleted on disk (zero stale-code degradation).
  2. Automatic edit-time invalidation via ``post_tool_outcome_hook`` across
     Claude Code (`Edit`/`Write`) and Antigravity (`edit_file`/`write_file`).
  3. Scoped semantic L2 fallback: matches paraphrased `search:`/`query:` keys at
     >= 0.92 cosine similarity, NEVER fuzzy-matches `file:` or `code:` keys.
  4. `before_web_hook` L2 cache lookup for fresh `url:` / `search:` entries.
  5. 3h / 6h / 9h Cache Keep-Alive manager (L2 TTL extension, window expiry,
     optional upstream 1-token Anthropic prefix ping, and CLI `slm cache keepalive`).
"""

from __future__ import annotations

import json
import time
from argparse import Namespace
from unittest.mock import AsyncMock, MagicMock

import numpy as np
import pytest

from superlocalmemory.optimize.cache.freshness import (
    invalidate_file_cache_for_path,
    is_semantic_eligible_key,
)
from superlocalmemory.optimize.config.schema import OptimizeConfig
from superlocalmemory.optimize.proxy.keepalive import CacheKeepAliveManager
from superlocalmemory.optimize.storage.db import CacheDB


class _MockServer:
    def __init__(self) -> None:
        self._tools: dict = {}

    def tool(self, *args, **kwargs):
        def decorator(fn):
            self._tools[fn.__name__] = fn
            return fn
        return decorator


@pytest.fixture()
def isolated_cache_db(tmp_path, monkeypatch):
    """Isolated CacheDB in tmp_path so tests never touch ~/.superlocalmemory."""
    db_path = tmp_path / "llmcache.db"
    db = CacheDB(db_path=db_path)
    monkeypatch.setattr(
        "superlocalmemory.mcp.tools_optimize.CacheDB",
        type("IsolatedCDB", (), {"get_default": staticmethod(lambda: db)}),
    )
    import superlocalmemory.mcp.tools_optimize as mod

    mod._kv_hits = 0
    mod._kv_misses = 0
    mod._kv_semantic_hits = 0
    mod._kv_stale_evictions = 0
    mod._kv_tokens_saved = 0
    yield db
    db.close()


@pytest.fixture()
def opt_tools():
    from superlocalmemory.mcp.tools_optimize import register_optimize_tools

    srv = _MockServer()
    register_optimize_tools(srv)
    return srv._tools


# ─── 1. File freshness envelope & auto-eviction ──────────────────────────────


async def test_file_freshness_hit_then_auto_evict_on_modify_and_delete(
    opt_tools, isolated_cache_db, tmp_path, monkeypatch
):
    monkeypatch.setenv("SLM_AGENT_ID", "antigravity")
    f = tmp_path / "module.py"
    f.write_text("VALUE = 1\n", encoding="utf-8")

    key = f"file:{f}"
    r_set = await opt_tools["slm_cache_set"](key=key, value="VALUE = 1\n", ttl_seconds=3600)
    assert r_set["ok"] is True
    assert r_set["stored"] is True
    assert r_set["file_guarded"] is True

    # Unchanged file -> exact hit
    r_hit = await opt_tools["slm_cache_get"](key=key)
    assert r_hit["ok"] is True
    assert r_hit["hit"] is True
    assert r_hit["value"] == "VALUE = 1\n"
    assert r_hit["cache_tier"] == "exact"

    # Modify file on disk -> auto-evict + clean miss (zero stale code!)
    f.write_text("VALUE = 2  # edited\n", encoding="utf-8")
    r_stale = await opt_tools["slm_cache_get"](key=key)
    assert r_stale["ok"] is True
    assert r_stale["hit"] is False
    assert r_stale["value"] is None
    assert r_stale["stale_evicted"] is True

    # Re-cache updated file, then delete file -> auto-evict + clean miss
    await opt_tools["slm_cache_set"](key=key, value="VALUE = 2  # edited\n", ttl_seconds=3600)
    f.unlink()
    r_del = await opt_tools["slm_cache_get"](key=key)
    assert r_del["ok"] is True
    assert r_del["hit"] is False
    assert r_del["stale_evicted"] is True

    stats = await opt_tools["slm_optimize_stats"]()
    assert stats["ok"] is True
    assert stats["cache_kv_hits"] >= 1
    assert stats["cache_kv_stale_evictions"] == 2
    assert stats["tokens_saved_kv"] >= 1


# ─── 2. Edit-time invalidation via PostToolUse hook ──────────────────────────


async def test_edit_time_invalidation_evicts_cached_file(
    opt_tools, isolated_cache_db, tmp_path, monkeypatch
):
    monkeypatch.setenv("SLM_AGENT_ID", "antigravity")
    f = tmp_path / "config.py"
    f.write_text("DEBUG = False\n", encoding="utf-8")

    key = f"file:{f}"
    await opt_tools["slm_cache_set"](key=key, value="DEBUG = False\n", ttl_seconds=3600)
    assert (await opt_tools["slm_cache_get"](key=key))["hit"] is True

    # Simulate IDE edit-time invalidation hook (including relative path resolved against cwd!)
    evicted = invalidate_file_cache_for_path("config.py", db=isolated_cache_db, base_dir=str(tmp_path))
    assert evicted == 1
    assert (await opt_tools["slm_cache_get"](key=key))["hit"] is False


async def test_freshness_rejects_toctou_missing_file_and_unguarded_legacy_blob(
    opt_tools, isolated_cache_db, tmp_path, monkeypatch
):
    from superlocalmemory.mcp.tools_optimize import _kv_location

    monkeypatch.setenv("SLM_AGENT_ID", "antigravity")

    # 1. Missing file cannot be certified as cached
    missing = tmp_path / "does_not_exist.py"
    r_miss = await opt_tools["slm_cache_set"](key=f"file:{missing}", value="x = 1")
    assert r_miss["ok"] is False and r_miss["stored"] is False

    # 2. TOCTOU race: expected_mtime_ns mismatch rejects stale write
    f = tmp_path / "race.py"
    f.write_text("v1\n", encoding="utf-8")
    r_toctou = await opt_tools["slm_cache_set"](
        key=f"file:{f}", value="v1\n", expected_mtime_ns=123456789
    )
    assert r_toctou["ok"] is False and r_toctou["stored"] is False
    assert "source_changed" in (r_toctou["note"] or "")

    # 2b. Intervening edit between read and cache_set WITHOUT expected_mtime_ns
    # MUST still be rejected because live file SHA-256 differs from stale value_bytes!
    r_mismatch = await opt_tools["slm_cache_set"](
        key=f"file:{f}", value="stale_old_bytes_never_certified\n"
    )
    assert r_mismatch["ok"] is False and r_mismatch["stored"] is False
    assert "source_content_mismatch" in (r_mismatch["note"] or "")

    # 3. Pre-upgrade unguarded plain blob for a file: key MUST be auto-evicted as stale
    cache_key, norm_tid = _kv_location(f"file:{f}")
    isolated_cache_db.set(
        cache_key, norm_tid, b"stale plain pre-upgrade content",
        model="mcp-kv", ttl_expires=time.time() + 3600, tags=["mcp-kv"],
    )
    r_legacy = await opt_tools["slm_cache_get"](key=f"file:{f}")
    assert r_legacy["ok"] is True
    assert r_legacy["hit"] is False
    assert r_legacy["stale_evicted"] is True


def test_post_tool_outcome_hook_triggers_invalidation_for_antigravity_and_claude(monkeypatch):
    from superlocalmemory.hooks import post_tool_outcome_hook as hook

    called_paths: list[tuple[str, str | None]] = []
    monkeypatch.setattr(
        "superlocalmemory.optimize.cache.freshness.invalidate_file_cache_for_path",
        lambda p, base_dir=None: called_paths.append((p, base_dir)) or 1,
    )
    hook._invalidate_l2_file_cache("Edit", {"file_path": "/tmp/a.py"}, cwd="/repo")
    hook._invalidate_l2_file_cache("edit_file", {"Path": "rel/b.py"}, cwd="/repo")
    hook._invalidate_l2_file_cache("write_file", {"TargetFile": "/tmp/c.py"}, cwd="/repo")
    hook._invalidate_l2_file_cache("Read", {"file_path": "/tmp/ignored.py"}, cwd="/repo")

    assert called_paths == [("/tmp/a.py", "/repo"), ("rel/b.py", "/repo"), ("/tmp/c.py", "/repo")]


# ─── 3. Scoped semantic L2 fallback (strict allowlist; NEVER code/files) ─────


async def test_scoped_semantic_fallback_hits_paraphrased_search_but_blocks_code(
    opt_tools, isolated_cache_db, monkeypatch
):
    monkeypatch.setenv("SLM_AGENT_ID", "antigravity")

    # Deterministic toy embedder: close vectors for paraphrased queries, orthogonal otherwise
    def _fake_embed(text: str) -> bytes | None:
        t = text.lower()
        if "sqlite" in t or "wal" in t:
            v = np.array([0.99, 0.14, 0.0, 0.0], dtype=np.float32)
            if "concurrency" in t:
                v = np.array([0.985, 0.17, 0.0, 0.0], dtype=np.float32)
        else:
            v = np.array([0.0, 0.0, 1.0, 0.0], dtype=np.float32)
        v = v / np.linalg.norm(v)
        return v.astype(np.float32).tobytes()

    monkeypatch.setattr("superlocalmemory.mcp.tools_optimize._embed_kv_text", _fake_embed)
    monkeypatch.setattr("superlocalmemory.mcp.tools_optimize._semantic_config_enabled", lambda: True)

    # Store search result -> indexed semantically
    r_set = await opt_tools["slm_cache_set"](
        key="search:sqlite wal mode locking",
        value="WAL allows concurrent readers with one writer.",
        ttl_seconds=3600,
    )
    assert r_set["ok"] is True
    assert r_set["semantic_indexed"] is True

    # Paraphrased query -> exact miss -> semantic hit >= 0.92!
    r_sem = await opt_tools["slm_cache_get"](
        key="search:sqlite wal concurrency behavior",
        semantic_fallback=True,
    )
    assert r_sem["ok"] is True
    assert r_sem["hit"] is True
    assert r_sem["cache_tier"] == "semantic"
    assert r_sem["similarity"] >= 0.92
    assert "concurrent readers" in r_sem["value"]

    # Unrelated query -> miss
    r_miss = await opt_tools["slm_cache_get"](
        key="search:kubernetes pod scheduling",
        semantic_fallback=True,
    )
    assert r_miss["hit"] is False

    # Code / file / unprefixed keys MUST NEVER match semantically (strict allowlist!)
    assert is_semantic_eligible_key("file:/repo/sqlite_wal.py") is False
    assert is_semantic_eligible_key("code:sqlite_wal_concurrency") is False
    assert is_semantic_eligible_key("/repo/sqlite_wal.py") is False
    assert is_semantic_eligible_key("raw_unprefixed_key_sqlite_wal") is False
    r_file_miss = await opt_tools["slm_cache_get"](
        key="file:/repo/sqlite_wal_concurrency.py",
        semantic_fallback=True,
    )
    assert r_file_miss["hit"] is False

    stats = await opt_tools["slm_optimize_stats"]()
    assert stats["cache_kv_semantic_hits"] == 1


# ─── 4. Pre-web hook L2 cache check (strict tenant isolation!) ───────────────


async def test_before_web_hook_finds_fresh_l2_cached_search_and_isolates_tenants(
    opt_tools, isolated_cache_db, tmp_path, monkeypatch
):
    from superlocalmemory.hooks import before_web_hook as bw

    monkeypatch.setattr("superlocalmemory.infra.data_root.state_path", lambda name: tmp_path / name)
    monkeypatch.setattr(
        "superlocalmemory.optimize.storage.db.CacheDB.get_default",
        classmethod(lambda cls: isolated_cache_db),
    )

    monkeypatch.setenv("SLM_AGENT_ID", "antigravity")
    await opt_tools["slm_cache_set"](
        key="search:antigravity hook json schema",
        value="Use injectSteps with systemMessage.systemMessage in Antigravity 2.x.",
        ttl_seconds=3600,
    )

    # Same agent sees its own cached search
    hit_text = bw._lookup_l2_web_cache("antigravity hook json schema")
    assert "systemMessage" in hit_text

    # Different agent MUST NOT see antigravity's cached entry (P0-1 cross-agent isolation!)
    monkeypatch.setenv("SLM_AGENT_ID", "other_agent")
    assert bw._lookup_l2_web_cache("antigravity hook json schema") == ""


# ─── 5. 3h / 6h / 9h Cache Keep-Alive Manager ────────────────────────────────


async def test_keepalive_preserves_base_ttl_and_honors_active_window_then_off(isolated_cache_db):
    now = time.time()
    ka_started = now - 60.0       # keep-alive window started 60s ago
    ka_expires = ka_started + 6 * 3600

    # Entry 1: was ALIVE when the keep-alive window started (expired 5s ago)
    isolated_cache_db.set(
        "k1", "tenant1", b"cached-payload",
        model="mcp-kv", ttl_expires=now - 5, tags=["mcp-kv"],
    )
    # Entry 2: already EXPIRED 300s ago (BEFORE keep-alive started) -> MUST NOT be revived!
    isolated_cache_db.set(
        "k_old", "tenant1", b"stale-old-payload",
        model="mcp-kv", ttl_expires=now - 300, tags=["mcp-kv"],
    )

    # Without keep-alive -> base TTL enforced -> both miss
    assert isolated_cache_db.get_value("k1", "tenant1") is None
    assert isolated_cache_db.get_value("k_old", "tenant1") is None

    # With active 6h keep-alive window -> k1 kept alive, k_old NOT revived!
    assert (
        isolated_cache_db.get_value(
            "k1", "tenant1", keepalive_until=ka_expires, keepalive_started_at=ka_started
        )
        == b"cached-payload"
    )
    assert (
        isolated_cache_db.get_value(
            "k_old", "tenant1", keepalive_until=ka_expires, keepalive_started_at=ka_started
        )
        is None
    )

    # Turning keep-alive OFF immediately restores base TTL enforcement -> k1 misses again!
    assert isolated_cache_db.get_value("k1", "tenant1", keepalive_until=0.0) is None

    # Active entry count tracked cleanly by CacheKeepAliveManager and auto-expires
    isolated_cache_db.set(
        "k2", "tenant1", b"active-payload",
        model="mcp-kv", ttl_expires=now + 600, tags=["mcp-kv"],
    )
    cfg = OptimizeConfig(
        keepalive_enabled=True,
        keepalive_window_hours=6,
        keepalive_expires_at=now + 6 * 3600,
        keepalive_upstream_ping=False,
    )
    ka = CacheKeepAliveManager(cfg, db_getter=lambda: isolated_cache_db)
    res = await ka.tick(now=now + 60)
    assert res["active"] is True
    assert res["l2_refreshed"] == 1
    assert res["upstream_pings"] == 0

    expired = await ka.tick(now=now + 6 * 3600 + 10)
    assert expired["active"] is False
    assert ka.is_active(now + 6 * 3600 + 10) is False


async def test_keepalive_upstream_ping_preserves_breakpoints_verifies_usage_and_scrubs_creds(
    isolated_cache_db,
):
    now = 1_800_000_000.0
    cfg = OptimizeConfig(
        keepalive_enabled=True,
        keepalive_window_hours=3,
        keepalive_expires_at=now + 3 * 3600,
        keepalive_upstream_ping=True,
    )
    ok_resp = MagicMock(status_code=200)
    ok_resp.json.return_value = {"usage": {"cache_read_input_tokens": 12000, "output_tokens": 1}}
    mock_http = MagicMock()
    mock_http.post = AsyncMock(return_value=ok_resp)

    ka = CacheKeepAliveManager(
        cfg,
        http_client_getter=lambda: mock_http,
        db_getter=lambda: isolated_cache_db,
    )
    ka.record_proxy_activity(
        provider="anthropic",
        tenant_id="t1",
        upstream_url="https://api.anthropic.com/v1/messages",
        fwd_headers={"x-api-key": "sk-test", "anthropic-version": "2023-06-01"},
        body={
            "model": "claude-sonnet-5-5",
            "system": [{"type": "text", "text": "System prompt", "cache_control": {"type": "ephemeral"}}],
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "text",
                            "text": "Long context",
                            "cache_control": {"type": "ephemeral"},
                        }
                    ],
                },
                {"role": "assistant", "content": "Ack"},
                {"role": "user", "content": "Followup"},
            ],
        },
        now=now,
    )

    # 60s idle: too soon -> no ping
    r1 = await ka.tick(now=now + 60)
    assert r1["upstream_pings"] == 0
    assert mock_http.post.call_count == 0

    # 240s idle (>= 225s threshold): fires 1-token prefix ping preserving message cache_control!
    r2 = await ka.tick(now=now + 240)
    assert r2["upstream_pings"] == 1
    assert mock_http.post.call_count == 1
    sent_payload = json.loads(mock_http.post.call_args.kwargs["content"].decode("utf-8"))
    assert sent_payload["max_tokens"] == 1
    assert sent_payload["stream"] is False
    assert "system" in sent_payload
    # Message-level cache_control breakpoint was preserved!
    assert sent_payload["messages"][0]["content"][0]["cache_control"] == {"type": "ephemeral"}

    # Disabling upstream_ping while L2 window stays active immediately scrubs RAM credentials!
    ka.update_config(
        OptimizeConfig(
            keepalive_enabled=True,
            keepalive_window_hours=3,
            keepalive_expires_at=now + 3 * 3600,
            keepalive_upstream_ping=False,
        )
    )
    assert ka.status(now=now + 250)["tracked_sessions"] == 0


def test_cli_cache_keepalive_presets_roundtrip(tmp_path, monkeypatch, capsys):
    from superlocalmemory.cli import cache_cmd
    from superlocalmemory.optimize.config.store import ConfigStore

    cfg_path = tmp_path / "optimize.json"
    store = ConfigStore(config_path=cfg_path)
    db = CacheDB(db_path=tmp_path / "llmcache.db")
    monkeypatch.setattr(cache_cmd, "_get_store", lambda: store)
    monkeypatch.setattr(cache_cmd, "_get_cache_db", lambda: db)

    # Enable 9h window
    cache_cmd.cmd_cache_keepalive(Namespace(window="9h", upstream_ping=False, json=True))
    out = json.loads(capsys.readouterr().out)
    assert out["status"] == "ok"
    assert out["active"] is True
    assert out["window_hours"] == 9
    assert out["remaining_seconds"] == 9 * 3600

    # Check status
    cache_cmd.cmd_cache_keepalive(Namespace(window="status", upstream_ping=False, json=True))
    st = json.loads(capsys.readouterr().out)
    assert st["active"] is True
    assert st["window_hours"] == 9

    # Turn off
    cache_cmd.cmd_cache_keepalive(Namespace(window="off", upstream_ping=False, json=True))
    off = json.loads(capsys.readouterr().out)
    assert off["active"] is False
    db.close()
