# Copyright (c) 2026 Varun Pratap Bhardwaj / Qualixar
# Licensed under AGPL-3.0-or-later - see LICENSE file
# Part of SuperLocalMemory V3 | https://qualixar.com | https://varunpratap.com

"""L2 cache freshness envelope, semantic eligibility, and edit-time invalidation.

ISOLATION GUARANTEE: This module MUST NOT import from ``superlocalmemory.storage.models``.

Design goals (v4.2.35 — verified against Codex gpt-6.2-sol audit):
  1. Zero stale-code degradation: file-backed KV entries record
     ``(realpath, dev, ino, mtime_ns, size, sha256)``. On write, full-file
     entries also verify content against disk (and optional ``expected_mtime_ns``)
     so an intervening edit between read and cache-set can NEVER certify stale
     bytes. On read, any missing envelope, symlink retarget, inode/mtime/size
     change, or content hash mismatch auto-evicts immediately.
  2. Automatic edit-time invalidation: file-backed entries are tagged with
     ``file:<realpath>`` in ``llmcache_tags`` so any IDE's PostToolUse hook
     evicts them in <1ms, resolving relative edit paths against workspace ``cwd``.
  3. Zero fuzzy-code degradation: semantic L2 fallback enforces a strict
     ALLOWLIST of prose namespaces (``search:``, ``query:``, ``url:``, ``web:``,
     ``doc:``, ``docs:``, ``answer:``) on BOTH write and read with NO override.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
from pathlib import Path
from typing import Any

logger = logging.getLogger("slm.optimize.cache.freshness")

_FILE_ENVELOPE_MAGIC = b"\x00SLM_FILE_V1\x00"
_FILE_ENVELOPE_SEP = b"\x00"
_MAX_HASH_FILE_BYTES = 2 * 1024 * 1024  # 2 MB cap for synchronous sha256 verification

# Strict ALLOWLIST of prose/web namespaces eligible for semantic L2 fallback.
# Unprefixed keys, file paths, and code keys are NEVER semantically indexed or matched.
_SEMANTIC_ALLOWED_PREFIXES: tuple[str, ...] = (
    "search:",
    "query:",
    "url:",
    "web:",
    "doc:",
    "docs:",
    "answer:",
)

# Tag recorded on semantic-eligible cache entries so candidate retrieval verifies
# eligibility even if a key is later reused.
SEMANTIC_ELIGIBLE_TAG = "sem-eligible"

# Tool names across Claude Code, Antigravity, Codex, Cursor, and VS Code
# that mutate files on disk and should invalidate cached file reads.
FILE_MUTATING_TOOLS: frozenset[str] = frozenset({
    "Edit",
    "Write",
    "MultiEdit",
    "NotebookEdit",
    "edit_file",
    "write_file",
    "write_to_file",
    "replace_file_content",
    "multi_replace_file_content",
})


def is_file_backed_request(key: str, source_path: str | None = None) -> bool:
    """True whenever the caller explicitly references a file via *source_path* or ``file:``."""
    if isinstance(source_path, str) and source_path.strip():
        return True
    return isinstance(key, str) and key.startswith("file:")


def _is_sliced_file_key(key: str) -> bool:
    """True when a ``file:`` key names a line-range slice (e.g. ``file:/a.py#L10-L20``)."""
    return isinstance(key, str) and key.startswith("file:") and "#" in key


def extract_file_path(
    key: str,
    source_path: str | None = None,
    *,
    base_dir: str | None = None,
) -> str | None:
    """Resolve an absolute realpath if *source_path* or a ``file:`` key names a path."""
    raw: str | None = None
    if isinstance(source_path, str) and source_path.strip():
        raw = source_path.strip()
    elif isinstance(key, str) and key.startswith("file:"):
        candidate = key[len("file:"):].strip()
        if "#" in candidate:
            candidate = candidate.split("#", 1)[0].strip()
        if candidate:
            raw = candidate
    if not raw:
        return None
    try:
        expanded = os.path.expanduser(raw)
        if not os.path.isabs(expanded):
            if isinstance(base_dir, str) and base_dir.strip() and os.path.isdir(base_dir.strip()):
                expanded = os.path.join(base_dir.strip(), expanded)
            else:
                return None
        return os.path.realpath(expanded)
    except OSError:
        return None


def file_cache_tag(real_path: str) -> str:
    """Canonical tag stored in ``llmcache_tags`` for edit-time invalidation."""
    return f"file:{real_path}"


def _file_sha256_hex(real_path: str, file_size: int) -> str | None:
    """Compute SHA-256 of a bounded local file, returning None if too large/unreadable."""
    if file_size > _MAX_HASH_FILE_BYTES:
        return None
    try:
        with open(real_path, "rb") as fh:
            return hashlib.sha256(fh.read()).hexdigest()
    except OSError:
        return None


def pack_file_envelope(
    value_bytes: bytes,
    key: str,
    source_path: str | None = None,
    *,
    expected_mtime_ns: int | None = None,
) -> tuple[bytes, str | None, str | None]:
    """Attach file ``(realpath, dev, ino, mtime_ns, size, sha256)`` when file-backed.

    Returns ``(stored_bytes, file_tag, reject_reason)``.
    - For non-file keys: returns ``(value_bytes, None, None)`` byte-for-byte unchanged.
    - For file-backed keys: rejects if file is missing, if ``expected_mtime_ns``
      disagrees with live ``mtime_ns``, or (for full-file keys without ``#``
      slice when value is full-file bytes) if live file SHA-256 differs from
      ``value_bytes`` — preventing TOCTOU certification of stale bytes.
    """
    if not is_file_backed_request(key, source_path):
        return value_bytes, None, None

    real_path = extract_file_path(key, source_path)
    if not real_path:
        return b"", None, "file_path_not_absolute"
    try:
        st = os.stat(real_path)
    except OSError:
        return b"", None, "file_missing"

    if expected_mtime_ns is not None and st.st_mtime_ns != int(expected_mtime_ns):
        return b"", None, "source_changed_before_cache_set"

    live_hash = _file_sha256_hex(real_path, int(st.st_size))
    if live_hash is None:
        return b"", None, "file_unhashable_or_too_large"
    # For unsliced full-file writes (whether keyed by file: or source_path), confirm
    # the bytes match disk right now so an intervening edit can never stamp stale bytes.
    if not _is_sliced_file_key(key) and (key.startswith("file:") or len(value_bytes) == int(st.st_size)):
        val_hash = hashlib.sha256(value_bytes).hexdigest()
        if val_hash != live_hash:
            return b"", None, "source_content_mismatch"

    meta_dict: dict[str, Any] = {
        "p": real_path,
        "d": int(st.st_dev),
        "i": int(st.st_ino),
        "m": int(st.st_mtime_ns),
        "s": int(st.st_size),
    }
    if live_hash is not None:
        meta_dict["h"] = live_hash[:32]

    meta = json.dumps(meta_dict, separators=(",", ":")).encode("utf-8")
    packed = _FILE_ENVELOPE_MAGIC + meta + _FILE_ENVELOPE_SEP + value_bytes
    return packed, file_cache_tag(real_path), None


def unpack_and_verify_freshness(
    blob: bytes,
    *,
    require_file_envelope: bool = False,
    expected_path: str | None = None,
) -> tuple[bytes, bool, str | None]:
    """Unwrap an optional file freshness envelope and verify the file on disk.

    Returns ``(payload_bytes, is_fresh, stale_reason)``.
    Verifies realpath match, symlink target, ``st_dev``, ``st_ino``,
    ``st_mtime_ns``, ``st_size``, and stored content hash prefix when present.
    """
    if not blob.startswith(_FILE_ENVELOPE_MAGIC):
        if require_file_envelope:
            return b"", False, "unguarded_blob"
        return blob, True, None

    rest = blob[len(_FILE_ENVELOPE_MAGIC):]
    sep_idx = rest.find(_FILE_ENVELOPE_SEP)
    if sep_idx < 0:
        return b"", False, "malformed_envelope"

    meta_raw = rest[:sep_idx]
    payload = rest[sep_idx + 1:]
    try:
        meta = json.loads(meta_raw.decode("utf-8"))
        real_path = str(meta["p"])
        saved_mtime_ns = int(meta["m"])
        saved_size = int(meta["s"])
        saved_dev = meta.get("d")
        saved_ino = meta.get("i")
        saved_hash = meta.get("h")
    except (ValueError, KeyError, TypeError, UnicodeDecodeError):
        return b"", False, "corrupt_metadata"

    if expected_path is not None and real_path != expected_path:
        return b"", False, "path_mismatch"

    try:
        live_real = os.path.realpath(expected_path or real_path)
        if live_real != real_path:
            return b"", False, "symlink_retargeted"
        st = os.stat(real_path)
    except OSError:
        return b"", False, "file_missing"

    if st.st_mtime_ns != saved_mtime_ns or st.st_size != saved_size:
        return b"", False, "file_modified"
    if saved_dev is not None and int(st.st_dev) != int(saved_dev):
        return b"", False, "device_changed"
    if saved_ino is not None and int(st.st_ino) != int(saved_ino):
        return b"", False, "inode_changed"
    if isinstance(saved_hash, str) and saved_hash:
        live_hash = _file_sha256_hex(real_path, int(st.st_size))
        if live_hash is None or live_hash[:len(saved_hash)] != saved_hash:
            return b"", False, "content_changed"

    return payload, True, None


def is_semantic_eligible_key(
    key: str,
    source_path: str | None = None,
) -> bool:
    """True ONLY for strictly allowlisted prose/web namespaces (no bypasses)."""
    if source_path:
        return False
    low = (key or "").strip().lower()
    if len(low) < 8:
        return False
    return low.startswith(_SEMANTIC_ALLOWED_PREFIXES)


def normalize_semantic_query(key: str) -> str:
    """Strip allowlisted L2 namespace prefixes to produce clean text for embedding."""
    stripped = (key or "").strip()
    low = stripped.lower()
    for prefix in _SEMANTIC_ALLOWED_PREFIXES:
        if low.startswith(prefix):
            return stripped[len(prefix):].strip()
    return stripped


def extract_tool_file_path(tool_input: Any) -> str | None:
    """Extract a mutated file path from any IDE's tool_input dictionary."""
    if not isinstance(tool_input, dict):
        return None
    for field in ("file_path", "path", "Path", "TargetFile", "target_file", "notebook_path"):
        val = tool_input.get(field)
        if isinstance(val, str) and val.strip():
            return val.strip()
    return None


def invalidate_file_cache_for_path(
    file_path: str,
    db: Any | None = None,
    *,
    base_dir: str | None = None,
) -> int:
    """Evict any L2 cache entries tagged for *file_path*. Fail-open and fast (<1ms)."""
    if not isinstance(file_path, str) or not file_path.strip():
        return 0
    try:
        expanded = os.path.expanduser(file_path.strip())
        if not os.path.isabs(expanded):
            if isinstance(base_dir, str) and base_dir.strip() and os.path.isdir(base_dir.strip()):
                expanded = os.path.join(base_dir.strip(), expanded)
            else:
                expanded = os.path.abspath(expanded)
        real_path = os.path.realpath(expanded)
        if db is None:
            from superlocalmemory.infra.data_root import state_path
            from superlocalmemory.optimize.storage.db import LLMCACHE_DBNAME, CacheDB

            db_file = Path(state_path(LLMCACHE_DBNAME))
            if not db_file.is_file():
                return 0
            db = CacheDB.get_default()
        return int(db.invalidate_by_tag(file_cache_tag(real_path)))
    except Exception as exc:  # noqa: BLE001 - fail-open hook helper
        logger.debug("invalidate_file_cache_for_path failed (non-fatal): %s", exc)
        return 0
