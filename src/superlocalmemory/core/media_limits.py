# Copyright (c) 2026 Varun Pratap Bhardwaj / Qualixar
# Licensed under AGPL-3.0-or-later - see LICENSE file
# Part of SuperLocalMemory V3 | https://qualixar.com | https://varunpratap.com

"""How much pasted media a remote app may send, without the HTTP client.

Split from ``core/media_fetch`` (which re-exports these): the MCP tools check the
size in every ``slm mcp`` process, and only the daemon ever fetches a file.
"""

from __future__ import annotations

#: The most pasted (base64) data a remote app may send, measured after decoding.
MAX_REMOTE_BASE64_BYTES = 512 * 1024


def base64_decoded_size(data: str) -> int:
    """How many bytes ``data`` (base64 text) decodes to, without decoding it."""
    text = data.rstrip("=")
    return len(text) * 3 // 4


def too_large_for_remote(data: str | None) -> bool:
    return bool(data) and base64_decoded_size(data) > MAX_REMOTE_BASE64_BYTES


__all__ = ["MAX_REMOTE_BASE64_BYTES", "base64_decoded_size", "too_large_for_remote"]
