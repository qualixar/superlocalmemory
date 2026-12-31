# Copyright (c) 2026 Varun Pratap Bhardwaj / Qualixar
# Licensed under AGPL-3.0-or-later - see LICENSE file
# Part of SuperLocalMemory V3 | https://qualixar.com | https://varunpratap.com

"""Which local model Mode B writes its summaries with (#367).

Extraction used the configured provider, but every Mode B summary posted to Ollama's
``/api/generate`` whatever the provider was. llama.cpp, LM Studio and vLLM have no
such address, so their summaries always fell back to the extractive ones, and with a
cloud address configured the memory text was posted to that host.
"""

from __future__ import annotations

from typing import Any

OLLAMA = "ollama"
CONFIGURED = "configured"
NONE = "none"


def summary_route(config: Any) -> str:
    """``ollama``, ``configured`` (the provider's own API) or ``none`` (extractive).

    No provider keeps the old Ollama default, and so does Ollama's own address under
    another provider name. Mode B is the local mode: a provider that is not on this
    computer or the local network gets nothing.
    """
    from superlocalmemory.core.data_locality import _OLLAMA_TEMPLATE_BASE, is_local_endpoint

    llm = getattr(config, "llm", None)
    provider = str(getattr(llm, "provider", "") or "").strip().lower()
    base = str(getattr(llm, "api_base", "") or "").strip()
    if provider in ("", "none", OLLAMA) or base.rstrip("/") == _OLLAMA_TEMPLATE_BASE:
        return OLLAMA
    return CONFIGURED if is_local_endpoint(base) else NONE


__all__ = ["CONFIGURED", "NONE", "OLLAMA", "summary_route"]
