# Copyright (c) 2026 Varun Pratap Bhardwaj / Qualixar
# Licensed under AGPL-3.0-or-later - see LICENSE file
# Part of SuperLocalMemory V3 | https://qualixar.com | https://varunpratap.com

"""Make PyTorch's Apple GPU allocator take the memory a small model needs.

It serves a request between 10 MB and 512 MB from a new 1 GiB heap, unless it
believes memory is short; then the heap is exactly the request
(``aten/src/ATen/mps/MPSAllocator.h``, ``createHeapBlock``, read at v2.13.0). "Short"
means the memory in use has reached the LOW watermark, a ratio of the GPU's
recommended maximum, compared in whole MiB. A ratio this small rounds to 0 MiB, so it
holds from the first request; 0 itself would switch the check off.

Measured with the real ranking model (133 MB of weights, one table of 47 MB) and 24
requests of 60 candidates: graphics memory 1,108 -> 149 MB after loading, the process
1,590 -> 769 MB after use, scores bit for bit the same, 198 ms against 201 ms.

Imports nothing heavy: a worker calls it before torch loads, which is when the
allocator reads the setting.
"""

from __future__ import annotations

from collections.abc import MutableMapping

LOW_WATERMARK_ENV = "PYTORCH_MPS_LOW_WATERMARK_RATIO"
EXACT_BLOCKS = "0.0000005"


def ask_for_exact_blocks(env: MutableMapping[str, str]) -> None:
    """Set the low watermark in ``env`` unless the person has chosen one."""
    env.setdefault(LOW_WATERMARK_ENV, EXACT_BLOCKS)


__all__ = ["EXACT_BLOCKS", "LOW_WATERMARK_ENV", "ask_for_exact_blocks"]
