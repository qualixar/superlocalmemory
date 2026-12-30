# Copyright (c) 2026 Varun Pratap Bhardwaj / Qualixar
# Licensed under AGPL-3.0-or-later - see LICENSE file
"""The ranking model's graphics memory is the size of the model, not a 1 GiB block.

PyTorch's Apple GPU allocator serves any request from 10 MB up to 512 MB out of a
1 GiB heap unless it believes memory is short; then it asks for exactly what is
needed (ATen/mps/MPSAllocator.h, ``createHeapBlock``). The ranking model is 133 MB
with one 47 MB table, so it cost 1,108 MB. With the low watermark set the same model
holds 149 MB; scores are bit for bit the same and requests take the same time.
"""

from __future__ import annotations

import os
import subprocess
import sys

from superlocalmemory.core import mps_memory


def _in_worker(env_extra: dict[str, str]) -> str:
    env = {k: v for k, v in os.environ.items() if k != mps_memory.LOW_WATERMARK_ENV}
    env.update(env_extra)
    code = (f"import superlocalmemory.core.reranker_worker, os; "
            f"print(os.environ.get('{mps_memory.LOW_WATERMARK_ENV}'))")
    return subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True,
                          check=True, timeout=60).stdout.strip()


def test_the_worker_asks_for_exact_size_blocks_before_torch_loads() -> None:
    assert _in_worker({}) == mps_memory.EXACT_BLOCKS


def test_a_person_can_still_choose_their_own_value() -> None:
    assert _in_worker({mps_memory.LOW_WATERMARK_ENV: "1.4"}) == "1.4"


def test_the_value_counts_as_short_of_memory_from_the_first_request() -> None:
    """The allocator compares whole MiB: the limit must round down to 0 on any Mac,
    and must not be 0 itself, which means "no limit"."""
    ratio = float(mps_memory.EXACT_BLOCKS)
    assert ratio > 0
    assert int(ratio * 512 * 1024**3) // (1024 * 1024) == 0, "even a 512 GB Mac"
    assert int(ratio * 4 * 1024**3) > 0, "never truncated to zero bytes on a small one"
