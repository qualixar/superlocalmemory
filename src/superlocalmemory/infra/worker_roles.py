# Copyright (c) 2026 Varun Pratap Bhardwaj / Qualixar
# Licensed under AGPL-3.0-or-later - see LICENSE file
"""What a model worker IS, as a marker set when it is spawned.

SLM runs separate processes for the embedder, the reranker, the recall worker and the picture
worker. The health monitor must tell them apart to release the right one under memory pressure.
In 4.2.36 it did so by looking for a file name in ``cmdline[:200]``; a picture worker started from
a deep virtualenv path has its file name past column 200, so the reranker was killed instead and
the next recall paid a 15 s cold start (2026-12-11).

The marker is the environment variable ``SLM_WORKER_ROLE``, set at every spawn site with
``with_role``. ``role_of`` reads it, and falls back to the FULL command line for a worker that was
started by an older version and is still running across an upgrade.
"""

from __future__ import annotations

from typing import Any, Mapping

ROLE_ENV = "SLM_WORKER_ROLE"

EMBEDDER = "embedder"
RERANKER = "reranker"
RECALL = "recall"
PICTURE = "picture"
BGWORKER = "bgworker"
ROLES = (EMBEDDER, RERANKER, RECALL, PICTURE, BGWORKER)

# Lower-cased fragments of a worker's FULL command line (never a truncated one).
_CMDLINE_FRAGMENTS: dict[str, tuple[str, ...]] = {
    EMBEDDER: ("superlocalmemory.core.embedding_worker",),
    RERANKER: ("superlocalmemory.core.reranker_worker",),
    RECALL: ("superlocalmemory.core.recall_worker",),
    PICTURE: ("multimodal_worker",),
    BGWORKER: ("superlocalmemory.core.bgworker",),
}

#: What memory pressure releases, least harm first. The embedder is never in this list: it pauses
#: itself (``core.embedding_memory``) and recall cannot run without it. The background worker goes
#: before the reranker: recall without background jobs loses nothing, recall without the reranker
#: loses ranking quality (and the supervisor restarts the worker once the machine has been calm).
PRESSURE_RELEASE_ORDER = (PICTURE, BGWORKER, RERANKER)


def with_role(env: Mapping[str, str], role: str) -> dict[str, str]:
    """A copy of ``env`` that marks the child as ``role``."""
    if role not in ROLES:
        raise ValueError(f"unknown worker role {role!r}; expected one of {ROLES}")
    marked = dict(env)
    marked[ROLE_ENV] = role
    return marked


def classify_cmdline(cmdline: str) -> str | None:
    """The role a FULL command line names, or None."""
    low = cmdline.lower()
    for role, fragments in _CMDLINE_FRAGMENTS.items():
        if any(fragment in low for fragment in fragments):
            return role
    return None


def role_of(process: Any, full_cmdline: str) -> str | None:
    """The role of a live process: its spawn marker first, its full command line second."""
    try:
        marked = process.environ().get(ROLE_ENV)
    except Exception:  # noqa: BLE001 - access denied, gone, or no environ(): the command line decides
        marked = None
    if marked in ROLES:
        return marked
    return classify_cmdline(full_cmdline)


def role_of_entry(entry: Mapping[str, Any]) -> str | None:
    """The role of one scanned worker entry; entries made before roles existed carry only a cmdline."""
    marked = entry.get("role")
    if marked in ROLES:
        return marked
    return classify_cmdline(str(entry.get("cmdline", "")))
