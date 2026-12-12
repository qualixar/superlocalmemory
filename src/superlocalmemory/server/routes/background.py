# Copyright (c) 2026 Varun Pratap Bhardwaj / Qualixar
# Licensed under AGPL-3.0-or-later - see LICENSE file
"""``GET /api/background/status``: is the background worker up, what is queued, what each job family costs.

Read-only. It answers from the in-memory state of the worker host (``core.bgworker.status``): the host
kind (``process``, ``thread`` or ``none``), its state, the queue length, per-family run counts and time, and the
counters of the second write lane. No store is opened, so it is safe to poll from the dashboard or ``slm doctor``.
It needs the review-read role like every other listing.
"""

from __future__ import annotations

import logging

from fastapi import APIRouter, HTTPException, Request

logger = logging.getLogger(__name__)

router = APIRouter(tags=["background"])


@router.get("/api/background/status")
def get_background_status(request: Request, profile_id: str = ""):
    from superlocalmemory.core import bgworker
    from superlocalmemory.server.routes import memories as m

    try:
        m._authorize_review_read(request, m._routed_profile(profile_id))
        return {"success": True, "background": bgworker.status()}
    except HTTPException:
        raise
    except m._UnknownRoutedProfile as exc:
        return m._unknown_profile_response(exc.profile_id)
    except Exception as exc:
        raise m._canonical_mutation_error(exc, "Background status read error")
