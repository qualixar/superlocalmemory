# Copyright (c) 2026 Varun Pratap Bhardwaj / Qualixar
# Licensed under AGPL-3.0-or-later - see LICENSE file
"""The background worker: one supervised, low-priority child process for work that is not a live request.

The child computes with the store opened READ-ONLY; the daemon stays the only writer (see
``supervisor`` for the daemon side and ``protocol`` for the wire format).
"""
