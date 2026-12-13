# Copyright (c) 2026 Varun Pratap Bhardwaj / Qualixar
# Licensed under AGPL-3.0-or-later - see LICENSE file
"""The job families that ship with SLM. Importing this package registers them."""

from superlocalmemory.core.bgworker.jobs import (  # noqa: F401  (registers the families)
    communities,
    graph_metrics,
    mining,
    retention,
)
