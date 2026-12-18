# Copyright (c) 2026 Varun Pratap Bhardwaj / Qualixar
# Licensed under AGPL-3.0-or-later - see LICENSE file
"""4.2.43 (B16): the per-prompt recall hook obeys the same budget and relevance gate as the start.

Before: it asked for 15 results and injected 14 of them (5.8 KB) whatever the prompt said.
After: at most 1500 bytes and 3 memories, each of which shares terms with the prompt, or nothing.
"""

from __future__ import annotations

import contextlib
import sqlite3

import pytest

from superlocalmemory.hooks import auto_recall_hook as hook

PROMPT = "fix the failing pytest in the retrieval module"


def _result(i: int, content: str, **extra) -> dict:
    return {"fact_id": f"f{i}", "content": content, "score": 0.7, "importance": 0.5,
            "tier": "supported", "source_type": "recall", **extra}


@pytest.fixture(autouse=True)
def _flat_idf_store(monkeypatch):
    """A bare store: no FTS table, so the gate uses a plain term overlap."""
    conn = sqlite3.connect(":memory:")

    @contextlib.contextmanager
    def fake():
        yield conn

    monkeypatch.setattr(hook, "_gate_conn", fake)
    yield
    conn.close()


def _lines(envelope: dict) -> list[str]:
    ctx = envelope.get("hookSpecificOutput", {}).get("additionalContext", "")
    return [ln for ln in ctx.splitlines() if ln.startswith("- ")]


def test_fourteen_loose_matches_become_nothing():
    results = [_result(i, f"Varun restarted Claude Code and ran compact number {i} " + "x " * 150)
               for i in range(14)]
    assert hook._format_envelope(results, query=PROMPT) == {}


def test_relevant_results_are_capped_at_three_and_1500_bytes():
    results = [_result(i, f"The failing pytest in the retrieval module was fixed in run {i}. "
                          + "detail " * 120) for i in range(14)]
    env = hook._format_envelope(results, query=PROMPT)
    ctx = env["hookSpecificOutput"]["additionalContext"]
    assert len(ctx.encode()) <= 1500
    assert 1 <= len(_lines(env)) <= 3


def test_irrelevant_neighbours_of_a_relevant_hit_are_dropped():
    results = [_result(0, "The failing pytest in the retrieval module needs a fixture."),
               _result(1, "Film three level one is boring, players want speed."),
               _result(2, "SEO gaps are ranked by score points.")]
    env = hook._format_envelope(results, query=PROMPT)
    assert len(_lines(env)) == 1
    assert "pytest" in _lines(env)[0]


def test_a_cosine_on_the_result_is_used_when_present():
    results = [_result(0, "Completely different words here", cosine=0.82),
               _result(1, "Another unrelated sentence entirely", cosine=0.40)]
    env = hook._format_envelope(results, query=PROMPT)
    assert len(_lines(env)) == 1


def test_no_query_means_cap_only_never_a_flood():
    results = [_result(i, f"memory {i} " + "word " * 100) for i in range(14)]
    ctx = hook._format_envelope(results)["hookSpecificOutput"]["additionalContext"]
    assert len(ctx.encode()) <= 1500
    assert len(_lines({"hookSpecificOutput": {"additionalContext": ctx}})) <= 3


def test_a_broken_store_injects_nothing(monkeypatch):
    @contextlib.contextmanager
    def broken():
        raise RuntimeError("no store")
        yield  # pragma: no cover

    monkeypatch.setattr(hook, "_gate_conn", broken)
    results = [_result(0, "The failing pytest in the retrieval module needs a fixture.")]
    assert hook._format_envelope(results, query=PROMPT) == {}
