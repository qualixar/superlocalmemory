# Copyright (c) 2026 Varun Pratap Bhardwaj / Qualixar
# Licensed under AGPL-3.0-or-later - see LICENSE file
"""4.2.42 gate maths B7: a standing rule or decision is shown only when it is about the prompt."""

from __future__ import annotations

import pytest

from superlocalmemory.core import standing_rules
from tests.helpers.agent_rule import firewall_on  # noqa: F401
from tests.mcp.test_session_init_standing_one_per_memory import _memory
from tests.test_core.test_coverage_backfill import _db as _migrated_store

pytestmark = pytest.mark.usefixtures("firewall_on")


@pytest.fixture()
def db(tmp_path):
    return _migrated_store(tmp_path / "memory.db")  # origins, trust and the decision log exist

PYTEST_RULE = "Always run the pytest suite for retrieval before you commit."
VIDEO_RULE = "Never put a real name in a video prompt or reel script."


def _contents(facts):
    return [f.content for f in facts]


def test_pytest_prompt_excludes_video_rule(db):
    _memory(db, PYTEST_RULE, [PYTEST_RULE])
    _memory(db, VIDEO_RULE, [VIDEO_RULE])
    got = standing_rules.standing_facts(db, "default", query="fix the failing pytest in retrieval")
    assert _contents(got) == [PYTEST_RULE]


def test_unrelated_prompt_no_rules_section(db):
    _memory(db, PYTEST_RULE, [PYTEST_RULE])
    _memory(db, VIDEO_RULE, [VIDEO_RULE])
    assert standing_rules.standing_facts(db, "default", query="what is the weather in Pune today") == []


def test_empty_query_no_rules(db):
    _memory(db, PYTEST_RULE, [PYTEST_RULE])
    assert standing_rules.standing_facts(db, "default", query="") == []


def test_caps_3_and_2(db):
    for i in range(6):
        t = f"Rule {i}: run the pytest suite for retrieval and check the results."
        _memory(db, t, [t], created=f"2026-10-{i + 1:02d}T10:00:00+00:00")
    for i in range(4):
        t = f"Decision {i}: the pytest suite for retrieval stays in CI."
        _memory(db, t, [t], kind="decision", created=f"2026-10-{i + 1:02d}T11:00:00+00:00")
    got = standing_rules.standing_facts(db, "default", query="run the pytest suite for retrieval")
    assert [f.kind for f in got].count("rule") == standing_rules.MAX_RULES == 3
    assert [f.kind for f in got].count("decision") == standing_rules.MAX_DECISIONS == 2


def test_semantic_relevance_from_recall_also_passes(db):
    mid = _memory(db, VIDEO_RULE, [VIDEO_RULE])
    got = standing_rules.standing_facts(db, "default", query="unrelated words only here",
                                        relevance={mid: 0.80})
    assert _contents(got) == [VIDEO_RULE]
