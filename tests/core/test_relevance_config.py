# Copyright (c) 2026 Varun Pratap Bhardwaj / Qualixar
# Licensed under AGPL-3.0-or-later - see LICENSE file
"""4.2.42 gate maths B8 (floors replace the sigmoid threshold) and B9 (age bypass)."""

from __future__ import annotations

import json
import logging
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace

from superlocalmemory.hooks import rules_engine
from superlocalmemory.mcp import session_start


def _result(fid, text, cosine=None, score=0.9, days_old=0):
    created = (datetime.now(UTC) - timedelta(days=days_old)).isoformat()
    return SimpleNamespace(
        score=score, evidence={"cosine": cosine} if cosine is not None else {},
        fact=SimpleNamespace(fact_id=fid, content=text, created_at=created))


CFG = {"relevance_floor_sem": 0.60, "relevance_floor_lex": 0.50}


def test_old_threshold_key_ignored_with_one_warning(tmp_path, caplog):
    path = tmp_path / "config.json"
    path.write_text(json.dumps({"rules": {"auto_recall": {"relevance_threshold": 0.3}},
                                "rules_version": 2}), encoding="utf-8")
    rules_engine._WARNED.clear()
    with caplog.at_level(logging.WARNING):
        a = rules_engine.RulesEngine(config_path=path).get_recall_config()
        b = rules_engine.RulesEngine(config_path=path).get_recall_config()
    assert "relevance_threshold" not in a and "relevance_threshold" not in b
    assert a["relevance_floor_sem"] == 0.60 and a["relevance_floor_lex"] == 0.50
    warned = [r for r in caplog.records if "relevance_threshold is ignored" in r.getMessage()]
    assert len(warned) == 1


def test_defaults_have_floors_not_threshold():
    cfg = rules_engine.DEFAULT_RULES["auto_recall"]
    assert "relevance_threshold" not in cfg
    assert (cfg["relevance_floor_sem"], cfg["relevance_floor_lex"]) == (0.60, 0.50)


def test_relevant_uses_cosine_not_rank_score():
    resp = SimpleNamespace(results=[
        _result("hi", "video reel captions", cosine=0.72, score=0.51),
        _result("lo", "video reel captions", cosine=0.40, score=0.99),
    ])
    out = session_start._relevant(resp, CFG, 0, "anything at all here")
    assert [r.fact.fact_id for r in out] == ["hi"]
    assert out[0].rel == 0.72 and out[0].rel_kind == "sem"


def test_old_boosted_low_cosine_fact_rejected():
    # 60 days old, max age 30: only a fact at floor + 0.10 gets past the age gate.
    resp = SimpleNamespace(results=[
        _result("boosted", "x", cosine=0.68, score=0.95, days_old=60),
        _result("strong", "y", cosine=0.77, score=0.60, days_old=60),
        _result("fresh", "z", cosine=0.68, score=0.55, days_old=1),
    ])
    out = session_start._relevant(resp, CFG, 30, "anything at all here")
    ids = {r.fact.fact_id for r in out}
    assert "boosted" not in ids and {"strong", "fresh"} <= ids


def test_lex_fallback_without_cosine():
    resp = SimpleNamespace(results=[
        _result("a", "fix the failing pytest in retrieval module"),
        _result("b", "render the reel with captions"),
    ])
    out = session_start._relevant(resp, CFG, 0, "fix the failing pytest in retrieval")
    assert [r.fact.fact_id for r in out] == ["a"] and out[0].rel_kind == "lex"
