# Copyright (c) 2026 Varun Pratap Bhardwaj / Qualixar
# Licensed under AGPL-3.0-or-later - see LICENSE file
"""4.2.42 gate maths B3: the relevance check is deterministic and its labels hold no text."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
LABELS = ROOT / "tests/fixtures/relevance_check_labels.jsonl"


def _mod():
    spec = importlib.util.spec_from_file_location("relevance_check", ROOT / "scripts/relevance_check.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _rows():
    return [json.loads(line) for line in LABELS.read_text().splitlines() if line.strip()]


def test_wilson_matches_the_formula():
    p, low, high = _mod().wilson(8, 10)
    assert p == 0.8 and round(low, 3) == 0.490 and round(high, 3) == 0.943
    assert _mod().wilson(0, 0) == (0.0, 0.0, 0.0)


def test_report_is_deterministic_from_the_fixture():
    mod = _mod()
    assert mod.render(mod.sweep(_rows())) == mod.render(mod.sweep(_rows()))


def test_labels_hold_ids_numbers_and_labels_only():
    rows = _rows()
    assert len(rows) == 120 and {set(r) == {"hash", "fact_id", "rel_lex", "rel_sem", "label"} for r in rows} == {True}
    assert len({r["hash"] for r in rows}) == 20


def test_choose_tau_none_when_recall_never_reaches_target():
    mod = _mod()
    table = mod.sweep(_rows())
    assert mod.choose_tau(table) is None  # 4.2.42: lexical recall stays under 0.70 at every floor


def test_semantic_floor_is_the_one_the_sweep_chooses():
    """4.2.43 (B3): TAU_SEM was measured with the real embedding model (daemon stopped, 120 pairs).
    0.65 kept 37% of the relevant facts; the highest floor with recall >= 0.70 is 0.60."""
    from superlocalmemory.core import relevance as rv

    mod = _mod()
    table = mod.sweep(_rows(), kind="sem")
    assert mod.choose_tau(table) == 0.60 == rv.TAU_SEM
    at = {r["tau"]: r for r in table}
    assert at[0.65]["recall"][0] < 0.40 and at[0.60]["recall"][0] >= 0.70
    assert at[0.60]["empty_correct"][0] >= 0.80


def test_the_lexical_sweep_is_unchanged():
    mod = _mod()
    assert [r["tau"] for r in mod.sweep(_rows())] == [0.30, 0.40, 0.50, 0.60]
