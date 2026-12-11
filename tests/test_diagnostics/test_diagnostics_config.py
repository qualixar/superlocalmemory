# Copyright (c) 2026 Varun Pratap Bhardwaj / Qualixar
# Licensed under AGPL-3.0-or-later - see LICENSE file

"""``diagnostics.level``: one switch for what bookkeeping a store keeps.

``standard`` (the default for users) keeps everything recall and remember read
and drops what is redundant or purely diagnostic. ``full`` (the author's own
machine) keeps all of it. Named overrides change one item without moving the
rest, and the environment beats the file.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from superlocalmemory.core import config as slm_config


@pytest.fixture()
def root(tmp_path, monkeypatch) -> Path:
    for name in list(os.environ):
        if name.startswith("SLM_DIAGNOSTICS_"):
            monkeypatch.delenv(name)
    return tmp_path


def _write(root: Path, section: object) -> None:
    (root / "config.json").write_text(json.dumps({"mode": "a", "diagnostics": section}))


class TestTheDefaultIsStandard:
    def test_no_file_means_standard(self, root) -> None:
        cfg = slm_config.load_diagnostics_config(root)
        assert cfg.level == "standard"

    def test_standard_keeps_only_fact_lineage(self, root) -> None:
        cfg = slm_config.load_diagnostics_config(root)
        assert cfg.lineage_scope == "fact"

    def test_a_file_without_the_section_means_standard(self, root) -> None:
        (root / "config.json").write_text(json.dumps({"mode": "a"}))
        assert slm_config.load_diagnostics_config(root).level == "standard"

    def test_standard_values_for_every_item(self, root) -> None:
        cfg = slm_config.load_diagnostics_config(root)
        assert cfg.tool_events_slim_days == 30
        assert cfg.undo_storage == "file"
        assert cfg.undo_expiry_days == 14
        assert cfg.audit_scope == "security"
        assert cfg.log_level == "WARNING"
        assert cfg.log_health_line == "on_change"
        assert cfg.log_cap_mb == 50


class TestFullRestoresTodaysBehaviour:
    def test_full_from_the_file(self, root) -> None:
        _write(root, {"level": "full"})
        cfg = slm_config.load_diagnostics_config(root)
        assert cfg.level == "full"
        assert cfg.lineage_scope == "all"
        assert cfg.tool_events_slim_days == 0  # 0 = never empty a row
        assert cfg.undo_storage == "db"
        assert cfg.undo_expiry_days == 90
        assert cfg.artifact_versions_keep == 0  # 0 = unlimited
        assert cfg.audit_scope == "all"
        assert cfg.log_level == "INFO"
        assert cfg.log_health_line == "always"
        assert cfg.log_cap_mb == 0  # 0 = no cap beyond rotation

    def test_full_from_the_environment(self, root, monkeypatch) -> None:
        monkeypatch.setenv("SLM_DIAGNOSTICS_LEVEL", "full")
        assert slm_config.load_diagnostics_config(root).level == "full"

    def test_the_environment_beats_the_file(self, root, monkeypatch) -> None:
        _write(root, {"level": "full"})
        monkeypatch.setenv("SLM_DIAGNOSTICS_LEVEL", "standard")
        assert slm_config.load_diagnostics_config(root).level == "standard"


class TestNamedOverrides:
    def test_one_item_changes_and_the_rest_follow_the_level(self, root) -> None:
        _write(root, {"level": "standard", "lineage_scope": "all"})
        cfg = slm_config.load_diagnostics_config(root)
        assert cfg.lineage_scope == "all"
        assert cfg.audit_scope == "security"

    def test_an_override_from_the_environment(self, root, monkeypatch) -> None:
        monkeypatch.setenv("SLM_DIAGNOSTICS_AUDIT_SCOPE", "all")
        assert slm_config.load_diagnostics_config(root).audit_scope == "all"

    def test_a_numeric_override(self, root) -> None:
        _write(root, {"tool_events_slim_days": 90, "log_cap_mb": 10})
        cfg = slm_config.load_diagnostics_config(root)
        assert (cfg.tool_events_slim_days, cfg.log_cap_mb) == (90, 10)


class TestBadInputNeverLoosensTheStore:
    @pytest.mark.parametrize("section", ["full", 7, None, ["full"], {"level": "verbose"},
                                         {"level": 3}])
    def test_an_unreadable_level_is_standard(self, root, section) -> None:
        _write(root, section)
        assert slm_config.load_diagnostics_config(root).level == "standard"

    def test_a_bad_override_is_ignored_not_fatal(self, root) -> None:
        _write(root, {"level": "full", "lineage_scope": "everything", "log_cap_mb": "lots",
                      "tool_events_slim_days": -4})
        cfg = slm_config.load_diagnostics_config(root)
        assert cfg.lineage_scope == "all"           # the level's own value
        assert cfg.log_cap_mb == 0
        assert cfg.tool_events_slim_days == 0

    def test_a_corrupt_file_is_standard(self, root) -> None:
        (root / "config.json").write_text("{not json")
        assert slm_config.load_diagnostics_config(root).level == "standard"


class TestTheFileIsReadAgainWhenItChanges:
    def test_a_writer_sees_a_change_without_a_restart(self, root) -> None:
        assert slm_config.load_diagnostics_config(root).level == "standard"
        _write(root, {"level": "full"})
        assert slm_config.load_diagnostics_config(root).level == "full"


class TestTheSectionSurvivesASave:
    def test_a_load_then_save_keeps_the_diagnostics_section(self, root) -> None:
        _write(root, {"level": "full"})
        cfg = slm_config.SLMConfig.load(root / "config.json")
        cfg.save(root / "config.json")
        saved = json.loads((root / "config.json").read_text())
        assert saved["diagnostics"] == {"level": "full"}
