# Copyright (c) 2026 Varun Pratap Bhardwaj / Qualixar
# Licensed under AGPL-3.0-or-later - see LICENSE file

"""The compliance audit chain at ``standard`` and ``full``, and the ``audit`` flag.

At ``standard`` the chain records security events (erasure, delete, permission
change, export); the per-save, per-recall and per-update entries that made it
the largest file in a small store are ``full``. The ``audit`` deployment flag,
which was logged at start-up and read by no writer, now decides the same thing.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from superlocalmemory.compliance.audit import AuditChain, is_security_operation

ROUTINE = ("store", "recall", "update")
SECURITY = ("delete", "gdpr_erase", "gdpr_erase_complete", "gdpr_erase_entity",
            "projection_erase", "access.user_created", "access.role_changed",
            "consent.analytics", "consent.jev.grant", "export", "gdpr_export")


@pytest.fixture()
def home(tmp_path, monkeypatch) -> Path:
    monkeypatch.delenv("SLM_DIAGNOSTICS_LEVEL", raising=False)
    monkeypatch.delenv("SLM_DIAGNOSTICS_AUDIT_SCOPE", raising=False)
    return tmp_path


def _operations(chain: AuditChain) -> list[str]:
    return [row["operation"] for row in reversed(chain.query(limit=1000))]


def _chain(home: Path) -> AuditChain:
    return AuditChain(home / "audit_chain.db", scoped=True)


class TestWhatCountsAsASecurityEvent:
    @pytest.mark.parametrize("operation", SECURITY)
    def test_security_operations(self, operation) -> None:
        assert is_security_operation(operation)

    @pytest.mark.parametrize("operation", ROUTINE)
    def test_routine_operations_are_not(self, operation) -> None:
        assert not is_security_operation(operation)


class TestStandard:
    def test_routine_operations_are_not_recorded(self, home) -> None:
        chain = _chain(home)
        for operation in ROUTINE:
            assert chain.log(operation, agent_id="a", profile_id="p") == ""
        assert _operations(chain) == []

    def test_security_operations_are_recorded(self, home) -> None:
        chain = _chain(home)
        for operation in SECURITY:
            assert chain.log(operation, agent_id="a", profile_id="p")
        assert _operations(chain) == list(SECURITY)

    def test_the_chain_still_verifies_after_skipped_events(self, home) -> None:
        chain = _chain(home)
        chain.log("delete", agent_id="a")
        chain.log("store", agent_id="a")
        chain.log("gdpr_erase", agent_id="gdpr")
        assert chain.verify_integrity()
        assert _operations(chain) == ["delete", "gdpr_erase"]


class TestFull:
    def test_everything_is_recorded_from_the_environment(self, home, monkeypatch) -> None:
        monkeypatch.setenv("SLM_DIAGNOSTICS_LEVEL", "full")
        chain = _chain(home)
        for operation in (*ROUTINE, "delete"):
            chain.log(operation, agent_id="a")
        assert _operations(chain) == [*ROUTINE, "delete"]

    def test_everything_is_recorded_from_the_config_file(self, home) -> None:
        (home / "config.json").write_text(json.dumps({"diagnostics": {"level": "full"}}))
        chain = _chain(home)
        chain.log("store", agent_id="a")
        assert _operations(chain) == ["store"]

    def test_a_named_override_alone_restores_everything(self, home, monkeypatch) -> None:
        monkeypatch.setenv("SLM_DIAGNOSTICS_AUDIT_SCOPE", "all")
        chain = _chain(home)
        chain.log("recall", agent_id="a")
        assert _operations(chain) == ["recall"]

    def test_the_setting_is_read_when_it_changes_not_when_the_chain_opens(self, home) -> None:
        chain = _chain(home)
        chain.log("store", agent_id="a")
        (home / "config.json").write_text(json.dumps({"diagnostics": {"level": "full"}}))
        chain.log("recall", agent_id="a")
        assert _operations(chain) == ["recall"]


class TestTheAuditFlag:
    def _deployment(self, home: Path, body: str) -> None:
        (home / "config.toml").write_text(body)

    def test_audit_off_keeps_only_security_events_even_at_full(self, home, monkeypatch) -> None:
        monkeypatch.setenv("SLM_DIAGNOSTICS_LEVEL", "full")
        self._deployment(home, '[deployment]\nmode = "personal"\naudit = false\n')
        chain = _chain(home)
        chain.log("store", agent_id="a")
        chain.log("delete", agent_id="a")
        assert _operations(chain) == ["delete"]

    def test_audit_on_in_personal_mode_follows_the_level(self, home) -> None:
        self._deployment(home, '[deployment]\nmode = "personal"\naudit = true\n')
        chain = _chain(home)
        chain.log("store", agent_id="a")
        assert _operations(chain) == []

    def test_an_enterprise_install_with_audit_on_records_everything(self, home) -> None:
        """Enterprise means "audit enabled": the standard level must not narrow it."""
        self._deployment(home, '[deployment]\nmode = "enterprise"\n')
        chain = _chain(home)
        chain.log("store", agent_id="a")
        assert _operations(chain) == ["store"]

    def test_an_enterprise_install_that_turned_audit_off_keeps_security_events(
            self, home) -> None:
        self._deployment(home, '[deployment]\nmode = "enterprise"\naudit = false\n')
        chain = _chain(home)
        chain.log("store", agent_id="a")
        chain.log("access.user_created", agent_id="a")
        assert _operations(chain) == ["access.user_created"]

    def test_a_broken_deployment_file_never_narrows_the_audit(self, home) -> None:
        """The loader fails closed to the enterprise preset, which audits everything."""
        self._deployment(home, "[deployment\nnot toml")
        chain = _chain(home)
        chain.log("store", agent_id="a")
        assert _operations(chain) == ["store"]


class TestAnInMemoryChainHasNoInstallationToAsk:
    def test_it_records_everything(self) -> None:
        chain = AuditChain(scoped=True)
        chain.log("store", agent_id="a")
        assert [r["operation"] for r in chain.query()] == ["store"]


class TestAChainOpenedWithoutAScopeIsUnchanged:
    """Every other writer and reader of the chain keeps working exactly as before."""

    def test_it_records_what_it_is_told_to_at_standard(self, home) -> None:
        chain = AuditChain(home / "audit_chain.db")
        assert chain.log("store", agent_id="a")
        assert _operations(chain) == ["store"]

    def test_even_with_the_audit_flag_off(self, home) -> None:
        (home / "config.toml").write_text('[deployment]\nmode = "personal"\naudit = false\n')
        chain = AuditChain(home / "audit_chain.db")
        chain.log("store", agent_id="a")
        assert _operations(chain) == ["store"]
