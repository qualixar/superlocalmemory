# Copyright (c) 2026 Varun Pratap Bhardwaj / Qualixar
# Licensed under AGPL-3.0-or-later - see LICENSE file

"""The engine's own audit chain keeps what the diagnostics policy keeps.

``test_audit_scope`` proves the scoping on a chain it opens itself. This proves the
chain the engine really opens (``core/engine_wiring.wire_hooks``): the post-hooks for
store, update and delete write the largest share of the file, and they are the
one high-volume site, so that chain is opened ``scoped=True`` and an operator's
``ops_resolve:`` remediation counts as a security event.
"""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from superlocalmemory.core.engine_wiring import wire_hooks
from superlocalmemory.core.hooks import HookRegistry

#: One of each writer the engine's chain can be asked to record besides its own hooks.
SECURITY_WRITES = ("gdpr_erase", "consent.analytics", "access.role_changed",
                   "ops_resolve:release_stale_hold")


@pytest.fixture()
def home(tmp_path, monkeypatch):
    for name in ("SLM_DIAGNOSTICS_LEVEL", "SLM_DIAGNOSTICS_AUDIT_SCOPE"):
        monkeypatch.delenv(name, raising=False)
    return tmp_path


def _engine(home):
    hooks = HookRegistry()
    wired = wire_hooks(hooks, SimpleNamespace(db_path=home / "memory.db"), None, None, "default")
    return hooks, wired["audit_chain"]


def _recorded(chain) -> list[str]:
    return [row["operation"] for row in reversed(chain.query(limit=1000))]


def _drive(hooks, chain, operations=("store", "update", "recall", "delete")) -> None:
    for operation in operations:
        hooks.run_post(operation, {"agent_id": "a", "profile_id": "default",
                                   "content_hash": "h"})
    for operation in SECURITY_WRITES:
        chain.log(operation, agent_id="a", profile_id="default")


class TestAtStandard:
    def test_a_store_and_an_update_write_nothing(self, home) -> None:
        hooks, chain = _engine(home)
        _drive(hooks, chain, ("store", "update", "recall"))
        assert [op for op in _recorded(chain) if op in ("store", "update", "recall")] == []

    def test_a_delete_and_every_security_write_record_one_entry_each(self, home) -> None:
        hooks, chain = _engine(home)
        _drive(hooks, chain)
        assert _recorded(chain) == ["delete", *SECURITY_WRITES]
        assert chain.verify_integrity()

    def test_an_operator_remediation_is_a_security_event(self, home) -> None:
        _, chain = _engine(home)
        assert chain.log("ops_resolve:release_stale_hold", agent_id="operator")
        assert _recorded(chain) == ["ops_resolve:release_stale_hold"]


class TestEverywhereElseRecordsEverything:
    def test_full(self, home, monkeypatch) -> None:
        monkeypatch.setenv("SLM_DIAGNOSTICS_LEVEL", "full")
        hooks, chain = _engine(home)
        _drive(hooks, chain)
        assert _recorded(chain) == ["store", "update", "recall", "delete", *SECURITY_WRITES]
        assert chain.verify_integrity()

    def test_enterprise_mode_at_standard(self, home) -> None:
        (home / "config.toml").write_text('[deployment]\nmode = "enterprise"\n')
        hooks, chain = _engine(home)
        _drive(hooks, chain)
        assert _recorded(chain) == ["store", "update", "recall", "delete", *SECURITY_WRITES]

    def test_the_audit_flag_alone_does_not_make_a_personal_install_record_everything(
            self, home) -> None:
        """``audit`` defaults to true for everyone, so it says nothing about the mode."""
        (home / "config.toml").write_text('[deployment]\nmode = "personal"\naudit = true\n')
        hooks, chain = _engine(home)
        _drive(hooks, chain, ("store",))
        assert "store" not in _recorded(chain)

    def test_audit_off_still_keeps_security_events(self, home) -> None:
        (home / "config.toml").write_text('[deployment]\nmode = "personal"\naudit = false\n')
        hooks, chain = _engine(home)
        _drive(hooks, chain)
        assert _recorded(chain) == ["delete", *SECURITY_WRITES]


class TestAnUnreadableConfigRecords:
    def test_a_broken_diagnostics_file(self, home) -> None:
        (home / "config.json").write_text("{not json")
        hooks, chain = _engine(home)
        _drive(hooks, chain, ("store",))
        assert _recorded(chain)[0] == "store"

    def test_a_diagnostics_file_that_is_not_an_object(self, home) -> None:
        (home / "config.json").write_text(json.dumps(["standard"]))
        hooks, chain = _engine(home)
        _drive(hooks, chain, ("store",))
        assert _recorded(chain)[0] == "store"

    def test_a_missing_file_is_not_unreadable_it_is_standard(self, home) -> None:
        hooks, chain = _engine(home)
        _drive(hooks, chain, ("store",))
        assert "store" not in _recorded(chain)

    def test_a_broken_deployment_file(self, home) -> None:
        (home / "config.toml").write_text("[deployment\nnot toml")
        hooks, chain = _engine(home)
        _drive(hooks, chain, ("store",))
        assert _recorded(chain)[0] == "store"

    def test_a_policy_that_cannot_be_asked(self, home, monkeypatch) -> None:
        from superlocalmemory.compliance import audit

        def refuse(_base):
            raise OSError("disk went away")
        monkeypatch.setattr(audit, "_deployment_for", refuse)
        hooks, chain = _engine(home)
        _drive(hooks, chain, ("store",))
        assert _recorded(chain)[0] == "store"
