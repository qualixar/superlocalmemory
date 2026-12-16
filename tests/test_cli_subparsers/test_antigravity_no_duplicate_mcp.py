"""Regression test: Antigravity plugin and manual mcp_config.json must never load two SLM copies."""

from __future__ import annotations

import json
from pathlib import Path

from superlocalmemory.hooks.portable_kit import connect_ide


def test_antigravity_connect_writes_mcp_when_plugin_not_installed(tmp_path: Path) -> None:
    res = connect_ide("antigravity", home=tmp_path)
    assert res["error"] is None
    assert res["mcp_config"] == "wrote"
    cfg = tmp_path / ".gemini" / "config" / "mcp_config.json"
    data = json.loads(cfg.read_text(encoding="utf-8"))
    assert "superlocalmemory" in data["mcpServers"]
    assert data["mcpServers"]["superlocalmemory"].get("disabled") is not True


def test_antigravity_connect_skips_and_disables_legacy_when_plugin_installed(tmp_path: Path) -> None:
    plugin_mcp = tmp_path / ".gemini" / "config" / "plugins" / "superlocalmemory" / "mcp_config.json"
    plugin_mcp.parent.mkdir(parents=True, exist_ok=True)
    servers = {"mcpServers": {"superlocalmemory": {"command": "slm", "args": ["mcp"]}}}
    plugin_mcp.write_text(json.dumps(servers), encoding="utf-8")

    manual_cfg = tmp_path / ".gemini" / "config" / "mcp_config.json"
    manual_cfg.parent.mkdir(parents=True, exist_ok=True)
    manual_cfg.write_text(
        json.dumps(
            {
                "mcpServers": {
                    "other-server": {"command": "npx", "args": ["other"]},
                    "superlocalmemory": {"command": "slm", "args": ["mcp"], "disabled": False},
                }
            }
        ),
        encoding="utf-8",
    )

    res = connect_ide("antigravity", home=tmp_path)
    assert res["error"] is None
    assert res["mcp_config"] == "skipped(plugin-managed)"
    assert res["legacy_entry_disabled"] is True

    updated = json.loads(manual_cfg.read_text(encoding="utf-8"))
    assert updated["mcpServers"]["superlocalmemory"]["disabled"] is True
    assert updated["mcpServers"]["other-server"] == {"command": "npx", "args": ["other"]}
