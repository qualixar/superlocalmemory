# Copyright (c) 2026 Varun Pratap Bhardwaj / Qualixar
# Licensed under AGPL-3.0-or-later - see LICENSE file
"""The two rollback switches are config keys, not only environment variables (plan section 6).

A launchd daemon has no easy way to receive an environment variable, so ``reranker.inline_respawn`` and
``media.recall_wake`` must be settable in config.json. The environment still wins when it is set.
"""

from __future__ import annotations

import json

import pytest

from superlocalmemory.core.config import config_flag
from superlocalmemory.retrieval import media_channel


def _write(tmp_path, data):
    (tmp_path / "config.json").write_text(json.dumps(data))
    return tmp_path


def test_config_flag_reads_a_section_key(tmp_path) -> None:
    root = _write(tmp_path, {"reranker": {"inline_respawn": True}})
    assert config_flag("reranker", "inline_respawn", False, base_dir=root) is True
    assert config_flag("reranker", "missing", "d", base_dir=root) == "d"
    assert config_flag("nosuch", "x", 7, base_dir=root) == 7


def test_config_flag_never_raises_on_a_broken_file(tmp_path) -> None:
    (tmp_path / "config.json").write_text("{not json")
    assert config_flag("reranker", "inline_respawn", "fallback", base_dir=tmp_path) == "fallback"


def test_config_flag_sees_a_changed_file(tmp_path) -> None:
    root = _write(tmp_path, {"media": {"recall_wake": "never"}})
    assert config_flag("media", "recall_wake", base_dir=root) == "never"
    _write(tmp_path, {"media": {"recall_wake": "always", "pad": "x" * 10}})
    assert config_flag("media", "recall_wake", base_dir=root) == "always"


@pytest.fixture
def data_root(tmp_path, monkeypatch):
    monkeypatch.setenv("SLM_DATA_DIR", str(tmp_path))
    monkeypatch.delenv("SLM_MEDIA_RECALL_WAKE", raising=False)
    monkeypatch.delenv("SLM_RERANKER_INLINE_RESPAWN", raising=False)
    return tmp_path


def test_media_wake_mode_comes_from_config_and_the_environment_wins(data_root, monkeypatch) -> None:
    assert media_channel.recall_wake_mode() == "intent"
    _write(data_root, {"media": {"recall_wake": "always"}})
    assert media_channel.recall_wake_mode() == "always"
    monkeypatch.setenv("SLM_MEDIA_RECALL_WAKE", "never")
    assert media_channel.recall_wake_mode() == "never"


def test_the_reranker_rollback_comes_from_config(data_root, monkeypatch) -> None:
    import importlib.util

    from superlocalmemory.retrieval import reranker as patched

    spec = importlib.util.spec_from_file_location("_real_reranker_flag", patched.__file__)
    real = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(real)
    assert real._inline_respawn_allowed() is False
    _write(data_root, {"reranker": {"inline_respawn": True}})
    assert real._inline_respawn_allowed() is True
    monkeypatch.setenv("SLM_RERANKER_INLINE_RESPAWN", "0")
    assert real._inline_respawn_allowed() is False
