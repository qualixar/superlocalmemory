# Copyright (c) 2026 Varun Pratap Bhardwaj / Qualixar
# Licensed under AGPL-3.0-or-later - see LICENSE file

"""The LLM reasoning-effort setting, ``llm.reasoning_effort`` (#355).

Until 4.2.36 there was no such setting: the only ``reasoning_effort`` SLM sent
was a hard-coded ``"none"`` for Azure gpt-5 deployments. Now a person can set
it in config.json (``"llm": {"reasoning_effort": "low"}``) or from the
dashboard's settings save, and the value reaches the request body of the
OpenAI-compatible and Azure providers.

Unset (the default) changes nothing: every request body is byte-for-byte what
4.2.35 sent, so a model or endpoint that rejects the field is never sent it.
"""

from __future__ import annotations

import json

import pytest

from superlocalmemory.core.config import (
    REASONING_EFFORTS,
    LLMConfig,
    SLMConfig,
    normalize_reasoning_effort,
)
from superlocalmemory.llm.backbone import LLMBackbone


def _payload(provider: str, model: str, effort: str = "", base: str = "") -> dict:
    config = LLMConfig(provider=provider, model=model, api_key="k", api_base=base,
                       reasoning_effort=effort)
    _url, _headers, payload = LLMBackbone(config)._build_request("q", "sys", 100, 0.0)
    return payload


# -- the value reaches the request ------------------------------------------

@pytest.mark.parametrize("effort", REASONING_EFFORTS)
def test_openai_compatible_requests_carry_the_setting(effort):
    assert _payload("openai", "gpt-5-mini", effort)["reasoning_effort"] == effort


def test_a_custom_openai_compatible_endpoint_carries_it_too():
    payload = _payload("openrouter", "some/model", "high", base="http://127.0.0.1:8080/v1")
    assert payload["reasoning_effort"] == "high"


def test_azure_gpt5_uses_the_setting_instead_of_the_hard_coded_none():
    assert _payload("azure", "gpt-5-chat", "medium",
                    base="https://x.openai.azure.com")["reasoning_effort"] == "medium"


# -- unset changes nothing ---------------------------------------------------

def test_unset_sends_no_field_to_openai_compatible_providers():
    assert "reasoning_effort" not in _payload("openai", "gpt-4o-mini")


def test_unset_keeps_azure_gpt5_s_previous_none():
    assert _payload("azure", "gpt-5-chat", base="https://x.openai.azure.com")[
        "reasoning_effort"] == "none"


def test_unset_azure_non_reasoning_model_gets_no_field():
    assert "reasoning_effort" not in _payload("azure", "gpt-4o", base="https://x.openai.azure.com")


def test_providers_without_the_parameter_never_get_it():
    """Anthropic and Ollama have their own controls; the field is not theirs."""
    assert "reasoning_effort" not in _payload("anthropic", "claude-sonnet-5-5", "high")
    assert "reasoning_effort" not in _payload("ollama", "qwen3:8b", "high",
                                              base="http://localhost:11434")


# -- validated at the boundary -----------------------------------------------

@pytest.mark.parametrize("raw,expected", [("", ""), ("LOW", "low"), (" high ", "high"),
                                          (None, "")])
def test_values_are_normalised(raw, expected):
    assert normalize_reasoning_effort(raw) == expected


@pytest.mark.parametrize("raw", ["max", "1", "extreme", 3])
def test_unknown_values_are_refused(raw):
    with pytest.raises(ValueError):
        normalize_reasoning_effort(raw)


# -- stored and kept ---------------------------------------------------------

def _write_config(tmp_path, llm: dict) -> None:
    (tmp_path / "config.json").write_text(json.dumps({
        "mode": "c", "base_dir": str(tmp_path),
        "llm": {"provider": "openai", "model": "gpt-5-mini", "api_key": "k", **llm}}))


def test_config_json_round_trips_the_setting(tmp_path, monkeypatch):
    monkeypatch.setenv("SLM_DATA_DIR", str(tmp_path))
    _write_config(tmp_path, {"reasoning_effort": "low"})
    config = SLMConfig.load(tmp_path / "config.json")
    assert config.llm.reasoning_effort == "low"
    config.save(tmp_path / "config.json")
    saved = json.loads((tmp_path / "config.json").read_text())
    assert saved["llm"]["reasoning_effort"] == "low"


def test_an_unset_value_is_not_written_into_config_json(tmp_path, monkeypatch):
    monkeypatch.setenv("SLM_DATA_DIR", str(tmp_path))
    _write_config(tmp_path, {})
    config = SLMConfig.load(tmp_path / "config.json")
    assert config.llm.reasoning_effort == ""
    config.save(tmp_path / "config.json")
    assert "reasoning_effort" not in json.loads((tmp_path / "config.json").read_text())["llm"]


def test_a_bad_stored_value_does_not_brick_load(tmp_path, monkeypatch):
    monkeypatch.setenv("SLM_DATA_DIR", str(tmp_path))
    _write_config(tmp_path, {"reasoning_effort": "turbo"})
    assert SLMConfig.load(tmp_path / "config.json").llm.reasoning_effort == ""


def test_the_dashboard_save_sets_keeps_and_clears_it(tmp_path):
    from superlocalmemory.core.config import Mode
    from superlocalmemory.server.routes.v3_api import apply_settings_update

    config = SLMConfig.for_mode(Mode.C, base_dir=tmp_path)
    config.llm = LLMConfig(provider="openai", model="gpt-5-mini", api_key="k")
    config = apply_settings_update(config, {"reasoning_effort": "Medium"})
    assert config.llm.reasoning_effort == "medium"
    config = apply_settings_update(config, {"model": "gpt-5"})
    assert config.llm.reasoning_effort == "medium", "an unrelated save dropped it"
    config = apply_settings_update(config, {"reasoning_effort": ""})
    assert config.llm.reasoning_effort == ""
    with pytest.raises(ValueError):
        apply_settings_update(config, {"reasoning_effort": "ludicrous"})


def test_setting_a_custom_endpoint_keeps_the_person_s_reasoning_effort(tmp_path):
    """The CLI rebuilds LLMConfig from scratch; it must carry the setting over."""
    import dataclasses

    from superlocalmemory.cli.provider_custom_endpoint import configure_custom_endpoint_provider
    from superlocalmemory.core.config import Mode

    config = SLMConfig.for_mode(Mode.A, base_dir=tmp_path)
    config.llm = dataclasses.replace(config.llm, reasoning_effort="low")
    config.save(mode_change=True)
    configure_custom_endpoint_provider(
        config, endpoint="http://127.0.0.1:8080/v1", api_key=None, model="local-model",
        target_mode="c", interactive=False)
    assert config.llm.reasoning_effort == "low"
