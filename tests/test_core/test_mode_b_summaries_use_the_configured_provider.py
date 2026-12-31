# Copyright (c) 2026 Varun Pratap Bhardwaj / Qualixar
# Licensed under AGPL-3.0-or-later - see LICENSE file
"""Mode B writes every summary with the provider the person configured (#367)."""

from __future__ import annotations

from types import SimpleNamespace as NS

import pytest

from superlocalmemory.core import fact_consolidator as fc
from superlocalmemory.core.mode_b_provider import summary_route
from superlocalmemory.learning.entity_compiler import EntityCompiler
from superlocalmemory.summaries import daily_reflection, project_work_log, session_summary

SUMMARY = "The Falcon printer has three parts, which are numbered one, two and three."
FACTS = [{"content": f"The Falcon printer has part number {n}."} for n in ("one", "two", "three")]
LOCAL = "http://127.0.0.1:8080/v1"


def _config(provider, base=""):
    return NS(mode=NS(value="b"), llm=NS(provider=provider, api_base=base, model="m"))


@pytest.mark.parametrize(("provider", "base", "route"), [
    ("ollama", "", "ollama"), ("", "", "ollama"), ("Ollama", "http://192.168.1.5:11434", "ollama"),
    ("openai", "http://localhost:11434/", "ollama"),
    ("openai", LOCAL, "configured"), ("OpenAI", "http://192.168.1.9:1234/v1", "configured"),
    ("openai", "https://api.openai.com/v1", "none"), ("openai", "", "none"),
    ("anthropic", "", "none"),
])
def test_the_route(provider, base, route):
    assert summary_route(_config(provider, base)) == route


CASES = [("ollama", "", ["ollama"]), ("openai", LOCAL, ["configured"]),
         ("openai", "https://api.openai.com/v1", [])]


@pytest.mark.parametrize(("provider", "base", "called"), CASES)
def test_consolidation(monkeypatch, provider, base, called):
    calls = []
    monkeypatch.setattr(fc, "_summarize_with_ollama", lambda *a: calls.append("ollama") or SUMMARY)
    monkeypatch.setattr(fc, "_summarize_with_cloud_llm",
                        lambda *a: calls.append("configured") or SUMMARY)
    text, by = fc._generate_summary("Falcon printer", FACTS, _config(provider, base))
    assert calls == called and text
    assert by == ("ollama" if called else "extractive"), "a value the table's CHECK allows"


@pytest.mark.parametrize("module", [daily_reflection, session_summary, project_work_log])
@pytest.mark.parametrize(("provider", "base", "called"), CASES)
def test_the_other_summaries(monkeypatch, module, provider, base, called):
    import inspect

    calls = []
    monkeypatch.setattr(module, "_call_ollama", lambda *a: calls.append("ollama") or SUMMARY)
    monkeypatch.setattr(module, "_call_cloud_llm", lambda *a: calls.append("configured") or SUMMARY)
    run = next(f for n, f in vars(module).items() if inspect.isfunction(f)
               and f.__module__ == module.__name__ and "summary_route" in inspect.getsource(f))
    args = {"config": _config(provider, base), "mode": "b", "project_path": "/work/falcon"}
    values = [args.get(name, "prompt" if name == "prompt" else FACTS)
              for name in inspect.signature(run).parameters]
    result = run(*values)
    assert calls == called
    assert (result[0] == SUMMARY) if called else (result[0] is None)


@pytest.mark.parametrize(("provider", "base", "called"), CASES)
def test_entity_profiles(monkeypatch, provider, base, called):
    calls = []
    compiler = EntityCompiler.__new__(EntityCompiler)
    compiler._mode, compiler._config = "b", _config(provider, base)
    monkeypatch.setattr(EntityCompiler, "_compile_mode_b", lambda *a: calls.append("ollama") or SUMMARY)
    monkeypatch.setattr(EntityCompiler, "_compile_mode_c",
                        lambda *a: calls.append("configured") or SUMMARY)
    assert compiler._compile_with_llm("Falcon", FACTS) == (SUMMARY if called else None)
    assert calls == called
