import tomllib
from pathlib import Path

from superlocalmemory.hooks import codex_assets

EXPECTED_SKILLS = {
    "slm-cache",
    "slm-compress",
    "slm-governance",
    "slm-graph",
    "slm-loop",
    "slm-media",
    "slm-mesh",
    "slm-profile",
    "slm-recall",
    "slm-remember",
    "slm-scope",
    "slm-session",
    "slm-status",
    "slm-web-access",
    "slm-cli",
}


def test_install_and_remove_assets_are_scoped_to_slm_paths(tmp_path):
    result = codex_assets.install_assets(home=tmp_path)

    assert result["success"] is True
    assert set(result["skills"]) == EXPECTED_SKILLS
    assert {
        path.parent.name
        for path in (tmp_path / ".agents" / "skills").glob("*/SKILL.md")
    } == EXPECTED_SKILLS
    assert (tmp_path / ".agents" / "skills" / "slm-recall" / "SKILL.md").exists()
    assert (tmp_path / ".codex" / "agents" / "slm-memory-advisor.toml").exists()
    assert codex_assets.status_assets(home=tmp_path)["installed"] is True

    other = tmp_path / ".codex" / "agents" / "user-agent.toml"
    other.write_text("name = 'user-agent'\n", encoding="utf-8")
    removed = codex_assets.remove_assets(home=tmp_path)

    assert removed["success"] is True
    assert other.exists()
    assert codex_assets.status_assets(home=tmp_path)["installed"] is False


def _write_foreign_agent(tmp_path):
    """An agent file this installer did not write, in the richer shape the
    hand-maintained advisors use."""
    agents = tmp_path / ".codex" / "agents"
    agents.mkdir(parents=True, exist_ok=True)
    target = agents / "slm-memory-advisor.toml"
    original = (
        'name = "slm-memory-advisor"\n'
        'description = "hand-maintained advisor"\n'
        'developer_instructions = """\n# Role\nDo not lose this body.\n"""\n'
    )
    target.write_text(original, encoding="utf-8")
    return target, original


def test_existing_foreign_agent_file_is_preserved_not_clobbered(tmp_path):
    """Regression: install once replaced two hand-maintained ~4.9KB advisors
    with one-line stubs, with no backup and no prompt."""
    target, original = _write_foreign_agent(tmp_path)

    result = codex_assets.install_assets(home=tmp_path)

    assert result["success"] is True
    assert target.read_text(encoding="utf-8") == original
    assert str(target) in result["agents_preserved"]
    assert str(target) not in result["agents_written"]
    assert "slm-memory-advisor.toml" not in result["agents"]
    # The other agent has no competing owner, so it is still installed.
    assert (tmp_path / ".codex" / "agents" / "slm-optimize-advisor.toml").exists()


def test_dry_run_reports_what_it_would_preserve(tmp_path):
    target, original = _write_foreign_agent(tmp_path)

    result = codex_assets.install_assets(home=tmp_path, dry_run=True)

    assert result["dry_run"] is True
    assert str(target) in result["agents_preserved"]
    assert target.read_text(encoding="utf-8") == original


def test_success_payload_names_only_paths_actually_written(tmp_path):
    """Regression: the payload once advertised a refresh of assets it had not
    touched, which the CLI reported to the operator as success."""
    target, _ = _write_foreign_agent(tmp_path)

    result = codex_assets.install_assets(home=tmp_path)

    for path in result["skills_written"] + result["agents_written"]:
        assert Path(path).exists(), f"payload names a path that was not written: {path}"
    assert str(target) not in result["skills_written"] + result["agents_written"]
    assert len(result["skills_written"]) == len(codex_assets.SKILLS)
    assert set(result["agents_written"]).isdisjoint(result["agents_preserved"])


def test_skill_paths_resolving_outside_the_written_location_are_reported(tmp_path):
    """Codex may read ~/.codex/skills/<name> pointed at a checkout, in which
    case writing ~/.agents/skills refreshes nothing it will load."""
    checkout = tmp_path / "checkout" / "slm-recall"
    checkout.mkdir(parents=True)
    (checkout / "SKILL.md").write_text("# served from a checkout\n", encoding="utf-8")
    codex_skills = tmp_path / ".codex" / "skills"
    codex_skills.mkdir(parents=True)
    (codex_skills / "slm-recall").symlink_to(checkout, target_is_directory=True)

    result = codex_assets.install_assets(home=tmp_path)

    assert str(codex_skills / "slm-recall") in result["skills_read_elsewhere"]
    assert (checkout / "SKILL.md").read_text(encoding="utf-8") == "# served from a checkout\n"


def test_unmodified_agent_file_is_still_refreshed_on_reinstall(tmp_path):
    """Preserving foreign files must not freeze legitimate upgrades."""
    first = codex_assets.install_assets(home=tmp_path)
    assert len(first["agents_written"]) == len(codex_assets.AGENTS)

    second = codex_assets.install_assets(home=tmp_path)

    assert len(second["agents_written"]) == len(codex_assets.AGENTS)
    assert second["agents_preserved"] == []


def test_force_overwrites_but_keeps_a_backup(tmp_path):
    target, original = _write_foreign_agent(tmp_path)

    result = codex_assets.install_assets(home=tmp_path, force=True)

    assert str(target) in result["agents_written"]
    assert result["agents_preserved"] == []
    assert target.with_suffix(".toml.bak").read_text(encoding="utf-8") == original
    assert target.read_text(encoding="utf-8") != original


def test_generated_agent_toml_parses_and_carries_the_full_advisor_body(tmp_path):
    """The advisors ship their real decision rules, not a summary of them."""
    codex_assets.install_assets(home=tmp_path)

    for filename in codex_assets.AGENTS:
        raw = (tmp_path / ".codex" / "agents" / filename).read_text(encoding="utf-8")
        data = tomllib.loads(raw)
        assert set(data) >= {"name", "description", "developer_instructions"}
        assert data["name"] == filename.removesuffix(".toml")
        assert "---" not in data["developer_instructions"].split("\n")[0]
        assert len(data["developer_instructions"]) > 800, f"{filename} looks like a stub"


def test_every_codex_agent_file_uses_developer_instructions() -> None:
    """Codex ignores a role file without ``developer_instructions`` and warns on
    every run ("malformed agent role definition"); 4.2.7 wrote ``instructions``."""
    import tomllib

    from superlocalmemory.hooks import codex_assets

    files = codex_assets._agent_files()  # noqa: SLF001
    assert set(files) == set(codex_assets.AGENTS)
    for filename, content in files.items():
        parsed = tomllib.loads(content)
        assert parsed["name"] == filename.removesuffix(".toml")
        assert parsed["description"]
        assert parsed["developer_instructions"].strip(), filename
        assert "instructions" not in parsed, filename


def test_an_upgrade_rewrites_a_file_slm_wrote_with_the_old_key(tmp_path) -> None:
    import json
    import tomllib

    from superlocalmemory.hooks import codex_assets

    agents = tmp_path / ".codex" / "agents"
    agents.mkdir(parents=True)
    old = 'name = "slm-loop-runner"\ndescription = "x"\ninstructions = \'\'\'\nbody\n\'\'\'\n'
    target = agents / "slm-loop-runner.toml"
    target.write_text(old, encoding="utf-8")
    manifest = {"slm-loop-runner.toml": codex_assets._digest(old)}  # noqa: SLF001
    (agents / codex_assets.MANIFEST_NAME).write_text(json.dumps(manifest), encoding="utf-8")

    codex_assets.install_assets(home=tmp_path)

    parsed = tomllib.loads(target.read_text(encoding="utf-8"))
    assert "developer_instructions" in parsed and "instructions" not in parsed


def test_the_wheel_ships_every_skill_the_codex_installer_installs() -> None:
    """A pip install reads Codex skills from the wheel's data files; a skill on the installer's
    list with no data-file entry makes the whole install fail with "missing"."""
    root = Path(__file__).resolve().parents[2]
    data = tomllib.loads((root / "pyproject.toml").read_text(encoding="utf-8"))["tool"]["setuptools"][
        "data-files"]
    prefix = "share/superlocalmemory/codex/skills/"
    shipped = {dest[len(prefix):] for dest in data if dest.startswith(prefix)}
    assert set(codex_assets.SKILLS) <= shipped
    for skill in codex_assets.SKILLS:
        assert data[prefix + skill] == [f"plugin-src/skills/{skill}/SKILL.md"]


# ---------------------------------------------------------------------------
# 4.2.39: skills the Codex plugin already supplies are not copied a second time
# ---------------------------------------------------------------------------

PLUGIN_ON = '[plugins."superlocalmemory-codex@qualixar"]\nenabled = true\n'


def _codex_config(home: Path, text: str) -> None:
    (home / ".codex").mkdir(parents=True, exist_ok=True)
    (home / ".codex" / "config.toml").write_text(text, encoding="utf-8")


def _agents_skills_files(home: Path) -> list[Path]:
    root = home / ".agents"
    return sorted(root.rglob("*")) if root.exists() else []


def test_plugin_present_reads_the_enabled_plugin_entry(tmp_path):
    _codex_config(tmp_path, PLUGIN_ON)
    assert codex_assets.codex_plugin_present(tmp_path) is True


def test_plugin_present_when_enabled_is_not_written(tmp_path):
    _codex_config(tmp_path, '[plugins."superlocalmemory-codex@qualixar"]\n')
    assert codex_assets.codex_plugin_present(tmp_path) is True


def test_plugin_present_is_false_when_disabled(tmp_path):
    _codex_config(tmp_path, '[plugins."superlocalmemory-codex@qualixar"]\nenabled = false\n')
    assert codex_assets.codex_plugin_present(tmp_path) is False


def test_plugin_present_is_false_without_a_config(tmp_path):
    assert codex_assets.codex_plugin_present(tmp_path) is False


def test_plugin_present_is_false_for_a_broken_config(tmp_path):
    _codex_config(tmp_path, '[plugins."superlocalmemory-codex@qualixar"\nenabled = = true\n')
    assert codex_assets.codex_plugin_present(tmp_path) is False


def test_plugin_present_ignores_other_plugins(tmp_path):
    _codex_config(tmp_path, '[plugins."other-plugin@qualixar"]\nenabled = true\n'
                            '[plugins."superlocalmemory@qualixar"]\nenabled = true\n')
    assert codex_assets.codex_plugin_present(tmp_path) is False


def test_plugin_present_is_false_when_plugins_is_not_a_table(tmp_path):
    _codex_config(tmp_path, 'plugins = "none"\n')
    assert codex_assets.codex_plugin_present(tmp_path) is False


def test_enabled_plugin_means_no_skill_copy_is_written(tmp_path):
    _codex_config(tmp_path, PLUGIN_ON)

    result = codex_assets.install_assets(home=tmp_path)

    assert result["success"] is True
    assert result["skills_written"] == []
    assert result["skills_from_plugin"] is True
    assert not (tmp_path / ".agents").exists()
    # Agent files behave as before.
    assert len(result["agents_written"]) == len(codex_assets.AGENTS)
    assert (tmp_path / ".codex" / "agents" / "slm-memory-advisor.toml").exists()
    assert codex_assets.read_version_stamp(tmp_path)


def test_enabled_plugin_leaves_existing_skill_copies_alone(tmp_path):
    _codex_config(tmp_path, PLUGIN_ON)
    old = tmp_path / ".agents" / "skills" / "slm-recall" / "SKILL.md"
    old.parent.mkdir(parents=True)
    old.write_text("# an older copy\n", encoding="utf-8")

    codex_assets.install_assets(home=tmp_path)

    assert old.read_text(encoding="utf-8") == "# an older copy\n"
    assert [p for p in _agents_skills_files(tmp_path) if p.is_file()] == [old]


def test_disabled_plugin_behaves_as_before(tmp_path):
    _codex_config(tmp_path, '[plugins."superlocalmemory-codex@qualixar"]\nenabled = false\n')

    result = codex_assets.install_assets(home=tmp_path)

    assert result["skills_from_plugin"] is False
    assert len(result["skills_written"]) == len(codex_assets.SKILLS)
    assert (tmp_path / ".agents" / "skills" / "slm-recall" / "SKILL.md").exists()


def test_no_config_behaves_as_before_and_says_so(tmp_path):
    result = codex_assets.install_assets(home=tmp_path)

    assert result["skills_from_plugin"] is False
    assert len(result["skills_written"]) == len(codex_assets.SKILLS)


def test_broken_config_behaves_as_before(tmp_path):
    _codex_config(tmp_path, "[plugins\n")

    result = codex_assets.install_assets(home=tmp_path)

    assert result["skills_from_plugin"] is False
    assert len(result["skills_written"]) == len(codex_assets.SKILLS)


def test_dry_run_with_the_plugin_names_no_skill_and_writes_nothing(tmp_path):
    _codex_config(tmp_path, PLUGIN_ON)

    result = codex_assets.install_assets(home=tmp_path, dry_run=True)

    assert result["dry_run"] is True
    assert result["skills_written"] == []
    assert result["skills_from_plugin"] is True
    assert not (tmp_path / ".agents").exists()
    assert not (tmp_path / ".codex" / "agents").exists()


def test_status_counts_the_plugin_as_the_skill_source(tmp_path):
    _codex_config(tmp_path, PLUGIN_ON)
    codex_assets.install_assets(home=tmp_path)

    status = codex_assets.status_assets(home=tmp_path)

    assert status["skills_from_plugin"] is True
    assert status["installed"] is True


def test_status_without_the_plugin_still_needs_the_skill_copies(tmp_path):
    codex_assets.install_assets(home=tmp_path)
    (tmp_path / ".agents" / "skills" / "slm-recall" / "SKILL.md").unlink()

    status = codex_assets.status_assets(home=tmp_path)

    assert status["skills_from_plugin"] is False
    assert status["installed"] is False


def test_shared_skills_and_removal_are_untouched_by_the_plugin(tmp_path):
    _codex_config(tmp_path, PLUGIN_ON)

    written = codex_assets.install_shared_skills(home=tmp_path)

    assert len(written) == len(codex_assets.SKILLS)
    removed = codex_assets.remove_assets(home=tmp_path)
    assert len(removed["removed"]) >= len(codex_assets.SKILLS)
