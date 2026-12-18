# Copyright (c) 2026 Varun Pratap Bhardwaj / Qualixar
# Licensed under AGPL-3.0-or-later - see LICENSE file
"""4.2.42 gate maths B14: a project is a git repository; a parent folder or home is not."""

from __future__ import annotations

import sqlite3
from pathlib import Path

from superlocalmemory.core import session_brief as sb


def _repo(path: Path) -> Path:
    (path / ".git").mkdir(parents=True)
    return path


def test_home_is_no_project(monkeypatch, tmp_path):
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: tmp_path))
    assert sb.resolve_project(tmp_path) is None
    assert sb.read_workspace(str(tmp_path)).keys == ()


def test_parent_of_three_repos_is_no_project(tmp_path):
    docs = tmp_path / "Documents"
    for n in ("a", "b", "c"):
        _repo(docs / n)
    assert sb.resolve_project(docs) is None
    assert sb.read_workspace(str(docs)).keys == ()


def test_child_repo_is_project(tmp_path):
    repo = _repo(tmp_path / "Documents" / "slm")
    (repo / "src" / "pkg").mkdir(parents=True)
    assert sb.resolve_project(repo) == "slm"
    assert sb.resolve_project(repo / "src" / "pkg") == "slm"   # a subfolder is its repo


def test_folder_without_git_is_no_project(tmp_path):
    (tmp_path / "scratch").mkdir()
    assert sb.resolve_project(tmp_path / "scratch") is None


def test_worktree_git_file_counts(tmp_path):
    wt = tmp_path / "wt"
    wt.mkdir()
    (wt / ".git").write_text("gitdir: /elsewhere\n")
    assert sb.resolve_project(wt) == "wt"


def test_project_match_is_exact_not_like(tmp_path):
    ws = sb.Workspace(root=str(tmp_path), name="slm", keys=("slm",), folder="slm")
    assert sb.relation("slm", ws) is True
    assert sb.relation("slm-website", ws) is False
    assert sb.relation("superlocalmemory/slm2", ws) is False
