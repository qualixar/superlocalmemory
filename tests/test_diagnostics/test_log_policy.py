# Copyright (c) 2026 Varun Pratap Bhardwaj / Qualixar
# Licensed under AGPL-3.0-or-later - see LICENSE file

"""File logs at ``standard`` and ``full``.

``standard``: WARNING and above, the 15-second health line only when something
changed, the HTTP client's per-request lines at WARNING, and 50 MB over the whole
logs folder. ``full``: INFO as before, nothing capped beyond rotation.
"""

from __future__ import annotations

import logging
import os
from pathlib import Path

import pytest

from superlocalmemory.core.config import DiagnosticsConfig, resolve_diagnostics
from superlocalmemory.infra import log_policy

STANDARD = resolve_diagnostics({})
FULL = resolve_diagnostics({"level": "full"})
MB = 1024 * 1024


class TestLevels:
    def test_standard_logs_warnings_and_above(self) -> None:
        assert log_policy.root_level(STANDARD) == logging.WARNING

    def test_full_logs_info_as_today(self) -> None:
        assert log_policy.root_level(FULL) == logging.INFO

    def test_an_override_changes_only_the_level(self) -> None:
        cfg = resolve_diagnostics({"log_level": "error"})
        assert log_policy.root_level(cfg) == logging.ERROR
        assert cfg.log_cap_mb == 50

    @pytest.mark.parametrize(("entry", "cfg", "kept"), [
        ("info", STANDARD, False), ("warning", STANDARD, True), ("error", STANDARD, True),
        ("info", FULL, True), ("debug", FULL, False),
    ])
    def test_a_structured_entry_passes_by_its_level(self, entry, cfg, kept) -> None:
        assert log_policy.structured_entry_passes(entry, cfg) is kept


class TestTheHttpClientIsQuietAtStandard:
    @pytest.fixture(autouse=True)
    def _restore(self):
        names = ("httpx", "httpcore")
        before = {n: logging.getLogger(n).level for n in names}
        yield
        for n, level in before.items():
            logging.getLogger(n).setLevel(level)

    def test_standard_raises_httpx_to_warning(self) -> None:
        logging.getLogger("httpx").setLevel(logging.INFO)
        log_policy.apply_third_party_levels(STANDARD)
        assert logging.getLogger("httpx").level == logging.WARNING
        assert logging.getLogger("httpcore").level == logging.WARNING

    def test_full_leaves_them_alone(self) -> None:
        logging.getLogger("httpx").setLevel(logging.NOTSET)
        log_policy.apply_third_party_levels(FULL)
        assert logging.getLogger("httpx").level == logging.NOTSET


class TestTheHealthLineOnlyOnChange:
    def _gate(self, cfg: DiagnosticsConfig = STANDARD):
        self.now = 1000.0
        return log_policy.HealthLineGate(cfg, clock=lambda: self.now)

    def _line(self, gate, *, rss=900.0, total=2400.0, pids=(11, 12)) -> bool:
        return gate.should_emit(memory_rss_mb=rss, total_rss_mb=total, worker_pids=pids)

    def test_the_first_line_is_written(self) -> None:
        assert self._line(self._gate())

    def test_an_unchanged_state_is_not_written_again(self) -> None:
        gate = self._gate()
        self._line(gate)
        for _ in range(20):
            self.now += 15
            assert not self._line(gate, rss=903.0, total=2410.0)

    def test_a_worker_appearing_or_leaving_is_a_change(self) -> None:
        gate = self._gate()
        self._line(gate)
        assert self._line(gate, pids=(11, 12, 13))
        assert self._line(gate, pids=(11,))

    def test_a_large_memory_move_is_a_change(self) -> None:
        gate = self._gate()
        self._line(gate)
        assert self._line(gate, total=2700.0)

    def test_a_liveness_line_is_still_written_now_and_then(self) -> None:
        gate = self._gate()
        self._line(gate)
        self.now += 601
        assert self._line(gate)
        self.now += 30
        assert not self._line(gate)

    def test_full_writes_every_line(self) -> None:
        gate = self._gate(FULL)
        assert all(self._line(gate) for _ in range(5))


def _make(root: Path, name: str, size: int, age: int = 0) -> Path:
    path = root / name
    path.write_bytes(b"x" * size)
    stamp = 1_700_000_000 - age
    os.utime(path, (stamp, stamp))
    return path


def _total(root: Path) -> int:
    return sum(p.stat().st_size for p in root.iterdir() if p.is_file())


class TestTheLogsFolderCap:
    def test_under_the_cap_nothing_changes(self, tmp_path) -> None:
        _make(tmp_path, "daemon.log", 10 * MB)
        assert log_policy.enforce_log_cap(tmp_path, STANDARD) == 0
        assert _total(tmp_path) == 10 * MB

    def test_the_oldest_rotated_copies_go_first(self, tmp_path) -> None:
        _make(tmp_path, "daemon.log", 20 * MB)
        _make(tmp_path, "daemon.json.log.1", 20 * MB, age=100)
        _make(tmp_path, "daemon.json.log.2", 20 * MB, age=200)
        freed = log_policy.enforce_log_cap(tmp_path, STANDARD)
        assert freed >= 20 * MB
        assert _total(tmp_path) <= 50 * MB
        assert not (tmp_path / "daemon.json.log.2").exists()
        assert (tmp_path / "daemon.log").stat().st_size == 20 * MB

    def test_a_huge_live_log_keeps_its_newest_bytes(self, tmp_path) -> None:
        live = tmp_path / "daemon-error.log"
        live.write_bytes(b"old\n" * (60 * MB // 4) + b"NEWEST LINE\n" * 4)
        assert log_policy.enforce_log_cap(tmp_path, STANDARD) > 15 * MB
        assert _total(tmp_path) <= 50 * MB
        assert live.stat().st_size > 1 * MB, "it keeps a useful tail, not nothing"
        assert live.read_bytes().endswith(b"NEWEST LINE\n")
        assert live.exists()

    def test_the_cap_is_total_across_files(self, tmp_path) -> None:
        for index in range(6):
            _make(tmp_path, ("daemon.log", "daemon-error.log", "daemon.json.log",
                             "plugin-hooks.log", "hook-perf.log", "topic-shift.log")[index],
                  12 * MB, age=index)
        log_policy.enforce_log_cap(tmp_path, STANDARD)
        assert _total(tmp_path) <= 50 * MB

    def test_full_does_not_cap(self, tmp_path) -> None:
        _make(tmp_path, "daemon.log", 60 * MB)
        assert log_policy.enforce_log_cap(tmp_path, FULL) == 0
        assert _total(tmp_path) == 60 * MB

    def test_a_missing_folder_is_not_an_error(self, tmp_path) -> None:
        assert log_policy.enforce_log_cap(tmp_path / "nope", STANDARD) == 0

    def test_a_folder_inside_the_logs_is_left_alone(self, tmp_path) -> None:
        (tmp_path / "sub").mkdir()
        _make(tmp_path / "sub", "keep.log", 5 * MB)
        _make(tmp_path, "daemon.log", 60 * MB)
        log_policy.enforce_log_cap(tmp_path, STANDARD)
        assert (tmp_path / "sub" / "keep.log").exists()


class TestOnlyLogsSlmOwnsAreTouched:
    """F4-2: the folder also holds state and an audit trail; a cap must not cut them."""

    CAP_1 = resolve_diagnostics({"log_cap_mb": 1})
    FOREIGN = ("restart-last.json", "mode-audit.log", "backup-recovery.log", "notes.log",
               "daemon.json", "daemon.log.bak", "mode-audit.log.1", "x.0.gz", "other.json.1.gz")

    def test_foreign_files_stay_byte_identical_at_a_one_megabyte_cap(self, tmp_path) -> None:
        for name in self.FOREIGN:
            (tmp_path / name).write_bytes((b"keep-this-line\n" * (10 * MB // 15 + 1))[:10 * MB])
        before = {n: (tmp_path / n).read_bytes() for n in self.FOREIGN}
        mtimes = {n: (tmp_path / n).stat().st_mtime_ns for n in self.FOREIGN}
        _make(tmp_path, "daemon.log", 5 * MB)
        log_policy.enforce_log_cap(tmp_path, self.CAP_1)
        assert {n: (tmp_path / n).read_bytes() for n in self.FOREIGN} == before
        assert {n: (tmp_path / n).stat().st_mtime_ns for n in self.FOREIGN} == mtimes
        assert (tmp_path / "daemon.log").stat().st_size < 1 * MB

    def test_foreign_files_do_not_count_toward_the_cap(self, tmp_path) -> None:
        _make(tmp_path, "restart-last.json", 70 * MB)
        _make(tmp_path, "daemon.log", 10 * MB)
        assert log_policy.enforce_log_cap(tmp_path, STANDARD) == 0
        assert (tmp_path / "daemon.log").stat().st_size == 10 * MB

    @pytest.mark.parametrize("name", [
        "daemon.log.1", "daemon.log.3.gz", "daemon-error.log.2", "daemon.json.log.5",
        "plugin-hooks.log.1", "hook-perf.log.1", "topic-shift.log.2.gz"])
    def test_a_rotated_copy_of_an_owned_log_goes_first(self, tmp_path, name) -> None:
        _make(tmp_path, "daemon.log", 30 * MB)
        _make(tmp_path, name, 30 * MB, age=500)
        log_policy.enforce_log_cap(tmp_path, STANDARD)
        assert not (tmp_path / name).exists()
        assert (tmp_path / "daemon.log").stat().st_size == 30 * MB

    def test_a_json_file_is_never_cut_even_when_it_looks_like_a_log(self, tmp_path) -> None:
        state = tmp_path / "restart-last.json"
        state.write_bytes(b'{"pid": 1, "pad": "' + b"x" * (60 * MB) + b'"}')
        before = state.read_bytes()
        log_policy.enforce_log_cap(tmp_path, STANDARD)
        assert state.read_bytes() == before


class TestTheThreadDump:
    """F6-2: the profiler appends a full dump per sample to ``thread-dump.log``, which sits
    beside the logs folder, so the folder cap alone never bounded it."""

    def test_a_huge_dump_beside_the_logs_folder_keeps_its_newest_bytes(self, tmp_path) -> None:
        logs = tmp_path / "logs"
        logs.mkdir()
        dump = tmp_path / "thread-dump.log"
        dump.write_bytes(b"Thread 0x1 (most recent call first)\n" * (70 * MB // 36)
                         + b"LAST SAMPLE\n")
        assert log_policy.enforce_log_cap(logs, STANDARD) > 20 * MB
        assert 1 * MB < dump.stat().st_size <= 50 * MB
        assert dump.read_bytes().endswith(b"LAST SAMPLE\n")

    def test_the_dump_counts_with_the_logs(self, tmp_path) -> None:
        logs = tmp_path / "logs"
        logs.mkdir()
        _make(logs, "daemon.log.1", 30 * MB, age=100)
        _make(logs, "daemon.log", 10 * MB)
        _make(tmp_path, "thread-dump.log", 30 * MB)
        log_policy.enforce_log_cap(logs, STANDARD)
        assert not (logs / "daemon.log.1").exists()  # 70 MB in all: the oldest copy goes

    def test_an_archived_dump_and_a_dump_beside_another_folder_are_left_alone(
            self, tmp_path) -> None:
        logs = tmp_path / "logs"
        logs.mkdir()
        _make(tmp_path, "thread-dump-hang-20261007.log", 80 * MB)
        _make(logs, "daemon.log", 1 * MB)
        log_policy.enforce_log_cap(logs, STANDARD)
        assert (tmp_path / "thread-dump-hang-20261007.log").stat().st_size == 80 * MB
        other = tmp_path / "elsewhere"
        other.mkdir()
        _make(other, "daemon.log", 1 * MB)
        _make(tmp_path, "thread-dump.log", 80 * MB)
        log_policy.enforce_log_cap(other, STANDARD)
        assert (tmp_path / "thread-dump.log").stat().st_size == 80 * MB
