# Copyright (c) 2026 Varun Pratap Bhardwaj / Qualixar
# Licensed under AGPL-3.0-or-later - see LICENSE file
"""12 Dec 2026: the F-02 keychain guard covers every credential reader, not only the signing key.

A test daemon with a made-up HOME ran a cloud backup (the copied store carried real backup destinations) and
``cloud_backup._get_credential`` asked the OS keychain for ``cloud_backup_key``; macOS showed the person at the
computer a "Keychain Not Found" dialog. The guard (``keychain_blocked``) already protected the signing key; it now
protects ``cloud_backup`` and ``ingestion.credentials`` too. When the keychain may not be asked, the existing
0600 file fallback answers and the keyring is never opened.
"""

from __future__ import annotations

import sys

import pytest

import superlocalmemory.infra.cloud_backup as cb
from superlocalmemory.ingestion import credentials as ingestion_credentials
from superlocalmemory.trust import signing_key as sk


class _Keyring:
    """Stands in for the ``keyring`` module and records every question put to it."""

    def __init__(self) -> None:
        self.asked: list[str] = []
        self.store: dict[tuple[str, str], str] = {}

    def set_password(self, service, key, value):
        self.asked.append("set")
        self.store[(service, key)] = value

    def get_password(self, service, key):
        self.asked.append("get")
        return self.store.get((service, key))

    def delete_password(self, service, key):
        self.asked.append("delete")
        self.store.pop((service, key), None)


@pytest.fixture
def keyring_spy(monkeypatch, tmp_path):
    spy = _Keyring()
    monkeypatch.setitem(sys.modules, "keyring", spy)
    monkeypatch.setattr(cb, "MEMORY_DIR", tmp_path / "slm-data")
    (tmp_path / "slm-data").mkdir()
    monkeypatch.setattr(ingestion_credentials, "_CRED_DIR", tmp_path / "creds")
    return spy


def _blocked(monkeypatch, reason: str | None) -> None:
    monkeypatch.setattr(sk, "keychain_blocked", lambda: reason)


def test_cloud_backup_credentials_in_a_test_run_use_the_file_store(keyring_spy, monkeypatch):
    _blocked(monkeypatch, sk.UNAVAILABLE_TEST_RUN)
    assert cb._store_credential("cloud_backup_key", "secret-value") is True
    assert cb._get_credential("cloud_backup_key") == "secret-value"  # the file fallback answers
    assert cb._delete_credential("cloud_backup_key") is True
    assert keyring_spy.asked == []


def test_without_a_login_keychain_nothing_secret_is_written_to_a_file(keyring_spy, monkeypatch, tmp_path):
    _blocked(monkeypatch, sk.UNAVAILABLE_NO_LOGIN_KEYCHAIN)
    assert cb._store_credential("github_pat", "ghp_secret") is False
    assert ingestion_credentials.store_credential("svc", "k", "secret-value") is False
    written = [p for p in tmp_path.rglob("*") if p.is_file() and b"secret" in p.read_bytes()]
    assert written == [] and keyring_spy.asked == []
    assert cb._delete_credential("github_pat") is False  # a keychain copy may remain: not reported as done
    assert ingestion_credentials.delete_credential("svc", "k") is False


def test_without_a_login_keychain_an_earlier_file_copy_is_still_readable(keyring_spy, monkeypatch):
    _blocked(monkeypatch, sk.UNAVAILABLE_TEST_RUN)
    assert cb._store_credential("cloud_backup_key", "old") is True
    _blocked(monkeypatch, sk.UNAVAILABLE_NO_LOGIN_KEYCHAIN)
    assert cb._get_credential("cloud_backup_key") == "old"


def test_cloud_backup_credentials_use_the_keychain_when_it_may_be_asked(keyring_spy, monkeypatch):
    _blocked(monkeypatch, None)
    assert cb._store_credential("github_pat", "token") is True
    assert cb._get_credential("github_pat") == "token"
    assert keyring_spy.asked[:2] == ["set", "get"]


def test_ingestion_credentials_never_open_a_blocked_keychain(keyring_spy, monkeypatch):
    _blocked(monkeypatch, sk.UNAVAILABLE_TEST_RUN)
    assert ingestion_credentials.store_credential("svc", "k", "v") is True
    assert ingestion_credentials.load_credential("svc", "k") == "v"
    assert ingestion_credentials.delete_credential("svc", "k") is True
    assert keyring_spy.asked == []


def test_ingestion_credentials_use_the_keychain_when_it_may_be_asked(keyring_spy, monkeypatch):
    _blocked(monkeypatch, None)
    assert ingestion_credentials.store_credential("svc", "k", "v") is True
    assert ingestion_credentials.load_credential("svc", "k") == "v"
    assert "set" in keyring_spy.asked and "get" in keyring_spy.asked


def test_a_guard_that_cannot_decide_means_the_keychain_is_not_asked(monkeypatch):
    def broken():
        raise OSError("cannot tell")

    monkeypatch.setattr(sk, "keychain_blocked", broken)
    assert sk.keychain_usable() is False
