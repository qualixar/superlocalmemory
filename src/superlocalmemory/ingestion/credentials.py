# Copyright (c) 2026 Varun Pratap Bhardwaj / Qualixar
# Licensed under AGPL-3.0-or-later - see LICENSE file
# Part of SuperLocalMemory V3 | https://qualixar.com | https://varunpratap.com

"""Cross-platform credential storage for ingestion adapters.

Uses OS keychain via keyring library (macOS Keychain, Windows Credential Locker,
Linux SecretService). Falls back to file-based storage with restricted permissions.

Part of Qualixar | Author: Varun Pratap Bhardwaj
License: AGPL-3.0-or-later
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

from superlocalmemory.infra.data_root import state_path
from superlocalmemory.trust.signing_key import keychain_refuses_writes, keychain_usable

logger = logging.getLogger("superlocalmemory.ingestion.credentials")

_CRED_DIR = None  # test-only compatibility override
_SERVICE_PREFIX = "slm"


def _credential_dir() -> Path:
    return Path(_CRED_DIR) if _CRED_DIR is not None else state_path("credentials")


def _no_keyring_here(exc: Exception) -> bool:
    """Whether this machine simply has no keychain (headless Linux), where the owner-only file is the store."""
    if isinstance(exc, ImportError):
        return True
    try:
        from keyring.errors import NoKeyringError
    except ImportError:
        return True
    return isinstance(exc, NoKeyringError)


def store_credential(service: str, key: str, value: str) -> bool:
    """Store a credential securely. Returns True on success."""
    if keychain_refuses_writes():
        logger.warning("%s/%s was NOT stored: this session cannot reach the login keychain", service, key)
        return False
    # Try OS keychain first
    try:
        if keychain_usable():
            import keyring
            keyring.set_password(f"{_SERVICE_PREFIX}-{service}", key, value)
            logger.debug("Stored %s/%s in OS keychain", service, key)
            return True
    except Exception as exc:
        if not _no_keyring_here(exc):  # there IS a keychain and it refused: do not quietly use a plain file
            logger.warning("%s/%s was NOT stored: the keychain refused it (%s)", service, key,
                           type(exc).__name__)
            return False

    # Fallback: restricted-permission file (0600) when no OS keychain is present
    try:
        cred_dir = _credential_dir()
        cred_dir.mkdir(parents=True, exist_ok=True)
        cred_file = cred_dir / f"{service}.json"

        existing = {}
        if cred_file.exists():
            try:
                existing = json.loads(cred_file.read_text(encoding="utf-8"))
            except (json.JSONDecodeError, OSError):
                pass

        existing[key] = value
        # Created 0600 and renamed into place: never readable by others, not even for a moment.
        from superlocalmemory.infra.cloud_backup import _atomic_write_creds

        _atomic_write_creds(cred_file, existing)

        logger.debug("Stored %s/%s in file (keychain unavailable)", service, key)
        return True
    except Exception as exc:
        logger.error("Failed to store credential %s/%s: %s", service, key, exc)
        return False


def load_credential(service: str, key: str) -> str | None:
    """Load a credential. Tries keychain first, then file."""
    # Try OS keychain
    try:
        if keychain_usable():
            import keyring
            value = keyring.get_password(f"{_SERVICE_PREFIX}-{service}", key)
            if value:
                return value
    except Exception:
        pass

    # Fallback: file
    try:
        cred_file = _credential_dir() / f"{service}.json"
        if cred_file.exists():
            data = json.loads(cred_file.read_text(encoding="utf-8"))
            return data.get(key)
    except Exception:
        pass

    return None


def delete_credential(service: str, key: str) -> bool:
    """Delete a credential from both keychain and file."""
    deleted = False

    # Try keychain
    try:
        if keychain_usable():
            import keyring
            keyring.delete_password(f"{_SERVICE_PREFIX}-{service}", key)
            deleted = True
    except Exception:
        pass

    # Also remove from file
    try:
        cred_file = _credential_dir() / f"{service}.json"
        if cred_file.exists():
            data = json.loads(cred_file.read_text(encoding="utf-8"))
            if key in data:
                del data[key]
                from superlocalmemory.infra.cloud_backup import _atomic_write_creds

                _atomic_write_creds(cred_file, data)
                deleted = True
    except Exception:
        pass

    if keychain_refuses_writes():
        logger.warning("%s/%s: this session cannot reach the login keychain; a copy may remain there", service, key)
        return False
    return deleted


def has_credential(service: str, key: str) -> bool:
    """Check if a credential exists."""
    return load_credential(service, key) is not None
