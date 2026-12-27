"""Key management abstraction backed by OS Keyring / Credential Manager.

Avoids plaintext .env files for SQLCipher AES-256 keys, FAISS index encryption keys,
and HMAC audit log signing keys, while allowing explicit key injection in tests.
"""

from __future__ import annotations

import secrets
from typing import Protocol

import keyring
from keyring.errors import KeyringError


class KeyProvider(Protocol):
    """Protocol for retrieving or provisioning named symmetric secrets."""

    def get_or_create_secret(self, key_name: str, *, num_bytes: int = 32) -> bytes:
        ...


class OSKeyringProvider:
    """Stores and retrieves hex-encoded keys via the OS credential store."""

    def __init__(self, service_name: str = "forensic-vector-storage") -> None:
        self.service_name = service_name

    def get_or_create_secret(self, key_name: str, *, num_bytes: int = 32) -> bytes:
        try:
            existing = keyring.get_password(self.service_name, key_name)
        except KeyringError as exc:
            raise RuntimeError(
                f"Unable to read key '{key_name}' from OS keyring ({self.service_name})"
            ) from exc

        if existing is not None:
            return bytes.fromhex(existing)

        new_secret = secrets.token_bytes(num_bytes)
        try:
            keyring.set_password(self.service_name, key_name, new_secret.hex())
        except KeyringError as exc:
            raise RuntimeError(
                f"Unable to persist key '{key_name}' to OS keyring ({self.service_name})"
            ) from exc
        return new_secret


class EphemeralKeyProvider:
    """In-memory key provider for automated tests or headless CI without OS keyring prompts."""

    def __init__(self, initial_keys: dict[str, bytes] | None = None) -> None:
        self._keys: dict[str, bytes] = dict(initial_keys or {})

    def get_or_create_secret(self, key_name: str, *, num_bytes: int = 32) -> bytes:
        if key_name not in self._keys:
            self._keys[key_name] = secrets.token_bytes(num_bytes)
        return self._keys[key_name]
