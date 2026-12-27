"""External append-only HMAC-SHA256 hash-chained audit logger and verifier."""

from __future__ import annotations

import hashlib
import hmac
import json
import os
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from pydantic import BaseModel

from .exceptions import AuditChainError

GENESIS_PREV_HMAC = "0" * 64


class AuditEntry(BaseModel):
    """Single immutable record in the external HMAC-chained audit log."""

    seq: int
    timestamp: str
    event_type: str
    actor_user_id: str
    actor_role: str
    target_uuid: str | None = None
    pseudonym_token: str | None = None
    details: dict[str, Any]
    prev_hmac: str
    hmac_hash: str


def _canonical_payload(
    seq: int,
    timestamp: str,
    event_type: str,
    actor_user_id: str,
    actor_role: str,
    target_uuid: str | None,
    pseudonym_token: str | None,
    details: dict[str, Any],
    prev_hmac: str,
) -> bytes:
    payload = {
        "seq": seq,
        "timestamp": timestamp,
        "event_type": event_type,
        "actor_user_id": actor_user_id,
        "actor_role": actor_role,
        "target_uuid": target_uuid,
        "pseudonym_token": pseudonym_token,
        "details": details,
        "prev_hmac": prev_hmac,
    }
    return json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")


def _compute_hmac(hmac_key: bytes, payload: bytes) -> str:
    return hmac.new(hmac_key, payload, hashlib.sha256).hexdigest()


class HMACAuditLogger:
    """Append-only external JSONL audit log with cryptographic HMAC chaining."""

    def __init__(self, log_path: Path, hmac_key: bytes) -> None:
        if len(hmac_key) < 16:
            raise ValueError("HMAC audit key must be at least 16 bytes")
        self.log_path = Path(log_path)
        self._hmac_key = hmac_key
        self._lock = threading.Lock()
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self._last_seq, self._last_hmac = self._load_tail_state()

    def _load_tail_state(self) -> tuple[int, str]:
        if not self.log_path.exists() or self.log_path.stat().st_size == 0:
            return 0, GENESIS_PREV_HMAC
        entries = self.verify_chain(self.log_path, self._hmac_key)
        if not entries:
            return 0, GENESIS_PREV_HMAC
        last = entries[-1]
        return last.seq, last.hmac_hash

    def pseudonymise_id(self, identifier: str) -> str:
        """Compute keyed pseudonym token for DPDP erasure tombstones."""
        return hmac.new(
            self._hmac_key,
            f"tombstone:{identifier}".encode("utf-8"),
            hashlib.sha256,
        ).hexdigest()

    def log_event(
        self,
        *,
        event_type: str,
        actor_user_id: str,
        actor_role: str,
        details: dict[str, Any],
        target_uuid: str | None = None,
        pseudonym_token: str | None = None,
    ) -> AuditEntry:
        """Append a signed audit entry and flush to disk."""
        with self._lock:
            seq = self._last_seq + 1
            timestamp = datetime.now(timezone.utc).isoformat()
            prev_hmac = self._last_hmac
            payload = _canonical_payload(
                seq=seq,
                timestamp=timestamp,
                event_type=event_type,
                actor_user_id=actor_user_id,
                actor_role=actor_role,
                target_uuid=target_uuid,
                pseudonym_token=pseudonym_token,
                details=details,
                prev_hmac=prev_hmac,
            )
            digest = _compute_hmac(self._hmac_key, payload)
            entry = AuditEntry(
                seq=seq,
                timestamp=timestamp,
                event_type=event_type,
                actor_user_id=actor_user_id,
                actor_role=actor_role,
                target_uuid=target_uuid,
                pseudonym_token=pseudonym_token,
                details=details,
                prev_hmac=prev_hmac,
                hmac_hash=digest,
            )
            line = entry.model_dump_json() + "\n"
            with self.log_path.open("a", encoding="utf-8") as fh:
                fh.write(line)
                fh.flush()
                os.fsync(fh.fileno())
            self._last_seq = seq
            self._last_hmac = digest
            return entry

    @staticmethod
    def verify_chain(log_path: Path, hmac_key: bytes) -> list[AuditEntry]:
        """Verify every record's sequence number, chain link, and HMAC-SHA256 signature."""
        path = Path(log_path)
        if not path.exists():
            return []

        entries: list[AuditEntry] = []
        expected_prev = GENESIS_PREV_HMAC
        expected_seq = 1

        with path.open("r", encoding="utf-8") as fh:
            for line_no, raw_line in enumerate(fh, start=1):
                stripped = raw_line.strip()
                if not stripped:
                    raise AuditChainError(f"Unexpected blank line at line {line_no}")
                try:
                    entry = AuditEntry.model_validate_json(stripped)
                except Exception as exc:
                    raise AuditChainError(
                        f"Malformed audit record at line {line_no}: {exc}"
                    ) from exc

                if entry.seq != expected_seq:
                    raise AuditChainError(
                        f"Sequence discontinuity at line {line_no}: expected {expected_seq}, got {entry.seq}"
                    )
                if entry.prev_hmac != expected_prev:
                    raise AuditChainError(
                        f"Broken HMAC chain at seq {entry.seq}: prev_hmac mismatch"
                    )

                payload = _canonical_payload(
                    seq=entry.seq,
                    timestamp=entry.timestamp,
                    event_type=entry.event_type,
                    actor_user_id=entry.actor_user_id,
                    actor_role=entry.actor_role,
                    target_uuid=entry.target_uuid,
                    pseudonym_token=entry.pseudonym_token,
                    details=entry.details,
                    prev_hmac=entry.prev_hmac,
                )
                expected_hmac = _compute_hmac(hmac_key, payload)
                if not hmac.compare_digest(entry.hmac_hash, expected_hmac):
                    raise AuditChainError(
                        f"HMAC signature mismatch at seq {entry.seq}: log entry was tampered"
                    )

                entries.append(entry)
                expected_prev = entry.hmac_hash
                expected_seq += 1

        return entries
