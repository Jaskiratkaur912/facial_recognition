"""Tests for external append-only HMAC-SHA256 hash-chained audit logging."""

from __future__ import annotations

import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from vector_storage.audit import HMACAuditLogger
from vector_storage.exceptions import AuditChainError


class TestVectorStorageAudit(unittest.TestCase):
    def test_hmac_audit_chain_append_and_verify(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            log_path = Path(td) / "audit_chain.jsonl"
            key = hashlib.sha256(b"audit-secret").digest()
            logger = HMACAuditLogger(log_path, key)

            e1 = logger.log_event(
                event_type="VECTOR_ADD",
                actor_user_id="op_1",
                actor_role="Operator",
                target_uuid="11111111-1111-4111-8111-111111111111",
                details={"count": 1},
            )
            e2 = logger.log_event(
                event_type="VECTOR_SEARCH",
                actor_user_id="rev_1",
                actor_role="Reviewer",
                details={"top_k": 5},
            )

            self.assertEqual(e2.prev_hmac, e1.hmac_hash)
            entries = HMACAuditLogger.verify_chain(log_path, key)
            self.assertEqual(len(entries), 2)
            self.assertEqual(entries[0].seq, 1)
            self.assertEqual(entries[1].seq, 2)

    def test_hmac_audit_detects_tampering_and_truncation(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            log_path = Path(td) / "audit_chain.jsonl"
            key = hashlib.sha256(b"audit-secret").digest()
            logger = HMACAuditLogger(log_path, key)

            for idx in range(3):
                logger.log_event(
                    event_type="VECTOR_ADD",
                    actor_user_id="op_1",
                    actor_role="Operator",
                    details={"idx": idx},
                )

            lines = log_path.read_text(encoding="utf-8").splitlines()
            tampered = json.loads(lines[1])
            tampered["actor_user_id"] = "attacker"
            log_path.write_text(
                "\n".join([lines[0], json.dumps(tampered), lines[2]]) + "\n",
                encoding="utf-8",
            )
            with self.assertRaises(AuditChainError):
                HMACAuditLogger.verify_chain(log_path, key)

            log_path.write_text("\n".join(lines[1:]) + "\n", encoding="utf-8")
            with self.assertRaises(AuditChainError):
                HMACAuditLogger.verify_chain(log_path, key)

            log_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
            wrong_key = hashlib.sha256(b"wrong-key").digest()
            with self.assertRaises(AuditChainError):
                HMACAuditLogger.verify_chain(log_path, wrong_key)


if __name__ == "__main__":
    unittest.main()
