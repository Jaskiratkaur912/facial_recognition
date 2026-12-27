from __future__ import annotations

import io
import json
import os
import stat
import tempfile
import unittest
import uuid
from pathlib import Path

from PIL import Image

from audit_log.logger import AuditLogger
from audit_log.providers import StaticAuditSecretProvider
from audit_log.reconcile import reconcile_erasure_journals
from ingest.batch_importer import BatchImporter, ImportConfig
from photo_vault import (
    ErasureIncompleteError,
    PhotoVault,
    VaultConfig,
    generate_uuid4,
)


def _jpeg_bytes(color: tuple[int, int, int] = (40, 120, 220), size: tuple[int, int] = (96, 96)) -> bytes:
    img = Image.new("RGB", size, color=color)
    buf = io.BytesIO()
    img.save(buf, format="JPEG")
    return buf.getvalue()


class TestIntegrationM4Vault(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.vault = PhotoVault(
            VaultConfig(vault_root=self.root / "vault", use_worker_process=False)
        )
        self.audit = AuditLogger(
            log_path=self.root / "audit" / "events.hmac.log",
            secret_provider=StaticAuditSecretProvider("audit-test-v1", os.urandom(32)),
        )
        self.case_id = generate_uuid4()

    def tearDown(self) -> None:
        self.vault.close()
        for path in self.root.rglob("*"):
            if path.is_file():
                try:
                    os.chmod(path, stat.S_IRUSR | stat.S_IWUSR)
                except OSError:
                    pass
        self._tmp.cleanup()

    def test_01_batch_import_checkpoint_resume_erasure_and_reconcile(self) -> None:
        dataset = self.root / "dataset" / "person_a"
        dataset.mkdir(parents=True)
        raw = _jpeg_bytes()
        (dataset / "1.jpg").write_bytes(raw)
        (dataset / "1_dup.jpg").write_bytes(raw)
        (dataset / "bad.jpg").write_bytes(b"corrupt")

        persons: dict[str, str] = {}

        def resolver(_case: str, label: str) -> str:
            return persons.setdefault(label, str(uuid.uuid4()))

        ckpt = self.root / "ckpt.json"
        report_path = self.root / "import_report.json"
        importer = BatchImporter(
            vault=self.vault,
            audit_logger=self.audit,
            person_resolver=resolver,
            config=ImportConfig(checkpoint_path=ckpt, report_path=report_path),
        )
        summary = importer.import_directory(
            self.root / "dataset",
            case_uuid=self.case_id,
            actor_id="officer-9",
            role="Operator",
            session_id="sess-1",
        )
        self.assertEqual(summary["total_files"], 3)
        self.assertEqual(summary["ingested"], 1)
        self.assertEqual(summary["skipped_duplicates"], 1)
        self.assertEqual(len(summary["errors"]), 1)
        self.assertTrue(report_path.is_file())

        # Resume run skips already-processed files via checkpoint
        resumed = importer.import_directory(
            self.root / "dataset",
            case_uuid=self.case_id,
            actor_id="officer-9",
            role="Operator",
            session_id="sess-2",
        )
        self.assertEqual(resumed["resumed_from_checkpoint"], 3)
        self.assertEqual(resumed["ingested"], 0)

        # Erase person + record tombstone + reconcile
        p_uuid = persons["person_a"]
        try:
            receipt = self.vault.erase_person(
                self.case_id,
                p_uuid,
                actor_id="admin-1",
                reason="Retention expiry",
                journal_id=generate_uuid4(),
            )
            self.audit.record_erasure_receipt(receipt, session_id="sess-3")
        except ErasureIncompleteError as exc:
            self.audit.record_erasure_error(exc, session_id="sess-3")
            raise

        recon = reconcile_erasure_journals(
            self.vault.config.erasure_journal_dir,
            self.audit.log_path,
            self.vault.config.vault_root,
        )
        self.assertTrue(recon.is_clean)

        chain = self.audit.verify_chain()
        self.assertTrue(chain.is_valid)
        self.assertGreater(chain.entries_verified, 0)

        # Tamper detection on external audit log
        lines = self.audit.log_path.read_text(encoding="utf-8").splitlines()
        obj = json.loads(lines[-1])
        obj["outcome"] = "FORGED"
        lines[-1] = json.dumps(obj, sort_keys=True)
        self.audit.log_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        self.assertFalse(self.audit.verify_chain().is_valid)

    def test_02_truncated_audit_log_line_fails_verification(self) -> None:
        self.audit.log_event(
            actor_id="op-1",
            role="Operator",
            session_id="sess-1",
            action="INGEST",
            target_uuid=generate_uuid4(),
            outcome="SUCCESS",
        )
        with self.audit.log_path.open("a", encoding="utf-8") as handle:
            handle.write('{"seq_id": 2, "outcome": "TRUNCAT')

        report = self.audit.verify_chain()
        self.assertFalse(report.is_valid)
        self.assertEqual(report.first_error_line, 2)

    def test_03_reconcile_flags_journal_missing_from_audit_and_tmp_files(self) -> None:
        p_uuid = generate_uuid4()
        self.vault.store_original(
            _jpeg_bytes(),
            case_uuid=self.case_id,
            person_uuid=p_uuid,
        )

        # Erase without recording the receipt in AuditLogger -> missing_in_audit
        self.vault.erase_person(
            self.case_id,
            p_uuid,
            actor_id="admin-1",
            reason="Unlogged erasure test",
            journal_id=generate_uuid4(),
        )

        # Place a leftover .tmp_* file outside person_dir so erase_person didn't remove it
        tmp_path = self.vault.config.originals_dir / ".tmp_stuck_upload"
        tmp_path.write_text("partial", encoding="utf-8")

        recon = reconcile_erasure_journals(
            self.vault.config.erasure_journal_dir,
            self.audit.log_path,
            self.vault.config.vault_root,
        )
        self.assertFalse(recon.is_clean)
        self.assertEqual(len(recon.missing_in_audit), 1)
        self.assertIn("originals/.tmp_stuck_upload", recon.orphaned_vault_entries)


if __name__ == "__main__":
    unittest.main()