"""End-to-end integration test across PhotoVault (Role 3), FaissVectorStore (Role 2), and AuditLogger (Role 5)."""

from __future__ import annotations

import hashlib
import io
import os
import stat
import tempfile
import unittest
from pathlib import Path

from PIL import Image

from audit_log.logger import AuditLogger
from audit_log.providers import StaticAuditSecretProvider
from audit_log.reconcile import reconcile_erasure_journals
from photo_vault import PhotoVault, VaultConfig, generate_uuid4
from tests.vector_storage_fixtures import make_unit_vec
from vector_storage import (
    ActorContext,
    CaseType,
    EphemeralKeyProvider,
    FaissVectorStore,
    LocalStorageConfig,
    QualityBin,
    Role,
    SearchQuery,
    VectorAddRequest,
    ViewLabel,
    purge_vectors_for_vault_receipt,
)


def _jpeg_bytes() -> bytes:
    img = Image.new("RGB", (128, 128), color=(60, 110, 190))
    buf = io.BytesIO()
    img.save(buf, format="JPEG")
    return buf.getvalue()


class TestRole2Role3Role5Integration(unittest.TestCase):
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
        self.store = FaissVectorStore(
            LocalStorageConfig(base_dir=self.root / "vector_db"),
            key_provider=EphemeralKeyProvider(
                {
                    "sqlcipher_db_key": hashlib.sha256(b"int-db").digest(),
                    "faiss_index_key": hashlib.sha256(b"int-faiss").digest(),
                    "audit_hmac_key": hashlib.sha256(b"int-hmac").digest(),
                }
            ),
        )

    def tearDown(self) -> None:
        self.store.close()
        self.vault.close()
        for path in self.root.rglob("*"):
            if path.is_file():
                try:
                    os.chmod(path, stat.S_IRUSR | stat.S_IWUSR)
                except OSError:
                    pass
        self._tmp.cleanup()

    def test_ingest_search_and_coordinated_vault_vector_erasure(self) -> None:
        op = ActorContext(user_id="officer-1", role=Role.OPERATOR)
        admin = ActorContext(user_id="admin-1", role=Role.ADMINISTRATOR)
        self.store.register_user(user_id=op.user_id, role=Role.OPERATOR, password_hash="h1")
        self.store.register_user(
            user_id=admin.user_id, role=Role.ADMINISTRATOR, password_hash="h2"
        )

        case_uuid = generate_uuid4()
        person_uuid = generate_uuid4()
        self.store.create_case(
            case_uuid=case_uuid,
            case_number="INT-2026-001",
            owner_user_id=op.user_id,
            case_type=CaseType.MISSING_PERSON,
        )
        self.store.register_person(person_uuid=person_uuid, case_uuid=case_uuid, actor=op)

        stored = self.vault.store_original(
            _jpeg_bytes(),
            case_uuid=case_uuid,
            person_uuid=person_uuid,
        )
        self.store.register_image(
            image_uuid=stored.image_uuid,
            person_uuid=person_uuid,
            view_label=ViewLabel.FRONTAL.value,
            raw_sha256_hash=stored.raw_sha256_hash,
            quality_bin=QualityBin.GOOD,
            actor=op,
            original_rel_path=stored.original_relative_path,
        )
        emb = make_unit_vec(888)
        self.store.add_vector(
            VectorAddRequest(
                person_uuid=person_uuid,
                image_uuid=stored.image_uuid,
                embedding=emb,
                view_label=ViewLabel.FRONTAL,
                quality_score=0.91,
                quality_bin=QualityBin.GOOD,
            ),
            actor=op,
        )

        hits = self.store.search_persons(
            SearchQuery(query_embedding=emb, actor=op, top_k=5, min_score=0.5)
        )
        self.assertEqual(len(hits.candidates), 1)
        self.assertEqual(hits.candidates[0].person_uuid, person_uuid)

        vault_receipt = self.vault.erase_person(
            case_uuid,
            person_uuid,
            actor_id=admin.user_id,
            reason="Retention expiry",
            journal_id=generate_uuid4(),
        )
        self.audit.record_erasure_receipt(vault_receipt, session_id="sess-erasure")
        vec_del = purge_vectors_for_vault_receipt(
            self.store,
            vault_receipt,
            actor=admin,
            audit_logger=self.audit,
            session_id="sess-erasure",
        )
        self.assertEqual(vec_del.deleted_vectors, 1)
        self.assertEqual(self.store.count_vectors(), 0)
        self.assertEqual(self.store.index_ntotal(), 0)

        recon = reconcile_erasure_journals(
            self.vault.config.erasure_journal_dir,
            self.audit.log_path,
            self.vault.config.vault_root,
        )
        self.assertTrue(recon.is_clean)
        self.assertTrue(self.audit.verify_chain().is_valid)
        self.assertGreaterEqual(len(self.store.verify_audit_chain()), 3)


if __name__ == "__main__":
    unittest.main()
