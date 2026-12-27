"""Tests for Local Mode: FaissVectorStore (SQLCipher AES-256 + FAISS IndexHNSWFlat)."""

from __future__ import annotations

import hashlib
import stat
import tempfile
import threading
import unittest
import uuid
from pathlib import Path

import numpy as np

from tests.vector_storage_fixtures import (
    build_seeded_local_env,
    make_req,
    make_unit_vec,
    perturb_vec,
)
from vector_storage import (
    ConfidenceBand,
    EphemeralKeyProvider,
    FaissVectorStore,
    HITLDecision,
    MANDATORY_HITL_BANNER,
    QualityBin,
    SearchQuery,
    ViewLabel,
)
from vector_storage.exceptions import (
    AuthorizationError,
    DuplicateVectorError,
    StorageCorruptionError,
)


class TestVectorStorageFaiss(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.env = build_seeded_local_env(Path(self._tmp.name))
        self.store: FaissVectorStore = self.env["store"]

    def tearDown(self) -> None:
        try:
            self.store.close()
        except Exception:
            pass
        self._tmp.cleanup()

    def test_sqlcipher_and_faiss_index_encrypted_at_rest(self) -> None:
        cfg = self.env["config"]
        op_a = self.env["op_a"]
        person_a1 = self.env["person_a1"]

        req = make_req(person_a1, make_unit_vec(10))
        rec = self.store.add_vector(req, actor=op_a)
        self.store.close()

        raw_db = cfg.db_path.read_bytes()
        self.assertNotIn(b"CASE-DL-2026-001", raw_db)
        self.assertNotIn(rec.vector_id.encode(), raw_db)
        self.assertNotIn(b"enc:Subject-A1-PII", raw_db)

        wrong_keys = EphemeralKeyProvider(
            {
                "sqlcipher_db_key": hashlib.sha256(b"wrong-db-key").digest(),
                "faiss_index_key": hashlib.sha256(b"wrong-faiss-key").digest(),
                "audit_hmac_key": hashlib.sha256(b"test-hmac-key").digest(),
            }
        )
        with self.assertRaises(StorageCorruptionError):
            FaissVectorStore(cfg, key_provider=wrong_keys)

        reopened = FaissVectorStore(cfg, key_provider=self.env["keys"])
        self.assertEqual(reopened.count_vectors(), 1)
        self.assertEqual(reopened.index_ntotal(), 1)
        reopened.close()

    def test_wal_mode_enabled(self) -> None:
        mode = self.store._conn.execute("PRAGMA journal_mode;").fetchone()[0]
        self.assertEqual(str(mode).lower(), "wal")

    def test_incomplete_multiview_and_per_person_max_not_averaged(self) -> None:
        op_a = self.env["op_a"]
        person_a1 = self.env["person_a1"]
        person_a2 = self.env["person_a2"]

        v_a1_front = make_unit_vec(1)
        v_a1_left = make_unit_vec(2)
        v_a1_left = v_a1_left - np.dot(v_a1_left, v_a1_front) * v_a1_front
        v_a1_left /= np.linalg.norm(v_a1_left)
        v_a2 = make_unit_vec(3)

        self.store.add_vectors_batch(
            [
                make_req(person_a1, v_a1_front, view_label=ViewLabel.FRONTAL, quality_score=0.95),
                make_req(
                    person_a1,
                    v_a1_left,
                    view_label=ViewLabel.LEFT_PROFILE,
                    quality_score=0.72,
                    quality_bin=QualityBin.FAIR,
                ),
                make_req(person_a2, v_a2, view_label=ViewLabel.OBLIQUE, quality_score=0.88),
            ],
            actor=op_a,
        )

        query_vec = perturb_vec(v_a1_left, noise_scale=0.004, seed=11)
        resp = self.store.search_persons(
            SearchQuery(query_embedding=query_vec, actor=op_a, top_k=5, min_score=0.40)
        )

        self.assertEqual(resp.advisory_notice, MANDATORY_HITL_BANNER)
        self.assertFalse(resp.no_match)
        self.assertEqual(len(resp.candidates), 1)
        top = resp.candidates[0]
        self.assertEqual(top.person_uuid, person_a1)
        self.assertGreater(top.best_similarity_score, 0.98)
        self.assertEqual(top.confidence_band, ConfidenceBand.HIGH)
        self.assertEqual(top.best_view_label, ViewLabel.LEFT_PROFILE)
        self.assertTrue(any("Non-frontal" in c for c in top.caveats))
        self.assertTrue(any("Fair quality" in c for c in top.caveats))

    def test_acl_isolation_and_rbac_enforcement(self) -> None:
        op_a = self.env["op_a"]
        op_b = self.env["op_b"]
        rev_a = self.env["rev_a"]
        person_a1 = self.env["person_a1"]
        person_b1 = self.env["person_b1"]

        target_vec = make_unit_vec(77)
        rec_a = self.store.add_vector(make_req(person_a1, make_unit_vec(78)), actor=op_a)
        rec_b = self.store.add_vector(make_req(person_b1, target_vec), actor=op_b)

        resp_a = self.store.search_persons(
            SearchQuery(query_embedding=target_vec, actor=op_a, top_k=5, min_score=-1.0)
        )
        self.assertTrue(all(c.person_uuid != person_b1 for c in resp_a.candidates))
        self.assertEqual(resp_a.total_authorized_vectors, 1)

        with self.assertRaises(AuthorizationError):
            self.store.get_vector(rec_b.vector_id, actor=op_a)
        with self.assertRaises(AuthorizationError):
            self.store.add_vector(make_req(person_b1, make_unit_vec(79)), actor=op_a)
        with self.assertRaises(AuthorizationError):
            self.store.delete_vector(rec_b.vector_id, actor=op_a)

        resp_rev = self.store.search_persons(
            SearchQuery(query_embedding=make_unit_vec(78), actor=rev_a, top_k=5, min_score=0.5)
        )
        self.assertEqual(len(resp_rev.candidates), 1)
        self.assertEqual(resp_rev.candidates[0].person_uuid, person_a1)

        self.store.record_hitl_decision(
            query_uuid=resp_rev.query_uuid,
            matched_person_uuid=person_a1,
            decision=HITLDecision.CONFIRM,
            actor=rev_a,
        )

        with self.assertRaises(AuthorizationError):
            self.store.add_vector(make_req(person_a1, make_unit_vec(80)), actor=rev_a)
        with self.assertRaises(AuthorizationError):
            self.store.delete_vector(rec_a.vector_id, actor=rev_a)

    def test_duplicate_vector_rejected_and_startup_reconciliation(self) -> None:
        cfg = self.env["config"]
        keys = self.env["keys"]
        op_a = self.env["op_a"]
        person_a1 = self.env["person_a1"]

        vid = str(uuid.uuid4())
        vec = make_unit_vec(55)
        self.store.add_vector(make_req(person_a1, vec, vector_id=vid), actor=op_a)

        with self.assertRaises(DuplicateVectorError):
            self.store.add_vector(make_req(person_a1, vec, vector_id=vid), actor=op_a)

        self.store.close()
        cfg.index_path.unlink()
        rebuilt = FaissVectorStore(cfg, key_provider=keys)
        self.assertEqual(rebuilt.index_ntotal(), 1)
        resp = rebuilt.search_persons(
            SearchQuery(query_embedding=vec, actor=op_a, top_k=5, min_score=0.8)
        )
        self.assertEqual(len(resp.candidates), 1)
        self.assertEqual(resp.candidates[0].best_vector_id, vid)
        rebuilt.close()

    def test_delete_compaction_and_reopen_persistence(self) -> None:
        cfg = self.env["config"]
        keys = self.env["keys"]
        op_a = self.env["op_a"]
        person_a1 = self.env["person_a1"]
        person_a2 = self.env["person_a2"]

        v1 = make_unit_vec(101)
        v2 = make_unit_vec(102)
        v3 = make_unit_vec(103)
        img1 = str(uuid.uuid4())

        self.store.add_vectors_batch(
            [
                make_req(person_a1, v1, image_uuid=img1),
                make_req(person_a1, v2),
                make_req(person_a2, v3),
            ],
            actor=op_a,
        )
        self.assertEqual(self.store.count_vectors(), 3)
        self.assertEqual(self.store.index_ntotal(), 3)

        del_res = self.store.delete_by_image(img1, actor=op_a, compact=False)
        self.assertEqual(del_res.deleted_vectors, 1)
        self.assertEqual(del_res.remaining_vectors, 2)
        self.assertEqual(self.store.index_ntotal(), 3)

        resp = self.store.search_persons(
            SearchQuery(query_embedding=v1, actor=op_a, top_k=5, min_score=0.9)
        )
        self.assertTrue(resp.no_match)

        self.assertEqual(self.store.compact(), 2)
        self.assertEqual(self.store.index_ntotal(), 2)

        del_p = self.store.delete_by_person(person_a1, actor=op_a)
        self.assertEqual(del_p.deleted_vectors, 1)
        self.assertTrue(del_p.compacted)
        self.assertEqual(del_p.remaining_vectors, 1)
        self.assertEqual(self.store.index_ntotal(), 1)

        self.store.close()
        reopened = FaissVectorStore(cfg, key_provider=keys)
        self.assertEqual(reopened.count_vectors(), 1)
        self.assertEqual(reopened.index_ntotal(), 1)
        resp2 = reopened.search_persons(
            SearchQuery(query_embedding=v3, actor=op_a, top_k=5, min_score=0.9)
        )
        self.assertEqual(len(resp2.candidates), 1)
        self.assertEqual(resp2.candidates[0].person_uuid, person_a2)
        reopened.close()

    def test_atomic_erasure_dpdp_and_bsa_compliance(self) -> None:
        op_a = self.env["op_a"]
        admin = self.env["admin"]
        case_a = self.env["case_a"]
        person_a1 = self.env["person_a1"]
        originals_dir = self.env["originals_dir"]
        derivatives_dir = self.env["derivatives_dir"]

        img_uuid = str(uuid.uuid4())
        orig_rel = f"{case_a}/{person_a1}/{img_uuid}.png"
        deriv_rel = f"{case_a}/{person_a1}/{img_uuid}_clahe.png"
        orig_file = originals_dir / orig_rel
        deriv_file = derivatives_dir / deriv_rel
        orig_file.parent.mkdir(parents=True, exist_ok=True)
        deriv_file.parent.mkdir(parents=True, exist_ok=True)
        orig_file.write_bytes(b"fake-png-bytes")
        deriv_file.write_bytes(b"fake-clahe-bytes")
        orig_file.chmod(stat.S_IRUSR | stat.S_IRGRP | stat.S_IROTH)

        self.store.register_image(
            image_uuid=img_uuid,
            person_uuid=person_a1,
            view_label=ViewLabel.FRONTAL.value,
            raw_sha256_hash="a" * 64,
            quality_bin=QualityBin.GOOD,
            actor=op_a,
            original_rel_path=orig_rel,
            derivative_rel_path=deriv_rel,
        )
        self.store.add_vector(
            make_req(person_a1, make_unit_vec(201), image_uuid=img_uuid),
            actor=op_a,
        )

        receipt = self.store.atomic_erase_person(
            person_a1,
            actor=admin,
            reason="DPDP Act 2023 retention expiry",
        )
        self.assertEqual(receipt.deleted_vectors, 1)
        self.assertEqual(receipt.deleted_images, 1)
        self.assertEqual(receipt.deleted_files, 2)
        self.assertTrue(receipt.pii_redacted)
        self.assertFalse(orig_file.exists())
        self.assertFalse(deriv_file.exists())
        self.assertEqual(self.store.index_ntotal(), 0)

        person_row = self.store._conn.execute(
            "SELECT full_name_encrypted, is_redacted FROM persons WHERE person_uuid = ?;",
            (person_a1,),
        ).fetchone()
        self.assertIsNone(person_row["full_name_encrypted"])
        self.assertEqual(person_row["is_redacted"], 1)

        entries = self.store.verify_audit_chain()
        tombstones = [e for e in entries if e.event_type == "ATOMIC_ERASURE_TOMBSTONE"]
        self.assertEqual(len(tombstones), 1)
        self.assertIsNotNone(tombstones[0].pseudonym_token)
        self.assertNotIn(person_a1, tombstones[0].model_dump_json())

    def test_concurrent_reads_under_wal(self) -> None:
        op_a = self.env["op_a"]
        person_a1 = self.env["person_a1"]

        vecs = [make_unit_vec(300 + i) for i in range(10)]
        self.store.add_vectors_batch([make_req(person_a1, v) for v in vecs], actor=op_a)

        errors: list[Exception] = []

        def worker(idx: int) -> None:
            try:
                resp = self.store.search_persons(
                    SearchQuery(
                        query_embedding=vecs[idx % len(vecs)],
                        actor=op_a,
                        top_k=5,
                        min_score=0.5,
                        log_search=False,
                    )
                )
                self.assertEqual(len(resp.candidates), 1)
                self.assertEqual(resp.candidates[0].person_uuid, person_a1)
            except Exception as exc:  # pragma: no cover
                errors.append(exc)

        threads = [threading.Thread(target=worker, args=(i,)) for i in range(16)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        self.assertEqual(errors, [])


if __name__ == "__main__":
    unittest.main()
