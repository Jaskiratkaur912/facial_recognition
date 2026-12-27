"""Scale & CPU-first SLA tests: ~1,000 persons x 10 views = 10,000 512-d vectors."""

from __future__ import annotations

import hashlib
import resource
import sys
import tempfile
import time
import unittest
import uuid
from pathlib import Path

import numpy as np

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
)


class TestVectorStorageScaleSLA(unittest.TestCase):
    def test_10k_vector_scale_sla_and_recall(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            cfg = LocalStorageConfig(
                base_dir=Path(td) / "scale_vault",
                use_sqlcipher=True,
                encrypt_faiss_index=True,
            )
            keys = EphemeralKeyProvider(
                {
                    "sqlcipher_db_key": hashlib.sha256(b"scale-db").digest(),
                    "faiss_index_key": hashlib.sha256(b"scale-faiss").digest(),
                    "audit_hmac_key": hashlib.sha256(b"scale-hmac").digest(),
                }
            )
            store = FaissVectorStore(cfg, key_provider=keys)

            op = ActorContext(user_id="scale_operator", role=Role.OPERATOR)
            store.register_user(user_id=op.user_id, role=Role.OPERATOR, password_hash="hash")
            case_id = str(uuid.uuid4())
            store.create_case(
                case_uuid=case_id,
                case_number="SCALE-10K-001",
                owner_user_id=op.user_id,
                case_type=CaseType.INVESTIGATION,
            )

            num_persons = 1000
            views_per_person = 10
            total_vectors = num_persons * views_per_person

            rng = np.random.default_rng(2026)
            base_embeddings = rng.standard_normal((num_persons, 512)).astype(np.float32)
            base_embeddings /= np.linalg.norm(base_embeddings, axis=1, keepdims=True)

            views = [
                ViewLabel.FRONTAL,
                ViewLabel.FRONTAL,
                ViewLabel.LEFT_PROFILE,
                ViewLabel.LEFT_PROFILE,
                ViewLabel.RIGHT_PROFILE,
                ViewLabel.RIGHT_PROFILE,
                ViewLabel.OBLIQUE,
                ViewLabel.OBLIQUE,
                ViewLabel.UNKNOWN,
                ViewLabel.FRONTAL,
            ]

            person_ids = [str(uuid.uuid4()) for _ in range(num_persons)]
            for pid in person_ids:
                store.register_person(person_uuid=pid, case_uuid=case_id, actor=op)

            batch: list[VectorAddRequest] = []
            for p_idx, pid in enumerate(person_ids):
                for v_idx in range(views_per_person):
                    noisy = (
                        base_embeddings[p_idx]
                        + rng.standard_normal(512).astype(np.float32) * 0.05
                    )
                    noisy /= np.linalg.norm(noisy)
                    batch.append(
                        VectorAddRequest(
                            person_uuid=pid,
                            image_uuid=str(uuid.uuid4()),
                            embedding=noisy,
                            view_label=views[v_idx],
                            quality_score=0.88,
                            quality_bin=QualityBin.GOOD,
                        )
                    )

            t_add0 = time.perf_counter()
            store.add_vectors_batch(batch, actor=op)
            t_add_s = time.perf_counter() - t_add0
            self.assertEqual(store.count_vectors(), total_vectors)
            self.assertEqual(store.index_ntotal(), total_vectors)
            self.assertLess(t_add_s, 30.0)

            hits = 0
            latencies_ms: list[float] = []
            for probe_idx in range(25):
                target_p = probe_idx * 40
                probe = (
                    base_embeddings[target_p]
                    + rng.standard_normal(512).astype(np.float32) * 0.05
                )
                probe /= np.linalg.norm(probe)
                t_q0 = time.perf_counter()
                resp = store.search_persons(
                    SearchQuery(
                        query_embedding=probe,
                        actor=op,
                        top_k=5,
                        min_score=0.35,
                        log_search=False,
                    )
                )
                latencies_ms.append((time.perf_counter() - t_q0) * 1000.0)
                if resp.candidates and resp.candidates[0].person_uuid == person_ids[target_p]:
                    hits += 1

            max_latency_ms = max(latencies_ms)
            max_rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            rss_bytes = max_rss if sys.platform == "darwin" else max_rss * 1024
            rss_gb = rss_bytes / (1024**3)

            self.assertLess(max_latency_ms, 3000.0)
            self.assertLess(rss_gb, 8.0)
            self.assertGreaterEqual(hits, 24)

            del_res = store.delete_by_person(person_ids[0], actor=op)
            self.assertEqual(del_res.deleted_vectors, views_per_person)
            self.assertEqual(del_res.remaining_vectors, total_vectors - views_per_person)
            self.assertEqual(store.index_ntotal(), total_vectors - views_per_person)

            store.close()


if __name__ == "__main__":
    unittest.main()
