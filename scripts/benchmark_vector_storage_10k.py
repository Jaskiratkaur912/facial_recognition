"""Benchmark script for Task 2: 1,000 persons x 10 views (10,000 512-d vectors) on CPU."""

from __future__ import annotations

import hashlib
import resource
import statistics
import sys
import tempfile
import time
import uuid
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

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


def main() -> None:
    with tempfile.TemporaryDirectory() as td:
        cfg = LocalStorageConfig(
            base_dir=Path(td) / "bench_vault",
            use_sqlcipher=True,
            encrypt_faiss_index=True,
        )
        keys = EphemeralKeyProvider(
            {
                "sqlcipher_db_key": hashlib.sha256(b"bench-db").digest(),
                "faiss_index_key": hashlib.sha256(b"bench-faiss").digest(),
                "audit_hmac_key": hashlib.sha256(b"bench-hmac").digest(),
            }
        )
        store = FaissVectorStore(cfg, key_provider=keys)
        op = ActorContext(user_id="bench_op", role=Role.OPERATOR)
        store.register_user(user_id=op.user_id, role=Role.OPERATOR, password_hash="hash")
        case_id = str(uuid.uuid4())
        store.create_case(
            case_uuid=case_id,
            case_number="BENCH-10K",
            owner_user_id=op.user_id,
            case_type=CaseType.INVESTIGATION,
        )

        num_persons = 1000
        views_per_person = 10
        rng = np.random.default_rng(42)
        bases = rng.standard_normal((num_persons, 512)).astype(np.float32)
        bases /= np.linalg.norm(bases, axis=1, keepdims=True)

        pids = [str(uuid.uuid4()) for _ in range(num_persons)]
        for pid in pids:
            store.register_person(person_uuid=pid, case_uuid=case_id, actor=op)

        reqs = []
        for idx, pid in enumerate(pids):
            for _ in range(views_per_person):
                v = bases[idx] + rng.standard_normal(512).astype(np.float32) * 0.05
                v /= np.linalg.norm(v)
                reqs.append(
                    VectorAddRequest(
                        person_uuid=pid,
                        image_uuid=str(uuid.uuid4()),
                        embedding=v,
                        view_label=ViewLabel.FRONTAL,
                        quality_score=0.9,
                        quality_bin=QualityBin.GOOD,
                    )
                )

        t0 = time.perf_counter()
        store.add_vectors_batch(reqs, actor=op)
        ingest_s = time.perf_counter() - t0

        latencies_ms = []
        rank1_hits = 0
        for p_idx in range(100):
            target = p_idx * 10
            q = bases[target] + rng.standard_normal(512).astype(np.float32) * 0.05
            q /= np.linalg.norm(q)
            tq0 = time.perf_counter()
            resp = store.search_persons(
                SearchQuery(
                    query_embedding=q,
                    actor=op,
                    top_k=5,
                    min_score=0.35,
                    log_search=False,
                )
            )
            latencies_ms.append((time.perf_counter() - tq0) * 1000.0)
            if resp.candidates and resp.candidates[0].person_uuid == pids[target]:
                rank1_hits += 1

        tdel0 = time.perf_counter()
        store.delete_by_person(pids[0], actor=op)
        del_ms = (time.perf_counter() - tdel0) * 1000.0

        max_rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        rss_bytes = max_rss if sys.platform == "darwin" else max_rss * 1024
        rss_mb = rss_bytes / (1024**2)
        print(f"Indexed vectors : {store.count_vectors() + views_per_person} (1,000 persons x 10 views)")
        print(f"Batch ingest    : {ingest_s:.3f} s")
        print(f"Search mean/p95 : {statistics.mean(latencies_ms):.2f} ms / {np.percentile(latencies_ms, 95):.2f} ms (SLA < 3000 ms)")
        print(f"Rank-1 accuracy : {rank1_hits}/100")
        print(f"Delete+compact  : {del_ms:.2f} ms")
        print(f"Process RSS     : {rss_mb:.1f} MB (Limit < 8192 MB)")
        store.close()


if __name__ == "__main__":
    main()
