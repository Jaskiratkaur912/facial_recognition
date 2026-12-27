# Phase 1 — Role 2: Forensic Face Vector Storage

Hardened multi-view 512-d face vector storage module implementing **Role 2 / Task 2 (Vector Storage)** from the *Lightweight Multi-View Facial Image Analysis & Forensic Case Management System* specification (Version 6.0).

## Dual-Mode Architecture

- **Mode A (`FaissVectorStore`) — Standalone Local Laptop**:
  - **SQLCipher (AES-256)** in WAL mode (`busy_timeout=5000`, `foreign_keys=ON`) storing `users`, `cases`, `case_assignments`, `persons`, `image_records`, `face_vectors`, and `search_log`.
  - **FAISS `IndexHNSWFlat(512, M=32, METRIC_INNER_PRODUCT)`** encrypted at rest with **AES-256-GCM** (`face_index.faiss.enc`) via atomic temp-file swap and automatic startup reconciliation.
  - **ACL-Scoped HNSW Search**: `faiss.SearchParametersHNSW` + `IDSelectorBatch` (with exact vectorized fallback for small authorized subsets `<= 256`).
  - **Compacting Deletes**: Rebuilds/compacts the HNSW index on deletion so purged embeddings do not linger in graph memory or on disk.

- **Mode B (`PgVectorStore`) — Police LAN / VPN Server Handover**:
  - **PostgreSQL + `pgvector`** (`vector(512)` column with `CREATE INDEX idx_face_vectors_hnsw ON face_vectors USING hnsw (embedding vector_cosine_ops) WITH (m = 32, ef_construction = 128)`).
  - Fully parameterized `psycopg` queries with row-level `cases.owner_user_id` and `case_assignments` ACL scoping, `hnsw.ef_search` / `hnsw.iterative_scan` tuning, and `REINDEX` compaction.

## Public API Reference

| Method / Function | Inputs | Returns | Raises | Teammate Usage |
| --- | --- | --- | --- | --- |
| `create_vector_store(...)` | `LocalStorageConfig` or `PgVectorConfig` | `BaseVectorStore` | `StorageCorruptionError` | Instantiates Mode A (`FaissVectorStore`) or Mode B (`PgVectorStore`). |
| `add_vector(...)` / `add_vectors_batch(...)` | `VectorAddRequest`, `actor` | `VectorRecord` / `list[VectorRecord]` | `ValidationError`, `SyntheticBlockedError`, `QualityGateError`, `AuthorizationError`, `DuplicateVectorError` | **Phase 2 CV pipeline** indexes L2-normalized 512-d embeddings per view. |
| `search_persons(...)` | `SearchQuery` | `SearchResponse` | `ValidationError`, `AuthorizationError` | Returns Top-K candidates aggregated by **max similarity per person** (never averaged), with confidence bands, caveats, and mandatory HITL banner. |
| `record_hitl_decision(...)` | `query_uuid`, `matched_person_uuid`, `HITLDecision`, `actor` | `str` (`log_id`) | `AuthorizationError`, `RecordNotFoundError` | Logs Reviewer `Confirm` / `Dismiss` / `Uncertain` decisions. |
| `delete_vector(...)`, `delete_by_image(...)`, `delete_by_person(...)`, `delete_by_case(...)` | target UUID(s), `actor`, `compact=True` | `DeleteResult` | `AuthorizationError`, `RecordNotFoundError` | Purges embeddings and compacts HNSW index state. |
| `atomic_erase_person(...)` / `atomic_erase_case(...)` | target UUID, `actor`, `reason` | `ErasureReceipt` | `AuthorizationError`, `RecordNotFoundError` | DPDP Act 2023 & BSA 2023 Sec. 63 erasure: removes vault files, purges `face_vectors`, compacts HNSW, redacts PII, writes pseudonymised HMAC tombstone. |
| `purge_vectors_for_vault_receipt(...)` | `store`, `photo_vault.ErasureReceipt`, `actor`, `audit_logger=None` | `DeleteResult` | `AuthorizationError` | Bridges **Role 3 (`PhotoVault`)** erasure receipts to **Role 2** vector deletion and **Role 5 (`AuditLogger`)**. |

## Schemas & Scripts

- `vector_storage/sql/pgvector_schema.sql` — PostgreSQL + `pgvector` HNSW DDL
- `vector_storage/sql/sqlite_schema.sql` — SQLCipher / SQLite WAL DDL
- `scripts/benchmark_vector_storage_10k.py` — 1,000 persons × 10 views (10,000 vectors) CPU latency & memory benchmark

## Verification

```bash
# Run Role 2 unit & integration tests (unittest or pytest)
python -m unittest discover -s tests -p "test_vector_storage*.py" -v

# Run 10,000-vector CPU benchmark
python scripts/benchmark_vector_storage_10k.py

# Run Bandit security scan
bandit -r vector_storage/
```
