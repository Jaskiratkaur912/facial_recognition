# Phase 1 — Role 6: Forensic Batch Importer

Multi-folder batch ingestion module implementing **Role 6 (Batch Importer)** from the *Lightweight Multi-View Facial Image Analysis & Forensic Case Management System* specification (Version 6.0).

## Capabilities

- **Multi-folder ingestion**: `import_directory(root, ...)` and `import_directories([r1, r2, ...], ...)` walk `root/<person_label>/**` recursively.
- **Exact SHA-256 deduplication**: Single-read hashing skips duplicates within a folder, across person folders, across multiple dataset roots, and across resumed runs (via `existing_raw_hashes` or checkpoint state).
- **Optional FR-14 near-duplicate flagging**: When `detect_near_duplicates=True`, computes a 64-bit dHash on the sanitised working PNG and flags close matches (`hamming_distance <= threshold`) **without** skipping or deleting either photo.
- **Security & forensic controls**:
  - Rejects symlinks and Windows NTFS reparse points/junctions and enforces path containment inside each dataset root.
  - Pre-read `lstat` checks reject empty files, non-regular files, and files exceeding `VaultConfig.max_upload_bytes` before buffering into RAM.
  - Single-read handoff to `PhotoVault.store_original(raw_bytes, ...)` eliminates TOCTOU double-reads.
  - RBAC check restricts imports to `Administrator` and `Operator` (`Reviewer` is denied and audited as `BATCH_IMPORT_DENIED`).
  - Refuses to write checkpoints, reports, or CSV exports inside protected vault directories.
  - Audit log metadata is strictly PII-free (opaque UUIDs, SHA-256 hashes, counts, and error codes only).
  - CSV error exports neutralize spreadsheet formula injection (`=`, `+`, `-`, `@`, `\t`, `\r`).
- **Crash-safe checkpointing**: Schema v2 checkpoint binds runs to `case_uuid`, seeds seen hashes on resume, supports configurable `checkpoint_flush_interval`, and offers `retry_errors=True`.
- **Dry-run & concurrency**: `dry_run=True` previews counts without mutating the vault, checkpoint, or person resolver; `max_workers=2` safely feeds `PhotoVault`'s shared `ProcessPoolExecutor(max_workers=2)` with in-flight hash coordination.

## CLI Usage

Always run via module entrypoint (`if __name__ == "__main__":` guarded for Windows `spawn` safety):

```powershell
# Using OS Keyring (recommended)
python -m ingest.cli `
  --dataset .\data\batch_1 .\data\batch_2 `
  --vault-root .\forensic_vault `
  --audit-log .\audit\events.hmac.log `
  --audit-key-id audit-hmac-v1 `
  --audit-key-source keyring `
  --case-uuid 11111111-1111-4111-8111-111111111111 `
  --actor-id admin-01 `
  --role Administrator `
  --person-map .\state\person_map.json `
  --checkpoint .\state\import_ckpt.json `
  --report .\reports\import_report.json `
  --errors-csv .\reports\import_errors.csv `
  --max-workers 2 `
  --checkpoint-interval 25 `
  --detect-near-duplicates
```

### Exit Codes
- `0`: Import completed cleanly (`status == "SUCCESS"`).
- `2`: Import completed with one or more per-file or per-folder errors (`status == "COMPLETED_WITH_ERRORS"`).
- `1`: Fatal configuration, authentication, key, path, or checkpoint error.

## Summary JSON Fields

Preserves all original keys (`case_uuid`, `total_files`, `resumed_from_checkpoint`, `ingested`, `skipped_duplicates`, `errors`, `records`) and adds `status`, `dry_run`, `folders_scanned`, `folders_failed`, `ignored_files`, `rejected_symlinks`, `near_duplicates`, `started_at_utc`, `finished_at_utc`, and `duration_seconds`.
