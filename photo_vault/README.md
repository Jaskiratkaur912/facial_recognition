# Phase 1 — Role 3: Forensic Photo Vault

UUID-partitioned storage module implementing **Role 3 (Photo Vault)** from the *Lightweight Multi-View Facial Image Analysis & Forensic Case Management System* specification (Version 6.0).

## Directory Layout

```text
{vault_root}/
├── originals/{case_uuid}/{person_uuid}/{image_uuid}.{ext}       # Untouched upload (0o400)
├── working/{case_uuid}/{person_uuid}/{image_uuid}.png           # EXIF-stripped PNG (0o400, compress_level=1)
├── derivatives/{case_uuid}/{person_uuid}/{derivative_uuid}.png  # Watermarked derivative (compress_level=1)
├── derivatives/{case_uuid}/{person_uuid}/{derivative_uuid}.hmac.json
├── research_derivatives/{case_uuid}/{person_uuid}/...           # Quarantined (Add-On B)
└── erasure_journal/{journal_id}.json                            # Pre-delete hashes + retry history
```

## Public API Reference

### `PhotoVault(config: VaultConfig)`
Create **one** `PhotoVault` instance for the whole application and call `vault.close()` at shutdown (or use `with PhotoVault(cfg) as vault:`). The shared 2-worker `ProcessPoolExecutor` uses a `BoundedSemaphore(2)` so per-photo timeouts only start once a worker is free. If a worker crashes, another upload running at the same time may also fail with `WorkerExecutionError` and need a retry.

| Method | Inputs | Returns | Raises | Teammate Usage |
| --- | --- | --- | --- | --- |
| `initialize()` | *(none)* | `None` | `OSError` | Creates top-level vault folders (`0o700` on POSIX). Called automatically in `__init__`. |
| `close()` | *(none)* | `None` | *(none)* | Shuts down the shared `ProcessPoolExecutor(max_workers=2)`. |
| `store_original(...)` | `raw_bytes`, `case_uuid`, `person_uuid`, `image_uuid=None` | `StoredOriginal` | `InvalidUUIDError`, `ValidationError`, `DecompressionBombError`, `OriginalAlreadyExistsError`, `WorkerExecutionError` | **Role 1** stores returned paths, dimensions, `raw_sha256_hash`, and `working_sha256_hash`. **Role 5** logs the store event. |
| `store_original_from_file(...)` | `source_path`, `case_uuid`, `person_uuid`, `image_uuid=None` | `StoredOriginal` | Same as `store_original` + `VaultFileNotFoundError` | **Role 6 (Batch Importer)** calls this per file, skips duplicates using `raw_sha256_hash`, and logs errors per file. |
| `get_original_path(...)` | `case_uuid`, `person_uuid`, `image_uuid` | `Path` | `InvalidUUIDError`, `PathTraversalError`, `VaultFileNotFoundError` | Returns verified path of untouched upload. |
| `get_working_path(...)` | `case_uuid`, `person_uuid`, `image_uuid` | `Path` | `InvalidUUIDError`, `PathTraversalError`, `VaultFileNotFoundError` | Returns verified path of EXIF-stripped PNG for CV processing (Phase 2). |
| `list_person_originals(...)` | `case_uuid`, `person_uuid` | `List[str]` | `InvalidUUIDError`, `PathTraversalError` | Lists canonical `image_uuid` values for a person (skips symlinks). |
| `verify_original_integrity(...)` | `case_uuid`, `person_uuid`, `image_uuid`, `expected_sha256` | `IntegrityReport` | `InvalidUUIDError`, `InvalidHashError`, `VaultFileNotFoundError` | **Role 5 / auditors** verify untouched original hash and read-only flag. |
| `verify_working_integrity(...)` | `case_uuid`, `person_uuid`, `image_uuid`, `expected_working_sha256` | `IntegrityReport` | `InvalidUUIDError`, `InvalidHashError`, `VaultFileNotFoundError` | Verify sanitised working PNG hash and read-only flag. |
| `read_original_verified(...)` | `case_uuid`, `person_uuid`, `image_uuid`, `expected_sha256` | `bytes` | `InvalidUUIDError`, `InvalidHashError`, `VaultFileNotFoundError`, `IntegrityError` | Single-read verify: reads file once, hashes those bytes, returns them on match. |
| `read_working_verified(...)` | `case_uuid`, `person_uuid`, `image_uuid`, `expected_working_sha256` | `bytes` | `InvalidUUIDError`, `InvalidHashError`, `VaultFileNotFoundError`, `IntegrityError` | Single-read verify for working PNG. |
| `create_derivative(...)` | `case_uuid`, `person_uuid`, `parent_image_uuid`, `parent_raw_sha256`, `parent_working_sha256`, `operation` (`"CLAHE"`/`"DENOISE"`), `hmac_key`, `hmac_key_id`, `derivative_uuid=None` | `StoredDerivative` | `InvalidUUIDError`, `InvalidHashError`, `ValidationError`, `IntegrityError`, `OriginalAlreadyExistsError`, `VaultFileNotFoundError`, `WorkerExecutionError` | Runs OpenCV `createCLAHE` or `bilateralFilter` on verified working PNG, applies fixed scaled watermark, signs metadata + `created_at_utc`. |
| `verify_derivative_binding(...)` | `case_uuid`, `person_uuid`, `derivative_uuid`, `hmac_key`, `hmac_key_id` | `bool` | `InvalidUUIDError`, `ValidationError`, `VaultFileNotFoundError`, `CorruptSidecarError` | Rejects moved derivatives, mismatched `hmac_key_id`, missing/tampered parent originals, and altered sidecar timestamps/hashes. |
| `erase_image(...)` | `case_uuid`, `person_uuid`, `image_uuid`, `actor_id`, `reason`, `journal_id` *(all required)* | `ErasureReceipt` | `InvalidUUIDError`, `ValidationError`, `VaultFileNotFoundError`, `ErasureIncompleteError` | Scans all 4 folders recursively (including `.tmp_*` files), saves `planned_hashes` before deleting, recovers hashes on retry. **Role 2** purges matching vectors; **Role 5** logs `ErasureReceipt`. |
| `erase_person(...)` | `case_uuid`, `person_uuid`, `actor_id`, `reason`, `journal_id` *(all required)* | `ErasureReceipt` | `InvalidUUIDError`, `ValidationError`, `VaultFileNotFoundError`, `ErasureIncompleteError` | Deletes all files for a person across all 4 folders with pre-delete hashing and retry recovery. |

### Utility Functions (`photo_vault`)
- `generate_uuid4() -> str`
- `validate_uuid4(value: str, label: str = "uuid") -> str` *(raises `InvalidUUIDError`)*
- `validate_sha256_hex(value: str, label: str = "sha256") -> str` *(raises `InvalidHashError`)*
- `validate_hmac_key(hmac_key: bytes, hmac_key_id: str) -> Tuple[bytes, str]` *(raises `ValidationError`; requires exact 32 bytes)*
- `load_hmac_key_from_keyring(service_name: str, hmac_key_id: str) -> bytes` *(raises `ValidationError`; lazy-imports `keyring`)*
- `sha256_bytes(data: bytes) -> str`
- `sha256_file(path: os.PathLike, chunk_size: int = 1024 * 1024) -> str`

## Verified Windows Benchmarks & Test Run
- **10 textured 1920×1080 (~2 MP) JPEGs** (avg `1,685.6 KB` each) through `ProcessPoolExecutor(max_workers=2)` with Windows Job Object memory cap (`2048 MB`) and `compress_level=1`:
  - **Total: `3.80s` (`0.38s/photo`)**
- **10 synthetic 4032×3024 (12 MP phone-sized) JPEGs** (avg `4.69 MB`, max `4.69 MB`) through the same shared 2-worker pool:
  - **Total: `16.94s` (`1.69s/photo`)** — leaves ~28 seconds of headroom inside the blueprint's 45-second 10-image batch target. *(Re-verify with 10 consented real phone photos on your target hardware before operational handover.)*
- **Test suite on Windows (with Job Objects active):** `python -m unittest discover -s tests -v` → **22/22 passed** (`5.375s`).

## Known Limits & Operational Warnings
1. **Large photos can be slow:** 48 MP photos take ~12s on CPU and can produce ~86 MB PNGs (within `max_internal_png_bytes = 200 MB` and `worker_timeout_seconds = 60.0s`). The blueprint's 3-second single-image target will not be met for 48 MP uploads.
2. **Windows Job Object review:** Per-worker memory capping on Windows uses `ctypes` Job Objects (`_apply_windows_job_memory_limit` in `security.py`). Have a teammate or mentor review this before real operational deployment on Windows.
3. **Server disk encryption & service account:** Read-only permissions (`0o400` / `0o700` on POSIX) do not stop a privileged OS account from tampering. Set up LUKS/BitLocker disk encryption and a dedicated service account on the server.
4. **Role 6 (Batch Importer) entrypoint guard:** Because the shared pool uses `multiprocessing` `spawn`, always guard scripts with:
   ```python
   if __name__ == "__main__":
       main()
   ```
5. **Pinned dependencies:** Keep `Pillow==13.0.0` (fixes open advisories against `12.3.0`). Install with `pip install -r requirements.txt`.
6. **Repository:** Move this folder out of `.gemini\scratch` into your private team Git repository before handover.
