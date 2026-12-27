"""Core UUID-partitioned forensic Photo Vault (Phase 1 - Role 3).

Directory layout:
    {vault_root}/
      originals/{case_uuid}/{person_uuid}/{image_uuid}.{ext}     # Untouched upload (0o400)
      working/{case_uuid}/{person_uuid}/{image_uuid}.png         # EXIF-stripped PNG (0o400)
      derivatives/{case_uuid}/{person_uuid}/{derivative_uuid}.png
      derivatives/{case_uuid}/{person_uuid}/{derivative_uuid}.hmac.json
      research_derivatives/{case_uuid}/{person_uuid}/...         # Quarantined (Add-On B)
      erasure_journal/{journal_id}.json                          # Intent/completion log
"""

from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import List, Optional, Tuple

from .exceptions import (
    CorruptSidecarError,
    ErasureIncompleteError,
    IntegrityError,
    InvalidUUIDError,
    OriginalAlreadyExistsError,
    ValidationError,
    VaultFileNotFoundError,
)
from .models import (
    ALLOWED_DERIVATIVE_OPERATIONS,
    ErasureReceipt,
    IntegrityReport,
    StoredDerivative,
    StoredOriginal,
    VaultConfig,
)
from .security import (
    FORMAT_TO_EXTENSION,
    SanitiseWorkerPool,
    apply_watermark,
    compute_derivative_hmac,
    constant_time_equals,
    enhance_working_image,
    ensure_within_root,
    generate_uuid4,
    is_file_read_only,
    mkdir_private,
    sanitise_image_bytes,
    set_writable,
    sha256_bytes,
    sha256_file,
    validate_hmac_key,
    validate_sha256_hex,
    validate_uuid4,
    write_bytes_no_overwrite_readonly,
    write_json_overwrite,
)

_REQUIRED_SIDECAR_FIELDS = frozenset(
    {
        "case_uuid",
        "person_uuid",
        "parent_image_uuid",
        "parent_raw_sha256",
        "derivative_uuid",
        "derivative_sha256",
        "operation",
        "watermark_text",
        "hmac_key_id",
        "hmac_signature",
        "created_at_utc",
    }
)


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


class PhotoVault:
    """Manages untouched originals, sanitised working PNGs, derivatives, and erasure."""

    def __init__(self, config: VaultConfig) -> None:
        self.config = config
        self._worker_pool: Optional[SanitiseWorkerPool] = (
            SanitiseWorkerPool(
                max_workers=2,
                max_image_pixels=config.max_image_pixels,
                memory_limit_mb=config.worker_memory_limit_mb,
                timeout_seconds=config.worker_timeout_seconds,
            )
            if config.use_worker_process
            else None
        )
        # Note: Do NOT mutate process-global Image.MAX_IMAGE_PIXELS here.
        self.initialize()

    def close(self) -> None:
        """Shut down the shared worker pool cleanly."""
        if self._worker_pool is not None:
            self._worker_pool.close()

    def __enter__(self) -> "PhotoVault":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def initialize(self) -> None:
        """Create the top-level vault directories with owner-only permissions (0o700)."""
        for directory in (
            self.config.originals_dir,
            self.config.working_dir,
            self.config.derivatives_dir,
            self.config.research_derivatives_dir,
            self.config.erasure_journal_dir,
        ):
            mkdir_private(directory)

    # ------------------------------------------------------------------
    # Path helpers (UUIDv4 validated + containment checked)
    # ------------------------------------------------------------------
    def _person_dir(self, root: Path, case_uuid: str, person_uuid: str) -> Path:
        c_id = validate_uuid4(case_uuid, "case_uuid")
        p_id = validate_uuid4(person_uuid, "person_uuid")
        target = root / c_id / p_id
        ensure_within_root(target, root)
        return target

    def _find_original_path(self, case_uuid: str, person_uuid: str, image_uuid: str) -> Path:
        i_id = validate_uuid4(image_uuid, "image_uuid")
        person_dir = self._person_dir(self.config.originals_dir, case_uuid, person_uuid)
        if not person_dir.is_dir():
            raise VaultFileNotFoundError(f"Original not found: {i_id}")
        matches = [
            person_dir / f"{i_id}{ext}"
            for ext in sorted(set(FORMAT_TO_EXTENSION.values()))
            if (person_dir / f"{i_id}{ext}").is_file()
            and not (person_dir / f"{i_id}{ext}").is_symlink()
        ]
        if not matches:
            raise VaultFileNotFoundError(f"Original not found: {i_id}")
        ensure_within_root(matches[0], self.config.originals_dir)
        return matches[0]

    def _working_path(self, case_uuid: str, person_uuid: str, image_uuid: str) -> Path:
        i_id = validate_uuid4(image_uuid, "image_uuid")
        target = self._person_dir(self.config.working_dir, case_uuid, person_uuid) / f"{i_id}.png"
        ensure_within_root(target, self.config.working_dir)
        return target

    def _derivative_paths(
        self, case_uuid: str, person_uuid: str, derivative_uuid: str
    ) -> Tuple[Path, Path]:
        d_id = validate_uuid4(derivative_uuid, "derivative_uuid")
        base_dir = self._person_dir(self.config.derivatives_dir, case_uuid, person_uuid)
        img_path = base_dir / f"{d_id}.png"
        sidecar_path = base_dir / f"{d_id}.hmac.json"
        ensure_within_root(img_path, self.config.derivatives_dir)
        ensure_within_root(sidecar_path, self.config.derivatives_dir)
        return img_path, sidecar_path

    def _sanitise(self, raw_bytes: bytes, *, max_file_bytes: int) -> Tuple[bytes, str, int, int]:
        if self._worker_pool is not None:
            return self._worker_pool.submit_sanitise(
                raw_bytes,
                max_file_bytes=max_file_bytes,
                max_image_pixels=self.config.max_image_pixels,
                max_dimension=self.config.max_dimension,
                allowed_formats=self.config.allowed_formats,
            )
        return sanitise_image_bytes(
            raw_bytes,
            max_file_bytes=max_file_bytes,
            max_image_pixels=self.config.max_image_pixels,
            max_dimension=self.config.max_dimension,
            allowed_formats=self.config.allowed_formats,
        )

    # ------------------------------------------------------------------
    # Untouched Originals + Sanitised Working PNGs
    # ------------------------------------------------------------------
    def store_original(
        self,
        raw_bytes: bytes,
        *,
        case_uuid: str,
        person_uuid: str,
        image_uuid: Optional[str] = None,
    ) -> StoredOriginal:
        """Save untouched upload in originals/ and EXIF-stripped PNG in working/."""
        c_id = validate_uuid4(case_uuid, "case_uuid")
        p_id = validate_uuid4(person_uuid, "person_uuid")
        i_id = generate_uuid4() if image_uuid is None else validate_uuid4(image_uuid, "image_uuid")

        # Validate & sanitise BEFORE writing anything to disk.
        clean_png, detected_format, width, height = self._sanitise(
            raw_bytes, max_file_bytes=self.config.max_upload_bytes
        )
        if len(clean_png) > self.config.max_internal_png_bytes:
            raise ValidationError(
                f"Sanitised working PNG ({len(clean_png)} bytes) exceeds internal limit "
                f"({self.config.max_internal_png_bytes} bytes)."
            )

        ext = FORMAT_TO_EXTENSION[detected_format]
        orig_path = self._person_dir(self.config.originals_dir, c_id, p_id) / f"{i_id}{ext}"
        ensure_within_root(orig_path, self.config.originals_dir)
        work_path = self._working_path(c_id, p_id, i_id)

        if orig_path.exists() or work_path.exists():
            raise OriginalAlreadyExistsError(
                f"Immutable original or working copy already exists for image_uuid={i_id}."
            )

        # Verify no sibling extension exists for this image_uuid.
        for other_ext in set(FORMAT_TO_EXTENSION.values()):
            sibling = orig_path.parent / f"{i_id}{other_ext}"
            if sibling.exists():
                raise OriginalAlreadyExistsError(
                    f"Immutable original already exists for image_uuid={i_id}."
                )

        raw_hash = sha256_bytes(raw_bytes)
        working_hash = sha256_bytes(clean_png)

        try:
            write_bytes_no_overwrite_readonly(orig_path, raw_bytes)
        except FileExistsError as exc:
            raise OriginalAlreadyExistsError(
                f"Immutable original already exists for image_uuid={i_id}."
            ) from exc

        try:
            write_bytes_no_overwrite_readonly(work_path, clean_png)
        except Exception:
            # Roll back the original if creating the working copy failed.
            self._force_unlink(orig_path)
            raise

        return StoredOriginal(
            case_uuid=c_id,
            person_uuid=p_id,
            image_uuid=i_id,
            original_path=orig_path,
            original_relative_path=orig_path.relative_to(self.config.vault_root).as_posix(),
            original_extension=ext,
            raw_sha256_hash=raw_hash,
            raw_file_size_bytes=len(raw_bytes),
            working_path=work_path,
            working_relative_path=work_path.relative_to(self.config.vault_root).as_posix(),
            working_sha256_hash=working_hash,
            working_file_size_bytes=len(clean_png),
            original_format=detected_format,
            width=width,
            height=height,
            stored_at_utc=_utc_now_iso(),
            is_read_only=is_file_read_only(orig_path) and is_file_read_only(work_path),
        )

    def store_original_from_file(
        self,
        source_path: os.PathLike,
        *,
        case_uuid: str,
        person_uuid: str,
        image_uuid: Optional[str] = None,
    ) -> StoredOriginal:
        """Convenience wrapper for Role 6 (Batch Importer) to ingest a file from disk."""
        path = Path(source_path)
        if not path.is_file():
            raise VaultFileNotFoundError(f"Source file not found: {path}")
        file_size = path.stat().st_size
        if file_size > self.config.max_upload_bytes:
            raise ValidationError(
                f"File size ({file_size} bytes) exceeds upload limit "
                f"({self.config.max_upload_bytes} bytes)."
            )
        return self.store_original(
            path.read_bytes(),
            case_uuid=case_uuid,
            person_uuid=person_uuid,
            image_uuid=image_uuid,
        )

    def get_original_path(self, case_uuid: str, person_uuid: str, image_uuid: str) -> Path:
        """Return the verified absolute path of an untouched original file."""
        return self._find_original_path(case_uuid, person_uuid, image_uuid)

    def get_working_path(self, case_uuid: str, person_uuid: str, image_uuid: str) -> Path:
        """Return the verified absolute path of the sanitised working PNG."""
        target = self._working_path(case_uuid, person_uuid, image_uuid)
        if not target.is_file() or target.is_symlink():
            raise VaultFileNotFoundError(f"Working PNG not found: {image_uuid}")
        return target

    def list_person_originals(self, case_uuid: str, person_uuid: str) -> List[str]:
        """List canonical image_uuid values stored for a person."""
        person_dir = self._person_dir(self.config.originals_dir, case_uuid, person_uuid)
        if not person_dir.is_dir():
            return []
        valid_exts = set(FORMAT_TO_EXTENSION.values())
        result = set()
        for entry in person_dir.iterdir():
            if entry.is_file() and not entry.is_symlink() and entry.suffix in valid_exts:
                ensure_within_root(entry, self.config.originals_dir)
                result.add(entry.stem)
        return sorted(result)

    def verify_original_integrity(
        self,
        case_uuid: str,
        person_uuid: str,
        image_uuid: str,
        expected_sha256: str,
    ) -> IntegrityReport:
        """Verify an untouched original file's SHA-256 digest and read-only status."""
        c_id = validate_uuid4(case_uuid, "case_uuid")
        p_id = validate_uuid4(person_uuid, "person_uuid")
        i_id = validate_uuid4(image_uuid, "image_uuid")
        expected_norm = validate_sha256_hex(expected_sha256, "expected_sha256")

        target = self._find_original_path(c_id, p_id, i_id)
        actual_hash = sha256_file(target)
        return IntegrityReport(
            case_uuid=c_id,
            person_uuid=p_id,
            image_uuid=i_id,
            target_kind="original",
            storage_path=target,
            expected_sha256=expected_norm,
            actual_sha256=actual_hash,
            is_valid=constant_time_equals(actual_hash, expected_norm),
            is_read_only=is_file_read_only(target),
            checked_at_utc=_utc_now_iso(),
        )

    def verify_working_integrity(
        self,
        case_uuid: str,
        person_uuid: str,
        image_uuid: str,
        expected_working_sha256: str,
    ) -> IntegrityReport:
        """Verify a sanitised working PNG's SHA-256 digest and read-only status."""
        c_id = validate_uuid4(case_uuid, "case_uuid")
        p_id = validate_uuid4(person_uuid, "person_uuid")
        i_id = validate_uuid4(image_uuid, "image_uuid")
        expected_norm = validate_sha256_hex(expected_working_sha256, "expected_working_sha256")

        target = self.get_working_path(c_id, p_id, i_id)
        actual_hash = sha256_file(target)
        return IntegrityReport(
            case_uuid=c_id,
            person_uuid=p_id,
            image_uuid=i_id,
            target_kind="working",
            storage_path=target,
            expected_sha256=expected_norm,
            actual_sha256=actual_hash,
            is_valid=constant_time_equals(actual_hash, expected_norm),
            is_read_only=is_file_read_only(target),
            checked_at_utc=_utc_now_iso(),
        )

    def read_original_verified(
        self,
        case_uuid: str,
        person_uuid: str,
        image_uuid: str,
        expected_sha256: str,
    ) -> bytes:
        """Read an original file ONCE, verify its SHA-256 in memory, and return those bytes."""
        c_id = validate_uuid4(case_uuid, "case_uuid")
        p_id = validate_uuid4(person_uuid, "person_uuid")
        i_id = validate_uuid4(image_uuid, "image_uuid")
        expected_norm = validate_sha256_hex(expected_sha256, "expected_sha256")

        target = self._find_original_path(c_id, p_id, i_id)
        data = target.read_bytes()
        actual_hash = sha256_bytes(data)
        if not constant_time_equals(actual_hash, expected_norm):
            raise IntegrityError(
                f"Tamper detected for original {i_id}: "
                f"expected {expected_norm}, got {actual_hash}."
            )
        return data

    def read_working_verified(
        self,
        case_uuid: str,
        person_uuid: str,
        image_uuid: str,
        expected_working_sha256: str,
    ) -> bytes:
        """Read a working PNG ONCE, verify its SHA-256 in memory, and return those bytes."""
        c_id = validate_uuid4(case_uuid, "case_uuid")
        p_id = validate_uuid4(person_uuid, "person_uuid")
        i_id = validate_uuid4(image_uuid, "image_uuid")
        expected_norm = validate_sha256_hex(expected_working_sha256, "expected_working_sha256")

        target = self.get_working_path(c_id, p_id, i_id)
        data = target.read_bytes()
        actual_hash = sha256_bytes(data)
        if not constant_time_equals(actual_hash, expected_norm):
            raise IntegrityError(
                f"Tamper detected for working PNG {i_id}: "
                f"expected {expected_norm}, got {actual_hash}."
            )
        return data

    # ------------------------------------------------------------------
    # Watermarked, HMAC-Bound Derivatives (fixed watermark, allowlisted ops)
    # ------------------------------------------------------------------
    def _save_derivative_internal(
        self,
        derivative_png_bytes: bytes,
        *,
        case_uuid: str,
        person_uuid: str,
        parent_image_uuid: str,
        parent_raw_sha256: str,
        operation: str,
        hmac_key: bytes,
        hmac_key_id: str,
        derivative_uuid: Optional[str] = None,
    ) -> StoredDerivative:
        c_id = validate_uuid4(case_uuid, "case_uuid")
        p_id = validate_uuid4(person_uuid, "person_uuid")
        parent_id = validate_uuid4(parent_image_uuid, "parent_image_uuid")
        parent_hash_norm = validate_sha256_hex(parent_raw_sha256, "parent_raw_sha256")
        key_bytes, key_id = validate_hmac_key(hmac_key, hmac_key_id)

        op = operation.strip().upper() if isinstance(operation, str) else ""
        if op not in ALLOWED_DERIVATIVE_OPERATIONS:
            raise ValidationError(
                f"Operation {operation!r} is not allowed. "
                f"Allowed: {', '.join(sorted(ALLOWED_DERIVATIVE_OPERATIONS))}."
            )

        d_id = (
            generate_uuid4()
            if derivative_uuid is None
            else validate_uuid4(derivative_uuid, "derivative_uuid")
        )

        # Verify parent original still exists and matches hash.
        report = self.verify_original_integrity(c_id, p_id, parent_id, parent_hash_norm)
        if not report.is_valid:
            raise IntegrityError(
                f"Cannot create derivative: parent original {parent_id} failed SHA-256 check."
            )

        # Use the separate internal PNG limit (e.g., 64 MB) instead of the 10 MB upload cap.
        clean_png, _, _, _ = self._sanitise(
            derivative_png_bytes, max_file_bytes=self.config.max_internal_png_bytes
        )

        # Fixed, non-overridable watermark generated strictly by the vault.
        wm_text = f"DERIVATIVE ({op}) - NOT ORIGINAL"
        wm_png, width, height = apply_watermark(clean_png, wm_text)
        deriv_hash = sha256_bytes(wm_png)
        created_at = _utc_now_iso()

        sig = compute_derivative_hmac(
            key_bytes,
            hmac_key_id=key_id,
            case_uuid=c_id,
            person_uuid=p_id,
            parent_image_uuid=parent_id,
            parent_raw_sha256=report.actual_sha256,
            derivative_uuid=d_id,
            derivative_sha256=deriv_hash,
            operation=op,
            watermark_text=wm_text,
            created_at_utc=created_at,
        )

        img_path, sidecar_path = self._derivative_paths(c_id, p_id, d_id)
        if img_path.exists() or sidecar_path.exists():
            raise OriginalAlreadyExistsError(
                f"Derivative already exists for derivative_uuid={d_id}."
            )

        sidecar_payload = {
            "case_uuid": c_id,
            "person_uuid": p_id,
            "parent_image_uuid": parent_id,
            "parent_raw_sha256": report.actual_sha256,
            "derivative_uuid": d_id,
            "derivative_sha256": deriv_hash,
            "operation": op,
            "watermark_text": wm_text,
            "hmac_key_id": key_id,
            "hmac_signature": sig,
            "created_at_utc": created_at,
        }
        sidecar_bytes = json.dumps(sidecar_payload, indent=2, sort_keys=True).encode("utf-8")

        write_bytes_no_overwrite_readonly(img_path, wm_png)
        try:
            write_bytes_no_overwrite_readonly(sidecar_path, sidecar_bytes)
        except Exception:
            # Clean up image if sidecar write fails so no orphan derivative remains.
            self._force_unlink(img_path)
            raise

        return StoredDerivative(
            case_uuid=c_id,
            person_uuid=p_id,
            parent_image_uuid=parent_id,
            derivative_uuid=d_id,
            operation=op,
            storage_path=img_path,
            sidecar_path=sidecar_path,
            relative_path=img_path.relative_to(self.config.vault_root).as_posix(),
            derivative_sha256_hash=deriv_hash,
            parent_raw_sha256_hash=report.actual_sha256,
            hmac_key_id=key_id,
            hmac_signature=sig,
            watermark_text=wm_text,
            width=width,
            height=height,
            file_size_bytes=len(wm_png),
            created_at_utc=created_at,
        )

    def create_derivative(
        self,
        *,
        case_uuid: str,
        person_uuid: str,
        parent_image_uuid: str,
        parent_raw_sha256: str,
        parent_working_sha256: str,
        operation: str,
        hmac_key: bytes,
        hmac_key_id: str,
        derivative_uuid: Optional[str] = None,
    ) -> StoredDerivative:
        """Run an allowlisted enhancement on the verified working PNG and save watermarked output."""
        op = operation.strip().upper() if isinstance(operation, str) else ""
        if op not in ALLOWED_DERIVATIVE_OPERATIONS:
            raise ValidationError(
                f"Operation {operation!r} is not allowed. "
                f"Allowed: {', '.join(sorted(ALLOWED_DERIVATIVE_OPERATIONS))}."
            )
        working_bytes = self.read_working_verified(
            case_uuid, person_uuid, parent_image_uuid, parent_working_sha256
        )
        enhanced_png = enhance_working_image(working_bytes, op)
        return self._save_derivative_internal(
            enhanced_png,
            case_uuid=case_uuid,
            person_uuid=person_uuid,
            parent_image_uuid=parent_image_uuid,
            parent_raw_sha256=parent_raw_sha256,
            operation=op,
            hmac_key=hmac_key,
            hmac_key_id=hmac_key_id,
            derivative_uuid=derivative_uuid,
        )

    def _load_sidecar(self, sidecar_path: Path) -> dict:
        try:
            meta = json.loads(sidecar_path.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise CorruptSidecarError(f"Unreadable or corrupt sidecar: {sidecar_path}") from exc
        if not isinstance(meta, dict):
            raise CorruptSidecarError(f"Sidecar JSON must be an object: {sidecar_path}")
        missing = _REQUIRED_SIDECAR_FIELDS - set(meta.keys())
        if missing:
            raise CorruptSidecarError(
                f"Sidecar {sidecar_path} is missing required fields: {sorted(missing)}"
            )
        return meta

    def verify_derivative_binding(
        self,
        case_uuid: str,
        person_uuid: str,
        derivative_uuid: str,
        hmac_key: bytes,
        hmac_key_id: str,
    ) -> bool:
        """Verify derivative file hash, path IDs, parent original integrity, and HMAC binding."""
        c_id = validate_uuid4(case_uuid, "case_uuid")
        p_id = validate_uuid4(person_uuid, "person_uuid")
        d_id = validate_uuid4(derivative_uuid, "derivative_uuid")
        key_bytes, key_id = validate_hmac_key(hmac_key, hmac_key_id)

        img_path, sidecar_path = self._derivative_paths(c_id, p_id, d_id)
        if not img_path.is_file() or img_path.is_symlink() or not sidecar_path.is_file():
            raise VaultFileNotFoundError(f"Derivative or sidecar missing: {d_id}")

        meta = self._load_sidecar(sidecar_path)

        # Reject moved/swapped derivatives whose sidecar IDs don't match requested path IDs.
        if (
            meta["case_uuid"] != c_id
            or meta["person_uuid"] != p_id
            or meta["derivative_uuid"] != d_id
        ):
            return False

        # Verify key_id matches caller's supplied key ID.
        if meta["hmac_key_id"] != key_id:
            return False

        # Verify the parent original still exists and still matches parent_raw_sha256.
        try:
            parent_report = self.verify_original_integrity(
                c_id, p_id, meta["parent_image_uuid"], meta["parent_raw_sha256"]
            )
        except (VaultFileNotFoundError, InvalidUUIDError):
            return False
        if not parent_report.is_valid:
            return False

        # Verify derivative file hash matches sidecar.
        actual_deriv_hash = sha256_file(img_path)
        if not constant_time_equals(actual_deriv_hash, meta["derivative_sha256"]):
            return False

        expected_sig = compute_derivative_hmac(
            key_bytes,
            hmac_key_id=meta["hmac_key_id"],
            case_uuid=meta["case_uuid"],
            person_uuid=meta["person_uuid"],
            parent_image_uuid=meta["parent_image_uuid"],
            parent_raw_sha256=meta["parent_raw_sha256"],
            derivative_uuid=meta["derivative_uuid"],
            derivative_sha256=actual_deriv_hash,
            operation=meta["operation"],
            watermark_text=meta["watermark_text"],
            created_at_utc=meta["created_at_utc"],
        )
        return constant_time_equals(expected_sig, meta["hmac_signature"])

    # ------------------------------------------------------------------
    # Journaled, Retry-Safe Erasure (covers originals, working, derivatives, research_derivatives)
    # ------------------------------------------------------------------
    @staticmethod
    def _force_unlink(path: Path) -> None:
        if path.is_symlink():
            path.unlink()
            return
        if path.exists():
            set_writable(path)
            path.unlink()

    @staticmethod
    def _prune_empty_dirs(start_dir: Path, stop_at: Path) -> None:
        current = start_dir
        stop_resolved = stop_at.resolve()
        while current.resolve() != stop_resolved:
            try:
                if current.exists() and not any(current.iterdir()):
                    current.rmdir()
                else:
                    break
            except OSError:
                break
            current = current.parent

    @staticmethod
    def _validate_actor_and_reason(actor_id: str, reason: str) -> Tuple[str, str]:
        if not isinstance(actor_id, str) or not actor_id.strip():
            raise ValidationError("actor_id must be a non-empty string.")
        if not isinstance(reason, str) or not reason.strip():
            raise ValidationError("reason must be a non-empty string.")
        return actor_id.strip(), reason.strip()

    @staticmethod
    def _merge_unique(existing: List[str], new_items: List[str]) -> List[str]:
        seen = set(existing)
        merged = list(existing)
        for item in new_items:
            if item not in seen:
                merged.append(item)
                seen.add(item)
        return merged

    @staticmethod
    def _load_existing_journal(
        journal_path: Path,
        *,
        case_uuid: str,
        person_uuid: str,
        image_uuid: Optional[str],
    ) -> Optional[dict]:
        if not journal_path.exists():
            return None
        try:
            data = json.loads(journal_path.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ValidationError(f"Existing erasure journal is unreadable: {journal_path}") from exc
        if not isinstance(data, dict):
            raise ValidationError(f"Existing erasure journal is malformed: {journal_path}")
        if (
            data.get("case_uuid") != case_uuid
            or data.get("person_uuid") != person_uuid
            or data.get("image_uuid") != image_uuid
        ):
            raise ValidationError(
                f"journal_id={journal_path.stem} belongs to a different case/person/image."
            )
        return data

    def _collect_image_derivatives(
        self, root: Path, case_uuid: str, person_uuid: str, image_uuid: str
    ) -> Tuple[List[Path], List[Path]]:
        """Recursively return (matched_files, unresolved_files) under `root/{case}/{person}`."""
        matched: List[Path] = []
        unresolved: List[Path] = []
        person_dir = self._person_dir(root, case_uuid, person_uuid)
        if not person_dir.is_dir():
            return matched, unresolved

        handled: set[Path] = set()
        all_entries = [
            e
            for e in sorted(person_dir.rglob("*"))
            if e.is_file() or e.is_symlink()
        ]

        for entry in all_entries:
            if entry.name.endswith(".hmac.json"):
                handled.add(entry)
                try:
                    meta = self._load_sidecar(entry)
                    d_uuid = validate_uuid4(meta["derivative_uuid"], "derivative_uuid")
                    p_uuid = validate_uuid4(meta["parent_image_uuid"], "parent_image_uuid")
                except (CorruptSidecarError, InvalidUUIDError):
                    unresolved.append(entry)
                    img_candidate = entry.parent / f"{entry.name[:-len('.hmac.json')]}.png"
                    if img_candidate.exists() or img_candidate.is_symlink():
                        unresolved.append(img_candidate)
                        handled.add(img_candidate)
                    continue

                img_path = entry.parent / f"{d_uuid}.png"
                if img_path.exists() or img_path.is_symlink():
                    handled.add(img_path)
                if p_uuid == image_uuid:
                    if img_path.exists() or img_path.is_symlink():
                        matched.append(img_path)
                    matched.append(entry)

        # Any remaining file anywhere in subfolders (including .tmp_* files or
        # orphan images with no sidecar) is flagged as unresolved.
        for entry in all_entries:
            if entry not in handled:
                unresolved.append(entry)

        return matched, unresolved

    def _collect_tmp_files(self, root: Path, case_uuid: str, person_uuid: str) -> List[Path]:
        """Find any leftover .tmp_* files inside `root/{case}/{person}`."""
        person_dir = self._person_dir(root, case_uuid, person_uuid)
        if not person_dir.is_dir():
            return []
        return [
            e
            for e in sorted(person_dir.rglob(".tmp_*"))
            if e.is_file() or e.is_symlink()
        ]

    def erase_image(
        self,
        case_uuid: str,
        person_uuid: str,
        image_uuid: str,
        *,
        actor_id: str,
        reason: str,
        journal_id: str,
    ) -> ErasureReceipt:
        """Journaled, retry-safe erasure of one image across all four vault directories."""
        c_id = validate_uuid4(case_uuid, "case_uuid")
        p_id = validate_uuid4(person_uuid, "person_uuid")
        i_id = validate_uuid4(image_uuid, "image_uuid")
        actor, why = self._validate_actor_and_reason(actor_id, reason)
        j_id = validate_uuid4(journal_id, "journal_id")
        journal_path = self.config.erasure_journal_dir / f"{j_id}.json"

        existing = self._load_existing_journal(
            journal_path, case_uuid=c_id, person_uuid=p_id, image_uuid=i_id
        )

        targets: List[Path] = []
        unresolved: List[Path] = []

        # originals/ (plus any leftover .tmp_* files)
        orig_dir = self._person_dir(self.config.originals_dir, c_id, p_id)
        if orig_dir.is_dir():
            for ext in set(FORMAT_TO_EXTENSION.values()):
                cand = orig_dir / f"{i_id}{ext}"
                if cand.exists() or cand.is_symlink():
                    targets.append(cand)
            unresolved.extend(self._collect_tmp_files(self.config.originals_dir, c_id, p_id))

        # working/ (plus any leftover .tmp_* files)
        work_path = self._working_path(c_id, p_id, i_id)
        if work_path.exists() or work_path.is_symlink():
            targets.append(work_path)
        unresolved.extend(self._collect_tmp_files(self.config.working_dir, c_id, p_id))

        # derivatives/ and research_derivatives/ (recursively including subfolders & .tmp_*)
        for root in (self.config.derivatives_dir, self.config.research_derivatives_dir):
            matched, unres = self._collect_image_derivatives(root, c_id, p_id, i_id)
            targets.extend(matched)
            unresolved.extend(unres)

        if not targets and not unresolved and existing is None:
            raise VaultFileNotFoundError(
                f"No vault files found to erase for image_uuid={i_id}."
            )

        now = _utc_now_iso()
        target_rels = [p.relative_to(self.config.vault_root).as_posix() for p in targets]
        unresolved_rels = [p.relative_to(self.config.vault_root).as_posix() for p in unresolved]

        prior_planned = list(existing.get("planned_files", [])) if existing else []
        prior_planned_hashes = dict(existing.get("planned_hashes", {})) if existing else {}
        prior_deleted = list(existing.get("deleted_files", [])) if existing else []
        prior_hashes = list(existing.get("sha256_before_erase", [])) if existing else []
        prior_attempts = list(existing.get("attempts", [])) if existing else []

        # Compute hashes BEFORE deleting anything so an interrupted erasure can recover them.
        merged_planned_hashes = dict(prior_planned_hashes)
        for path, rel in zip(targets, target_rels):
            if (
                rel not in merged_planned_hashes
                and path.is_file()
                and not path.is_symlink()
                and not path.name.endswith(".hmac.json")
            ):
                try:
                    merged_planned_hashes[rel] = sha256_file(path)
                except OSError:
                    pass

        merged_planned = self._merge_unique(prior_planned, target_rels)

        # Step 1: Log erasure intent + pre-delete hashes BEFORE deleting any file.
        write_json_overwrite(
            journal_path,
            {
                "journal_id": j_id,
                "case_uuid": c_id,
                "person_uuid": p_id,
                "image_uuid": i_id,
                "actor_id": actor,
                "reason": why,
                "status": "pending",
                "planned_files": merged_planned,
                "planned_hashes": merged_planned_hashes,
                "deleted_files": prior_deleted,
                "sha256_before_erase": prior_hashes,
                "unresolved_files": unresolved_rels,
                "attempts": prior_attempts,
                "updated_at_utc": now,
            },
        )

        newly_deleted: List[str] = []
        newly_hashes: List[str] = []
        failed: List[str] = []

        # Recover any previously planned file that is already gone (interrupted prior attempt).
        target_rel_set = set(target_rels)
        for rel in merged_planned:
            if rel not in target_rel_set and rel not in prior_deleted:
                abs_path = self.config.vault_root / rel
                if not abs_path.exists() and not abs_path.is_symlink():
                    newly_deleted.append(rel)
                    saved_hash = merged_planned_hashes.get(rel)
                    if saved_hash:
                        newly_hashes.append(saved_hash)

        for path in targets:
            rel = path.relative_to(self.config.vault_root).as_posix()
            try:
                saved_hash = merged_planned_hashes.get(rel)
                self._force_unlink(path)
                newly_deleted.append(rel)
                if saved_hash:
                    newly_hashes.append(saved_hash)
            except OSError:
                failed.append(rel)

        for root in (
            self.config.originals_dir,
            self.config.working_dir,
            self.config.derivatives_dir,
            self.config.research_derivatives_dir,
        ):
            self._prune_empty_dirs(self._person_dir(root, c_id, p_id), root)

        all_deleted = self._merge_unique(prior_deleted, newly_deleted)
        all_hashes = self._merge_unique(prior_hashes, newly_hashes)
        status = "failed" if (failed or unresolved_rels) else "completed"
        finished_at = _utc_now_iso()

        prior_attempts.append(
            {
                "actor_id": actor,
                "reason": why,
                "status": status,
                "deleted_this_attempt": newly_deleted,
                "failed_this_attempt": failed,
                "unresolved_this_attempt": unresolved_rels,
                "timestamp_utc": finished_at,
            }
        )

        write_json_overwrite(
            journal_path,
            {
                "journal_id": j_id,
                "case_uuid": c_id,
                "person_uuid": p_id,
                "image_uuid": i_id,
                "actor_id": actor,
                "reason": why,
                "status": status,
                "planned_files": merged_planned,
                "planned_hashes": merged_planned_hashes,
                "deleted_files": all_deleted,
                "sha256_before_erase": all_hashes,
                "failed_files": failed,
                "unresolved_files": unresolved_rels,
                "attempts": prior_attempts,
                "updated_at_utc": finished_at,
            },
        )

        receipt = ErasureReceipt(
            journal_id=j_id,
            case_uuid=c_id,
            person_uuid=p_id,
            image_uuid=i_id,
            actor_id=actor,
            reason=why,
            status=status,
            attempt_count=len(prior_attempts),
            deleted_files=tuple(all_deleted),
            sha256_before_erase=tuple(all_hashes),
            failed_files=tuple(failed),
            unresolved_files=tuple(unresolved_rels),
            erased_at_utc=finished_at,
        )
        if status == "failed":
            raise ErasureIncompleteError(
                f"Erasure incomplete for image_uuid={i_id} "
                f"(failed={len(failed)}, unresolved={len(unresolved_rels)}).",
                receipt=receipt,
            )
        return receipt

    def erase_person(
        self,
        case_uuid: str,
        person_uuid: str,
        *,
        actor_id: str,
        reason: str,
        journal_id: str,
    ) -> ErasureReceipt:
        """Journaled, retry-safe erasure of ALL files for a person across all four folders."""
        c_id = validate_uuid4(case_uuid, "case_uuid")
        p_id = validate_uuid4(person_uuid, "person_uuid")
        actor, why = self._validate_actor_and_reason(actor_id, reason)
        j_id = validate_uuid4(journal_id, "journal_id")
        journal_path = self.config.erasure_journal_dir / f"{j_id}.json"

        existing = self._load_existing_journal(
            journal_path, case_uuid=c_id, person_uuid=p_id, image_uuid=None
        )

        roots = (
            self.config.originals_dir,
            self.config.working_dir,
            self.config.derivatives_dir,
            self.config.research_derivatives_dir,
        )

        targets: List[Path] = []
        for root in roots:
            person_dir = self._person_dir(root, c_id, p_id)
            if person_dir.is_dir():
                for entry in sorted(person_dir.rglob("*")):
                    if entry.is_file() or entry.is_symlink():
                        targets.append(entry)

        if not targets and existing is None:
            raise VaultFileNotFoundError(
                f"No vault files found to erase for person_uuid={p_id}."
            )

        target_rels = [p.relative_to(self.config.vault_root).as_posix() for p in targets]
        prior_planned = list(existing.get("planned_files", [])) if existing else []
        prior_planned_hashes = dict(existing.get("planned_hashes", {})) if existing else {}
        prior_deleted = list(existing.get("deleted_files", [])) if existing else []
        prior_hashes = list(existing.get("sha256_before_erase", [])) if existing else []
        prior_attempts = list(existing.get("attempts", [])) if existing else []

        # Compute hashes BEFORE deleting anything so an interrupted erasure can recover them.
        merged_planned_hashes = dict(prior_planned_hashes)
        for path, rel in zip(targets, target_rels):
            if (
                rel not in merged_planned_hashes
                and path.is_file()
                and not path.is_symlink()
                and not path.name.endswith(".hmac.json")
            ):
                try:
                    merged_planned_hashes[rel] = sha256_file(path)
                except OSError:
                    pass

        merged_planned = self._merge_unique(prior_planned, target_rels)

        write_json_overwrite(
            journal_path,
            {
                "journal_id": j_id,
                "case_uuid": c_id,
                "person_uuid": p_id,
                "image_uuid": None,
                "actor_id": actor,
                "reason": why,
                "status": "pending",
                "planned_files": merged_planned,
                "planned_hashes": merged_planned_hashes,
                "deleted_files": prior_deleted,
                "sha256_before_erase": prior_hashes,
                "attempts": prior_attempts,
                "updated_at_utc": _utc_now_iso(),
            },
        )

        newly_deleted: List[str] = []
        newly_hashes: List[str] = []
        failed: List[str] = []

        # Recover any previously planned file that is already gone (interrupted prior attempt).
        target_rel_set = set(target_rels)
        for rel in merged_planned:
            if rel not in target_rel_set and rel not in prior_deleted:
                abs_path = self.config.vault_root / rel
                if not abs_path.exists() and not abs_path.is_symlink():
                    newly_deleted.append(rel)
                    saved_hash = merged_planned_hashes.get(rel)
                    if saved_hash:
                        newly_hashes.append(saved_hash)

        for path in targets:
            rel = path.relative_to(self.config.vault_root).as_posix()
            try:
                saved_hash = merged_planned_hashes.get(rel)
                self._force_unlink(path)
                newly_deleted.append(rel)
                if saved_hash:
                    newly_hashes.append(saved_hash)
            except OSError:
                failed.append(rel)

        for root in roots:
            self._prune_empty_dirs(self._person_dir(root, c_id, p_id), root)

        all_deleted = self._merge_unique(prior_deleted, newly_deleted)
        all_hashes = self._merge_unique(prior_hashes, newly_hashes)
        status = "failed" if failed else "completed"
        finished_at = _utc_now_iso()

        prior_attempts.append(
            {
                "actor_id": actor,
                "reason": why,
                "status": status,
                "deleted_this_attempt": newly_deleted,
                "failed_this_attempt": failed,
                "unresolved_this_attempt": [],
                "timestamp_utc": finished_at,
            }
        )

        write_json_overwrite(
            journal_path,
            {
                "journal_id": j_id,
                "case_uuid": c_id,
                "person_uuid": p_id,
                "image_uuid": None,
                "actor_id": actor,
                "reason": why,
                "status": status,
                "planned_files": merged_planned,
                "planned_hashes": merged_planned_hashes,
                "deleted_files": all_deleted,
                "sha256_before_erase": all_hashes,
                "failed_files": failed,
                "unresolved_files": [],
                "attempts": prior_attempts,
                "updated_at_utc": finished_at,
            },
        )

        receipt = ErasureReceipt(
            journal_id=j_id,
            case_uuid=c_id,
            person_uuid=p_id,
            image_uuid=None,
            actor_id=actor,
            reason=why,
            status=status,
            attempt_count=len(prior_attempts),
            deleted_files=tuple(all_deleted),
            sha256_before_erase=tuple(all_hashes),
            failed_files=tuple(failed),
            unresolved_files=(),
            erased_at_utc=finished_at,
        )
        if status == "failed":
            raise ErasureIncompleteError(
                f"Erasure incomplete for person_uuid={p_id} (failed={len(failed)}).",
                receipt=receipt,
            )
        return receipt
