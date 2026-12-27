"""Comprehensive unit and security tests for the Phase 1 Photo Vault (Role 3).

Covers review items including OpenCV CLAHE/bilateral enforcement, 200 MB internal PNG cap,
60s worker timeout, recursive erasure across subfolders and .tmp_* files, retry-safe
journal merging with actor_id/reason, and strict HMAC derivative verification:
    python -m unittest discover -s tests -v
"""

from __future__ import annotations

import io
import json
import os
import secrets
import stat
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from pathlib import Path
from unittest.mock import patch

from PIL import Image

from photo_vault import (
    CorruptSidecarError,
    ErasureIncompleteError,
    InvalidHashError,
    InvalidUUIDError,
    OriginalAlreadyExistsError,
    PhotoVault,
    ValidationError,
    VaultConfig,
    VaultFileNotFoundError,
    WorkerExecutionError,
    generate_uuid4,
    sha256_bytes,
)
from photo_vault.security import enhance_working_image, set_writable, sha256_file, validate_hmac_key


def _make_image_bytes(
    fmt: str = "JPEG",
    mode: str = "RGB",
    size: tuple[int, int] = (120, 120),
    color: tuple = (80, 120, 160),
    exif: Image.Exif | None = None,
) -> bytes:
    img = Image.new(mode, size, color=color)
    buf = io.BytesIO()
    save_kwargs = {}
    if exif is not None and fmt == "JPEG":
        save_kwargs["exif"] = exif.tobytes()
    img.save(buf, format=fmt, **save_kwargs)
    return buf.getvalue()


def _make_mpo_bytes(size: tuple[int, int] = (120, 100)) -> bytes:
    """Create a synthetic two-frame MPO (multi-picture JPEG) image."""
    f1 = Image.new("RGB", size, color=(20, 80, 200))
    f2 = Image.new("RGB", (60, 50), color=(200, 40, 40))
    buf = io.BytesIO()
    f1.save(buf, format="MPO", save_all=True, append_images=[f2])
    return buf.getvalue()


def _fake_cv_enhance(png_bytes: bytes, operation: str) -> bytes:
    """Deterministic stub used when OpenCV is absent in sandboxed test runs."""
    return png_bytes


class TestPhotoVault(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.vault_root = Path(self._tmp.name) / "vault"
        self.vault = PhotoVault(
            VaultConfig(vault_root=self.vault_root, use_worker_process=False)
        )
        self.case_id = generate_uuid4()
        self.person_id = generate_uuid4()
        self.hmac_key = secrets.token_bytes(32)
        self.hmac_key_id = "vault-hmac-test-v1"
        self.actor = "officer-001"
        self.reason = "Unit test retention erasure"

    def tearDown(self) -> None:
        for path in self.vault_root.rglob("*"):
            if path.is_file():
                try:
                    os.chmod(path, stat.S_IRUSR | stat.S_IWUSR)
                except OSError:
                    pass
        self._tmp.cleanup()

    def test_01_untouched_original_and_working_png_dual_hashes(self) -> None:
        exif = Image.Exif()
        exif[0x010F] = "SecretCameraMake"
        raw_jpeg = _make_image_bytes(fmt="JPEG", size=(160, 120), exif=exif)

        stored = self.vault.store_original(
            raw_jpeg, case_uuid=self.case_id, person_uuid=self.person_id
        )

        self.assertEqual(stored.original_path.read_bytes(), raw_jpeg)
        self.assertEqual(stored.original_extension, ".jpg")
        self.assertEqual(stored.raw_sha256_hash, sha256_bytes(raw_jpeg))
        self.assertEqual(stored.raw_sha256_hash, sha256_file(stored.original_path))
        self.assertTrue(stored.original_relative_path.startswith("originals/"))
        self.assertTrue(stored.working_path.is_file())
        self.assertTrue(stored.working_relative_path.startswith("working/"))
        self.assertEqual(stored.working_sha256_hash, sha256_file(stored.working_path))
        self.assertNotEqual(stored.raw_sha256_hash, stored.working_sha256_hash)
        with Image.open(stored.working_path) as working_img:
            self.assertEqual(working_img.format, "PNG")
            self.assertEqual(len(working_img.getexif()), 0)

        self.assertTrue(
            self.vault.verify_original_integrity(
                self.case_id, self.person_id, stored.image_uuid, stored.raw_sha256_hash
            ).is_valid
        )
        self.assertTrue(
            self.vault.verify_working_integrity(
                self.case_id, self.person_id, stored.image_uuid, stored.working_sha256_hash
            ).is_valid
        )
        self.assertTrue(stored.is_read_only)

    def test_02_mpo_accepted_and_frame_zero_used(self) -> None:
        mpo_bytes = _make_mpo_bytes(size=(120, 100))
        stored = self.vault.store_original(
            mpo_bytes, case_uuid=self.case_id, person_uuid=self.person_id
        )
        self.assertEqual(stored.original_format, "MPO")
        self.assertEqual(stored.original_extension, ".jpg")
        self.assertEqual(stored.original_path.read_bytes(), mpo_bytes)
        self.assertEqual((stored.width, stored.height), (120, 100))
        with Image.open(stored.working_path) as w:
            pixel = w.getpixel((10, 10))
            self.assertGreater(pixel[2], pixel[0])

    def test_03_defaults_for_48mp_200mb_png_and_60s_timeout(self) -> None:
        cfg = VaultConfig(vault_root=self.vault_root / "cfg_check")
        self.assertGreaterEqual(cfg.max_image_pixels, 50_000_000)
        self.assertGreaterEqual(cfg.max_dimension, 10_000)
        self.assertEqual(cfg.max_internal_png_bytes, 200 * 1024 * 1024)
        self.assertEqual(cfg.worker_timeout_seconds, 60.0)
        self.assertEqual(cfg.worker_memory_limit_mb, 2048)

    def test_04_separate_internal_png_limit(self) -> None:
        vault = PhotoVault(
            VaultConfig(
                vault_root=self.vault_root / "split_limits",
                max_upload_bytes=10_000,
                max_internal_png_bytes=5_000_000,
                use_worker_process=False,
            )
        )
        raw_jpeg = _make_image_bytes(fmt="JPEG", size=(300, 300), color=(100, 150, 200))
        self.assertLess(len(raw_jpeg), 10_000)
        stored = vault.store_original(
            raw_jpeg, case_uuid=self.case_id, person_uuid=self.person_id
        )
        with patch("photo_vault.vault.enhance_working_image", side_effect=_fake_cv_enhance):
            deriv = vault.create_derivative(
                case_uuid=self.case_id,
                person_uuid=self.person_id,
                parent_image_uuid=stored.image_uuid,
                parent_raw_sha256=stored.raw_sha256_hash,
                parent_working_sha256=stored.working_sha256_hash,
                operation="CLAHE",
                hmac_key=self.hmac_key,
                hmac_key_id=self.hmac_key_id,
            )
        self.assertTrue(deriv.storage_path.is_file())

    def test_05_16bit_dark_and_alpha_transparency(self) -> None:
        img16 = Image.new("I;16", (40, 40), color=1000)
        buf16 = io.BytesIO()
        img16.save(buf16, format="PNG")
        s16 = self.vault.store_original(
            buf16.getvalue(), case_uuid=self.case_id, person_uuid=self.person_id
        )
        with Image.open(s16.working_path) as w16:
            r, g, b = w16.getpixel((10, 10))
            self.assertLess(r, 20)
            self.assertLess(g, 20)
            self.assertLess(b, 20)

        rgba = Image.new("RGBA", (40, 40), color=(255, 0, 0, 0))
        buf_rgba = io.BytesIO()
        rgba.save(buf_rgba, format="PNG")
        s_rgba = self.vault.store_original(
            buf_rgba.getvalue(), case_uuid=self.case_id, person_uuid=self.person_id
        )
        with Image.open(s_rgba.working_path) as w_rgba:
            self.assertEqual(w_rgba.getpixel((10, 10)), (255, 255, 255))

    def test_06_07_erasure_covers_all_dirs_and_journal(self) -> None:
        raw = _make_image_bytes(fmt="PNG", size=(100, 100))
        stored = self.vault.store_original(
            raw, case_uuid=self.case_id, person_uuid=self.person_id
        )
        with patch("photo_vault.vault.enhance_working_image", side_effect=_fake_cv_enhance):
            deriv = self.vault.create_derivative(
                case_uuid=self.case_id,
                person_uuid=self.person_id,
                parent_image_uuid=stored.image_uuid,
                parent_raw_sha256=stored.raw_sha256_hash,
                parent_working_sha256=stored.working_sha256_hash,
                operation="DENOISE",
                hmac_key=self.hmac_key,
                hmac_key_id=self.hmac_key_id,
            )

        with self.assertRaises(VaultFileNotFoundError):
            self.vault.erase_image(
                self.case_id,
                self.person_id,
                generate_uuid4(),
                actor_id=self.actor,
                reason=self.reason,
                journal_id=generate_uuid4(),
            )

        rd_dir = self.vault.config.research_derivatives_dir / self.case_id / self.person_id
        rd_dir.mkdir(parents=True, exist_ok=True)
        rd_file = rd_dir / f"{generate_uuid4()}.png"
        rd_file.write_bytes(raw)

        receipt = self.vault.erase_person(
            self.case_id,
            self.person_id,
            actor_id=self.actor,
            reason=self.reason,
            journal_id=generate_uuid4(),
        )
        self.assertEqual(receipt.status, "completed")
        self.assertEqual(receipt.actor_id, self.actor)
        self.assertEqual(receipt.reason, self.reason)
        self.assertFalse(stored.original_path.exists())
        self.assertFalse(stored.working_path.exists())
        self.assertFalse(deriv.storage_path.exists())
        self.assertFalse(deriv.sidecar_path.exists())
        self.assertFalse(rd_file.exists())

        journal_file = self.vault.config.erasure_journal_dir / f"{receipt.journal_id}.json"
        journal = json.loads(journal_file.read_text(encoding="utf-8"))
        self.assertEqual(journal["status"], "completed")
        self.assertEqual(journal["actor_id"], self.actor)
        self.assertEqual(journal["reason"], self.reason)

    def test_06_erase_image_catches_subfolder_and_tmp_files(self) -> None:
        raw = _make_image_bytes(fmt="PNG", size=(80, 80))
        stored = self.vault.store_original(
            raw, case_uuid=self.case_id, person_uuid=self.person_id
        )
        # Nested subfolder inside research_derivatives/
        nested = (
            self.vault.config.research_derivatives_dir
            / self.case_id
            / self.person_id
            / "age_prog"
        )
        nested.mkdir(parents=True, exist_ok=True)
        nested_file = nested / "synthetic.png"
        nested_file.write_bytes(raw)

        # Leftover .tmp_* file inside originals/
        tmp_leftover = stored.original_path.parent / ".tmp_aborted"
        tmp_leftover.write_bytes(b"partial")

        with self.assertRaises(ErasureIncompleteError) as ctx:
            self.vault.erase_image(
                self.case_id,
                self.person_id,
                stored.image_uuid,
                actor_id=self.actor,
                reason=self.reason,
                journal_id=generate_uuid4(),
            )
        unresolved = ctx.exception.receipt.unresolved_files
        self.assertTrue(any("age_prog/synthetic.png" in p for p in unresolved))
        self.assertTrue(any(".tmp_aborted" in p for p in unresolved))

    def test_07_retry_preserves_journal_and_rejects_wrong_owner(self) -> None:
        raw = _make_image_bytes(fmt="PNG", size=(80, 80))
        stored = self.vault.store_original(
            raw, case_uuid=self.case_id, person_uuid=self.person_id
        )
        j_id = generate_uuid4()

        first = self.vault.erase_image(
            self.case_id,
            self.person_id,
            stored.image_uuid,
            actor_id=self.actor,
            reason=self.reason,
            journal_id=j_id,
        )
        self.assertEqual(len(first.deleted_files), 2)
        self.assertEqual(first.attempt_count, 1)

        # Retry with the SAME journal_id must NOT wipe deleted_files to 0.
        retried = self.vault.erase_image(
            self.case_id,
            self.person_id,
            stored.image_uuid,
            actor_id=self.actor,
            reason="Retry verification",
            journal_id=j_id,
        )
        self.assertEqual(len(retried.deleted_files), 2)
        self.assertEqual(retried.attempt_count, 2)

        # Reusing that journal_id for a different image must fail.
        with self.assertRaises(ValidationError):
            self.vault.erase_image(
                self.case_id,
                self.person_id,
                generate_uuid4(),
                actor_id=self.actor,
                reason="Wrong image",
                journal_id=j_id,
            )

        # Blank actor_id or reason must be rejected.
        with self.assertRaises(ValidationError):
            self.vault.erase_image(
                self.case_id,
                self.person_id,
                stored.image_uuid,
                actor_id="   ",
                reason="Valid reason",
                journal_id=generate_uuid4(),
            )
        with self.assertRaises(ValidationError):
            self.vault.erase_image(
                self.case_id,
                self.person_id,
                stored.image_uuid,
                actor_id=self.actor,
                reason="",
                journal_id=generate_uuid4(),
            )

    def test_07b_interrupted_erasure_retry_recovers_deleted_and_hashes(self) -> None:
        # Test both erase_image and erase_person when interrupted right after unlink.
        for mode in ("image", "person"):
            raw = _make_image_bytes(fmt="PNG", size=(80, 80))
            stored = self.vault.store_original(
                raw, case_uuid=self.case_id, person_uuid=self.person_id
            )
            j_id = generate_uuid4()
            journal_path = self.vault.config.erasure_journal_dir / f"{j_id}.json"
            real_write_json = __import__(
                "photo_vault.vault", fromlist=["write_json_overwrite"]
            ).write_json_overwrite

            calls = {"n": 0}

            def crash_after_pending(path: Path, payload: dict) -> None:
                calls["n"] += 1
                if calls["n"] == 2:
                    raise RuntimeError("Simulated crash right after deleting files")
                real_write_json(path, payload)

            with patch("photo_vault.vault.write_json_overwrite", side_effect=crash_after_pending):
                with self.assertRaises(RuntimeError):
                    if mode == "image":
                        self.vault.erase_image(
                            self.case_id,
                            self.person_id,
                            stored.image_uuid,
                            actor_id=self.actor,
                            reason="Interrupted test",
                            journal_id=j_id,
                        )
                    else:
                        self.vault.erase_person(
                            self.case_id,
                            self.person_id,
                            actor_id=self.actor,
                            reason="Interrupted test",
                            journal_id=j_id,
                        )

            # Files are gone, journal is still pending with planned_hashes saved.
            self.assertFalse(stored.original_path.exists())
            self.assertFalse(stored.working_path.exists())
            pending = json.loads(journal_path.read_text(encoding="utf-8"))
            self.assertEqual(pending["status"], "pending")
            self.assertEqual(len(pending["planned_hashes"]), 2)

            # Retry with the same journal_id must recover both deleted files and both hashes.
            if mode == "image":
                receipt = self.vault.erase_image(
                    self.case_id,
                    self.person_id,
                    stored.image_uuid,
                    actor_id=self.actor,
                    reason="Retry after crash",
                    journal_id=j_id,
                )
            else:
                receipt = self.vault.erase_person(
                    self.case_id,
                    self.person_id,
                    actor_id=self.actor,
                    reason="Retry after crash",
                    journal_id=j_id,
                )

            self.assertEqual(receipt.status, "completed")
            self.assertEqual(len(receipt.deleted_files), 2)
            self.assertIn(stored.raw_sha256_hash, receipt.sha256_before_erase)
            self.assertIn(stored.working_sha256_hash, receipt.sha256_before_erase)

    def test_08_moved_derivative_and_missing_parent_rejected(self) -> None:
        raw = _make_image_bytes(fmt="PNG", size=(120, 120))
        stored = self.vault.store_original(
            raw, case_uuid=self.case_id, person_uuid=self.person_id
        )
        with patch("photo_vault.vault.enhance_working_image", side_effect=_fake_cv_enhance):
            deriv = self.vault.create_derivative(
                case_uuid=self.case_id,
                person_uuid=self.person_id,
                parent_image_uuid=stored.image_uuid,
                parent_raw_sha256=stored.raw_sha256_hash,
                parent_working_sha256=stored.working_sha256_hash,
                operation="CLAHE",
                hmac_key=self.hmac_key,
                hmac_key_id=self.hmac_key_id,
            )
        self.assertTrue(
            self.vault.verify_derivative_binding(
                self.case_id,
                self.person_id,
                deriv.derivative_uuid,
                self.hmac_key,
                self.hmac_key_id,
            )
        )

        other_person = generate_uuid4()
        moved_dir = self.vault.config.derivatives_dir / self.case_id / other_person
        moved_dir.mkdir(parents=True, exist_ok=True)
        (moved_dir / deriv.storage_path.name).write_bytes(deriv.storage_path.read_bytes())
        (moved_dir / deriv.sidecar_path.name).write_bytes(deriv.sidecar_path.read_bytes())
        self.assertFalse(
            self.vault.verify_derivative_binding(
                self.case_id,
                other_person,
                deriv.derivative_uuid,
                self.hmac_key,
                self.hmac_key_id,
            )
        )

        set_writable(stored.original_path)
        stored.original_path.unlink()
        self.assertFalse(
            self.vault.verify_derivative_binding(
                self.case_id,
                self.person_id,
                deriv.derivative_uuid,
                self.hmac_key,
                self.hmac_key_id,
            )
        )

    def test_09_only_allowlisted_operations_and_no_fake_clahe_fallback(self) -> None:
        raw = _make_image_bytes(fmt="PNG", size=(160, 120))
        stored = self.vault.store_original(
            raw, case_uuid=self.case_id, person_uuid=self.person_id
        )
        with self.assertRaises(ValidationError):
            self.vault.create_derivative(
                case_uuid=self.case_id,
                person_uuid=self.person_id,
                parent_image_uuid=stored.image_uuid,
                parent_raw_sha256=stored.raw_sha256_hash,
                parent_working_sha256=stored.working_sha256_hash,
                operation="ARBITRARY_CUSTOM_OP",
                hmac_key=self.hmac_key,
                hmac_key_id=self.hmac_key_id,
            )

        # Ensure enhance_working_image refuses to fake CLAHE/DENOISE if OpenCV is missing.
        with patch.dict("sys.modules", {"cv2": None}):
            with self.assertRaises(ValidationError):
                enhance_working_image(stored.working_path.read_bytes(), "CLAHE")
            with self.assertRaises(ValidationError):
                enhance_working_image(stored.working_path.read_bytes(), "DENOISE")

        with patch("photo_vault.vault.enhance_working_image", side_effect=_fake_cv_enhance):
            deriv = self.vault.create_derivative(
                case_uuid=self.case_id,
                person_uuid=self.person_id,
                parent_image_uuid=stored.image_uuid,
                parent_raw_sha256=stored.raw_sha256_hash,
                parent_working_sha256=stored.working_sha256_hash,
                operation="CLAHE",
                hmac_key=self.hmac_key,
                hmac_key_id=self.hmac_key_id,
            )
        self.assertEqual(deriv.watermark_text, "DERIVATIVE (CLAHE) - NOT ORIGINAL")

    def test_10_sidecar_write_failure_cleans_up_image(self) -> None:
        raw = _make_image_bytes(fmt="PNG", size=(100, 100))
        stored = self.vault.store_original(
            raw, case_uuid=self.case_id, person_uuid=self.person_id
        )
        d_id = generate_uuid4()
        real_write = __import__(
            "photo_vault.vault", fromlist=["write_bytes_no_overwrite_readonly"]
        ).write_bytes_no_overwrite_readonly

        call_count = {"n": 0}

        def fail_second(path: Path, data: bytes) -> None:
            call_count["n"] += 1
            if call_count["n"] == 2:
                raise OSError("Simulated sidecar disk failure")
            real_write(path, data)

        with patch("photo_vault.vault.enhance_working_image", side_effect=_fake_cv_enhance):
            with patch("photo_vault.vault.write_bytes_no_overwrite_readonly", side_effect=fail_second):
                with self.assertRaises(OSError):
                    self.vault.create_derivative(
                        case_uuid=self.case_id,
                        person_uuid=self.person_id,
                        parent_image_uuid=stored.image_uuid,
                        parent_raw_sha256=stored.raw_sha256_hash,
                        parent_working_sha256=stored.working_sha256_hash,
                        operation="CLAHE",
                        hmac_key=self.hmac_key,
                        hmac_key_id=self.hmac_key_id,
                        derivative_uuid=d_id,
                    )

        deriv_img = self.vault.config.derivatives_dir / self.case_id / self.person_id / f"{d_id}.png"
        self.assertFalse(deriv_img.exists())

    def test_11_permissions_strict_owner_readonly(self) -> None:
        raw = _make_image_bytes(fmt="PNG", size=(64, 64))
        stored = self.vault.store_original(
            raw, case_uuid=self.case_id, person_uuid=self.person_id
        )
        mode = os.stat(stored.original_path).st_mode
        self.assertEqual(mode & stat.S_IWUSR, 0)
        if os.name == "posix":
            self.assertEqual(stat.S_IMODE(mode), 0o400)
            self.assertEqual(stat.S_IMODE(os.stat(stored.original_path.parent).st_mode), 0o700)

    def test_12_read_original_verified_single_read(self) -> None:
        raw = _make_image_bytes(fmt="PNG", size=(64, 64))
        stored = self.vault.store_original(
            raw, case_uuid=self.case_id, person_uuid=self.person_id
        )
        real_read = Path.read_bytes
        reads = {"count": 0}

        def counted_read(self_path: Path) -> bytes:
            reads["count"] += 1
            return real_read(self_path)

        with patch.object(Path, "read_bytes", counted_read):
            data = self.vault.read_original_verified(
                self.case_id, self.person_id, stored.image_uuid, stored.raw_sha256_hash
            )
        self.assertEqual(reads["count"], 1)
        self.assertEqual(data, raw)

    def test_13_global_max_image_pixels_unchanged(self) -> None:
        before = Image.MAX_IMAGE_PIXELS
        PhotoVault(
            VaultConfig(
                vault_root=self.vault_root / "other_vault",
                max_image_pixels=123_456,
                use_worker_process=False,
            )
        )
        self.assertEqual(Image.MAX_IMAGE_PIXELS, before)

    def test_14_domain_errors_no_raw_crashes(self) -> None:
        raw = _make_image_bytes(fmt="PNG", size=(64, 64))
        stored = self.vault.store_original(
            raw, case_uuid=self.case_id, person_uuid=self.person_id
        )
        with self.assertRaises(InvalidHashError):
            self.vault.verify_original_integrity(
                self.case_id, self.person_id, stored.image_uuid, "not-a-sha256"
            )
        with self.assertRaises(InvalidUUIDError):
            self.vault.store_original(raw, case_uuid="../bad", person_uuid=self.person_id)
        with self.assertRaises(OriginalAlreadyExistsError):
            self.vault.store_original(
                raw,
                case_uuid=self.case_id,
                person_uuid=self.person_id,
                image_uuid=stored.image_uuid,
            )

        with patch("photo_vault.vault.enhance_working_image", side_effect=_fake_cv_enhance):
            deriv = self.vault.create_derivative(
                case_uuid=self.case_id,
                person_uuid=self.person_id,
                parent_image_uuid=stored.image_uuid,
                parent_raw_sha256=stored.raw_sha256_hash,
                parent_working_sha256=stored.working_sha256_hash,
                operation="CLAHE",
                hmac_key=self.hmac_key,
                hmac_key_id=self.hmac_key_id,
            )
        set_writable(deriv.sidecar_path)
        deriv.sidecar_path.write_text("{broken", encoding="utf-8")
        with self.assertRaises(CorruptSidecarError):
            self.vault.verify_derivative_binding(
                self.case_id,
                self.person_id,
                deriv.derivative_uuid,
                self.hmac_key,
                self.hmac_key_id,
            )

    def test_15_hmac_key_32_bytes_and_signed_timestamp(self) -> None:
        with self.assertRaises(ValidationError):
            validate_hmac_key(b"short", "k1")
        with self.assertRaises(ValidationError):
            validate_hmac_key(secrets.token_bytes(32), "  ")

        raw = _make_image_bytes(fmt="PNG", size=(100, 100))
        stored = self.vault.store_original(
            raw, case_uuid=self.case_id, person_uuid=self.person_id
        )
        with patch("photo_vault.vault.enhance_working_image", side_effect=_fake_cv_enhance):
            deriv = self.vault.create_derivative(
                case_uuid=self.case_id,
                person_uuid=self.person_id,
                parent_image_uuid=stored.image_uuid,
                parent_raw_sha256=stored.raw_sha256_hash,
                parent_working_sha256=stored.working_sha256_hash,
                operation="CLAHE",
                hmac_key=self.hmac_key,
                hmac_key_id=self.hmac_key_id,
            )
        meta = json.loads(deriv.sidecar_path.read_text(encoding="utf-8"))
        meta["created_at_utc"] = "1999-01-01T00:00:00+00:00"
        set_writable(deriv.sidecar_path)
        deriv.sidecar_path.write_text(json.dumps(meta), encoding="utf-8")
        self.assertFalse(
            self.vault.verify_derivative_binding(
                self.case_id,
                self.person_id,
                deriv.derivative_uuid,
                self.hmac_key,
                self.hmac_key_id,
            )
        )

    def test_16_worker_process_decoding_end_to_end(self) -> None:
        with PhotoVault(
            VaultConfig(
                vault_root=self.vault_root / "worker_vault",
                use_worker_process=True,
                worker_timeout_seconds=60.0,
                worker_memory_limit_mb=2048,
            )
        ) as worker_vault:
            raw = _make_image_bytes(fmt="JPEG", size=(100, 80))
            stored = worker_vault.store_original(
                raw, case_uuid=self.case_id, person_uuid=self.person_id
            )
            self.assertEqual(stored.original_path.read_bytes(), raw)
            self.assertTrue(stored.working_path.is_file())

    def test_17_hung_worker_rebuilds_pool(self) -> None:
        with PhotoVault(
            VaultConfig(
                vault_root=self.vault_root / "hung_vault",
                use_worker_process=True,
                worker_timeout_seconds=10.0,
                worker_memory_limit_mb=2048,
            )
        ) as worker_vault:
            pool = worker_vault._worker_pool
            assert pool is not None

            # Force a timeout on the first call, then ensure pool generation advances
            # and a normal upload succeeds right after rebuilding.
            with patch(
                "concurrent.futures._base.Future.result",
                side_effect=TimeoutError("simulated hang"),
            ):
                with self.assertRaises(WorkerExecutionError):
                    worker_vault.store_original(
                        _make_image_bytes(fmt="JPEG", size=(64, 64)),
                        case_uuid=self.case_id,
                        person_uuid=self.person_id,
                    )
            self.assertGreaterEqual(pool._generation, 1)

            stored = worker_vault.store_original(
                _make_image_bytes(fmt="JPEG", size=(80, 80)),
                case_uuid=self.case_id,
                person_uuid=self.person_id,
            )
            self.assertTrue(stored.original_path.is_file())

    def test_18_crashed_worker_rebuilds_pool(self) -> None:
        with PhotoVault(
            VaultConfig(
                vault_root=self.vault_root / "crash_vault",
                use_worker_process=True,
                worker_timeout_seconds=60.0,
                worker_memory_limit_mb=2048,
            )
        ) as worker_vault:
            pool = worker_vault._worker_pool
            assert pool is not None

            with patch(
                "concurrent.futures._base.Future.result",
                side_effect=BrokenProcessPool("simulated crash"),
            ):
                with self.assertRaises(WorkerExecutionError):
                    worker_vault.store_original(
                        _make_image_bytes(fmt="JPEG", size=(64, 64)),
                        case_uuid=self.case_id,
                        person_uuid=self.person_id,
                    )
            self.assertGreaterEqual(pool._generation, 1)

            stored = worker_vault.store_original(
                _make_image_bytes(fmt="JPEG", size=(80, 80)),
                case_uuid=self.case_id,
                person_uuid=self.person_id,
            )
            self.assertTrue(stored.original_path.is_file())

    def test_19_concurrent_uploads_shared_pool(self) -> None:
        with PhotoVault(
            VaultConfig(
                vault_root=self.vault_root / "concurrent_vault",
                use_worker_process=True,
                worker_timeout_seconds=60.0,
                worker_memory_limit_mb=2048,
            )
        ) as worker_vault:
            payloads = [
                _make_image_bytes(fmt="JPEG", size=(200, 160), color=(i * 20, 90, 140))
                for i in range(6)
            ]

            def upload(raw: bytes):
                return worker_vault.store_original(
                    raw, case_uuid=self.case_id, person_uuid=self.person_id
                )

            with ThreadPoolExecutor(max_workers=4) as threads:
                results = list(threads.map(upload, payloads))

            self.assertEqual(len(results), 6)
            self.assertEqual(len({r.image_uuid for r in results}), 6)
            for res in results:
                self.assertTrue(res.original_path.is_file())
                self.assertTrue(res.working_path.is_file())

    def test_20_many_concurrent_uploads_short_timeout(self) -> None:
        # 20 uploads queued against 2 workers with a short per-photo timeout:
        # timeout must start only once a worker slot is free, so all 20 succeed.
        with PhotoVault(
            VaultConfig(
                vault_root=self.vault_root / "queued_vault",
                use_worker_process=True,
                worker_timeout_seconds=5.0,
                worker_memory_limit_mb=2048,
            )
        ) as worker_vault:
            payloads = [
                _make_image_bytes(fmt="JPEG", size=(640, 480), color=((i * 12) % 255, 100, 150))
                for i in range(20)
            ]

            def upload(raw: bytes):
                return worker_vault.store_original(
                    raw, case_uuid=self.case_id, person_uuid=self.person_id
                )

            with ThreadPoolExecutor(max_workers=20) as threads:
                results = list(threads.map(upload, payloads))

            self.assertEqual(len(results), 20)
            self.assertEqual(len({r.image_uuid for r in results}), 20)
            for res in results:
                self.assertTrue(res.original_path.is_file())
                self.assertTrue(res.working_path.is_file())


if __name__ == "__main__":
    unittest.main()
