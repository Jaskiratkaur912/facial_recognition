from __future__ import annotations

import csv
import io
import json
import os
import stat
import tempfile
import unittest
import uuid
from pathlib import Path
from unittest import mock

import numpy as np
from PIL import Image

from audit_log.logger import AuditLogger
from audit_log.providers import StaticAuditSecretProvider
from ingest import (
    BatchImporter,
    BatchImportError,
    ImportConfig,
    export_errors_csv,
    format_summary,
)
from ingest.cli import main as cli_main
from photo_vault.exceptions import InvalidUUIDError
from photo_vault.models import VaultConfig
from photo_vault.security import generate_uuid4
from photo_vault.vault import PhotoVault


def _jpeg_bytes(color: tuple[int, int, int] = (10, 20, 30), size: tuple[int, int] = (64, 64)) -> bytes:
    img = Image.new("RGB", size, color=color)
    buf = io.BytesIO()
    img.save(buf, format="JPEG")
    return buf.getvalue()


def _png_bytes(color: tuple[int, int, int] = (80, 120, 160), size: tuple[int, int] = (64, 64)) -> bytes:
    img = Image.new("RGB", size, color=color)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def _textured_image_bytes(
    *,
    seed: int = 1,
    size: tuple[int, int] = (128, 128),
    fmt: str = "JPEG",
    quality: int = 92,
) -> bytes:
    rng = np.random.default_rng(seed)
    # Smooth gradient + seeded block pattern so dHash stays stable across resize/recompress.
    y = np.linspace(0, 255, size[1], dtype=np.float32)[:, None]
    x = np.linspace(0, 255, size[0], dtype=np.float32)[None, :]
    blocks = rng.integers(0, 255, size=(8, 8), dtype=np.uint8)
    blocks_img = Image.fromarray(blocks, mode="L").resize(size, Image.Resampling.NEAREST)
    base = np.asarray(blocks_img, dtype=np.float32) * 0.7 + ((x + y) * 0.15)
    rgb = np.stack(
        [
            np.clip(base, 0, 255),
            np.clip(base * 0.85 + 20, 0, 255),
            np.clip(base * 0.65 + x * 0.25, 0, 255),
        ],
        axis=-1,
    ).astype(np.uint8)
    img = Image.fromarray(rgb, mode="RGB")
    buf = io.BytesIO()
    save_kwargs = {"format": fmt}
    if fmt == "JPEG":
        save_kwargs["quality"] = quality
    img.save(buf, **save_kwargs)
    return buf.getvalue()


def _resized_recompressed_copy(raw_bytes: bytes, new_size: tuple[int, int] = (96, 96)) -> bytes:
    with Image.open(io.BytesIO(raw_bytes)) as img:
        resized = img.resize(new_size, Image.Resampling.LANCZOS)
        buf = io.BytesIO()
        resized.save(buf, format="JPEG", quality=70)
        return buf.getvalue()


class TestBatchImporter(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.vault = PhotoVault(
            VaultConfig(vault_root=self.root / "vault", use_worker_process=False)
        )
        self.audit = AuditLogger(
            self.root / "audit" / "events.hmac.log",
            StaticAuditSecretProvider("audit-v1", os.urandom(32)),
        )
        self.case_uuid = generate_uuid4()
        self._persons: dict[str, str] = {}

    def tearDown(self) -> None:
        self.vault.close()
        for p in self.root.rglob("*"):
            if p.is_file():
                try:
                    os.chmod(p, stat.S_IRUSR | stat.S_IWUSR)
                except OSError:
                    pass
        self._tmp.cleanup()

    def _resolve_person(self, _case: str, label: str) -> str:
        return self._persons.setdefault(label, generate_uuid4())

    def test_dedup_and_error_reporting(self) -> None:
        ds = self.root / "dataset" / "subj_1"
        ds.mkdir(parents=True)
        raw = _jpeg_bytes()
        (ds / "a.jpg").write_bytes(raw)
        (ds / "a_dup.jpg").write_bytes(raw)
        (ds / "bad.jpg").write_bytes(b"not-an-image")

        report_path = self.root / "report.json"
        importer = BatchImporter(
            vault=self.vault,
            audit_logger=self.audit,
            person_resolver=lambda _c, _label: str(uuid.uuid4()),
            config=ImportConfig(report_path=report_path),
        )
        summary = importer.import_directory(
            self.root / "dataset",
            case_uuid=self.case_uuid,
            actor_id="op-1",
            role="Operator",
            session_id="sess-1",
        )
        self.assertEqual(summary["status"], "COMPLETED_WITH_ERRORS")
        self.assertEqual(summary["total_files"], 3)
        self.assertEqual(summary["ingested"], 1)
        self.assertEqual(summary["skipped_duplicates"], 1)
        self.assertEqual(len(summary["errors"]), 1)
        self.assertEqual(summary["errors"][0]["stage"], "vault")
        self.assertTrue(report_path.is_file())
        self.assertTrue(self.audit.verify_chain().is_valid)

    def test_multi_directory_cross_root_dedup_and_basename_collision(self) -> None:
        root_a = self.root / "src_a" / "batch"
        root_b = self.root / "src_b" / "batch"
        (root_a / "person_1" / "nested").mkdir(parents=True)
        (root_b / "person_2").mkdir(parents=True)
        (root_b / "empty_person").mkdir(parents=True)

        img1 = _jpeg_bytes((10, 20, 30))
        img2 = _png_bytes((200, 100, 50))
        (root_a / "person_1" / "front.JPG").write_bytes(img1)
        (root_a / "person_1" / "notes.txt").write_text("ignore me", encoding="utf-8")
        (root_a / "person_1" / "nested" / "side.PNG").write_bytes(img2)
        (root_b / "person_2" / "dup_of_front.jpg").write_bytes(img1)
        (root_a / "stray_top_level.txt").write_text("top level", encoding="utf-8")

        resolved_labels: list[str] = []

        def resolver(_c: str, label: str) -> str:
            resolved_labels.append(label)
            return self._resolve_person(_c, label)

        importer = BatchImporter(
            vault=self.vault,
            audit_logger=self.audit,
            person_resolver=resolver,
        )
        summary = importer.import_directories(
            [root_a, root_b],
            case_uuid=self.case_uuid,
            actor_id="admin-1",
            role="Administrator",
            session_id="sess-multi",
        )
        self.assertEqual(summary["status"], "SUCCESS")
        self.assertEqual(summary["folders_scanned"], 3)
        self.assertEqual(summary["total_files"], 3)
        self.assertEqual(summary["ingested"], 2)
        self.assertEqual(summary["skipped_duplicates"], 1)
        self.assertEqual(summary["ignored_files"], 2)
        # Empty folder and duplicate-only folder must not resolve new person UUIDs!
        self.assertEqual(resolved_labels, ["person_1"])

    def test_cross_run_dedup_from_checkpoint_and_retry_errors(self) -> None:
        ds = self.root / "dataset" / "subject_alpha"
        ds.mkdir(parents=True)
        raw = _jpeg_bytes((33, 66, 99))
        (ds / "orig.jpg").write_bytes(raw)
        flaky_path = ds / "flaky.jpg"
        flaky_path.write_bytes(b"broken")

        ckpt = self.root / "state" / "ckpt.json"
        importer = BatchImporter(
            vault=self.vault,
            audit_logger=self.audit,
            person_resolver=self._resolve_person,
            config=ImportConfig(checkpoint_path=ckpt, checkpoint_flush_interval=10),
        )
        first = importer.import_directory(
            self.root / "dataset",
            case_uuid=self.case_uuid,
            actor_id="op-1",
            role="Operator",
            session_id="sess-1",
        )
        self.assertEqual(first["ingested"], 1)
        self.assertEqual(len(first["errors"]), 1)
        self.assertTrue(ckpt.is_file())

        # Fix flaky file and add a copy of orig.jpg in a brand-new folder; run with a NEW importer instance.
        flaky_path.write_bytes(_jpeg_bytes((99, 66, 33)))
        ds2 = self.root / "dataset" / "subject_beta"
        ds2.mkdir(parents=True)
        (ds2 / "reused_photo.jpg").write_bytes(raw)

        importer2 = BatchImporter(
            vault=self.vault,
            audit_logger=self.audit,
            person_resolver=self._resolve_person,
            config=ImportConfig(checkpoint_path=ckpt, retry_errors=True),
        )
        second = importer2.import_directory(
            self.root / "dataset",
            case_uuid=self.case_uuid,
            actor_id="op-1",
            role="Operator",
            session_id="sess-2",
        )
        self.assertEqual(second["resumed_from_checkpoint"], 1)
        self.assertEqual(second["ingested"], 1)
        self.assertEqual(second["skipped_duplicates"], 1)
        self.assertEqual(len(second["errors"]), 0)
        self.assertEqual(second["status"], "SUCCESS")

    def test_empty_and_oversized_files_rejected_before_reading(self) -> None:
        vault = PhotoVault(
            VaultConfig(
                vault_root=self.root / "small_vault",
                max_upload_bytes=1024,
                use_worker_process=False,
            )
        )
        try:
            ds = self.root / "dataset" / "p1"
            ds.mkdir(parents=True)
            (ds / "empty.jpg").write_bytes(b"")
            (ds / "huge.jpg").write_bytes(b"x" * 2048)
            importer = BatchImporter(
                vault=vault,
                audit_logger=self.audit,
                person_resolver=self._resolve_person,
            )
            summary = importer.import_directory(
                self.root / "dataset",
                case_uuid=self.case_uuid,
                actor_id="op-1",
                role="Operator",
                session_id="sess-size",
            )
            self.assertEqual(summary["ingested"], 0)
            codes = {e["code"] for e in summary["errors"]}
            self.assertEqual(codes, {"EmptyFile", "FileTooLarge"})
        finally:
            vault.close()

    def test_rbac_denies_reviewer_and_logs_event(self) -> None:
        ds = self.root / "dataset"
        ds.mkdir()
        importer = BatchImporter(
            vault=self.vault,
            audit_logger=self.audit,
            person_resolver=self._resolve_person,
        )
        with self.assertRaises(PermissionError):
            importer.import_directory(
                ds,
                case_uuid=self.case_uuid,
                actor_id="rev-1",
                role="Reviewer",
                session_id="sess-rev",
            )
        entries = [
            json.loads(line)
            for line in self.audit.log_path.read_text(encoding="utf-8").splitlines()
        ]
        self.assertEqual(entries[-1]["action"], "BATCH_IMPORT_DENIED")
        self.assertEqual(entries[-1]["outcome"], "DENIED")
        self.assertTrue(self.audit.verify_chain().is_valid)

    def test_invalid_case_uuid_and_vault_output_path_guards(self) -> None:
        ds = self.root / "dataset"
        ds.mkdir()
        importer = BatchImporter(
            vault=self.vault,
            audit_logger=self.audit,
            person_resolver=self._resolve_person,
        )
        with self.assertRaises(InvalidUUIDError):
            importer.import_directory(
                ds,
                case_uuid="not-a-uuid",
                actor_id="op-1",
                role="Operator",
                session_id="s-1",
            )

        bad_cfg = ImportConfig(report_path=self.vault.config.originals_dir / "leak.json")
        bad_importer = BatchImporter(
            vault=self.vault,
            audit_logger=self.audit,
            person_resolver=self._resolve_person,
            config=bad_cfg,
        )
        with self.assertRaises(BatchImportError):
            bad_importer.import_directory(
                ds,
                case_uuid=self.case_uuid,
                actor_id="op-1",
                role="Operator",
                session_id="s-1",
            )

    def test_checkpoint_corrupt_and_case_mismatch(self) -> None:
        ds = self.root / "dataset"
        ds.mkdir()
        ckpt = self.root / "ckpt.json"
        ckpt.write_text("{corrupt json", encoding="utf-8")
        importer = BatchImporter(
            vault=self.vault,
            audit_logger=self.audit,
            person_resolver=self._resolve_person,
            config=ImportConfig(checkpoint_path=ckpt),
        )
        with self.assertRaises(BatchImportError):
            importer.import_directory(
                ds,
                case_uuid=self.case_uuid,
                actor_id="op-1",
                role="Operator",
                session_id="s-1",
            )

        ckpt.write_text(
            json.dumps({"case_uuid": generate_uuid4(), "processed": {}}),
            encoding="utf-8",
        )
        with self.assertRaises(BatchImportError):
            importer.import_directory(
                ds,
                case_uuid=self.case_uuid,
                actor_id="op-1",
                role="Operator",
                session_id="s-1",
            )

    def test_symlink_rejection(self) -> None:
        ds = self.root / "dataset" / "p1"
        ds.mkdir(parents=True)
        good_file = ds / "ok.jpg"
        good_file.write_bytes(_jpeg_bytes())
        evil_file = ds / "evil.jpg"
        evil_file.write_bytes(_jpeg_bytes((255, 0, 0)))

        real_check = __import__(
            "ingest.batch_importer", fromlist=["_is_symlink_or_reparse"]
        )._is_symlink_or_reparse

        def fake_symlink(path: Path) -> bool:
            if path.name == "evil.jpg":
                return True
            return real_check(path)

        importer = BatchImporter(
            vault=self.vault,
            audit_logger=self.audit,
            person_resolver=self._resolve_person,
        )
        with mock.patch("ingest.batch_importer._is_symlink_or_reparse", side_effect=fake_symlink):
            summary = importer.import_directory(
                self.root / "dataset",
                case_uuid=self.case_uuid,
                actor_id="op-1",
                role="Operator",
                session_id="sess-sym",
            )
        self.assertEqual(summary["ingested"], 1)
        self.assertEqual(summary["rejected_symlinks"], 1)
        self.assertEqual(summary["errors"][0]["code"], "SymlinkRejected")

    def test_resolver_failure_and_invalid_uuid_isolated_per_folder(self) -> None:
        ds_bad = self.root / "dataset" / "bad_folder"
        ds_invalid = self.root / "dataset" / "invalid_uuid_folder"
        ds_good = self.root / "dataset" / "good_folder"
        ds_bad.mkdir(parents=True)
        ds_invalid.mkdir(parents=True)
        ds_good.mkdir(parents=True)
        (ds_bad / "1.jpg").write_bytes(_jpeg_bytes((1, 2, 3)))
        (ds_invalid / "2.jpg").write_bytes(_jpeg_bytes((4, 5, 6)))
        (ds_good / "3.jpg").write_bytes(_jpeg_bytes((7, 8, 9)))

        def resolver(_c: str, label: str) -> str:
            if label == "bad_folder":
                raise RuntimeError("db unavailable")
            if label == "invalid_uuid_folder":
                return "not-a-valid-uuid"
            return self._resolve_person(_c, label)

        importer = BatchImporter(
            vault=self.vault,
            audit_logger=self.audit,
            person_resolver=resolver,
        )
        summary = importer.import_directory(
            self.root / "dataset",
            case_uuid=self.case_uuid,
            actor_id="op-1",
            role="Operator",
            session_id="sess-res",
        )
        self.assertEqual(summary["ingested"], 1)
        self.assertEqual(summary["folders_failed"], 2)
        codes = {e["code"] for e in summary["errors"]}
        self.assertEqual(codes, {"ResolverError", "InvalidPersonUUID"})

    def test_audit_log_is_pii_free(self) -> None:
        secret_name = "Rahul_Sharma_Confidential"
        ds = self.root / "dataset" / secret_name
        ds.mkdir(parents=True)
        (ds / "passport_photo_rahul.jpg").write_bytes(_jpeg_bytes())
        (ds / "corrupt_rahul.jpg").write_bytes(b"bad")

        importer = BatchImporter(
            vault=self.vault,
            audit_logger=self.audit,
            person_resolver=self._resolve_person,
        )
        importer.import_directory(
            self.root / "dataset",
            case_uuid=self.case_uuid,
            actor_id="op-1",
            role="Operator",
            session_id="sess-pii",
        )
        raw_log = self.audit.log_path.read_text(encoding="utf-8")
        self.assertNotIn(secret_name, raw_log)
        self.assertNotIn("passport_photo_rahul", raw_log)
        self.assertNotIn("corrupt_rahul", raw_log)
        self.assertTrue(self.audit.verify_chain().is_valid)

    def test_near_duplicate_flagging_does_not_skip(self) -> None:
        ds = self.root / "dataset" / "p1"
        ds.mkdir(parents=True)
        orig = _textured_image_bytes(seed=42)
        resized = _resized_recompressed_copy(orig, (96, 96))
        distinct = _textured_image_bytes(seed=999)
        (ds / "1_orig.jpg").write_bytes(orig)
        (ds / "2_resized.jpg").write_bytes(resized)
        (ds / "3_distinct.jpg").write_bytes(distinct)

        importer = BatchImporter(
            vault=self.vault,
            audit_logger=self.audit,
            person_resolver=self._resolve_person,
            config=ImportConfig(detect_near_duplicates=True, near_duplicate_hamming_threshold=6),
        )
        summary = importer.import_directory(
            self.root / "dataset",
            case_uuid=self.case_uuid,
            actor_id="op-1",
            role="Operator",
            session_id="sess-phash",
        )
        self.assertEqual(summary["ingested"], 3)
        self.assertEqual(summary["skipped_duplicates"], 0)
        self.assertEqual(len(summary["near_duplicates"]), 1)
        self.assertTrue(self.audit.verify_chain().is_valid)

    def test_dry_run_has_zero_side_effects_and_allows_real_run(self) -> None:
        ds = self.root / "dataset" / "p1"
        ds.mkdir(parents=True)
        raw = _jpeg_bytes((11, 22, 33))
        (ds / "1.jpg").write_bytes(raw)
        (ds / "1_dup.jpg").write_bytes(raw)
        (ds / "bad.jpg").write_bytes(b"not-a-real-image")

        ckpt = self.root / "ckpt.json"
        resolver_calls: list[str] = []

        def resolver(_c: str, label: str) -> str:
            resolver_calls.append(label)
            return self._resolve_person(_c, label)

        dry_importer = BatchImporter(
            vault=self.vault,
            audit_logger=self.audit,
            person_resolver=resolver,
            config=ImportConfig(checkpoint_path=ckpt, dry_run=True),
        )
        dry_summary = dry_importer.import_directory(
            self.root / "dataset",
            case_uuid=self.case_uuid,
            actor_id="op-1",
            role="Operator",
            session_id="sess-dry",
        )
        self.assertTrue(dry_summary["dry_run"])
        self.assertEqual(dry_summary["status"], "COMPLETED_WITH_ERRORS")
        self.assertEqual(dry_summary["ingested"], 1)
        self.assertEqual(dry_summary["skipped_duplicates"], 1)
        self.assertEqual(len(dry_summary["errors"]), 1)
        self.assertEqual(resolver_calls, [])
        self.assertFalse(ckpt.exists())
        self.assertEqual(list(self.vault.config.originals_dir.rglob("*.jpg")), [])

        # Same importer instance switched to real run must match dry-run exactly!
        dry_importer.config = ImportConfig(checkpoint_path=ckpt, dry_run=False)
        real_summary = dry_importer.import_directory(
            self.root / "dataset",
            case_uuid=self.case_uuid,
            actor_id="op-1",
            role="Operator",
            session_id="sess-real",
        )
        self.assertEqual(real_summary["ingested"], 1)
        self.assertEqual(real_summary["skipped_duplicates"], 1)
        self.assertEqual(len(real_summary["errors"]), 1)
        self.assertEqual(len(list(self.vault.config.originals_dir.rglob("*.jpg"))), 1)

    def test_csv_export_neutralizes_formula_injection(self) -> None:
        summary = {
            "errors": [
                {
                    "path": "=cmd|' /C calc'!A0",
                    "stage": "validation",
                    "code": "+BAD",
                    "person_label": "@SUM(A1)",
                    "reason": "-injected",
                }
            ]
        }
        csv_path = self.root / "errors.csv"
        export_errors_csv(summary, csv_path)
        with csv_path.open("r", encoding="utf-8", newline="") as handle:
            rows = list(csv.DictReader(handle))
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["path"], "'=cmd|' /C calc'!A0")
        self.assertEqual(rows[0]["code"], "'+BAD")
        self.assertEqual(rows[0]["person_label"], "'@SUM(A1)")
        self.assertEqual(rows[0]["reason"], "'-injected")

    def test_single_read_no_toctou_double_read(self) -> None:
        ds = self.root / "dataset" / "p1"
        ds.mkdir(parents=True)
        (ds / "one.jpg").write_bytes(_jpeg_bytes())

        importer = BatchImporter(
            vault=self.vault,
            audit_logger=self.audit,
            person_resolver=self._resolve_person,
        )
        with mock.patch.object(
            self.vault, "store_original_from_file", wraps=self.vault.store_original_from_file
        ) as spy_from_file, mock.patch.object(
            self.vault, "store_original", wraps=self.vault.store_original
        ) as spy_store:
            summary = importer.import_directory(
                self.root / "dataset",
                case_uuid=self.case_uuid,
                actor_id="op-1",
                role="Operator",
                session_id="sess-single-read",
            )
        self.assertEqual(summary["ingested"], 1)
        spy_from_file.assert_not_called()
        spy_store.assert_called_once()

    def test_concurrent_import_dedups_safely(self) -> None:
        ds = self.root / "dataset"
        dup_bytes = _jpeg_bytes((15, 25, 35))
        for i in range(6):
            sub = ds / f"subj_{i}"
            sub.mkdir(parents=True)
            (sub / "unique.jpg").write_bytes(_jpeg_bytes((10 * i + 20, 50, 90)))
            (sub / "shared_dup.jpg").write_bytes(dup_bytes)

        importer = BatchImporter(
            vault=self.vault,
            audit_logger=self.audit,
            person_resolver=self._resolve_person,
            config=ImportConfig(max_workers=2),
        )
        summary = importer.import_directory(
            ds,
            case_uuid=self.case_uuid,
            actor_id="op-1",
            role="Operator",
            session_id="sess-concurrent",
        )
        self.assertEqual(summary["total_files"], 12)
        self.assertEqual(summary["ingested"], 7)  # 6 unique + 1 copy of shared_dup
        self.assertEqual(summary["skipped_duplicates"], 5)
        self.assertEqual(len(summary["errors"]), 0)
        self.assertTrue(self.audit.verify_chain().is_valid)
        self.assertIn("Ingested                : 7", format_summary(summary))

    def test_cli_end_to_end_exit_codes(self) -> None:
        ds1 = self.root / "cli_ds1" / "alpha"
        ds2 = self.root / "cli_ds2" / "beta"
        ds1.mkdir(parents=True)
        ds2.mkdir(parents=True)
        raw = _jpeg_bytes((55, 66, 77))
        (ds1 / "a.jpg").write_bytes(raw)
        (ds2 / "a_copy.jpg").write_bytes(raw)
        (ds2 / "b.jpg").write_bytes(_jpeg_bytes((77, 66, 55)))

        env_var = "FFS_TEST_CLI_AUDIT_KEY"
        os.environ[env_var] = os.urandom(32).hex()
        try:
            person_map = self.root / "state" / "person_map.json"
            report = self.root / "reports" / "cli_report.json"
            errors_csv = self.root / "reports" / "cli_errors.csv"
            ckpt = self.root / "state" / "cli_ckpt.json"

            # Clean success -> exit code 0
            rc = cli_main(
                [
                    "--dataset",
                    str(self.root / "cli_ds1"),
                    str(self.root / "cli_ds2"),
                    "--vault-root",
                    str(self.root / "cli_vault"),
                    "--audit-log",
                    str(self.root / "cli_audit.hmac.log"),
                    "--audit-key-id",
                    "cli-v1",
                    "--audit-key-source",
                    "env",
                    "--audit-env-var",
                    env_var,
                    "--case-uuid",
                    self.case_uuid,
                    "--actor-id",
                    "admin-cli",
                    "--role",
                    "Administrator",
                    "--person-map",
                    str(person_map),
                    "--checkpoint",
                    str(ckpt),
                    "--report",
                    str(report),
                    "--errors-csv",
                    str(errors_csv),
                    "--no-worker-process",
                ]
            )
            self.assertEqual(rc, 0)
            data = json.loads(report.read_text(encoding="utf-8"))
            self.assertEqual(data["ingested"], 2)
            self.assertEqual(data["skipped_duplicates"], 1)
            self.assertTrue(person_map.is_file())
            self.assertTrue(errors_csv.is_file())

            # Add corrupt file -> exit code 2 (completed with errors)
            (ds2 / "bad.jpg").write_bytes(b"corrupt")
            rc_err = cli_main(
                [
                    "--dataset",
                    str(self.root / "cli_ds1"),
                    str(self.root / "cli_ds2"),
                    "--vault-root",
                    str(self.root / "cli_vault"),
                    "--audit-log",
                    str(self.root / "cli_audit.hmac.log"),
                    "--audit-key-id",
                    "cli-v1",
                    "--audit-key-source",
                    "env",
                    "--audit-env-var",
                    env_var,
                    "--case-uuid",
                    self.case_uuid,
                    "--actor-id",
                    "admin-cli",
                    "--role",
                    "Administrator",
                    "--person-map",
                    str(person_map),
                    "--checkpoint",
                    str(ckpt),
                    "--report",
                    str(report),
                    "--errors-csv",
                    str(errors_csv),
                    "--no-worker-process",
                ]
            )
            self.assertEqual(rc_err, 2)

            # Invalid UUID -> exit code 1
            rc_fatal = cli_main(
                [
                    "--dataset",
                    str(self.root / "cli_ds1"),
                    "--vault-root",
                    str(self.root / "cli_vault"),
                    "--audit-log",
                    str(self.root / "cli_audit.hmac.log"),
                    "--audit-key-id",
                    "cli-v1",
                    "--audit-key-source",
                    "env",
                    "--audit-env-var",
                    env_var,
                    "--case-uuid",
                    "bad-uuid",
                    "--actor-id",
                    "admin-cli",
                    "--role",
                    "Administrator",
                    "--no-worker-process",
                ]
            )
            self.assertEqual(rc_fatal, 1)
        finally:
            os.environ.pop(env_var, None)

    def test_worker_process_10_image_batch_under_sla(self) -> None:
        vault = PhotoVault(
            VaultConfig(vault_root=self.root / "proc_vault", use_worker_process=True)
        )
        try:
            ds = self.root / "proc_ds" / "subj_a"
            ds.mkdir(parents=True)
            for i in range(10):
                (ds / f"img_{i:02d}.jpg").write_bytes(
                    _textured_image_bytes(seed=100 + i, size=(640, 480))
                )
            importer = BatchImporter(
                vault=vault,
                audit_logger=self.audit,
                person_resolver=self._resolve_person,
                config=ImportConfig(max_workers=2),
            )
            summary = importer.import_directory(
                self.root / "proc_ds",
                case_uuid=self.case_uuid,
                actor_id="op-1",
                role="Operator",
                session_id="sess-perf",
            )
            self.assertEqual(summary["ingested"], 10)
            self.assertEqual(len(summary["errors"]), 0)
            self.assertLess(summary["duration_seconds"], 45.0)
            self.assertTrue(self.audit.verify_chain().is_valid)
        finally:
            vault.close()


if __name__ == "__main__":
    unittest.main()
