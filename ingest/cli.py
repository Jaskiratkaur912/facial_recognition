"""Command-line interface for the forensic Batch Importer (Role 6).

Example usage:
    python -m ingest.cli \\
        --dataset ./data/batch_1 ./data/batch_2 \\
        --vault-root ./forensic_vault \\
        --audit-log ./audit/events.hmac.log \\
        --audit-key-id audit-hmac-v1 \\
        --audit-key-source env \\
        --case-uuid 11111111-1111-4111-8111-111111111111 \\
        --actor-id admin-01 \\
        --role Administrator \\
        --person-map ./state/person_map.json \\
        --checkpoint ./state/import_ckpt.json \\
        --report ./reports/import_report.json \\
        --errors-csv ./reports/import_errors.csv

NOTE: Always guarded with `if __name__ == "__main__":` for multiprocessing spawn safety.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Optional, Sequence

from audit_log.logger import AuditLogger
from audit_log.providers import (
    AuditKeyError,
    EnvAuditSecretProvider,
    KeyringAuditSecretProvider,
)
from ingest.batch_importer import (
    ALLOWED_IMPORT_ROLES,
    BatchImporter,
    BatchImportError,
    ImportConfig,
    format_summary,
)
from photo_vault.exceptions import PhotoVaultError
from photo_vault.models import VaultConfig
from photo_vault.security import generate_uuid4, validate_uuid4, write_json_overwrite
from photo_vault.vault import PhotoVault


class PersistentPersonResolver:
    """Deterministic folder-label -> UUIDv4 mapper persisted outside the vault."""

    def __init__(self, map_path: Optional[Path] = None, *, read_only: bool = False) -> None:
        self.map_path = Path(map_path) if map_path else None
        self.read_only = read_only
        self._mapping: dict[str, dict[str, str]] = {}
        if self.map_path and self.map_path.exists():
            data = json.loads(self.map_path.read_text(encoding="utf-8"))
            if not isinstance(data, dict):
                raise BatchImportError(f"Person map file {self.map_path} must contain a JSON object.")
            self._mapping = {
                str(k): dict(v) for k, v in data.items() if isinstance(v, dict)
            }

    def resolve(self, case_uuid: str, person_label: str) -> str:
        case_map = self._mapping.setdefault(case_uuid, {})
        existing = case_map.get(person_label)
        if existing is not None:
            return validate_uuid4(existing, "person_uuid")
        new_uuid = generate_uuid4()
        case_map[person_label] = new_uuid
        if self.map_path and not self.read_only:
            write_json_overwrite(self.map_path, self._mapping)
        return new_uuid


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m ingest.cli",
        description="Load one or more folders of photos into PhotoVault with deduplication and audit logging.",
    )
    parser.add_argument(
        "--dataset",
        nargs="+",
        required=True,
        type=Path,
        help="One or more dataset root directories containing per-person subfolders.",
    )
    parser.add_argument("--vault-root", required=True, type=Path, help="Path to forensic PhotoVault root.")
    parser.add_argument("--audit-log", required=True, type=Path, help="Path to external HMAC audit log JSONL.")
    parser.add_argument("--audit-key-id", required=True, help="HMAC key identifier (e.g. audit-hmac-v1).")
    parser.add_argument(
        "--audit-key-source",
        choices=("keyring", "env"),
        default="keyring",
        help="Where to load the 32-byte audit HMAC key (never passed on CLI).",
    )
    parser.add_argument(
        "--keyring-service",
        default="forensic_face_system",
        help="OS Keyring service name when --audit-key-source=keyring.",
    )
    parser.add_argument(
        "--audit-env-var",
        default="FFS_AUDIT_HMAC_KEY_HEX",
        help="Env var name holding hex-encoded 32-byte HMAC key when --audit-key-source=env.",
    )
    parser.add_argument("--case-uuid", required=True, help="Canonical UUIDv4 of the target case.")
    parser.add_argument("--actor-id", required=True, help="Operator or Administrator user ID.")
    parser.add_argument(
        "--role",
        required=True,
        choices=sorted(ALLOWED_IMPORT_ROLES),
        help="RBAC role executing the import.",
    )
    parser.add_argument(
        "--session-id",
        default=None,
        help="Optional session UUID/identifier (auto-generated UUIDv4 if omitted).",
    )
    parser.add_argument(
        "--person-map",
        type=Path,
        default=None,
        help="Optional JSON file persisting case_uuid -> {folder_label: person_uuid}.",
    )
    parser.add_argument("--checkpoint", type=Path, default=None, help="Checkpoint JSON file path.")
    parser.add_argument("--report", type=Path, default=None, help="Summary JSON report output path.")
    parser.add_argument("--errors-csv", type=Path, default=None, help="CSV export path for errors.")
    parser.add_argument(
        "--checkpoint-interval",
        type=int,
        default=1,
        help="Flush checkpoint every N processed files (default: 1).",
    )
    parser.add_argument(
        "--max-workers",
        type=int,
        default=1,
        help="Concurrent threads feeding PhotoVault's shared worker pool (default: 1).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Scan, validate, and report duplicates/errors without mutating vault or checkpoint.",
    )
    parser.add_argument(
        "--retry-errors",
        action="store_true",
        help="Retry files previously recorded with status='error' in the checkpoint.",
    )
    parser.add_argument(
        "--detect-near-duplicates",
        action="store_true",
        help="Compute perceptual dHash on working PNGs to flag near-duplicates without skipping.",
    )
    parser.add_argument(
        "--no-worker-process",
        action="store_true",
        help="Disable PhotoVault's isolated ProcessPoolExecutor (for small local debugging only).",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    try:
        case_uuid = validate_uuid4(args.case_uuid, "case_uuid")
        session_id = args.session_id or generate_uuid4()

        if args.audit_key_source == "keyring":
            provider = KeyringAuditSecretProvider(args.keyring_service, args.audit_key_id)
        else:
            provider = EnvAuditSecretProvider(args.audit_key_id, env_var=args.audit_env_var)

        audit_logger = AuditLogger(args.audit_log, provider)
        resolver = PersistentPersonResolver(args.person_map, read_only=args.dry_run)
        import_config = ImportConfig(
            checkpoint_path=args.checkpoint,
            report_path=args.report,
            errors_csv_path=args.errors_csv,
            dry_run=args.dry_run,
            retry_errors=args.retry_errors,
            checkpoint_flush_interval=args.checkpoint_interval,
            max_workers=args.max_workers,
            detect_near_duplicates=args.detect_near_duplicates,
        )
        vault_config = VaultConfig(
            vault_root=args.vault_root,
            use_worker_process=not args.no_worker_process,
        )

        with PhotoVault(vault_config) as vault:
            importer = BatchImporter(
                vault=vault,
                audit_logger=audit_logger,
                person_resolver=resolver.resolve,
                config=import_config,
            )
            summary = importer.import_directories(
                args.dataset,
                case_uuid=case_uuid,
                actor_id=args.actor_id,
                role=args.role,
                session_id=session_id,
            )

        print(format_summary(summary))
        return 0 if summary["status"] == "SUCCESS" else 2

    except (
        AuditKeyError,
        BatchImportError,
        PhotoVaultError,
        FileNotFoundError,
        PermissionError,
        ValueError,
        OSError,
    ) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
