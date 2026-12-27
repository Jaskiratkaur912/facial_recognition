"""Hardened multi-folder forensic batch importer (Phase 1 — Role 6).

Implements Version 6.0 specification controls:
- Multi-folder recursive traversal without following symlinks or Windows junctions
- Strict path-containment verification against each dataset root
- RBAC enforcement (only Administrator and Operator may run imports)
- Pre-read file-size and empty-file checks (prevents OOM/DoS on oversized inputs)
- Single-read SHA-256 hashing before vault storage (eliminates TOCTOU double-reads)
- Cross-folder and cross-run exact SHA-256 deduplication (with thread-safe in-flight coordination)
- Optional FR-14 perceptual near-duplicate flagging (dHash on sanitised working PNG; never auto-skips)
- Crash-safe checkpointing with case-UUID binding, configurable flush interval, and retry-errors mode
- Optional concurrent feeding of PhotoVault's shared ProcessPoolExecutor
- Dry-run preview mode without vault or checkpoint mutation
- PII-free HMAC-chained audit logging and structured error taxonomy
- CSV error export with spreadsheet formula-injection neutralization
"""

from __future__ import annotations

import csv
import hashlib
import json
import os
import stat
import tempfile
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterable, Optional, Sequence, Set

from PIL import Image

from audit_log.logger import AuditLogger
from photo_vault.exceptions import PhotoVaultError, ValidationError
from photo_vault.models import StoredOriginal
from photo_vault.security import (
    FORMAT_TO_EXTENSION,
    sha256_bytes,
    validate_uuid4,
    write_json_overwrite,
)
from photo_vault.vault import PhotoVault

ALLOWED_IMPORT_ROLES: frozenset[str] = frozenset({"Administrator", "Operator"})
CHECKPOINT_SCHEMA_VERSION = 2
_FILE_ATTRIBUTE_REPARSE_POINT = 0x0400
_CSV_FORMULA_PREFIXES = ("=", "+", "-", "@", "\t", "\r")


class BatchImportError(RuntimeError):
    """Raised when batch import configuration or checkpoint state is invalid."""


@dataclass(frozen=True)
class ImportConfig:
    """Configuration options for :class:`BatchImporter`."""

    allowed_extensions: tuple[str, ...] = (".jpg", ".jpeg", ".mpo", ".png")
    checkpoint_path: Optional[Path] = None
    report_path: Optional[Path] = None
    errors_csv_path: Optional[Path] = None
    dry_run: bool = False
    retry_errors: bool = False
    checkpoint_flush_interval: int = 1
    max_workers: int = 1
    detect_near_duplicates: bool = False
    near_duplicate_hamming_threshold: int = 6

    def __post_init__(self) -> None:
        if self.checkpoint_flush_interval < 1:
            raise BatchImportError("checkpoint_flush_interval must be >= 1.")
        if self.max_workers < 1:
            raise BatchImportError("max_workers must be >= 1.")
        if self.near_duplicate_hamming_threshold < 0 or self.near_duplicate_hamming_threshold > 64:
            raise BatchImportError("near_duplicate_hamming_threshold must be between 0 and 64.")


@dataclass(frozen=True)
class _CandidateTask:
    root: Path
    root_prefix: str
    person_label: str
    file_path: Path
    rel_key: str


class _InFlightHashTracker:
    """Prevents concurrent threads from ingesting identical bytes twice.

    If the owning thread succeeds, waiters observe the stored image_uuid and skip
    as duplicates. If the owning thread fails, a waiter is allowed to attempt
    ingestion itself so transient errors do not drop a valid duplicate copy.
    """

    def __init__(self) -> None:
        self._cond = threading.Condition()
        self._in_flight: dict[str, str] = {}

    def acquire_or_wait(
        self,
        raw_hash: str,
        seen_hashes: Set[str],
        hash_to_image: dict[str, str],
    ) -> tuple[bool, Optional[str]]:
        """Return (is_duplicate, existing_image_uuid).

        When is_duplicate is False, the caller owns raw_hash and MUST call release().
        """
        with self._cond:
            while True:
                if raw_hash in seen_hashes:
                    return True, hash_to_image.get(raw_hash)
                if raw_hash not in self._in_flight:
                    self._in_flight[raw_hash] = "pending"
                    return False, None
                self._cond.wait()

    def release(
        self,
        raw_hash: str,
        *,
        succeeded: bool,
        image_uuid: Optional[str],
        seen_hashes: Set[str],
        hash_to_image: dict[str, str],
    ) -> None:
        with self._cond:
            self._in_flight.pop(raw_hash, None)
            if succeeded:
                seen_hashes.add(raw_hash)
                if image_uuid:
                    hash_to_image[raw_hash] = image_uuid
            self._cond.notify_all()


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _is_symlink_or_reparse(path: Path) -> bool:
    """Return True if path is a symlink or a Windows NTFS reparse point/junction."""
    try:
        if path.is_symlink():
            return True
        st = os.lstat(path)
        if stat.S_ISLNK(st.st_mode):
            return True
        attrs = getattr(st, "st_file_attributes", 0)
        if attrs & _FILE_ATTRIBUTE_REPARSE_POINT:
            return True
    except OSError:
        return False
    return False


def _is_within_root(path: Path, resolved_root: Path) -> bool:
    try:
        return path.resolve().is_relative_to(resolved_root)
    except (OSError, ValueError):
        return False


def _sanitize_csv_cell(value: object) -> str:
    text = str(value)
    if text and text[0] in _CSV_FORMULA_PREFIXES:
        return "'" + text
    return text


def compute_dhash_hex(image_path: Path, hash_size: int = 8) -> str:
    """Compute a 64-bit difference hash (hex) for perceptual near-duplicate flagging.

    Intended to run on sanitised working PNGs already validated by PhotoVault.
    """
    with Image.open(image_path) as img:
        gray = img.convert("L").resize((hash_size + 1, hash_size), Image.Resampling.LANCZOS)
        pixels = list(gray.get_flattened_data())
    stride = hash_size + 1
    bits = 0
    for row in range(hash_size):
        offset = row * stride
        for col in range(hash_size):
            bits = (bits << 1) | (1 if pixels[offset + col] > pixels[offset + col + 1] else 0)
    hex_len = (hash_size * hash_size) // 4
    return f"{bits:0{hex_len}x}"


def _hamming_distance_hex(hex_a: str, hex_b: str) -> int:
    return (int(hex_a, 16) ^ int(hex_b, 16)).bit_count()


def export_errors_csv(summary: dict[str, object], csv_path: Path) -> Path:
    """Atomically write batch import errors to CSV with formula-injection protection."""
    target = Path(csv_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    errors = summary.get("errors", [])
    fieldnames = ["path", "stage", "code", "person_label", "reason"]

    fd, tmp_name = tempfile.mkstemp(prefix=".tmp_", dir=str(target.parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fieldnames)
            writer.writeheader()
            if isinstance(errors, list):
                for err in errors:
                    if not isinstance(err, dict):
                        continue
                    writer.writerow(
                        {col: _sanitize_csv_cell(err.get(col, "")) for col in fieldnames}
                    )
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, target)
    except Exception:
        try:
            if tmp_path.exists():
                tmp_path.unlink()
        except OSError:
            pass
        raise
    return target


def format_summary(summary: dict[str, object]) -> str:
    """Render a concise human-readable summary of a batch import run."""
    errors = summary.get("errors", [])
    near_dups = summary.get("near_duplicates", [])
    error_count = len(errors) if isinstance(errors, list) else 0
    near_dup_count = len(near_dups) if isinstance(near_dups, list) else 0
    lines = [
        f"Batch Import Status     : {summary.get('status', 'UNKNOWN')}",
        f"Case UUID               : {summary.get('case_uuid', '')}",
        f"Dry Run                 : {summary.get('dry_run', False)}",
        f"Folders Scanned         : {summary.get('folders_scanned', 0)}",
        f"Folders Failed          : {summary.get('folders_failed', 0)}",
        f"Total Candidate Files   : {summary.get('total_files', 0)}",
        f"Ingested                : {summary.get('ingested', 0)}",
        f"Skipped Duplicates      : {summary.get('skipped_duplicates', 0)}",
        f"Resumed From Checkpoint : {summary.get('resumed_from_checkpoint', 0)}",
        f"Ignored Non-Image Files : {summary.get('ignored_files', 0)}",
        f"Rejected Symlinks       : {summary.get('rejected_symlinks', 0)}",
        f"Near-Duplicate Flags    : {near_dup_count}",
        f"Errors                  : {error_count}",
        f"Duration (s)            : {summary.get('duration_seconds', 0.0)}",
    ]
    return "\n".join(lines)


class BatchImporter:
    """Walks one or more dataset trees and routes every valid photo through PhotoVault."""

    def __init__(
        self,
        vault: PhotoVault,
        audit_logger: AuditLogger,
        person_resolver: Callable[[str, str], str],
        existing_raw_hashes: Optional[Set[str]] = None,
        config: Optional[ImportConfig] = None,
    ) -> None:
        self.vault = vault
        self.audit = audit_logger
        self.person_resolver = person_resolver
        self.config = config or ImportConfig()
        self.seen_hashes: Set[str] = (
            {h.lower() for h in existing_raw_hashes} if existing_raw_hashes else set()
        )
        self._hash_to_image_uuid: dict[str, str] = {}
        self._dhash_index: list[tuple[str, str, str]] = []  # (image_uuid, person_uuid, dhash_hex)
        self._state_lock = threading.Lock()
        self._resolver_lock = threading.Lock()

    def _validate_external_output_path(self, path: Optional[Path], label: str) -> None:
        if path is None:
            return
        resolved = Path(path).resolve()
        for protected in (
            self.vault.config.originals_dir,
            self.vault.config.working_dir,
            self.vault.config.derivatives_dir,
            self.vault.config.research_derivatives_dir,
            self.vault.config.erasure_journal_dir,
        ):
            if resolved.is_relative_to(protected.resolve()):
                raise BatchImportError(
                    f"{label} ({resolved}) must not reside inside forensic vault directory {protected}."
                )

    def _validate_auth(
        self,
        *,
        case_uuid: str,
        actor_id: str,
        role: str,
        session_id: str,
    ) -> tuple[str, str, str, str]:
        c_id = validate_uuid4(case_uuid, "case_uuid")
        clean_actor = actor_id.strip()
        clean_role = role.strip()
        clean_session = session_id.strip()
        if not clean_actor or not clean_role or not clean_session:
            raise ValueError("actor_id, role, and session_id must be non-empty.")

        if clean_role not in ALLOWED_IMPORT_ROLES:
            self.audit.log_event(
                actor_id=clean_actor,
                role=clean_role,
                session_id=clean_session,
                action="BATCH_IMPORT_DENIED",
                target_uuid=c_id,
                outcome="DENIED",
                metadata={"reason": "role_not_authorized"},
            )
            raise PermissionError(
                f"Role {clean_role!r} is not authorized to run batch imports. "
                f"Allowed roles: {', '.join(sorted(ALLOWED_IMPORT_ROLES))}."
            )
        return c_id, clean_actor, clean_role, clean_session

    def _load_checkpoint(
        self,
        path: Path,
        expected_case_uuid: str,
        *,
        seed_state: bool = True,
    ) -> tuple[dict[str, dict[str, Any]], set[str]]:
        if not path.exists():
            return {}, set()
        try:
            raw_text = path.read_text(encoding="utf-8")
            data = json.loads(raw_text)
        except (OSError, json.JSONDecodeError) as exc:
            raise BatchImportError(f"Checkpoint file {path} is corrupt or unreadable: {exc}") from exc

        if not isinstance(data, dict):
            raise BatchImportError(f"Checkpoint file {path} must contain a JSON object.")

        ckpt_case = data.get("case_uuid")
        if ckpt_case is not None and str(ckpt_case).lower() != expected_case_uuid:
            raise BatchImportError(
                f"Checkpoint case_uuid mismatch: checkpoint belongs to {ckpt_case!r}, "
                f"current run is for {expected_case_uuid!r}."
            )

        processed = data.get("processed", {})
        if not isinstance(processed, dict):
            raise BatchImportError(f"Checkpoint field 'processed' in {path} must be a JSON object.")

        result: dict[str, dict[str, Any]] = {}
        loaded_hashes: set[str] = set()
        for key, value in processed.items():
            if not isinstance(key, str) or not isinstance(value, dict):
                continue
            result[key] = dict(value)
            status = value.get("status")
            raw_hash = value.get("raw_sha256_hash")
            if isinstance(raw_hash, str) and len(raw_hash) == 64:
                clean_hash = raw_hash.lower()
                if status in ("ingested", "duplicate"):
                    loaded_hashes.add(clean_hash)
                    if seed_state:
                        self.seen_hashes.add(clean_hash)
                        img_id = value.get("image_uuid")
                        if status == "ingested" and isinstance(img_id, str):
                            self._hash_to_image_uuid[clean_hash] = img_id
            dhash_hex = value.get("dhash_hex")
            if (
                seed_state
                and status == "ingested"
                and isinstance(dhash_hex, str)
                and len(dhash_hex) == 16
                and isinstance(value.get("image_uuid"), str)
                and isinstance(value.get("person_uuid"), str)
            ):
                self._dhash_index.append((value["image_uuid"], value["person_uuid"], dhash_hex))
        return result, loaded_hashes

    def _save_checkpoint(
        self,
        path: Path,
        case_uuid: str,
        processed: dict[str, dict[str, Any]],
    ) -> None:
        write_json_overwrite(
            path,
            {
                "schema_version": CHECKPOINT_SCHEMA_VERSION,
                "case_uuid": case_uuid,
                "updated_at_utc": _utc_now_iso(),
                "processed": processed,
            },
        )

    def _build_root_prefixes(self, roots: Sequence[Path]) -> list[tuple[Path, str]]:
        if len(roots) == 1:
            return [(roots[0], "")]
        counts: dict[str, int] = {}
        for r in roots:
            counts[r.name] = counts.get(r.name, 0) + 1
        result: list[tuple[Path, str]] = []
        for r in roots:
            if counts[r.name] > 1:
                tag = hashlib.sha256(str(r.resolve()).encode("utf-8")).hexdigest()[:8]
                result.append((r, f"{r.name}_{tag}/"))
            else:
                result.append((r, f"{r.name}/"))
        return result

    def _scan_root(
        self,
        root: Path,
        root_prefix: str,
        allowed_exts: set[str],
        vault_exts: set[str],
        *,
        errors: list[dict[str, str]],
    ) -> tuple[list[_CandidateTask], int, int, int]:
        """Recursively discover candidate image files without following symlinks/junctions."""
        resolved_root = root.resolve()
        tasks: list[_CandidateTask] = []
        folders_scanned = 0
        ignored_files = 0
        rejected_symlinks = 0

        try:
            top_entries = sorted(root.iterdir(), key=lambda p: p.name)
        except OSError as exc:
            errors.append(
                {
                    "path": root_prefix.rstrip("/") or root.name,
                    "stage": "filesystem",
                    "code": type(exc).__name__,
                    "person_label": "",
                    "reason": str(exc),
                }
            )
            return tasks, folders_scanned, ignored_files, rejected_symlinks

        for entry in top_entries:
            rel_entry = f"{root_prefix}{entry.name}"
            if _is_symlink_or_reparse(entry):
                rejected_symlinks += 1
                errors.append(
                    {
                        "path": rel_entry,
                        "stage": "filesystem",
                        "code": "SymlinkRejected",
                        "person_label": entry.name,
                        "reason": "Symlinks and reparse points are prohibited during batch import.",
                    }
                )
                continue

            if not entry.is_dir():
                ignored_files += 1
                continue

            if not _is_within_root(entry, resolved_root):
                rejected_symlinks += 1
                errors.append(
                    {
                        "path": rel_entry,
                        "stage": "filesystem",
                        "code": "PathTraversalRejected",
                        "person_label": entry.name,
                        "reason": "Directory resolves outside dataset root.",
                    }
                )
                continue

            person_label = entry.name
            folders_scanned += 1
            dir_stack: list[Path] = [entry]

            while dir_stack:
                current_dir = dir_stack.pop()
                try:
                    children = sorted(current_dir.iterdir(), key=lambda p: p.name)
                except OSError as exc:
                    errors.append(
                        {
                            "path": f"{root_prefix}{current_dir.relative_to(root).as_posix()}",
                            "stage": "filesystem",
                            "code": type(exc).__name__,
                            "person_label": person_label,
                            "reason": str(exc),
                        }
                    )
                    continue

                subdirs: list[Path] = []
                for child in children:
                    rel_child = f"{root_prefix}{child.relative_to(root).as_posix()}"
                    if _is_symlink_or_reparse(child):
                        rejected_symlinks += 1
                        errors.append(
                            {
                                "path": rel_child,
                                "stage": "filesystem",
                                "code": "SymlinkRejected",
                                "person_label": person_label,
                                "reason": "Symlinks and reparse points are prohibited during batch import.",
                            }
                        )
                        continue

                    if not _is_within_root(child, resolved_root):
                        rejected_symlinks += 1
                        errors.append(
                            {
                                "path": rel_child,
                                "stage": "filesystem",
                                "code": "PathTraversalRejected",
                                "person_label": person_label,
                                "reason": "Path resolves outside dataset root.",
                            }
                        )
                        continue

                    if child.is_dir():
                        subdirs.append(child)
                        continue

                    if not child.is_file():
                        ignored_files += 1
                        continue

                    ext = child.suffix.lower()
                    if ext not in allowed_exts and ext not in vault_exts:
                        ignored_files += 1
                        continue

                    tasks.append(
                        _CandidateTask(
                            root=root,
                            root_prefix=root_prefix,
                            person_label=person_label,
                            file_path=child,
                            rel_key=rel_child,
                        )
                    )
                # Preserve sorted traversal order when popping from stack.
                for sd in reversed(subdirs):
                    dir_stack.append(sd)

        return tasks, folders_scanned, ignored_files, rejected_symlinks

    def _resolve_person_uuid(
        self,
        case_uuid: str,
        person_label: str,
        cache: dict[tuple[str, str], str],
    ) -> str:
        cache_key = (case_uuid, person_label)
        with self._resolver_lock:
            if cache_key in cache:
                return cache[cache_key]
            resolved = self.person_resolver(case_uuid, person_label)
            clean_uuid = validate_uuid4(resolved, "person_uuid")
            cache[cache_key] = clean_uuid
            return clean_uuid

    def _read_and_validate_file(self, path: Path, max_bytes: int) -> bytes:
        """Read a single regular file safely with pre-read size and symlink checks."""
        if _is_symlink_or_reparse(path):
            raise _TaggedError("SymlinkRejected", "filesystem", "Refusing to read symlink/reparse point.")
        st = os.lstat(path)
        if not stat.S_ISREG(st.st_mode):
            raise _TaggedError("NotARegularFile", "filesystem", "Path is not a regular file.")
        if st.st_size == 0:
            raise _TaggedError("EmptyFile", "validation", "Image file is empty (0 bytes).")
        if st.st_size > max_bytes:
            raise _TaggedError(
                "FileTooLarge",
                "validation",
                f"File size ({st.st_size} bytes) exceeds upload limit ({max_bytes} bytes).",
            )
        # Re-check via open descriptor size cap so a growing file cannot OOM the process.
        with path.open("rb") as handle:
            data = handle.read(max_bytes + 1)
        if not data:
            raise _TaggedError("EmptyFile", "validation", "Image file is empty (0 bytes).")
        if len(data) > max_bytes:
            raise _TaggedError(
                "FileTooLarge",
                "validation",
                f"File grew beyond upload limit ({max_bytes} bytes) during read.",
            )
        return data

    def _check_near_duplicates(
        self,
        *,
        image_uuid: str,
        person_uuid: str,
        dhash_hex: str,
        case_uuid: str,
        actor_id: str,
        role: str,
        session_id: str,
    ) -> list[dict[str, object]]:
        threshold = self.config.near_duplicate_hamming_threshold
        matches: list[dict[str, object]] = []
        with self._state_lock:
            for existing_img_uuid, existing_person_uuid, existing_hex in self._dhash_index:
                dist = _hamming_distance_hex(dhash_hex, existing_hex)
                if dist <= threshold:
                    matches.append(
                        {
                            "image_uuid": image_uuid,
                            "person_uuid": person_uuid,
                            "matched_image_uuid": existing_img_uuid,
                            "matched_person_uuid": existing_person_uuid,
                            "hamming_distance": dist,
                            "dhash_hex": dhash_hex,
                        }
                    )
            self._dhash_index.append((image_uuid, person_uuid, dhash_hex))

        for match in matches:
            self.audit.log_event(
                actor_id=actor_id,
                role=role,
                session_id=session_id,
                action="BATCH_IMPORT_NEAR_DUPLICATE",
                target_uuid=image_uuid,
                outcome="FLAGGED",
                metadata={
                    "case_uuid": case_uuid,
                    "person_uuid": person_uuid,
                    "matched_image_uuid": match["matched_image_uuid"],
                    "hamming_distance": match["hamming_distance"],
                },
            )
        return matches

    def _process_single_task(
        self,
        task: _CandidateTask,
        *,
        case_uuid: str,
        actor_id: str,
        role: str,
        session_id: str,
        person_cache: dict[tuple[str, str], str],
        failed_folders: set[str],
        in_flight: _InFlightHashTracker,
        dry_run_seen: Set[str],
        processed: dict[str, dict[str, Any]],
        records: list[dict[str, object]],
        errors: list[dict[str, str]],
        near_duplicates: list[dict[str, object]],
        counters: dict[str, int],
    ) -> None:
        max_bytes = self.vault.config.max_upload_bytes
        dry_run = self.config.dry_run
        person_uuid: Optional[str] = None
        raw_hash: Optional[str] = None
        owns_hash = False

        try:
            # 1. Read once with pre-read symlink, regular-file, empty, and size checks.
            raw_bytes = self._read_and_validate_file(task.file_path, max_bytes)
            raw_hash = sha256_bytes(raw_bytes)

            # 2. Fast exact-hash deduplication before resolving a new person UUID.
            if dry_run:
                with self._state_lock:
                    if raw_hash in dry_run_seen:
                        counters["skipped_duplicates"] += 1
                        return
                # Run the same sandboxed validation as a real import so dry-run
                # reports corrupt/disguised/bomb images with zero disk writes.
                self.vault._sanitise(raw_bytes, max_file_bytes=max_bytes)
                with self._state_lock:
                    if raw_hash in dry_run_seen:
                        counters["skipped_duplicates"] += 1
                        return
                    dry_run_seen.add(raw_hash)
                    counters["ingested"] += 1
                    records.append(
                        {
                            "person_label": task.person_label,
                            "rel_path": task.rel_key,
                            "raw_sha256_hash": raw_hash,
                            "dry_run": True,
                        }
                    )
                return

            is_dup, existing_img_uuid = in_flight.acquire_or_wait(
                raw_hash, self.seen_hashes, self._hash_to_image_uuid
            )
            if is_dup:
                dup_target = existing_img_uuid or case_uuid
                with self._state_lock:
                    counters["skipped_duplicates"] += 1
                    processed[task.rel_key] = {
                        "status": "duplicate",
                        "raw_sha256_hash": raw_hash,
                        "duplicate_of_image_uuid": existing_img_uuid,
                    }
                    counters["dirty_since_flush"] += 1
                self.audit.log_event(
                    actor_id=actor_id,
                    role=role,
                    session_id=session_id,
                    action="BATCH_IMPORT_DUPLICATE_SKIP",
                    target_uuid=dup_target,
                    outcome="SKIPPED",
                    metadata={
                        "case_uuid": case_uuid,
                        "raw_sha256_hash": raw_hash,
                        "duplicate_of_image_uuid": existing_img_uuid,
                    },
                )
                return

            owns_hash = True

            # 3. Lazily resolve person_uuid only when a non-duplicate image will be stored.
            try:
                person_uuid = self._resolve_person_uuid(case_uuid, task.person_label, person_cache)
            except PhotoVaultError as exc:
                with self._state_lock:
                    failed_folders.add(f"{task.root_prefix}{task.person_label}")
                raise _TaggedError("InvalidPersonUUID", "resolver", str(exc)) from exc
            except Exception as exc:
                with self._state_lock:
                    failed_folders.add(f"{task.root_prefix}{task.person_label}")
                raise _TaggedError("ResolverError", "resolver", str(exc)) from exc

            # 4. Ingest the exact bytes already read and hashed (no TOCTOU double-read).
            stored: StoredOriginal = self.vault.store_original(
                raw_bytes,
                case_uuid=case_uuid,
                person_uuid=person_uuid,
            )

            dhash_hex: Optional[str] = None
            if self.config.detect_near_duplicates:
                try:
                    dhash_hex = compute_dhash_hex(stored.working_path)
                except Exception:
                    dhash_hex = None

            in_flight.release(
                raw_hash,
                succeeded=True,
                image_uuid=stored.image_uuid,
                seen_hashes=self.seen_hashes,
                hash_to_image=self._hash_to_image_uuid,
            )
            owns_hash = False

            rec: dict[str, object] = {
                "person_label": task.person_label,
                "person_uuid": person_uuid,
                "image_uuid": stored.image_uuid,
                "raw_sha256_hash": stored.raw_sha256_hash,
                "working_sha256_hash": stored.working_sha256_hash,
                "original_relative_path": stored.original_relative_path,
                "working_relative_path": stored.working_relative_path,
            }
            if dhash_hex is not None:
                rec["dhash_hex"] = dhash_hex

            with self._state_lock:
                counters["ingested"] += 1
                records.append(rec)
                processed[task.rel_key] = {"status": "ingested", **rec}
                counters["dirty_since_flush"] += 1

            self.audit.log_event(
                actor_id=actor_id,
                role=role,
                session_id=session_id,
                action="VAULT_STORE_ORIGINAL",
                target_uuid=stored.image_uuid,
                outcome="SUCCESS",
                metadata={
                    "case_uuid": case_uuid,
                    "person_uuid": person_uuid,
                    "raw_sha256_hash": stored.raw_sha256_hash,
                    "working_sha256_hash": stored.working_sha256_hash,
                },
            )

            if dhash_hex is not None:
                matches = self._check_near_duplicates(
                    image_uuid=stored.image_uuid,
                    person_uuid=person_uuid,
                    dhash_hex=dhash_hex,
                    case_uuid=case_uuid,
                    actor_id=actor_id,
                    role=role,
                    session_id=session_id,
                )
                if matches:
                    with self._state_lock:
                        near_duplicates.extend(matches)

        except _TaggedError as exc:
            err_rec = {
                "path": task.rel_key,
                "stage": exc.stage,
                "code": exc.code,
                "person_label": task.person_label,
                "reason": str(exc),
            }
            with self._state_lock:
                errors.append(err_rec)
                if not dry_run:
                    processed[task.rel_key] = {
                        "status": "error",
                        "stage": exc.stage,
                        "code": exc.code,
                        "reason": str(exc),
                    }
                    counters["dirty_since_flush"] += 1
            if not dry_run:
                self.audit.log_event(
                    actor_id=actor_id,
                    role=role,
                    session_id=session_id,
                    action="VAULT_STORE_ORIGINAL",
                    target_uuid=person_uuid or case_uuid,
                    outcome="FAILED",
                    metadata={
                        "case_uuid": case_uuid,
                        "stage": exc.stage,
                        "error": exc.code,
                    },
                )
        except (PhotoVaultError, OSError) as exc:
            stage = "vault" if isinstance(exc, PhotoVaultError) else "filesystem"
            code = type(exc).__name__
            err_rec = {
                "path": task.rel_key,
                "stage": stage,
                "code": code,
                "person_label": task.person_label,
                "reason": str(exc),
            }
            with self._state_lock:
                errors.append(err_rec)
                if not dry_run:
                    processed[task.rel_key] = {
                        "status": "error",
                        "stage": stage,
                        "code": code,
                        "reason": str(exc),
                    }
                    counters["dirty_since_flush"] += 1
            if not dry_run:
                self.audit.log_event(
                    actor_id=actor_id,
                    role=role,
                    session_id=session_id,
                    action="VAULT_STORE_ORIGINAL",
                    target_uuid=person_uuid or case_uuid,
                    outcome="FAILED",
                    metadata={
                        "case_uuid": case_uuid,
                        "stage": stage,
                        "error": code,
                    },
                )
        finally:
            if owns_hash and raw_hash is not None:
                in_flight.release(
                    raw_hash,
                    succeeded=False,
                    image_uuid=None,
                    seen_hashes=self.seen_hashes,
                    hash_to_image=self._hash_to_image_uuid,
                )
            if not dry_run and self.config.checkpoint_path is not None:
                with self._state_lock:
                    if counters["dirty_since_flush"] >= self.config.checkpoint_flush_interval:
                        self._save_checkpoint(self.config.checkpoint_path, case_uuid, processed)
                        counters["dirty_since_flush"] = 0

    def import_directory(
        self,
        dataset_root: Path,
        *,
        case_uuid: str,
        actor_id: str,
        role: str,
        session_id: str,
    ) -> dict[str, object]:
        """Import a single dataset root directory containing per-person subdirectories."""
        return self.import_directories(
            [dataset_root],
            case_uuid=case_uuid,
            actor_id=actor_id,
            role=role,
            session_id=session_id,
        )

    def import_directories(
        self,
        dataset_roots: Iterable[Path],
        *,
        case_uuid: str,
        actor_id: str,
        role: str,
        session_id: str,
    ) -> dict[str, object]:
        """Import multiple dataset root directories with cross-folder deduplication."""
        c_id, clean_actor, clean_role, clean_session = self._validate_auth(
            case_uuid=case_uuid,
            actor_id=actor_id,
            role=role,
            session_id=session_id,
        )
        self._validate_external_output_path(self.config.checkpoint_path, "checkpoint_path")
        self._validate_external_output_path(self.config.report_path, "report_path")
        self._validate_external_output_path(self.config.errors_csv_path, "errors_csv_path")

        roots = [Path(r) for r in dataset_roots]
        if not roots:
            raise BatchImportError("At least one dataset root directory must be provided.")
        for root in roots:
            if not root.is_dir():
                raise FileNotFoundError(f"Dataset directory not found: {root}")

        started_at = _utc_now_iso()
        started_monotonic = datetime.now(timezone.utc)

        allowed_exts = {
            ext.lower() if ext.startswith(".") else f".{ext.lower()}"
            for ext in self.config.allowed_extensions
        }
        vault_exts = set(FORMAT_TO_EXTENSION.values())

        processed: dict[str, dict[str, Any]] = {}
        ckpt_hashes: set[str] = set()
        if self.config.checkpoint_path is not None:
            processed, ckpt_hashes = self._load_checkpoint(
                self.config.checkpoint_path,
                c_id,
                seed_state=not self.config.dry_run,
            )

        errors: list[dict[str, str]] = []
        records: list[dict[str, object]] = []
        near_duplicates: list[dict[str, object]] = []
        failed_folders: set[str] = set()
        person_cache: dict[tuple[str, str], str] = {}
        in_flight = _InFlightHashTracker()
        dry_run_seen: Set[str] = set(self.seen_hashes) | ckpt_hashes
        counters: dict[str, int] = {
            "ingested": 0,
            "skipped_duplicates": 0,
            "resumed_from_checkpoint": 0,
            "dirty_since_flush": 0,
        }

        all_tasks: list[_CandidateTask] = []
        folders_scanned = 0
        ignored_files = 0
        rejected_symlinks = 0

        for root, prefix in self._build_root_prefixes(roots):
            tasks, f_count, ign_count, sym_count = self._scan_root(
                root,
                prefix,
                allowed_exts,
                vault_exts,
                errors=errors,
            )
            all_tasks.extend(tasks)
            folders_scanned += f_count
            ignored_files += ign_count
            rejected_symlinks += sym_count

        total_files = len(all_tasks)
        pending_tasks: list[_CandidateTask] = []
        for task in all_tasks:
            prev_entry = processed.get(task.rel_key)
            if prev_entry is not None:
                if self.config.retry_errors and prev_entry.get("status") == "error":
                    pending_tasks.append(task)
                else:
                    counters["resumed_from_checkpoint"] += 1
                continue
            pending_tasks.append(task)

        try:
            if self.config.max_workers == 1 or len(pending_tasks) <= 1:
                for task in pending_tasks:
                    self._process_single_task(
                        task,
                        case_uuid=c_id,
                        actor_id=clean_actor,
                        role=clean_role,
                        session_id=clean_session,
                        person_cache=person_cache,
                        failed_folders=failed_folders,
                        in_flight=in_flight,
                        dry_run_seen=dry_run_seen,
                        processed=processed,
                        records=records,
                        errors=errors,
                        near_duplicates=near_duplicates,
                        counters=counters,
                    )
            else:
                with ThreadPoolExecutor(max_workers=self.config.max_workers) as pool:
                    futures = [
                        pool.submit(
                            self._process_single_task,
                            task,
                            case_uuid=c_id,
                            actor_id=clean_actor,
                            role=clean_role,
                            session_id=clean_session,
                            person_cache=person_cache,
                            failed_folders=failed_folders,
                            in_flight=in_flight,
                            dry_run_seen=dry_run_seen,
                            processed=processed,
                            records=records,
                            errors=errors,
                            near_duplicates=near_duplicates,
                            counters=counters,
                        )
                        for task in pending_tasks
                    ]
                    for future in as_completed(futures):
                        future.result()
        finally:
            if (
                not self.config.dry_run
                and self.config.checkpoint_path is not None
                and counters["dirty_since_flush"] > 0
            ):
                with self._state_lock:
                    self._save_checkpoint(self.config.checkpoint_path, c_id, processed)
                    counters["dirty_since_flush"] = 0

        finished_at = _utc_now_iso()
        duration_seconds = round((datetime.now(timezone.utc) - started_monotonic).total_seconds(), 4)
        status = "SUCCESS" if not errors else "COMPLETED_WITH_ERRORS"

        summary: dict[str, object] = {
            "case_uuid": c_id,
            "status": status,
            "dry_run": self.config.dry_run,
            "folders_scanned": folders_scanned,
            "folders_failed": len(failed_folders),
            "total_files": total_files,
            "resumed_from_checkpoint": counters["resumed_from_checkpoint"],
            "ingested": counters["ingested"],
            "skipped_duplicates": counters["skipped_duplicates"],
            "ignored_files": ignored_files,
            "rejected_symlinks": rejected_symlinks,
            "near_duplicates": near_duplicates,
            "errors": errors,
            "records": records,
            "started_at_utc": started_at,
            "finished_at_utc": finished_at,
            "duration_seconds": duration_seconds,
        }

        audit_action = (
            "BATCH_IMPORT_DRY_RUN_COMPLETE" if self.config.dry_run else "BATCH_IMPORT_COMPLETE"
        )
        self.audit.log_event(
            actor_id=clean_actor,
            role=clean_role,
            session_id=clean_session,
            action=audit_action,
            target_uuid=c_id,
            outcome=status,
            metadata={
                "dry_run": self.config.dry_run,
                "folders_scanned": folders_scanned,
                "folders_failed": len(failed_folders),
                "total_files": total_files,
                "resumed_from_checkpoint": counters["resumed_from_checkpoint"],
                "ingested": counters["ingested"],
                "skipped_duplicates": counters["skipped_duplicates"],
                "ignored_files": ignored_files,
                "rejected_symlinks": rejected_symlinks,
                "near_duplicate_count": len(near_duplicates),
                "error_count": len(errors),
                "duration_seconds": duration_seconds,
            },
        )

        if self.config.report_path is not None:
            write_json_overwrite(self.config.report_path, summary)
        if self.config.errors_csv_path is not None:
            export_errors_csv(summary, self.config.errors_csv_path)

        return summary


class _TaggedError(ValidationError):
    """Internal helper carrying structured stage and error code metadata."""

    def __init__(self, code: str, stage: str, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.stage = stage
