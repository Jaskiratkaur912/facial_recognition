"""Typed configuration and result models for the Photo Vault."""

from dataclasses import dataclass, field
from pathlib import Path
from typing import FrozenSet, Tuple

ALLOWED_DERIVATIVE_OPERATIONS: FrozenSet[str] = frozenset({"CLAHE", "DENOISE"})


@dataclass(frozen=True)
class VaultConfig:
    """Configuration for the UUID-partitioned forensic Photo Vault.

    Limits:
    - max_upload_bytes: 10 MB cap for external uploaded originals (JPEG/MPO/PNG).
    - max_internal_png_bytes: 200 MB cap for internal lossless PNGs (working/ & derivatives/).
    - max_image_pixels: 64 MP ceiling (accepts 48 MP phone photos safely).
    - max_dimension: 12,000 px max width or height.
    - worker_timeout_seconds: 60s ceiling (48 MP photos take ~12s on CPU; exceeds 3s target).
    """

    vault_root: Path
    max_upload_bytes: int = 10 * 1024 * 1024
    max_internal_png_bytes: int = 200 * 1024 * 1024
    max_image_pixels: int = 64_000_000
    max_dimension: int = 12_000
    allowed_formats: Tuple[str, ...] = ("JPEG", "MPO", "PNG")
    use_worker_process: bool = True
    worker_timeout_seconds: float = 60.0
    worker_memory_limit_mb: int = 2048

    def __post_init__(self) -> None:
        object.__setattr__(self, "vault_root", Path(self.vault_root).resolve())

    @property
    def originals_dir(self) -> Path:
        """Untouched raw uploaded files."""
        return self.vault_root / "originals"

    @property
    def working_dir(self) -> Path:
        """Sanitised, EXIF-stripped PNG working copies."""
        return self.vault_root / "working"

    @property
    def derivatives_dir(self) -> Path:
        """Watermarked, HMAC-bound derivative images and sidecars."""
        return self.vault_root / "derivatives"

    @property
    def research_derivatives_dir(self) -> Path:
        """Isolated quarantine directory for Add-On B outputs (never indexed)."""
        return self.vault_root / "research_derivatives"

    @property
    def erasure_journal_dir(self) -> Path:
        """Intent and completion journal for retry-safe erasure."""
        return self.vault_root / "erasure_journal"


@dataclass(frozen=True)
class StoredOriginal:
    """Metadata returned after storing an untouched original and its working PNG."""

    case_uuid: str
    person_uuid: str
    image_uuid: str
    original_path: Path
    original_relative_path: str
    original_extension: str
    raw_sha256_hash: str
    raw_file_size_bytes: int
    working_path: Path
    working_relative_path: str
    working_sha256_hash: str
    working_file_size_bytes: int
    original_format: str
    width: int
    height: int
    stored_at_utc: str
    is_read_only: bool


@dataclass(frozen=True)
class StoredDerivative:
    """Metadata returned after storing a watermarked, HMAC-bound derivative."""

    case_uuid: str
    person_uuid: str
    parent_image_uuid: str
    derivative_uuid: str
    operation: str
    storage_path: Path
    sidecar_path: Path
    relative_path: str
    derivative_sha256_hash: str
    parent_raw_sha256_hash: str
    hmac_key_id: str
    hmac_signature: str
    watermark_text: str
    width: int
    height: int
    file_size_bytes: int
    created_at_utc: str


@dataclass(frozen=True)
class IntegrityReport:
    """Result of verifying a vault file's SHA-256 digest."""

    case_uuid: str
    person_uuid: str
    image_uuid: str
    target_kind: str  # "original" or "working"
    storage_path: Path
    expected_sha256: str
    actual_sha256: str
    is_valid: bool
    is_read_only: bool
    checked_at_utc: str


@dataclass(frozen=True)
class ErasureReceipt:
    """Pseudonymised receipt for journaled, retry-safe erasure.

    Pass this to the external HMAC-chained audit log (Role 5) as a tombstone.
    """

    journal_id: str
    case_uuid: str
    person_uuid: str
    image_uuid: str | None
    actor_id: str
    reason: str
    status: str  # "pending", "completed", "failed"
    attempt_count: int = 1
    deleted_files: Tuple[str, ...] = field(default_factory=tuple)
    sha256_before_erase: Tuple[str, ...] = field(default_factory=tuple)
    failed_files: Tuple[str, ...] = field(default_factory=tuple)
    unresolved_files: Tuple[str, ...] = field(default_factory=tuple)
    erased_at_utc: str = ""
