"""Forensic Photo Vault package (Phase 1 - Role 3)."""

from .exceptions import (
    CorruptSidecarError,
    DecompressionBombError,
    ErasureIncompleteError,
    IntegrityError,
    InvalidHashError,
    InvalidUUIDError,
    OriginalAlreadyExistsError,
    PathTraversalError,
    PhotoVaultError,
    ValidationError,
    VaultFileNotFoundError,
    WorkerExecutionError,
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
    generate_uuid4,
    load_hmac_key_from_keyring,
    sha256_bytes,
    sha256_file,
    validate_hmac_key,
    validate_sha256_hex,
    validate_uuid4,
)
from .vault import PhotoVault

__all__ = [
    "ALLOWED_DERIVATIVE_OPERATIONS",
    "CorruptSidecarError",
    "DecompressionBombError",
    "ErasureIncompleteError",
    "ErasureReceipt",
    "IntegrityError",
    "IntegrityReport",
    "InvalidHashError",
    "InvalidUUIDError",
    "OriginalAlreadyExistsError",
    "PathTraversalError",
    "PhotoVault",
    "PhotoVaultError",
    "StoredDerivative",
    "StoredOriginal",
    "ValidationError",
    "VaultConfig",
    "VaultFileNotFoundError",
    "WorkerExecutionError",
    "generate_uuid4",
    "load_hmac_key_from_keyring",
    "sha256_bytes",
    "sha256_file",
    "validate_hmac_key",
    "validate_sha256_hex",
    "validate_uuid4",
]
