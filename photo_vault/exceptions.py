"""Domain-specific exceptions for the forensic Photo Vault."""


class PhotoVaultError(Exception):
    """Base exception for all Photo Vault operations."""


class InvalidUUIDError(PhotoVaultError):
    """Raised when an identifier is not a canonical UUIDv4."""


class InvalidHashError(PhotoVaultError):
    """Raised when a SHA-256 hex digest is malformed."""


class PathTraversalError(PhotoVaultError):
    """Raised when a resolved path escapes the configured vault root."""


class ValidationError(PhotoVaultError):
    """Raised when an uploaded image, operation, or parameter fails checks."""


class DecompressionBombError(ValidationError):
    """Raised when an image exceeds safe pixel or dimension limits."""


class OriginalAlreadyExistsError(PhotoVaultError):
    """Raised when attempting to overwrite an immutable original or derivative file."""


class VaultFileNotFoundError(PhotoVaultError):
    """Raised when a requested original, working copy, or derivative does not exist."""


class CorruptSidecarError(PhotoVaultError):
    """Raised when a derivative sidecar is missing, invalid JSON, or missing fields."""


class IntegrityError(PhotoVaultError):
    """Raised when a SHA-256 or HMAC integrity check fails."""


class WorkerExecutionError(PhotoVaultError):
    """Raised when an isolated image-decoding worker crashes or times out."""


class ErasureIncompleteError(PhotoVaultError):
    """Raised when journaled erasure could not remove or verify every file."""

    def __init__(self, message: str, receipt: object | None = None) -> None:
        super().__init__(message)
        self.receipt = receipt
