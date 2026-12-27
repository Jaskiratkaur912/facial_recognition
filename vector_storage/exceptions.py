"""Domain and security exceptions for hardened face vector storage."""


class VectorStorageError(Exception):
    """Base exception for all vector storage operations."""


class ValidationError(VectorStorageError):
    """Raised when vector payloads, UUIDs, or metadata fail validation."""


class SyntheticBlockedError(ValidationError):
    """Raised when synthetic/generative or sketch imagery attempts to enter vector storage."""


class QualityGateError(ValidationError):
    """Raised when an input fails the automated quality gate for gallery indexing."""


class AuthorizationError(VectorStorageError):
    """Raised when RBAC or row-level case ACL checks fail."""


class DuplicateVectorError(VectorStorageError):
    """Raised when inserting a vector_id that already exists."""


class RecordNotFoundError(VectorStorageError):
    """Raised when a referenced user, case, person, or vector record does not exist."""


class StorageCorruptionError(VectorStorageError):
    """Raised when encrypted storage decryption or FAISS/SQLite reconciliation fails."""


class AuditChainError(VectorStorageError):
    """Raised when the external append-only HMAC audit log fails integrity verification."""
