"""Domain exceptions raised by repositories and services."""

from typing import Any


class AppError(Exception):
    """Base application error carrying a machine-readable error code."""

    def __init__(
        self,
        message: str,
        *,
        code: str = "APP_ERROR",
        status_code: int = 500,
        details: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(message)
        self.message = message
        self.code = code
        self.status_code = status_code
        self.details = details or {}


class DatabaseError(AppError):
    """Raised when a SQLite connection or query fails unexpectedly."""

    def __init__(
        self,
        message: str = "A database error occurred.",
        details: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(
            message,
            code="DATABASE_ERROR",
            status_code=503,
            details=details,
        )


class DocumentNotFoundError(AppError):
    """Raised when a requested document ID does not exist."""

    def __init__(self, doc_id: int) -> None:
        super().__init__(
            f"Document with id {doc_id} was not found.",
            code="DOCUMENT_NOT_FOUND",
            status_code=404,
            details={"document_id": doc_id},
        )


class DuplicateDocumentError(AppError):
    """Raised when creating or updating a document conflicts with an existing one."""

    def __init__(
        self,
        message: str = "A duplicate or near-duplicate document already exists.",
        details: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(
            message,
            code="DUPLICATE_DOCUMENT",
            status_code=409,
            details=details,
        )


class InvalidQueryError(AppError):
    """Raised when a search or natural-language query fails validation."""

    def __init__(
        self,
        message: str,
        *,
        code: str = "INVALID_QUERY",
        details: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(
            message,
            code=code,
            status_code=400,
            details=details,
        )
