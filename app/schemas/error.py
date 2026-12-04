"""Standardized API error response schemas."""

from typing import Any
from pydantic import BaseModel, Field


class ErrorDetail(BaseModel):
    """Structured error payload returned by global exception handlers."""

    code: str = Field(..., description="Machine-readable error identifier.")
    message: str = Field(..., description="Human-readable error summary.")
    details: dict[str, Any] = Field(
        default_factory=dict,
        description="Optional structured context about the error.",
    )


class ErrorResponse(BaseModel):
    """Top-level error envelope returned for all handled API errors."""

    error: ErrorDetail
