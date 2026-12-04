"""Pydantic schemas for Document CRUD operations."""

from typing import Annotated
from pydantic import BaseModel, ConfigDict, Field, StringConstraints, model_validator

NonEmptyName = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=200)]
NonEmptyCategory = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=100)]
NonEmptyDescription = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=500)]
NonEmptyContent = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]


class DocumentCreate(BaseModel):
    """Request payload for creating a new document."""

    name: NonEmptyName = Field(..., description="Document title.")
    category: NonEmptyCategory = Field(..., description="Document category.")
    description: NonEmptyDescription = Field(..., description="Short summary of the document.")
    content: NonEmptyContent = Field(..., description="Full text body of the document.")


class DocumentUpdate(BaseModel):
    """Request payload for partially updating an existing document."""

    name: NonEmptyName | None = Field(default=None, description="Updated document title.")
    category: NonEmptyCategory | None = Field(default=None, description="Updated category.")
    description: NonEmptyDescription | None = Field(default=None, description="Updated summary.")
    content: NonEmptyContent | None = Field(default=None, description="Updated full text body.")

    @model_validator(mode="after")
    def require_at_least_one_field(self) -> "DocumentUpdate":
        """Ensure PATCH requests supply at least one field to update."""
        if (
            self.name is None
            and self.category is None
            and self.description is None
            and self.content is None
        ):
            raise ValueError("At least one field must be provided for update.")
        return self


class DocumentResponse(BaseModel):
    """Full document representation returned by CRUD endpoints."""

    model_config = ConfigDict(from_attributes=True)

    id: int
    name: str
    category: str
    description: str
    content: str
    created_at: str
    updated_at: str


class DocumentListResponse(BaseModel):
    """Collection response returned when listing documents."""

    total: int
    documents: list[DocumentResponse]


class DocumentDeleteResponse(BaseModel):
    """Confirmation payload returned after deleting a document."""

    deleted: bool
    id: int
    message: str
