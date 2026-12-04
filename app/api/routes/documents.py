"""FastAPI routes for Document CRUD operations."""

from typing import Annotated

from fastapi import APIRouter, Depends, Path, Query, status

from app.api.dependencies import get_document_service
from app.schemas.document import (
    DocumentCreate,
    DocumentDeleteResponse,
    DocumentListResponse,
    DocumentResponse,
    DocumentUpdate,
)
from app.services.document_service import DocumentService

router = APIRouter(prefix="/documents", tags=["documents"])


@router.post(
    "",
    response_model=DocumentResponse,
    status_code=status.HTTP_201_CREATED,
)
def create_document(
    payload: DocumentCreate,
    service: DocumentService = Depends(get_document_service),
) -> DocumentResponse:
    """Create a new document."""
    record = service.create_document(payload)
    return DocumentResponse.model_validate(record)


@router.get("", response_model=DocumentListResponse)
def list_documents(
    category: Annotated[str | None, Query(description="Optional category filter.")] = None,
    service: DocumentService = Depends(get_document_service),
) -> DocumentListResponse:
    """List all documents, optionally filtered by category."""
    records = service.list_documents(category=category)
    return DocumentListResponse(
        total=len(records),
        documents=[DocumentResponse.model_validate(r) for r in records],
    )


@router.get("/{doc_id}", response_model=DocumentResponse)
def get_document(
    doc_id: Annotated[int, Path(gt=0, description="Positive integer document ID.")],
    service: DocumentService = Depends(get_document_service),
) -> DocumentResponse:
    """Retrieve a single document by ID."""
    record = service.get_document(doc_id)
    return DocumentResponse.model_validate(record)


@router.patch("/{doc_id}", response_model=DocumentResponse)
def update_document(
    doc_id: Annotated[int, Path(gt=0, description="Positive integer document ID.")],
    payload: DocumentUpdate,
    service: DocumentService = Depends(get_document_service),
) -> DocumentResponse:
    """Partially update an existing document."""
    record = service.update_document(doc_id, payload)
    return DocumentResponse.model_validate(record)


@router.delete("/{doc_id}", response_model=DocumentDeleteResponse)
def delete_document(
    doc_id: Annotated[int, Path(gt=0, description="Positive integer document ID.")],
    service: DocumentService = Depends(get_document_service),
) -> DocumentDeleteResponse:
    """Delete a document by ID."""
    service.delete_document(doc_id)
    return DocumentDeleteResponse(
        deleted=True,
        id=doc_id,
        message=f"Document {doc_id} deleted successfully.",
    )
