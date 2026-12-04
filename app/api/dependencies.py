"""FastAPI dependency providers."""

from fastapi import Request

from app.services.document_service import DocumentService
from app.services.search_service import SearchService


def get_document_service(request: Request) -> DocumentService:
    """Return the application-scoped DocumentService instance."""
    return request.app.state.document_service


def get_search_service(request: Request) -> SearchService:
    """Return the application-scoped SearchService instance."""
    return request.app.state.search_service
