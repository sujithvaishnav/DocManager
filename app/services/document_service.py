"""Business logic service for document CRUD operations."""

from datetime import datetime, timezone
from typing import Callable

from app.exceptions import DocumentNotFoundError
from app.repositories.document_repo import DocumentRecord, DocumentRepository
from app.schemas.document import DocumentCreate, DocumentUpdate
from app.services.duplicate_checker import DuplicateChecker


def utc_now_iso() -> str:
    """Return current UTC timestamp formatted as ISO-8601 with Z suffix."""
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


class DocumentService:
    """Coordinates validation, duplicate guards, persistence, and index sync."""

    def __init__(
        self,
        repository: DocumentRepository,
        duplicate_checker: DuplicateChecker,
        on_change: Callable[[], None] | None = None,
    ) -> None:
        self.repository = repository
        self.duplicate_checker = duplicate_checker
        self._on_change = on_change

    def set_on_change_callback(self, callback: Callable[[], None]) -> None:
        """Register a hook invoked after successful create/update/delete."""
        self._on_change = callback

    def _notify_change(self) -> None:
        if self._on_change is not None:
            self._on_change()

    def create_document(self, payload: DocumentCreate) -> DocumentRecord:
        """Create a new document after running exact and near-duplicate checks."""
        existing = self.repository.list_by_category(payload.category)
        self.duplicate_checker.check_for_duplicate(
            name=payload.name,
            category=payload.category,
            description=payload.description,
            existing_in_category=existing,
        )

        now = utc_now_iso()
        record = self.repository.create(
            name=payload.name,
            category=payload.category,
            description=payload.description,
            content=payload.content,
            created_at=now,
            updated_at=now,
        )
        self._notify_change()
        return record

    def get_document(self, doc_id: int) -> DocumentRecord:
        """Retrieve a single document or raise DocumentNotFoundError."""
        record = self.repository.get_by_id(doc_id)
        if record is None:
            raise DocumentNotFoundError(doc_id)
        return record

    def list_documents(self, category: str | None = None) -> list[DocumentRecord]:
        """List all stored documents, optionally filtered by category."""
        return self.repository.list_all(category=category)

    def update_document(self, doc_id: int, payload: DocumentUpdate) -> DocumentRecord:
        """Partially update a document, re-checking duplicates excluding itself."""
        existing_doc = self.repository.get_by_id(doc_id)
        if existing_doc is None:
            raise DocumentNotFoundError(doc_id)

        new_name = payload.name if payload.name is not None else existing_doc.name
        new_category = payload.category if payload.category is not None else existing_doc.category
        new_description = (
            payload.description if payload.description is not None else existing_doc.description
        )
        new_content = payload.content if payload.content is not None else existing_doc.content

        siblings = self.repository.list_by_category(new_category, exclude_id=doc_id)
        self.duplicate_checker.check_for_duplicate(
            name=new_name,
            category=new_category,
            description=new_description,
            existing_in_category=siblings,
        )

        updated = self.repository.update(
            doc_id,
            name=new_name,
            category=new_category,
            description=new_description,
            content=new_content,
            updated_at=utc_now_iso(),
        )
        if updated is None:
            raise DocumentNotFoundError(doc_id)

        self._notify_change()
        return updated

    def delete_document(self, doc_id: int) -> None:
        """Delete a document by ID or raise DocumentNotFoundError."""
        deleted = self.repository.delete(doc_id)
        if not deleted:
            raise DocumentNotFoundError(doc_id)
        self._notify_change()
