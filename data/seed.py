"""Idempotent CLI and programmatic database seeder for sample documents."""

from dataclasses import dataclass
import json
from pathlib import Path

from app.config import Settings, get_settings
from app.exceptions import DuplicateDocumentError
from app.repositories.database import DatabaseManager
from app.repositories.document_repo import DocumentRepository
from app.schemas.document import DocumentCreate
from app.services.document_service import DocumentService
from app.services.duplicate_checker import DuplicateChecker

DEFAULT_SAMPLE_FILE = Path(__file__).resolve().parent / "sample_documents.json"


@dataclass(frozen=True, slots=True)
class SeedResult:
    """Summary counts from running the database seeder."""

    created: int
    skipped: int
    total_in_db: int


def load_sample_documents(sample_file: Path = DEFAULT_SAMPLE_FILE) -> list[DocumentCreate]:
    """Load and validate sample document definitions from JSON."""
    raw_items = json.loads(sample_file.read_text(encoding="utf-8"))
    return [DocumentCreate.model_validate(item) for item in raw_items]


def seed_database(
    settings: Settings | None = None,
    sample_file: Path = DEFAULT_SAMPLE_FILE,
) -> SeedResult:
    """Initialize schema and idempotently seed sample documents."""
    active_settings = settings or get_settings()
    db = DatabaseManager(active_settings.database_path)
    db.initialize_schema()

    repo = DocumentRepository(db)
    checker = DuplicateChecker(
        similarity_threshold=active_settings.duplicate_similarity_threshold
    )
    service = DocumentService(repository=repo, duplicate_checker=checker)

    created = 0
    skipped = 0
    for doc_payload in load_sample_documents(sample_file):
        try:
            service.create_document(doc_payload)
            created += 1
        except DuplicateDocumentError:
            skipped += 1

    return SeedResult(
        created=created,
        skipped=skipped,
        total_in_db=repo.count(),
    )


def main() -> None:
    """CLI entry point: python -m data.seed."""
    result = seed_database()
    print(
        f"Seed complete: created={result.created}, "
        f"skipped={result.skipped}, total_in_db={result.total_in_db}"
    )


if __name__ == "__main__":
    main()
