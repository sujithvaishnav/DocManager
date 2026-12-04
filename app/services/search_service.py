"""Search orchestration service connecting SQLite storage, NLP, and BM25."""

from dataclasses import dataclass
from typing import Literal

from app.repositories.document_repo import DocumentRepository
from app.search.bm25_engine import BM25SearchEngine, ScoredDocument
from app.search.preprocessor import TextPreprocessor


@dataclass(frozen=True, slots=True)
class SearchOutcome:
    """Domain output returned by SearchService for both search modes."""

    query: str
    query_type: Literal["keyword", "natural_language"]
    interpreted_terms: list[str]
    results: list[ScoredDocument]
    message: str


class SearchService:
    """Coordinates query preprocessing, lazy index sync, and BM25 ranking."""

    def __init__(
        self,
        *,
        repository: DocumentRepository,
        preprocessor: TextPreprocessor,
        engine: BM25SearchEngine,
        default_limit: int = 10,
    ) -> None:
        self.repository = repository
        self.preprocessor = preprocessor
        self.engine = engine
        self.default_limit = default_limit

    def invalidate_index(self) -> None:
        """Mark the in-memory BM25 index stale after a CRUD mutation."""
        self.engine.mark_dirty()

    def rebuild_index(self) -> None:
        """Load all documents from SQLite and rebuild the BM25 index."""
        documents = self.repository.list_all()
        self.engine.rebuild(documents)

    def _ensure_index_fresh(self) -> None:
        if self.engine.is_dirty:
            self.rebuild_index()

    def search_keywords(
        self,
        query: str,
        *,
        limit: int | None = None,
    ) -> SearchOutcome:
        """Execute keyword search against the field-weighted BM25 index."""
        return self._execute_search(
            query=query,
            natural_language=False,
            query_type="keyword",
            limit=limit,
        )

    def query_natural_language(
        self,
        query: str,
        *,
        limit: int | None = None,
    ) -> SearchOutcome:
        """Execute natural-language question search using question-scaffolding cleanup."""
        return self._execute_search(
            query=query,
            natural_language=True,
            query_type="natural_language",
            limit=limit,
        )

    def _execute_search(
        self,
        *,
        query: str,
        natural_language: bool,
        query_type: Literal["keyword", "natural_language"],
        limit: int | None,
    ) -> SearchOutcome:
        query_tokens = self.preprocessor.preprocess_query(
            query,
            natural_language=natural_language,
        )
        self._ensure_index_fresh()

        effective_limit = limit if limit is not None else self.default_limit
        scored = self.engine.search(query_tokens, limit=effective_limit)

        if not scored:
            message = (
                "No relevant documents matched your query. "
                "Try different keywords or broaden your question."
            )
        elif len(scored) == 1:
            message = "Found 1 relevant document."
        else:
            message = f"Found {len(scored)} relevant documents."

        return SearchOutcome(
            query=query.strip(),
            query_type=query_type,
            interpreted_terms=query_tokens.surface_tokens,
            results=scored,
            message=message,
        )
