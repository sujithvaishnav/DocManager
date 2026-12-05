"""Search orchestration service connecting SQLite storage, BM25, and embeddings."""

from dataclasses import dataclass
from typing import Literal

import numpy as np

from app.repositories.document_repo import DocumentRecord, DocumentRepository
from app.search.bm25_engine import ScoredDocument
from app.search.embedder import format_document_for_embedding
from app.search.hybrid_engine import HybridSearchEngine, SearchMode
from app.search.preprocessor import TextPreprocessor


@dataclass(frozen=True, slots=True)
class SearchOutcome:
    """Domain output returned by SearchService across all search modes."""

    query: str
    query_type: Literal["keyword", "natural_language"]
    search_mode: SearchMode
    interpreted_terms: list[str]
    results: list[ScoredDocument]
    message: str


class SearchService:
    """Coordinates query preprocessing, lazy BM25/embedding sync, and hybrid ranking."""

    def __init__(
        self,
        *,
        repository: DocumentRepository,
        preprocessor: TextPreprocessor,
        engine: HybridSearchEngine,
        default_limit: int = 10,
    ) -> None:
        self.repository = repository
        self.preprocessor = preprocessor
        self.engine = engine
        self.default_limit = default_limit

    def invalidate_index(self) -> None:
        """Mark the in-memory search index stale after a CRUD mutation."""
        self.engine.bm25_engine.mark_dirty()

    def _sync_embeddings(self, documents: list[DocumentRecord]) -> np.ndarray:
        """Load cached SQLite embeddings and compute/upsert missing or stale vectors."""
        embedder = self.engine.embedder
        if not documents:
            return np.empty((0, 0), dtype=np.float32)

        cached = self.repository.list_embeddings()
        model_name = embedder.model_name

        stale_docs: list[DocumentRecord] = []
        for doc in documents:
            emb = cached.get(doc.id)
            if (
                emb is None
                or emb.model_name != model_name
                or emb.updated_at < doc.updated_at
            ):
                stale_docs.append(doc)

        if stale_docs:
            texts = [format_document_for_embedding(doc) for doc in stale_docs]
            new_vectors = embedder.encode(texts)
            for doc, vec in zip(stale_docs, new_vectors):
                vec_f32 = np.asarray(vec, dtype=np.float32)
                self.repository.upsert_embedding(
                    document_id=doc.id,
                    model_name=model_name,
                    dimension=int(vec_f32.shape[0]),
                    vector=vec_f32.tobytes(),
                    updated_at=doc.updated_at,
                )
            cached = self.repository.list_embeddings()

        matrix_rows = [
            np.frombuffer(cached[doc.id].vector, dtype=np.float32)
            for doc in documents
        ]
        return np.vstack(matrix_rows).astype(np.float32, copy=False)

    def rebuild_index(self) -> None:
        """Load documents from SQLite, rebuild BM25, and sync dense embeddings."""
        documents = self.repository.list_all()
        self.engine.bm25_engine.rebuild(documents)
        vectors = self._sync_embeddings(documents)
        self.engine.rebuild_semantic_index(documents, vectors)

    def _ensure_index_fresh(self) -> None:
        if self.engine.bm25_engine.is_dirty:
            self.rebuild_index()

    def search_keywords(
        self,
        query: str,
        *,
        mode: SearchMode = "hybrid",
        limit: int | None = None,
    ) -> SearchOutcome:
        """Execute keyword-focused search in hybrid, keyword, or semantic mode."""
        return self._execute_search(
            query=query,
            natural_language=False,
            query_type="keyword",
            mode=mode,
            limit=limit,
        )

    def query_natural_language(
        self,
        query: str,
        *,
        mode: SearchMode = "hybrid",
        limit: int | None = None,
    ) -> SearchOutcome:
        """Execute natural-language question retrieval in hybrid, keyword, or semantic mode."""
        return self._execute_search(
            query=query,
            natural_language=True,
            query_type="natural_language",
            mode=mode,
            limit=limit,
        )

    def _execute_search(
        self,
        *,
        query: str,
        natural_language: bool,
        query_type: Literal["keyword", "natural_language"],
        mode: SearchMode,
        limit: int | None,
    ) -> SearchOutcome:
        query_tokens = self.preprocessor.preprocess_query(
            query,
            natural_language=natural_language,
        )
        self._ensure_index_fresh()

        effective_limit = limit if limit is not None else self.default_limit
        scored = self.engine.search(
            query_tokens,
            query.strip(),
            mode=mode,
            limit=effective_limit,
        )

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
            search_mode=mode,
            interpreted_terms=query_tokens.surface_tokens,
            results=scored,
            message=message,
        )
