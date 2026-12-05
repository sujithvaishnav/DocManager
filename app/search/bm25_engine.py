"""Per-field rank-bm25 retrieval engine with bounded score normalization."""

from collections import defaultdict
from dataclasses import dataclass
import threading
from typing import Protocol

from rank_bm25 import BM25Okapi

from app.repositories.document_repo import DocumentRecord
from app.search.explainer import (
    SEARCHABLE_FIELDS,
    RelevanceExplanation,
    build_relevance_explanation,
)
from app.search.preprocessor import PreprocessedTokens, TextPreprocessor


@dataclass(frozen=True, slots=True)
class FieldWeights:
    """Configurable multiplicative weights per document field."""

    name: float = 3.0
    description: float = 2.0
    category: float = 1.5
    content: float = 1.0

    def as_dict(self) -> dict[str, float]:
        """Return field weights keyed by field name."""
        return {
            "name": self.name,
            "description": self.description,
            "category": self.category,
            "content": self.content,
        }


@dataclass(frozen=True, slots=True)
class ScoredDocument:
    """A ranked search candidate paired with scores and explanation."""

    document: DocumentRecord
    score: float
    raw_score: float
    explanation: RelevanceExplanation
    bm25_score: float = 0.0
    semantic_score: float = 0.0


@dataclass(frozen=True, slots=True)
class _IndexedDocument:
    """Pre-tokenized representation of a document stored in the BM25 index."""

    record: DocumentRecord
    field_stems: dict[str, list[str]]
    field_stem_sets: dict[str, set[str]]
    content_stem_to_surface: dict[str, list[str]]


class Retriever(Protocol):
    """Minimal retriever interface allowing future dense/hybrid backends."""

    def search(
        self,
        query_tokens: PreprocessedTokens,
        *,
        limit: int = 10,
        apply_threshold: bool = True,
    ) -> list[ScoredDocument]:
        """Return ranked documents matching preprocessed query tokens."""


class BM25SearchEngine:
    """In-memory per-field BM25Okapi search engine with RLock synchronization."""

    def __init__(
        self,
        *,
        preprocessor: TextPreprocessor | None = None,
        field_weights: FieldWeights | None = None,
        norm_k: float = 5.0,
        min_score_threshold: float = 0.10,
    ) -> None:
        self.preprocessor = preprocessor or TextPreprocessor()
        self.field_weights = field_weights or FieldWeights()
        self.norm_k = norm_k
        self.min_score_threshold = min_score_threshold

        self._lock = threading.RLock()
        self._indexed_docs: list[_IndexedDocument] = []
        self._field_indexes: dict[str, BM25Okapi | None] = {
            field: None for field in SEARCHABLE_FIELDS
        }
        self._dirty: bool = True

    @property
    def is_dirty(self) -> bool:
        """Return whether the in-memory index requires rebuilding from storage."""
        with self._lock:
            return self._dirty

    @property
    def document_count(self) -> int:
        """Return the number of currently indexed documents."""
        with self._lock:
            return len(self._indexed_docs)

    def mark_dirty(self) -> None:
        """Mark the index stale so the next search rebuilds it."""
        with self._lock:
            self._dirty = True

    def rebuild(self, documents: list[DocumentRecord]) -> None:
        """Tokenize all documents and construct per-field BM25Okapi indexes."""
        indexed: list[_IndexedDocument] = []
        field_corpora: dict[str, list[list[str]]] = {
            field: [] for field in SEARCHABLE_FIELDS
        }

        for doc in documents:
            field_stems: dict[str, list[str]] = {}
            field_stem_sets: dict[str, set[str]] = {}
            content_stem_to_surface: dict[str, list[str]] = defaultdict(list)

            for field in SEARCHABLE_FIELDS:
                raw_value = getattr(doc, field)
                tokens = self.preprocessor.preprocess_document_text(raw_value)
                field_stems[field] = tokens.stems
                field_stem_sets[field] = set(tokens.stems)
                field_corpora[field].append(tokens.stems)

                if field == "content":
                    for surface, stem in tokens.token_pairs:
                        if surface not in content_stem_to_surface[stem]:
                            content_stem_to_surface[stem].append(surface)

            indexed.append(
                _IndexedDocument(
                    record=doc,
                    field_stems=field_stems,
                    field_stem_sets=field_stem_sets,
                    content_stem_to_surface=dict(content_stem_to_surface),
                )
            )

        built_indexes: dict[str, BM25Okapi | None] = {}
        for field in SEARCHABLE_FIELDS:
            corpus = field_corpora[field]
            if not corpus or not any(corpus):
                built_indexes[field] = None
                continue
            bm25 = BM25Okapi(corpus)
            # On tiny corpora (e.g., 1-2 docs), rank-bm25 can assign negative IDFs
            # to matched terms because average_idf <= 0; floor to keep matches positive.
            if bm25.average_idf <= 0 or len(corpus) <= 2:
                bm25.idf = {
                    term: max(float(val), 0.25) for term, val in bm25.idf.items()
                }
            built_indexes[field] = bm25

        with self._lock:
            self._indexed_docs = indexed
            self._field_indexes = built_indexes
            self._dirty = False

    def normalize_score(self, raw_score: float) -> float:
        """Map unbounded raw BM25 score into [0.0, 1.0) via raw / (raw + k)."""
        if raw_score <= 0.0:
            return 0.0
        return raw_score / (raw_score + self.norm_k)

    def search(
        self,
        query_tokens: PreprocessedTokens,
        *,
        limit: int = 10,
        apply_threshold: bool = True,
    ) -> list[ScoredDocument]:
        """Score, filter, explain, and rank indexed documents for query_tokens."""
        if not query_tokens.stems or limit <= 0:
            return []

        with self._lock:
            if not self._indexed_docs:
                return []

            weights = self.field_weights.as_dict()
            query_stem_set = set(query_tokens.stems)

            raw_field_scores: dict[str, list[float]] = {}
            for field in SEARCHABLE_FIELDS:
                bm25 = self._field_indexes[field]
                if bm25 is None:
                    raw_field_scores[field] = [0.0] * len(self._indexed_docs)
                else:
                    raw_field_scores[field] = [
                        max(0.0, float(score))
                        for score in bm25.get_scores(query_tokens.stems)
                    ]

            results: list[ScoredDocument] = []
            for idx, indexed_doc in enumerate(self._indexed_docs):
                has_any_term_match = any(
                    bool(indexed_doc.field_stem_sets[field] & query_stem_set)
                    for field in SEARCHABLE_FIELDS
                )
                if not has_any_term_match:
                    continue

                contributions: dict[str, float] = {}
                raw_total = 0.0
                for field in SEARCHABLE_FIELDS:
                    field_score = raw_field_scores[field][idx]
                    weighted = weights[field] * field_score
                    contributions[field] = weighted
                    raw_total += weighted

                if raw_total <= 0.0:
                    continue

                normalized = self.normalize_score(raw_total)
                if apply_threshold and normalized < self.min_score_threshold:
                    continue

                explanation = build_relevance_explanation(
                    query_tokens=query_tokens,
                    doc_content=indexed_doc.record.content,
                    doc_field_stem_sets=indexed_doc.field_stem_sets,
                    doc_content_stem_to_surface=indexed_doc.content_stem_to_surface,
                    field_contributions=contributions,
                )

                rounded_norm = round(normalized, 4)
                results.append(
                    ScoredDocument(
                        document=indexed_doc.record,
                        score=rounded_norm,
                        raw_score=round(raw_total, 4),
                        explanation=explanation,
                        bm25_score=rounded_norm,
                        semantic_score=0.0,
                    )
                )

        results.sort(key=lambda item: (-item.raw_score, item.document.id))
        return results[:limit]
