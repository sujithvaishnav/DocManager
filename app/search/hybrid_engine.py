"""Hybrid retrieval engine fusing field-weighted BM25 and dense cosine similarity."""

import threading
from typing import Literal

import numpy as np

from app.repositories.document_repo import DocumentRecord
from app.search.bm25_engine import BM25SearchEngine, ScoredDocument
from app.search.embedder import Embedder
from app.search.explainer import build_hybrid_explanation, split_sentences
from app.search.preprocessor import PreprocessedTokens

SearchMode = Literal["hybrid", "keyword", "semantic"]


class HybridSearchEngine:
    """Combines BM25SearchEngine and NumPy cosine similarity via gated weighted fusion."""

    def __init__(
        self,
        *,
        bm25_engine: BM25SearchEngine,
        embedder: Embedder,
        hybrid_alpha: float = 0.50,
        min_semantic_threshold: float = 0.28,
    ) -> None:
        self.bm25_engine = bm25_engine
        self.embedder = embedder
        self.hybrid_alpha = hybrid_alpha
        self.min_semantic_threshold = min_semantic_threshold

        self._lock = threading.RLock()
        self._documents: list[DocumentRecord] = []
        self._doc_matrix: np.ndarray | None = None

    def rebuild_semantic_index(
        self,
        documents: list[DocumentRecord],
        vectors: np.ndarray,
    ) -> None:
        """Replace the in-memory document list and L2-normalized embedding matrix."""
        with self._lock:
            self._documents = list(documents)
            if not documents or vectors.size == 0:
                self._doc_matrix = None
            else:
                self._doc_matrix = np.asarray(vectors, dtype=np.float32)

    def _find_best_matching_sentence(
        self,
        doc: DocumentRecord,
        query_vec: np.ndarray,
    ) -> str:
        """Select the sentence from description + content most similar to query_vec."""
        sentences = split_sentences(f"{doc.description} {doc.content}")
        if not sentences:
            return doc.description
        if len(sentences) == 1:
            return sentences[0]

        sent_vecs = self.embedder.encode(sentences)
        sims = sent_vecs @ query_vec
        best_idx = int(np.argmax(sims))
        return sentences[best_idx]

    def search(
        self,
        query_tokens: PreprocessedTokens,
        raw_query: str,
        *,
        mode: SearchMode = "hybrid",
        limit: int = 10,
    ) -> list[ScoredDocument]:
        """Search documents in hybrid, keyword (BM25), or semantic mode."""
        if limit <= 0:
            return []

        if mode == "keyword":
            return self.bm25_engine.search(
                query_tokens,
                limit=limit,
                apply_threshold=True,
            )

        with self._lock:
            docs = list(self._documents)
            doc_matrix = self._doc_matrix

        if not docs or doc_matrix is None:
            return []

        query_vec = self.embedder.encode([raw_query])[0]
        raw_cosines = doc_matrix @ query_vec
        semantic_scores = [max(0.0, float(val)) for val in raw_cosines]

        bm25_by_id: dict[int, ScoredDocument] = {}
        if mode == "hybrid":
            bm25_count = max(1, self.bm25_engine.document_count)
            bm25_hits = self.bm25_engine.search(
                query_tokens,
                limit=bm25_count,
                apply_threshold=False,
            )
            bm25_by_id = {hit.document.id: hit for hit in bm25_hits}

        bm25_floor = self.bm25_engine.min_score_threshold
        candidates: list[tuple[float, DocumentRecord, ScoredDocument | None, float, float]] = []

        for idx, doc in enumerate(docs):
            sem_score = semantic_scores[idx]
            bm25_hit = bm25_by_id.get(doc.id)
            bm25_score = bm25_hit.bm25_score if bm25_hit is not None else 0.0

            if mode == "semantic":
                if sem_score < self.min_semantic_threshold:
                    continue
                active_score = sem_score
            else:
                passes_bm25 = bm25_score >= bm25_floor
                passes_semantic = sem_score >= self.min_semantic_threshold
                if not (passes_bm25 or passes_semantic):
                    continue
                active_score = (
                    self.hybrid_alpha * bm25_score
                    + (1.0 - self.hybrid_alpha) * sem_score
                )

            candidates.append((active_score, doc, bm25_hit, bm25_score, sem_score))

        candidates.sort(key=lambda item: (-item[0], item[1].id))
        top_candidates = candidates[:limit]

        results: list[ScoredDocument] = []
        for active_score, doc, bm25_hit, bm25_score, sem_score in top_candidates:
            signals: list[str] = []
            if bm25_score > 0.0:
                signals.append("lexical_bm25")
            if sem_score >= self.min_semantic_threshold or mode == "semantic":
                signals.append("semantic_embedding")
            if not signals:
                signals.append("lexical_bm25")

            needs_semantic_snippet = (
                bm25_hit is None or not bm25_hit.explanation.matched_terms
            )
            best_sentence = (
                self._find_best_matching_sentence(doc, query_vec)
                if needs_semantic_snippet
                else None
            )

            explanation = build_hybrid_explanation(
                query_tokens=query_tokens,
                lexical_explanation=bm25_hit.explanation if bm25_hit is not None else None,
                bm25_score=bm25_score,
                semantic_score=sem_score,
                signals=signals,
                semantic_snippet=best_sentence,
                fallback_content=doc.content,
            )

            results.append(
                ScoredDocument(
                    document=doc,
                    score=round(active_score, 4),
                    raw_score=bm25_hit.raw_score if bm25_hit is not None else 0.0,
                    explanation=explanation,
                    bm25_score=round(bm25_score, 4),
                    semantic_score=round(sem_score, 4),
                )
            )

        return results
