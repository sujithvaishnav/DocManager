"""Two-tier duplicate detection using normalized keys and TF-IDF cosine similarity."""

from collections import Counter
import math
import re
from typing import Iterable

from app.exceptions import DuplicateDocumentError
from app.repositories.document_repo import DocumentRecord, normalize_key

_BASIC_STOPWORDS = frozenset(
    {
        "a", "an", "and", "are", "as", "at", "be", "by", "for", "from",
        "in", "into", "is", "it", "of", "on", "or", "that", "the", "this",
        "to", "was", "were", "with",
    }
)


def _tokenize_for_similarity(text: str) -> list[str]:
    """Tokenize text into lowercase alphanumeric words excluding basic filler."""
    tokens = re.findall(r"[a-z0-9]+", text.lower())
    filtered = [tok for tok in tokens if tok not in _BASIC_STOPWORDS]
    return filtered if filtered else tokens


def compute_tfidf_cosine_against_corpus(
    candidate_text: str,
    existing_texts: list[str],
) -> list[float]:
    """Compute TF-IDF cosine similarity between candidate_text and each existing text."""
    if not existing_texts:
        return []

    candidate_tokens = _tokenize_for_similarity(candidate_text)
    if not candidate_tokens:
        return [0.0] * len(existing_texts)

    doc_tokens_list = [_tokenize_for_similarity(text) for text in existing_texts]
    all_docs = [candidate_tokens, *doc_tokens_list]
    n_docs = len(all_docs)

    df: Counter[str] = Counter()
    for tokens in all_docs:
        df.update(set(tokens))

    idf = {
        term: math.log((n_docs + 1) / (freq + 1)) + 1.0
        for term, freq in df.items()
    }

    def to_unit_tfidf(tokens: Iterable[str]) -> dict[str, float]:
        tf = Counter(tokens)
        if not tf:
            return {}
        vec = {term: count * idf[term] for term, count in tf.items()}
        norm = math.sqrt(sum(val * val for val in vec.values()))
        if norm == 0.0:
            return {}
        return {term: val / norm for term, val in vec.items()}

    candidate_vec = to_unit_tfidf(candidate_tokens)
    if not candidate_vec:
        return [0.0] * len(existing_texts)

    similarities: list[float] = []
    for tokens in doc_tokens_list:
        existing_vec = to_unit_tfidf(tokens)
        dot = sum(
            weight * existing_vec.get(term, 0.0)
            for term, weight in candidate_vec.items()
        )
        similarities.append(min(1.0, max(0.0, dot)))

    return similarities


class DuplicateChecker:
    """Checks exact normalized (name, category) and near-duplicate similarity."""

    def __init__(self, similarity_threshold: float = 0.85) -> None:
        self.similarity_threshold = similarity_threshold

    def check_for_duplicate(
        self,
        *,
        name: str,
        category: str,
        description: str,
        existing_in_category: list[DocumentRecord],
    ) -> None:
        """Raise DuplicateDocumentError on exact or TF-IDF near-duplicate match."""
        if not existing_in_category:
            return

        name_norm = normalize_key(name)
        for existing in existing_in_category:
            if existing.name_normalized == name_norm:
                raise DuplicateDocumentError(
                    f"A document named '{existing.name}' already exists in category '{existing.category}'.",
                    details={
                        "reason": "exact_name_category_match",
                        "conflicting_document_id": existing.id,
                        "conflicting_name": existing.name,
                    },
                )

        candidate_summary = f"{name} {description}"
        existing_summaries = [
            f"{doc.name} {doc.description}" for doc in existing_in_category
        ]
        similarities = compute_tfidf_cosine_against_corpus(
            candidate_summary,
            existing_summaries,
        )

        for existing, sim in zip(existing_in_category, similarities):
            if sim >= self.similarity_threshold:
                raise DuplicateDocumentError(
                    (
                        f"Near-duplicate document detected: '{existing.name}' in category "
                        f"'{existing.category}' (TF-IDF similarity {sim:.2f})."
                    ),
                    details={
                        "reason": "near_duplicate_similarity",
                        "conflicting_document_id": existing.id,
                        "conflicting_name": existing.name,
                        "similarity": round(sim, 4),
                        "threshold": self.similarity_threshold,
                    },
                )
