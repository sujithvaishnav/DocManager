"""Embedding generation abstraction backed by sentence-transformers."""

import threading
from typing import Protocol

import numpy as np

from app.repositories.document_repo import DocumentRecord


def format_document_for_embedding(doc: DocumentRecord) -> str:
    """Build the structured passage embedded for a document."""
    return f"{doc.name}. Category: {doc.category}. {doc.description} {doc.content}"


class Embedder(Protocol):
    """Protocol for text embedding backends, enabling fast mock injection in tests."""

    @property
    def model_name(self) -> str:
        """Identifier of the embedding model."""

    @property
    def dimension(self) -> int:
        """Vector dimensionality produced by encode()."""

    def encode(self, texts: list[str]) -> np.ndarray:
        """Encode texts into an L2-normalized float32 array of shape (N, dimension)."""


class SentenceTransformerEmbedder:
    """Lazy-loaded local sentence-transformers embedder."""

    def __init__(self, model_name: str = "all-MiniLM-L6-v2") -> None:
        self._model_name = model_name
        self._model = None
        self._dimension: int | None = None
        self._load_lock = threading.Lock()

    @property
    def model_name(self) -> str:
        return self._model_name

    @property
    def dimension(self) -> int:
        if self._dimension is None:
            model = self._get_model()
            dim_fn = getattr(model, "get_embedding_dimension", None) or getattr(
                model, "get_sentence_embedding_dimension"
            )
            dim = dim_fn()
            self._dimension = int(dim) if dim is not None else 384
        return self._dimension

    def _get_model(self):
        if self._model is None:
            with self._load_lock:
                if self._model is None:
                    from sentence_transformers import SentenceTransformer

                    self._model = SentenceTransformer(self._model_name)
                    dim_fn = getattr(
                        self._model, "get_embedding_dimension", None
                    ) or getattr(self._model, "get_sentence_embedding_dimension")
                    dim = dim_fn()
                    if dim is not None:
                        self._dimension = int(dim)
        return self._model

    def encode(self, texts: list[str]) -> np.ndarray:
        """Encode input strings into L2-normalized float32 embeddings."""
        if not texts:
            return np.empty((0, self.dimension), dtype=np.float32)

        model = self._get_model()
        vectors = model.encode(
            texts,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        return np.asarray(vectors, dtype=np.float32)
