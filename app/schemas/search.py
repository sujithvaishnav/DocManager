"""Pydantic schemas for keyword search and natural-language query APIs."""

from typing import Literal
from pydantic import BaseModel, ConfigDict, Field

SearchMode = Literal["hybrid", "keyword", "semantic"]


class NaturalLanguageQueryRequest(BaseModel):
    """Request payload for natural-language question search."""

    query: str = Field(..., description="Natural-language question or search prompt.")
    limit: int = Field(
        default=10,
        ge=1,
        le=50,
        description="Maximum number of ranked documents to return.",
    )
    mode: SearchMode = Field(
        default="hybrid",
        description="Retrieval mode: 'hybrid' (BM25 + semantic), 'keyword' (BM25), or 'semantic'.",
    )


class ExplanationResponse(BaseModel):
    """Structured explanation detailing why a document matched a query."""

    model_config = ConfigDict(from_attributes=True)

    matched_terms: list[str]
    matched_fields: list[str]
    field_contributions: dict[str, float]
    query_coverage: str
    snippet: str
    summary: str
    retrieval_signals: list[str] = Field(default_factory=lambda: ["lexical_bm25"])


class SearchResultItem(BaseModel):
    """Single ranked document hit returned by search and NL query endpoints."""

    id: int
    name: str
    category: str
    description: str
    score: float
    raw_score: float
    bm25_score: float = 0.0
    semantic_score: float = 0.0
    explanation: ExplanationResponse


class SearchResponse(BaseModel):
    """Unified response envelope for keyword search and NL query endpoints."""

    query: str
    query_type: Literal["keyword", "natural_language"]
    search_mode: SearchMode = "hybrid"
    interpreted_terms: list[str]
    total_results: int
    message: str
    results: list[SearchResultItem]
