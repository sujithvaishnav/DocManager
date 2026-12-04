"""Pydantic schemas for keyword search and natural-language query APIs."""

from typing import Literal
from pydantic import BaseModel, ConfigDict, Field


class NaturalLanguageQueryRequest(BaseModel):
    """Request payload for natural-language question search."""

    query: str = Field(..., description="Natural-language question or search prompt.")
    limit: int = Field(
        default=10,
        ge=1,
        le=50,
        description="Maximum number of ranked documents to return.",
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


class SearchResultItem(BaseModel):
    """Single ranked document hit returned by search and NL query endpoints."""

    id: int
    name: str
    category: str
    description: str
    score: float
    raw_score: float
    explanation: ExplanationResponse


class SearchResponse(BaseModel):
    """Unified response envelope for keyword search and NL query endpoints."""

    query: str
    query_type: Literal["keyword", "natural_language"]
    interpreted_terms: list[str]
    total_results: int
    message: str
    results: list[SearchResultItem]
