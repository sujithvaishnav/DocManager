"""FastAPI routes for keyword search and natural-language queries."""

from typing import Annotated

from fastapi import APIRouter, Depends, Query

from app.api.dependencies import get_search_service
from app.schemas.search import (
    ExplanationResponse,
    NaturalLanguageQueryRequest,
    SearchMode,
    SearchResponse,
    SearchResultItem,
)
from app.services.search_service import SearchOutcome, SearchService

router = APIRouter(prefix="/documents", tags=["search"])


def _to_search_response(outcome: SearchOutcome) -> SearchResponse:
    items = [
        SearchResultItem(
            id=hit.document.id,
            name=hit.document.name,
            category=hit.document.category,
            description=hit.document.description,
            score=hit.score,
            raw_score=hit.raw_score,
            bm25_score=hit.bm25_score,
            semantic_score=hit.semantic_score,
            explanation=ExplanationResponse.model_validate(hit.explanation),
        )
        for hit in outcome.results
    ]
    return SearchResponse(
        query=outcome.query,
        query_type=outcome.query_type,
        search_mode=outcome.search_mode,
        interpreted_terms=outcome.interpreted_terms,
        total_results=len(items),
        message=outcome.message,
        results=items,
    )


@router.get("/search", response_model=SearchResponse)
def search_documents(
    q: Annotated[str, Query(description="Keyword search query.")],
    limit: Annotated[
        int,
        Query(ge=1, le=50, description="Maximum number of ranked documents to return."),
    ] = 10,
    mode: Annotated[
        SearchMode,
        Query(description="Retrieval mode: hybrid, keyword (BM25), or semantic."),
    ] = "hybrid",
    service: SearchService = Depends(get_search_service),
) -> SearchResponse:
    """Search documents using hybrid (BM25 + semantic), keyword, or semantic retrieval."""
    outcome = service.search_keywords(q, mode=mode, limit=limit)
    return _to_search_response(outcome)


@router.post("/query", response_model=SearchResponse)
def query_documents_natural_language(
    payload: NaturalLanguageQueryRequest,
    service: SearchService = Depends(get_search_service),
) -> SearchResponse:
    """Retrieve and rank documents for a natural-language question with explanations."""
    outcome = service.query_natural_language(
        payload.query,
        mode=payload.mode,
        limit=payload.limit,
    )
    return _to_search_response(outcome)
