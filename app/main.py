"""FastAPI application factory, lifespan wiring, and centralized error handling."""

from contextlib import asynccontextmanager
from typing import AsyncIterator

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from app.api.routes.documents import router as documents_router
from app.api.routes.health import router as health_router
from app.api.routes.search import router as search_router
from app.config import Settings, get_settings
from app.exceptions import AppError
from app.repositories.database import DatabaseManager
from app.repositories.document_repo import DocumentRepository
from app.schemas.error import ErrorDetail, ErrorResponse
from app.search.bm25_engine import BM25SearchEngine, FieldWeights
from app.search.embedder import Embedder, SentenceTransformerEmbedder
from app.search.hybrid_engine import HybridSearchEngine
from app.search.preprocessor import TextPreprocessor
from app.services.document_service import DocumentService
from app.services.duplicate_checker import DuplicateChecker
from app.services.search_service import SearchService


def _error_json_response(
    *,
    status_code: int,
    code: str,
    message: str,
    details: dict | None = None,
) -> JSONResponse:
    body = ErrorResponse(
        error=ErrorDetail(code=code, message=message, details=details or {})
    )
    return JSONResponse(status_code=status_code, content=body.model_dump())


def _register_exception_handlers(application: FastAPI) -> None:
    @application.exception_handler(AppError)
    async def handle_app_error(_request: Request, exc: AppError) -> JSONResponse:
        return _error_json_response(
            status_code=exc.status_code,
            code=exc.code,
            message=exc.message,
            details=exc.details,
        )

    @application.exception_handler(RequestValidationError)
    async def handle_validation_error(
        _request: Request,
        exc: RequestValidationError,
    ) -> JSONResponse:
        cleaned_errors = [
            {
                "loc": list(err.get("loc", ())),
                "msg": str(err.get("msg", "Invalid value")),
                "type": str(err.get("type", "value_error")),
            }
            for err in exc.errors()
        ]
        return _error_json_response(
            status_code=422,
            code="VALIDATION_ERROR",
            message="Request validation failed.",
            details={"errors": cleaned_errors},
        )

    @application.exception_handler(Exception)
    async def handle_unexpected_error(
        _request: Request,
        _exc: Exception,
    ) -> JSONResponse:
        return _error_json_response(
            status_code=500,
            code="INTERNAL_SERVER_ERROR",
            message="An unexpected internal error occurred.",
        )


def create_app(
    settings: Settings | None = None,
    *,
    embedder: Embedder | None = None,
) -> FastAPI:
    """Create and configure the FastAPI application instance."""
    active_settings = settings or get_settings()
    db_manager = DatabaseManager(active_settings.database_path)
    document_repo = DocumentRepository(db_manager)
    duplicate_checker = DuplicateChecker(
        similarity_threshold=active_settings.duplicate_similarity_threshold
    )

    preprocessor = TextPreprocessor()
    bm25_engine = BM25SearchEngine(
        preprocessor=preprocessor,
        field_weights=FieldWeights(
            name=active_settings.bm25_weight_name,
            description=active_settings.bm25_weight_description,
            category=active_settings.bm25_weight_category,
            content=active_settings.bm25_weight_content,
        ),
        norm_k=active_settings.bm25_norm_k,
        min_score_threshold=active_settings.min_score_threshold,
    )
    active_embedder = embedder or SentenceTransformerEmbedder(
        model_name=active_settings.embedding_model_name
    )
    hybrid_engine = HybridSearchEngine(
        bm25_engine=bm25_engine,
        embedder=active_embedder,
        hybrid_alpha=active_settings.hybrid_alpha,
        min_semantic_threshold=active_settings.min_semantic_threshold,
    )
    search_service = SearchService(
        repository=document_repo,
        preprocessor=preprocessor,
        engine=hybrid_engine,
        default_limit=active_settings.default_search_limit,
    )
    document_service = DocumentService(
        repository=document_repo,
        duplicate_checker=duplicate_checker,
        on_change=search_service.invalidate_index,
    )

    @asynccontextmanager
    async def lifespan(application: FastAPI) -> AsyncIterator[None]:
        db_manager.initialize_schema()
        search_service.rebuild_index()
        application.state.db = db_manager
        application.state.document_repo = document_repo
        application.state.document_service = document_service
        application.state.search_service = search_service
        yield

    application = FastAPI(
        title=active_settings.app_name,
        version="0.1.0",
        description="Document Intelligence & Search System API",
        lifespan=lifespan,
    )
    application.state.db = db_manager
    application.state.document_repo = document_repo
    application.state.document_service = document_service
    application.state.search_service = search_service

    if settings is not None:
        application.dependency_overrides[get_settings] = lambda: active_settings

    _register_exception_handlers(application)
    application.include_router(health_router)
    # Register static search/query routes before /documents/{doc_id}.
    application.include_router(search_router)
    application.include_router(documents_router)
    return application


app = create_app()
