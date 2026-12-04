"""FastAPI application factory, lifespan wiring, and centralized error handling."""

from contextlib import asynccontextmanager
from typing import AsyncIterator

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from app.api.routes.documents import router as documents_router
from app.api.routes.health import router as health_router
from app.config import Settings, get_settings
from app.exceptions import AppError
from app.repositories.database import DatabaseManager
from app.repositories.document_repo import DocumentRepository
from app.schemas.error import ErrorDetail, ErrorResponse
from app.services.document_service import DocumentService
from app.services.duplicate_checker import DuplicateChecker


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


def create_app(settings: Settings | None = None) -> FastAPI:
    """Create and configure the FastAPI application instance."""
    active_settings = settings or get_settings()
    db_manager = DatabaseManager(active_settings.database_path)
    document_repo = DocumentRepository(db_manager)
    duplicate_checker = DuplicateChecker(
        similarity_threshold=active_settings.duplicate_similarity_threshold
    )
    document_service = DocumentService(
        repository=document_repo,
        duplicate_checker=duplicate_checker,
    )

    @asynccontextmanager
    async def lifespan(application: FastAPI) -> AsyncIterator[None]:
        db_manager.initialize_schema()
        application.state.db = db_manager
        application.state.document_repo = document_repo
        application.state.document_service = document_service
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

    if settings is not None:
        application.dependency_overrides[get_settings] = lambda: active_settings

    _register_exception_handlers(application)
    application.include_router(health_router)
    application.include_router(documents_router)
    return application


app = create_app()
