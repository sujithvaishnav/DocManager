"""FastAPI application factory."""

from fastapi import FastAPI

from app.api.routes.health import router as health_router
from app.config import Settings, get_settings


def create_app(settings: Settings | None = None) -> FastAPI:
    """Create and configure the FastAPI application instance."""
    active_settings = settings or get_settings()

    application = FastAPI(
        title=active_settings.app_name,
        version="0.1.0",
        description="Document Intelligence & Search System API",
    )

    if settings is not None:
        application.dependency_overrides[get_settings] = lambda: active_settings

    application.include_router(health_router)
    return application


app = create_app()
