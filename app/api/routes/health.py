"""Health check endpoint."""

from fastapi import APIRouter, Depends

from app.config import Settings, get_settings

router = APIRouter(tags=["health"])


@router.get("/health")
def health_check(settings: Settings = Depends(get_settings)) -> dict[str, str]:
    """Return basic application liveness information."""
    return {
        "status": "ok",
        "app": settings.app_name,
        "environment": settings.environment,
    }
