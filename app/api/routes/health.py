"""Health check endpoint verifying app and SQLite readiness."""

from fastapi import APIRouter, Depends, Request
from fastapi.responses import JSONResponse

from app.config import Settings, get_settings
from app.exceptions import DatabaseError
from app.repositories.database import DatabaseManager

router = APIRouter(tags=["health"])


@router.get("/health")
def health_check(
    request: Request,
    settings: Settings = Depends(get_settings),
) -> JSONResponse:
    """Return application liveness and SQLite database connectivity status."""
    db: DatabaseManager = request.app.state.db
    try:
        connected = db.check_connection()
    except DatabaseError as exc:
        return JSONResponse(
            status_code=503,
            content={
                "status": "error",
                "app": settings.app_name,
                "environment": settings.environment,
                "database": "unavailable",
                "error": exc.details.get("reason", exc.message),
            },
        )

    if not connected:
        return JSONResponse(
            status_code=503,
            content={
                "status": "error",
                "app": settings.app_name,
                "environment": settings.environment,
                "database": "unavailable",
            },
        )

    return JSONResponse(
        status_code=200,
        content={
            "status": "ok",
            "app": settings.app_name,
            "environment": settings.environment,
            "database": "connected",
        },
    )
