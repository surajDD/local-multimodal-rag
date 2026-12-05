"""System health check route."""

from __future__ import annotations

from fastapi import APIRouter, Depends, Response, status

from Api.schemas.common import HealthResponse
from Core.config import Settings, get_settings
from Core.health import run_full_health_check

router = APIRouter(tags=["Health"])


@router.get("/health", response_model=HealthResponse)
def health_check(
    response: Response,
    settings: Settings = Depends(get_settings),
) -> HealthResponse:
    report = run_full_health_check(settings=settings)
    if report["status"] == "unhealthy":
        response.status_code = status.HTTP_503_SERVICE_UNAVAILABLE
    return HealthResponse(**report)
