"""Common API error and health response schemas."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel


class ErrorResponse(BaseModel):
    error_code: str
    message: str
    request_id: str | None = None


class HealthResponse(BaseModel):
    status: str
    components: dict[str, Any]
    memory: dict[str, Any]
