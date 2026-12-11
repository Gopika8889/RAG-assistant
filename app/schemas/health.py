"""Health check response schemas."""

from typing import Literal

from pydantic import BaseModel


class HealthResponse(BaseModel):
    """Service health and dependency readiness report."""

    status: Literal["ok", "degraded"]
    app_name: str
    environment: str
    database: Literal["ok", "error"]
    llm_provider: str
