"""Pydantic schemas for /admin/audit and /admin/stats endpoints."""

from __future__ import annotations

from datetime import datetime

from pydantic import BaseModel


class AuditLogItem(BaseModel):
    """Sanitized audit log record returned to HR admins."""

    id: int
    request_id: str
    user_id: int | None = None
    username: str | None = None
    user_role: str | None = None
    event_type: str
    redacted_query: str | None = None
    outcome: str
    retrieved_doc_ids: list[str]
    guardrails_triggered: list[str]
    support_score: float | None = None
    refused: bool
    latency_ms: float | None = None
    created_at: datetime


class AdminAuditResponse(BaseModel):
    """Paginated audit log response."""

    items: list[AuditLogItem]
    limit: int
    offset: int


class AdminStatsResponse(BaseModel):
    """Aggregate operational and guardrail statistics."""

    total_events: int
    total_ask_requests: int
    refused_count: int
    blocked_injections_count: int
    average_latency_ms: float
