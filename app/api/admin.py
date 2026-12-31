"""HR Admin audit log and operational statistics endpoints."""

from __future__ import annotations

import json

from fastapi import APIRouter, Depends, Query

from app.core.dependencies import get_audit_repo, require_role
from app.core.security import Role
from app.db.models import User
from app.db.repository import AuditLogRepository
from app.schemas.admin import AdminAuditResponse, AdminStatsResponse, AuditLogItem

router = APIRouter(prefix="/admin", tags=["admin"])


def _parse_json_list(raw: str | None) -> list[str]:
    if not raw:
        return []
    try:
        parsed = json.loads(raw)
        return [str(item) for item in parsed] if isinstance(parsed, list) else []
    except ValueError:
        return []


@router.get("/audit", response_model=AdminAuditResponse)
def list_audit_logs(
    limit: int = Query(default=50, ge=1, le=500),
    offset: int = Query(default=0, ge=0),
    outcome: str | None = Query(default=None),
    refused: bool | None = Query(default=None),
    event_type: str | None = Query(default=None),
    _admin_user: User = Depends(require_role(Role.HR_ADMIN)),
    audit_repo: AuditLogRepository = Depends(get_audit_repo),
) -> AdminAuditResponse:
    """List PII-redacted audit trail entries (hr_admin only)."""
    rows = audit_repo.list_recent(
        limit=limit,
        offset=offset,
        outcome=outcome,
        refused=refused,
        event_type=event_type,
    )
    items = [
        AuditLogItem(
            id=row.id,
            request_id=row.request_id,
            user_id=row.user_id,
            username=row.username,
            user_role=row.user_role,
            event_type=row.event_type,
            redacted_query=row.redacted_query,
            outcome=row.outcome,
            retrieved_doc_ids=_parse_json_list(row.retrieved_doc_ids_json),
            guardrails_triggered=_parse_json_list(row.guardrails_triggered_json),
            support_score=row.support_score,
            refused=bool(row.refused),
            latency_ms=row.latency_ms,
            created_at=row.created_at,
        )
        for row in rows
    ]
    return AdminAuditResponse(items=items, limit=limit, offset=offset)


@router.get("/stats", response_model=AdminStatsResponse)
def get_audit_stats(
    _admin_user: User = Depends(require_role(Role.HR_ADMIN)),
    audit_repo: AuditLogRepository = Depends(get_audit_repo),
) -> AdminStatsResponse:
    """Return aggregate refusal, blocked injection, and latency stats (hr_admin only)."""
    stats = audit_repo.get_stats()
    return AdminStatsResponse(**stats)
