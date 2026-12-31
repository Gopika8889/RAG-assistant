"""Repository classes for database operations on users and audit logs."""

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.core.security import Role
from app.db.models import AuditLog, User


class UserRepository:
    """Data access operations for User records."""

    def __init__(self, session: Session) -> None:
        self._session = session

    def get_by_id(self, user_id: int) -> User | None:
        """Fetch a user by primary key."""
        return self._session.get(User, user_id)

    def get_by_username(self, username: str) -> User | None:
        """Fetch a user by unique username."""
        stmt = select(User).where(User.username == username)
        return self._session.scalar(stmt)

    def create_user(
        self,
        *,
        username: str,
        email: str,
        hashed_password: str,
        role: Role,
        is_active: bool = True,
    ) -> User:
        """Persist a new user and return the refreshed ORM object."""
        user = User(
            username=username,
            email=email,
            hashed_password=hashed_password,
            role=role.value,
            is_active=is_active,
        )
        self._session.add(user)
        self._session.commit()
        self._session.refresh(user)
        return user

    def list_users(self) -> list[User]:
        """Return all users ordered by ID."""
        stmt = select(User).order_by(User.id)
        return list(self._session.scalars(stmt).all())


class AuditLogRepository:
    """Data access operations for PII-redacted AuditLog records."""

    def __init__(self, session: Session) -> None:
        self._session = session

    def create_log(
        self,
        *,
        request_id: str,
        event_type: str,
        outcome: str,
        user_id: int | None = None,
        username: str | None = None,
        user_role: str | None = None,
        redacted_query: str | None = None,
        citations_json: str | None = None,
        retrieved_doc_ids_json: str | None = None,
        guardrails_triggered_json: str | None = None,
        support_score: float | None = None,
        refused: bool = False,
        latency_ms: float | None = None,
    ) -> AuditLog:
        """Insert a new audit log entry."""
        entry = AuditLog(
            request_id=request_id,
            user_id=user_id,
            username=username,
            user_role=user_role,
            event_type=event_type,
            redacted_query=redacted_query,
            outcome=outcome,
            citations_json=citations_json,
            retrieved_doc_ids_json=retrieved_doc_ids_json,
            guardrails_triggered_json=guardrails_triggered_json,
            support_score=support_score,
            refused=refused,
            latency_ms=latency_ms,
        )
        self._session.add(entry)
        self._session.commit()
        self._session.refresh(entry)
        return entry

    def list_recent(
        self,
        limit: int = 100,
        offset: int = 0,
        *,
        outcome: str | None = None,
        refused: bool | None = None,
        event_type: str | None = None,
    ) -> list[AuditLog]:
        """Return recent audit log entries with optional filtering and pagination."""
        stmt = select(AuditLog)
        if outcome is not None:
            stmt = stmt.where(AuditLog.outcome == outcome)
        if refused is not None:
            stmt = stmt.where(AuditLog.refused.is_(refused))
        if event_type is not None:
            stmt = stmt.where(AuditLog.event_type == event_type)
        stmt = stmt.order_by(AuditLog.id.desc()).offset(offset).limit(limit)
        return list(self._session.scalars(stmt).all())

    def get_stats(self) -> dict[str, int | float]:
        """Compute aggregate audit statistics across logged /ask and auth events."""
        total_events = self._session.scalar(select(func.count(AuditLog.id))) or 0
        ask_count = (
            self._session.scalar(
                select(func.count(AuditLog.id)).where(AuditLog.event_type == "ask_query")
            )
            or 0
        )
        refused_count = (
            self._session.scalar(
                select(func.count(AuditLog.id)).where(
                    AuditLog.event_type == "ask_query",
                    AuditLog.refused.is_(True),
                )
            )
            or 0
        )
        blocked_injections_count = (
            self._session.scalar(
                select(func.count(AuditLog.id)).where(
                    AuditLog.outcome == "blocked_injection"
                )
            )
            or 0
        )
        avg_latency = self._session.scalar(
            select(func.avg(AuditLog.latency_ms)).where(
                AuditLog.event_type == "ask_query",
                AuditLog.latency_ms.is_not(None),
            )
        )
        return {
            "total_events": int(total_events),
            "total_ask_requests": int(ask_count),
            "refused_count": int(refused_count),
            "blocked_injections_count": int(blocked_injections_count),
            "average_latency_ms": round(float(avg_latency or 0.0), 2),
        }
