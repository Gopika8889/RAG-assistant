"""Repository classes for database operations on users and audit logs."""

from sqlalchemy import select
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
            latency_ms=latency_ms,
        )
        self._session.add(entry)
        self._session.commit()
        self._session.refresh(entry)
        return entry

    def list_recent(self, limit: int = 100) -> list[AuditLog]:
        """Return the most recent audit log entries."""
        stmt = select(AuditLog).order_by(AuditLog.id.desc()).limit(limit)
        return list(self._session.scalars(stmt).all())
