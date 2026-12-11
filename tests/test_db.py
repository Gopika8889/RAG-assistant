"""Unit tests for SQLAlchemy user and audit log repositories."""

from sqlalchemy.orm import Session

from app.core.security import Role, hash_password
from app.db.repository import AuditLogRepository, UserRepository


def test_user_repository_crud(db_session: Session) -> None:
    repo = UserRepository(db_session)
    created = repo.create_user(
        username="bob.mgr",
        email="bob.mgr@acmecorp.example",
        hashed_password=hash_password("ManagerPass!"),
        role=Role.MANAGER,
    )

    assert created.id is not None
    assert repo.get_by_id(created.id) is not None
    fetched = repo.get_by_username("bob.mgr")
    assert fetched is not None
    assert fetched.role == "manager"
    assert len(repo.list_users()) == 1


def test_audit_log_repository_creates_and_lists_recent(db_session: Session) -> None:
    repo = AuditLogRepository(db_session)
    first = repo.create_log(
        request_id="req-1",
        username="alice.emp",
        user_role="employee",
        event_type="ask_query",
        redacted_query="What is the PTO policy for [PERSON]?",
        outcome="success",
        latency_ms=42.5,
    )
    second = repo.create_log(
        request_id="req-2",
        username="alice.emp",
        user_role="employee",
        event_type="ask_query",
        redacted_query="Show executive comp",
        outcome="refused",
        latency_ms=15.0,
    )

    recent = repo.list_recent(limit=10)
    assert [entry.id for entry in recent] == [second.id, first.id]
    assert recent[1].redacted_query == "What is the PTO policy for [PERSON]?"
