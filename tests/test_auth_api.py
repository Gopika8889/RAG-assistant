"""API tests for /health, /auth/login, /auth/me, and RBAC dependency guards."""

from fastapi import Depends, FastAPI
from fastapi.testclient import TestClient
from sqlalchemy.orm import Session

from app.core.dependencies import require_role
from app.core.security import Role, hash_password
from app.db.models import User
from app.db.repository import AuditLogRepository, UserRepository


def _create_user(
    db_session: Session,
    *,
    username: str,
    role: Role,
    password: str = "SecretPass!2026",
    is_active: bool = True,
) -> User:
    repo = UserRepository(db_session)
    return repo.create_user(
        username=username,
        email=f"{username}@acmecorp.example",
        hashed_password=hash_password(password),
        role=role,
        is_active=is_active,
    )


def test_health_endpoint(client: TestClient) -> None:
    response = client.get("/health", headers={"X-Request-ID": "trace-health-1"})
    assert response.status_code == 200
    assert response.headers["X-Request-ID"] == "trace-health-1"
    body = response.json()
    assert body["status"] == "ok"
    assert body["database"] == "ok"
    assert body["llm_provider"] == "mock"


def test_login_success_and_me_endpoint(client: TestClient, db_session: Session) -> None:
    _create_user(db_session, username="alice.emp", role=Role.EMPLOYEE)

    login_resp = client.post(
        "/auth/login",
        json={"username": "alice.emp", "password": "SecretPass!2026"},
    )
    assert login_resp.status_code == 200
    token_data = login_resp.json()
    assert token_data["token_type"] == "bearer"
    assert token_data["role"] == "employee"

    me_resp = client.get(
        "/auth/me",
        headers={"Authorization": f"Bearer {token_data['access_token']}"},
    )
    assert me_resp.status_code == 200
    me_data = me_resp.json()
    assert me_data["username"] == "alice.emp"
    assert me_data["role"] == "employee"

    logs = AuditLogRepository(db_session).list_recent()
    assert len(logs) == 1
    assert logs[0].event_type == "auth_login"
    assert logs[0].outcome == "success"


def test_login_invalid_credentials_and_inactive_user(
    client: TestClient,
    db_session: Session,
) -> None:
    _create_user(db_session, username="inactive.user", role=Role.EMPLOYEE, is_active=False)

    bad_resp = client.post(
        "/auth/login",
        json={"username": "inactive.user", "password": "WrongPassword"},
    )
    assert bad_resp.status_code == 401

    inactive_resp = client.post(
        "/auth/login",
        json={"username": "inactive.user", "password": "SecretPass!2026"},
    )
    assert inactive_resp.status_code == 403

    logs = AuditLogRepository(db_session).list_recent()
    assert [log.outcome for log in logs] == ["account_inactive", "auth_failed"]


def test_me_requires_valid_bearer_token(client: TestClient) -> None:
    assert client.get("/auth/me").status_code == 401
    assert (
        client.get("/auth/me", headers={"Authorization": "Bearer invalid.jwt.token"}).status_code
        == 401
    )


def test_require_role_guard(app: FastAPI, client: TestClient, db_session: Session) -> None:
    @app.get("/admin-only-test")
    def admin_only_probe(
        current_user: User = Depends(require_role(Role.HR_ADMIN)),
    ) -> dict[str, str]:
        return {"username": current_user.username}

    _create_user(db_session, username="alice.emp", role=Role.EMPLOYEE)
    _create_user(db_session, username="carol.hr", role=Role.HR_ADMIN)

    emp_token = client.post(
        "/auth/login",
        json={"username": "alice.emp", "password": "SecretPass!2026"},
    ).json()["access_token"]
    hr_token = client.post(
        "/auth/login",
        json={"username": "carol.hr", "password": "SecretPass!2026"},
    ).json()["access_token"]

    denied = client.get(
        "/admin-only-test",
        headers={"Authorization": f"Bearer {emp_token}"},
    )
    assert denied.status_code == 403

    allowed = client.get(
        "/admin-only-test",
        headers={"Authorization": f"Bearer {hr_token}"},
    )
    assert allowed.status_code == 200
    assert allowed.json() == {"username": "carol.hr"}
