"""Unit tests for password hashing, JWT tokens, and RBAC role hierarchy."""

from datetime import timedelta

import pytest

from app.core.config import Settings
from app.core.security import (
    InvalidTokenError,
    Role,
    allowed_document_roles,
    create_access_token,
    decode_access_token,
    hash_password,
    verify_password,
)


def test_password_hashing_round_trip() -> None:
    hashed = hash_password("SuperSecret!2026")
    assert hashed != "SuperSecret!2026"
    assert verify_password("SuperSecret!2026", hashed) is True
    assert verify_password("WrongPassword", hashed) is False


def test_jwt_round_trip_and_invalid_tokens(test_settings: Settings) -> None:
    token = create_access_token(
        subject="alice.emp",
        role=Role.EMPLOYEE,
        settings=test_settings,
    )
    payload = decode_access_token(token, test_settings)
    assert payload.sub == "alice.emp"
    assert payload.role == Role.EMPLOYEE

    with pytest.raises(InvalidTokenError):
        decode_access_token(f"{token}tampered", test_settings)

    expired_token = create_access_token(
        subject="alice.emp",
        role=Role.EMPLOYEE,
        settings=test_settings,
        expires_delta=timedelta(seconds=-5),
    )
    with pytest.raises(InvalidTokenError):
        decode_access_token(expired_token, test_settings)


def test_role_document_access_hierarchy() -> None:
    assert allowed_document_roles(Role.EMPLOYEE) == ["employee"]
    assert allowed_document_roles(Role.MANAGER) == ["employee", "manager"]
    assert allowed_document_roles(Role.HR_ADMIN) == ["employee", "manager", "hr_admin"]
