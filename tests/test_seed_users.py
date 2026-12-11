"""Tests for the demo user seed script."""

from pathlib import Path

import pytest

from app.core.config import get_settings
from app.db.repository import UserRepository
from app.db.session import create_db_engine, create_session_factory
from scripts.seed_users import seed_users


def test_seed_users_is_idempotent(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    db_file = tmp_path / "seed_test.db"
    monkeypatch.setenv("JWT_SECRET_KEY", "seed-test-secret-key-at-least-32-chars")
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{db_file.as_posix()}")
    get_settings.cache_clear()

    try:
        created_first = seed_users()
        created_second = seed_users()
    finally:
        get_settings.cache_clear()

    assert created_first == 3
    assert created_second == 0

    engine = create_db_engine(f"sqlite:///{db_file.as_posix()}")
    session_factory = create_session_factory(engine)
    with session_factory() as session:
        users = UserRepository(session).list_users()
    engine.dispose()

    assert {u.username: u.role for u in users} == {
        "alice.emp": "employee",
        "bob.mgr": "manager",
        "carol.hr": "hr_admin",
    }
