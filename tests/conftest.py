"""Shared pytest fixtures for Phase 1 tests."""

from collections.abc import Generator
from pathlib import Path

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from sqlalchemy.orm import Session

from app.core.config import Settings
from app.main import create_app


@pytest.fixture()
def test_settings(tmp_path: Path) -> Settings:
    """Return isolated test Settings backed by a temporary SQLite database."""
    db_file = tmp_path / "test_rag.db"
    return Settings(
        app_name="Test Enterprise RAG",
        app_env="test",
        log_level="INFO",
        jwt_secret_key="unit-test-secret-key-minimum-32-chars!!",
        jwt_algorithm="HS256",
        access_token_expire_minutes=30,
        database_url=f"sqlite:///{db_file.as_posix()}",
        llm_provider="mock",
    )


@pytest.fixture()
def app(test_settings: Settings) -> FastAPI:
    """Create a FastAPI application configured for testing."""
    return create_app(test_settings)


@pytest.fixture()
def client(app: FastAPI) -> Generator[TestClient, None, None]:
    """Yield a TestClient with FastAPI lifespan events executed."""
    with TestClient(app) as test_client:
        yield test_client


@pytest.fixture()
def db_session(app: FastAPI, client: TestClient) -> Generator[Session, None, None]:
    """Yield a SQLAlchemy session connected to the initialized test DB."""
    session_factory = app.state.session_factory
    session: Session = session_factory()
    try:
        yield session
    finally:
        session.close()
