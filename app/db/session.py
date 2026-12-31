"""SQLAlchemy engine and session helpers."""

from pathlib import Path

from sqlalchemy import Engine, create_engine, text
from sqlalchemy.orm import Session, sessionmaker

from app.db.models import Base


def _ensure_sqlite_directory(database_url: str) -> None:
    """Create parent directory for file-backed SQLite databases if needed."""
    if not database_url.startswith("sqlite:///"):
        return
    raw_path = database_url.removeprefix("sqlite:///")
    if raw_path in ("", ":memory:"):
        return
    db_path = Path(raw_path)
    db_path.parent.mkdir(parents=True, exist_ok=True)


def create_db_engine(database_url: str) -> Engine:
    """Create a configured SQLAlchemy Engine for SQLite or other backends."""
    _ensure_sqlite_directory(database_url)
    connect_args: dict[str, object] = {}
    if database_url.startswith("sqlite"):
        connect_args["check_same_thread"] = False
    return create_engine(database_url, connect_args=connect_args, future=True)


def create_session_factory(engine: Engine) -> sessionmaker[Session]:
    """Build a SQLAlchemy sessionmaker bound to the provided engine."""
    return sessionmaker(bind=engine, autoflush=False, autocommit=False, expire_on_commit=False)


def _ensure_audit_log_columns(engine: Engine) -> None:
    """Add Phase 4 audit columns if upgrading an existing SQLite audit_logs table."""
    if engine.dialect.name != "sqlite":
        return
    expected_columns = {
        "retrieved_doc_ids_json": "TEXT",
        "guardrails_triggered_json": "TEXT",
        "support_score": "FLOAT",
        "refused": "BOOLEAN NOT NULL DEFAULT 0",
    }
    with engine.begin() as conn:
        rows = conn.execute(text("PRAGMA table_info(audit_logs)")).fetchall()
        existing = {row[1] for row in rows}
        for col_name, col_ddl in expected_columns.items():
            if col_name not in existing:
                conn.execute(text(f"ALTER TABLE audit_logs ADD COLUMN {col_name} {col_ddl}"))


def init_db(engine: Engine) -> None:
    """Create all database tables if they do not exist and ensure Phase 4 columns."""
    Base.metadata.create_all(bind=engine)
    _ensure_audit_log_columns(engine)
