"""Seed initial Acme Corp demo users for employee, manager, and hr_admin roles."""

import argparse
from dataclasses import dataclass

from app.core.config import get_settings
from app.core.logging import configure_logging, get_logger
from app.core.security import Role, hash_password
from app.db.repository import UserRepository
from app.db.session import create_db_engine, create_session_factory, init_db

logger = get_logger(__name__)


@dataclass(frozen=True)
class SeedUserSpec:
    """Specification for a seeded demo user account."""

    username: str
    email: str
    password: str
    role: Role


DEFAULT_DEMO_USERS: tuple[SeedUserSpec, ...] = (
    SeedUserSpec(
        username="alice.emp",
        email="alice.emp@acmecorp.example",
        password="EmployeePass!2026",
        role=Role.EMPLOYEE,
    ),
    SeedUserSpec(
        username="bob.mgr",
        email="bob.mgr@acmecorp.example",
        password="ManagerPass!2026",
        role=Role.MANAGER,
    ),
    SeedUserSpec(
        username="carol.hr",
        email="carol.hr@acmecorp.example",
        password="HrAdminPass!2026",
        role=Role.HR_ADMIN,
    ),
)


def seed_users(specs: tuple[SeedUserSpec, ...] = DEFAULT_DEMO_USERS) -> int:
    """Insert demo users idempotently and return the count of newly created accounts."""
    settings = get_settings()
    configure_logging(settings.log_level)

    engine = create_db_engine(settings.database_url)
    init_db(engine)
    session_factory = create_session_factory(engine)

    created = 0
    with session_factory() as session:
        repo = UserRepository(session)
        for spec in specs:
            if repo.get_by_username(spec.username) is not None:
                logger.info(
                    "Seed user already exists; skipping",
                    extra={"extra_fields": {"username": spec.username}},
                )
                continue
            repo.create_user(
                username=spec.username,
                email=spec.email,
                hashed_password=hash_password(spec.password),
                role=spec.role,
            )
            created += 1
            logger.info(
                "Created seed user",
                extra={"extra_fields": {"username": spec.username, "role": spec.role.value}},
            )

    engine.dispose()
    return created


def main() -> None:
    """CLI entrypoint for seeding demo users."""
    parser = argparse.ArgumentParser(description="Seed demo Acme Corp users into SQLite.")
    parser.parse_args()
    created = seed_users()
    print(f"Seed complete. Newly created users: {created}")


if __name__ == "__main__":
    main()
