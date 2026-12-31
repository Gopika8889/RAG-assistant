"""FastAPI dependency injection helpers for config, DB sessions, and RBAC auth."""

from collections.abc import Callable, Generator

from fastapi import Depends, HTTPException, Request, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from sqlalchemy.orm import Session

from app.core.config import Settings, get_settings
from app.core.security import InvalidTokenError, Role, decode_access_token
from app.db.models import User
from app.db.repository import AuditLogRepository, UserRepository
from app.generation.llm import LLMClient
from app.guardrails.hallucination import HallucinationChecker
from app.guardrails.pii import PIIRedactor
from app.retrieval.retriever import Retriever

bearer_scheme = HTTPBearer(auto_error=False)


def get_app_settings() -> Settings:
    """Provide application settings as a FastAPI dependency."""
    return get_settings()


def get_db(request: Request) -> Generator[Session, None, None]:
    """Yield a scoped SQLAlchemy session from app state."""
    session_factory = request.app.state.session_factory
    session: Session = session_factory()
    try:
        yield session
    finally:
        session.close()


def get_user_repo(db: Session = Depends(get_db)) -> UserRepository:
    """Provide a UserRepository bound to the request session."""
    return UserRepository(db)


def get_audit_repo(db: Session = Depends(get_db)) -> AuditLogRepository:
    """Provide an AuditLogRepository bound to the request session."""
    return AuditLogRepository(db)


def get_current_user(
    credentials: HTTPAuthorizationCredentials | None = Depends(bearer_scheme),
    settings: Settings = Depends(get_app_settings),
    user_repo: UserRepository = Depends(get_user_repo),
) -> User:
    """Authenticate the caller via Bearer JWT and load their active user record."""
    if credentials is None or credentials.scheme.lower() != "bearer":
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Missing authentication token.",
            headers={"WWW-Authenticate": "Bearer"},
        )

    try:
        payload = decode_access_token(credentials.credentials, settings)
    except InvalidTokenError as exc:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail=str(exc),
            headers={"WWW-Authenticate": "Bearer"},
        ) from exc

    user = user_repo.get_by_username(payload.sub)
    if user is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="User account not found.",
            headers={"WWW-Authenticate": "Bearer"},
        )
    if not user.is_active:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="User account is inactive.",
        )
    return user


def require_role(*allowed_roles: Role) -> Callable[[User], User]:
    """Build a FastAPI dependency that restricts access to specific roles."""

    def _role_guard(current_user: User = Depends(get_current_user)) -> User:
        try:
            user_role = Role(current_user.role)
        except ValueError as exc:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Unknown user role.",
            ) from exc

        if user_role not in allowed_roles:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Insufficient role permissions.",
            )
        return current_user

    return _role_guard


def get_retriever(request: Request) -> Retriever:
    """Provide the lifespan-initialized Retriever instance."""
    retriever: Retriever | None = getattr(request.app.state, "retriever", None)
    if retriever is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Retrieval index is not initialized.",
        )
    return retriever


def get_llm_client(request: Request) -> LLMClient:
    """Provide the lifespan-initialized LLMClient instance."""
    return request.app.state.llm_client


def get_pii_redactor(request: Request) -> PIIRedactor:
    """Provide the lifespan-initialized PIIRedactor instance."""
    return request.app.state.pii_redactor


def get_hallucination_checker(request: Request) -> HallucinationChecker:
    """Provide the lifespan-initialized HallucinationChecker instance."""
    return request.app.state.hallucination_checker
