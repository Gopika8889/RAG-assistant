"""Authentication endpoints for login and current user inspection."""

from fastapi import APIRouter, Depends, HTTPException, Request, status

from app.core.config import Settings
from app.core.dependencies import (
    get_app_settings,
    get_audit_repo,
    get_current_user,
    get_user_repo,
)
from app.core.logging import get_logger, request_id_ctx
from app.core.security import Role, create_access_token, verify_password
from app.db.models import User
from app.db.repository import AuditLogRepository, UserRepository
from app.schemas.auth import LoginRequest, TokenResponse, UserResponse

router = APIRouter(prefix="/auth", tags=["auth"])
logger = get_logger(__name__)


@router.post("/login", response_model=TokenResponse)
def login(
    payload: LoginRequest,
    request: Request,
    settings: Settings = Depends(get_app_settings),
    user_repo: UserRepository = Depends(get_user_repo),
    audit_repo: AuditLogRepository = Depends(get_audit_repo),
) -> TokenResponse:
    """Authenticate a user with username/password and issue a signed JWT."""
    req_id = request_id_ctx.get() or getattr(request.state, "request_id", "unknown")
    user = user_repo.get_by_username(payload.username)

    if user is None or not verify_password(payload.password, user.hashed_password):
        audit_repo.create_log(
            request_id=req_id,
            username=payload.username,
            event_type="auth_login",
            outcome="auth_failed",
        )
        logger.warning(
            "Authentication failed",
            extra={"extra_fields": {"username": payload.username, "outcome": "auth_failed"}},
        )
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid username or password.",
            headers={"WWW-Authenticate": "Bearer"},
        )

    if not user.is_active:
        audit_repo.create_log(
            request_id=req_id,
            user_id=user.id,
            username=user.username,
            user_role=user.role,
            event_type="auth_login",
            outcome="account_inactive",
        )
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="User account is inactive.",
        )

    role = Role(user.role)
    token = create_access_token(subject=user.username, role=role, settings=settings)

    audit_repo.create_log(
        request_id=req_id,
        user_id=user.id,
        username=user.username,
        user_role=role.value,
        event_type="auth_login",
        outcome="success",
    )
    logger.info(
        "User authenticated",
        extra={"extra_fields": {"user_id": user.id, "role": role.value}},
    )

    return TokenResponse(
        access_token=token,
        expires_in_minutes=settings.access_token_expire_minutes,
        role=role,
    )


@router.get("/me", response_model=UserResponse)
def read_current_user(current_user: User = Depends(get_current_user)) -> UserResponse:
    """Return the profile and RBAC role of the currently authenticated user."""
    return UserResponse.model_validate(current_user)
