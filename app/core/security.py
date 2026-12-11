"""Password hashing, role hierarchy, and JWT authentication utilities."""

from datetime import UTC, datetime, timedelta
from enum import StrEnum

from jose import JWTError, jwt
from passlib.context import CryptContext
from pydantic import BaseModel

from app.core.config import Settings

pwd_context = CryptContext(schemes=["bcrypt"], deprecated="auto")


class Role(StrEnum):
    """Enterprise authorization roles ordered by increasing privilege."""

    EMPLOYEE = "employee"
    MANAGER = "manager"
    HR_ADMIN = "hr_admin"


ROLE_DOCUMENT_ACCESS: dict[Role, tuple[Role, ...]] = {
    Role.EMPLOYEE: (Role.EMPLOYEE,),
    Role.MANAGER: (Role.EMPLOYEE, Role.MANAGER),
    Role.HR_ADMIN: (Role.EMPLOYEE, Role.MANAGER, Role.HR_ADMIN),
}


class TokenPayload(BaseModel):
    """Validated claims extracted from a JWT access token."""

    sub: str
    role: Role
    exp: int


class InvalidTokenError(Exception):
    """Raised when a JWT is expired, malformed, or fails validation."""


def allowed_document_roles(role: Role) -> list[str]:
    """Return all document role tags accessible to a user with the given role."""
    return [r.value for r in ROLE_DOCUMENT_ACCESS[role]]


def hash_password(password: str) -> str:
    """Hash a plaintext password using bcrypt."""
    return pwd_context.hash(password)


def verify_password(plain_password: str, hashed_password: str) -> bool:
    """Verify a plaintext password against a stored bcrypt hash."""
    return pwd_context.verify(plain_password, hashed_password)


def create_access_token(
    subject: str,
    role: Role,
    settings: Settings,
    expires_delta: timedelta | None = None,
) -> str:
    """Create a signed JWT access token containing user identity and role."""
    expire = datetime.now(UTC) + (
        expires_delta or timedelta(minutes=settings.access_token_expire_minutes)
    )
    payload = {
        "sub": subject,
        "role": role.value,
        "exp": int(expire.timestamp()),
    }
    return jwt.encode(
        payload,
        settings.jwt_secret_key.get_secret_value(),
        algorithm=settings.jwt_algorithm,
    )


def decode_access_token(token: str, settings: Settings) -> TokenPayload:
    """Decode and validate a JWT access token."""
    try:
        raw_payload = jwt.decode(
            token,
            settings.jwt_secret_key.get_secret_value(),
            algorithms=[settings.jwt_algorithm],
        )
        return TokenPayload.model_validate(raw_payload)
    except (JWTError, ValueError) as exc:
        raise InvalidTokenError("Invalid or expired authentication token.") from exc
