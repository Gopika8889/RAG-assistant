"""Authentication and user profile schemas."""

from pydantic import BaseModel, ConfigDict, Field

from app.core.security import Role


class LoginRequest(BaseModel):
    """Credentials payload for user authentication."""

    username: str = Field(..., min_length=1, max_length=64)
    password: str = Field(..., min_length=1, max_length=128)


class TokenResponse(BaseModel):
    """Bearer JWT access token returned upon successful login."""

    access_token: str
    token_type: str = "bearer"
    expires_in_minutes: int
    role: Role


class UserResponse(BaseModel):
    """Public user representation returned by auth endpoints."""

    model_config = ConfigDict(from_attributes=True)

    id: int
    username: str
    email: str
    role: Role
    is_active: bool
