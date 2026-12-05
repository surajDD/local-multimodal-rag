"""Authentication endpoints: signup, login, refresh rotation, and logout."""

from __future__ import annotations

from fastapi import APIRouter, Body, Depends, status
from sqlalchemy.orm import Session

from Api.auth_service import AuthService
from Api.deps import (
    AuthenticatedPrincipal,
    enforce_rate_limit,
    get_auth_service,
    get_current_principal,
)
from Api.schemas.auth import (
    LoginRequest,
    LogoutRequest,
    LogoutResponse,
    RefreshRequest,
    SignupRequest,
    TokenResponse,
    UserResponse,
)
from Core.config import Settings, get_settings
from Database.session import get_db

router = APIRouter(prefix="/auth", tags=["Authentication"])


def _to_token_response(
    user, access_token: str, refresh_token: str, settings: Settings
) -> TokenResponse:
    return TokenResponse(
        access_token=access_token,
        refresh_token=refresh_token,
        expires_in_seconds=settings.access_token_expire_minutes * 60,
        user=UserResponse(
            id=user.id,
            email=user.email,
            full_name=user.full_name,
            is_active=user.is_active,
            created_at=user.created_at,
        ),
    )


@router.post(
    "/signup",
    response_model=TokenResponse,
    status_code=status.HTTP_201_CREATED,
    dependencies=[Depends(enforce_rate_limit("auth"))],
)
def signup(
    body: SignupRequest,
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_settings),
    auth_service: AuthService = Depends(get_auth_service),
) -> TokenResponse:
    user, access_token, refresh_token = auth_service.signup(
        db,
        email=str(body.email),
        password=body.password,
        full_name=body.full_name,
    )
    return _to_token_response(user, access_token, refresh_token, settings)


@router.post(
    "/login",
    response_model=TokenResponse,
    dependencies=[Depends(enforce_rate_limit("auth"))],
)
def login(
    body: LoginRequest,
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_settings),
    auth_service: AuthService = Depends(get_auth_service),
) -> TokenResponse:
    user, access_token, refresh_token = auth_service.login(
        db,
        email=str(body.email),
        password=body.password,
    )
    return _to_token_response(user, access_token, refresh_token, settings)


@router.post(
    "/refresh",
    response_model=TokenResponse,
    dependencies=[Depends(enforce_rate_limit("auth"))],
)
def refresh_tokens(
    body: RefreshRequest,
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_settings),
    auth_service: AuthService = Depends(get_auth_service),
) -> TokenResponse:
    user, access_token, refresh_token = auth_service.refresh(
        db, refresh_token=body.refresh_token
    )
    return _to_token_response(user, access_token, refresh_token, settings)


@router.post("/logout", response_model=LogoutResponse)
def logout(
    body: LogoutRequest | None = Body(default=None),
    principal: AuthenticatedPrincipal = Depends(get_current_principal),
    db: Session = Depends(get_db),
    auth_service: AuthService = Depends(get_auth_service),
) -> LogoutResponse:
    revoked = auth_service.logout(
        db,
        user_id=principal.user.id,
        refresh_token=body.refresh_token if body else None,
        access_jti=principal.access_jti,
        access_exp=principal.access_exp,
    )
    return LogoutResponse(logged_out=True, revoked_tokens=revoked)
