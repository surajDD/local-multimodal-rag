"""FastAPI dependencies for authentication, Redis access, and rate limiting."""

from __future__ import annotations

import time
import uuid
from dataclasses import dataclass

import redis
from fastapi import Depends, Request
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from sqlalchemy.orm import Session

from Api.auth_service import AuthService
from Core.config import Settings, get_settings
from Core.exceptions import AuthenticationError, RateLimitExceededError
from Core.security import decode_token
from Database.models import User
from Database.repositories import UserRepository
from Database.session import get_db

_bearer_scheme = HTTPBearer(auto_error=False)
_redis_pool: redis.ConnectionPool | None = None


def get_redis_client(settings: Settings | None = None) -> redis.Redis:
    """Return a Redis client backed by a shared connection pool."""
    global _redis_pool
    cfg = settings or get_settings()
    if _redis_pool is None:
        _redis_pool = redis.ConnectionPool.from_url(
            cfg.redis_url,
            decode_responses=True,
            max_connections=20,
            socket_connect_timeout=3,
        )
    return redis.Redis(connection_pool=_redis_pool)


def get_redis_dep() -> redis.Redis:
    """Zero-arg FastAPI dependency returning a Redis client."""
    return get_redis_client()


def reset_redis_pool() -> None:
    global _redis_pool
    if _redis_pool is not None:
        _redis_pool.disconnect()
    _redis_pool = None


def get_auth_service(
    settings: Settings = Depends(get_settings),
    redis_client: redis.Redis = Depends(get_redis_dep),
) -> AuthService:
    return AuthService(settings=settings, redis_client=redis_client)


@dataclass(slots=True)
class AuthenticatedPrincipal:
    user: User
    access_jti: str
    access_exp: int


def get_current_principal(
    credentials: HTTPAuthorizationCredentials | None = Depends(_bearer_scheme),
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_settings),
    auth_service: AuthService = Depends(get_auth_service),
) -> AuthenticatedPrincipal:
    """Authenticate caller strictly from verified Bearer JWT; never trust body/header user IDs."""
    if credentials is None or credentials.scheme.lower() != "bearer":
        raise AuthenticationError("Missing Bearer authentication token")

    payload = decode_token(
        credentials.credentials, expected_type="access", settings=settings
    )
    jti = str(payload.get("jti", ""))
    if auth_service.is_access_token_revoked(jti):
        raise AuthenticationError("Access token has been revoked")

    try:
        user_id = uuid.UUID(str(payload["sub"]))
    except ValueError as exc:
        raise AuthenticationError("Invalid token subject") from exc

    user = UserRepository.get_by_id(db, user_id)
    if user is None or not user.is_active:
        raise AuthenticationError("Authenticated user not found or inactive")

    return AuthenticatedPrincipal(
        user=user,
        access_jti=jti,
        access_exp=int(payload["exp"]),
    )


def get_current_user(
    principal: AuthenticatedPrincipal = Depends(get_current_principal),
) -> User:
    return principal.user


def enforce_rate_limit(bucket: str, limit_per_minute: int | None = None):
    """Dependency factory enforcing per-IP / per-key Redis sliding-minute rate limits."""

    def _checker(
        request: Request,
        settings: Settings = Depends(get_settings),
        redis_client: redis.Redis = Depends(get_redis_dep),
    ) -> None:
        max_calls = limit_per_minute or (
            settings.auth_rate_limit_per_minute
            if bucket == "auth"
            else settings.rate_limit_per_minute
        )
        client_ip = request.client.host if request.client else "unknown"
        window = int(time.time() // 60)
        key = f"rl:{bucket}:{client_ip}:{window}"
        try:
            count = redis_client.incr(key)
            if count == 1:
                redis_client.expire(key, 65)
            if count > max_calls:
                raise RateLimitExceededError(
                    f"Rate limit exceeded ({max_calls} requests per minute)."
                )
        except redis.RedisError:
            # Do not crash API if Redis rate-limit counter is temporarily unavailable
            return

    return _checker
