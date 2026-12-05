"""Authentication service implementing Argon2id + JWT + Refresh-Token Rotation + Redis JTI revocation."""

from __future__ import annotations

import uuid
from datetime import datetime, timezone

import redis
from sqlalchemy.orm import Session

from Core.config import Settings, get_settings
from Core.exceptions import AuthenticationError, ConflictError
from Core.logging import get_logger
from Core.security import (
    create_access_token,
    create_refresh_token,
    decode_token,
    hash_password,
    hash_token,
    password_needs_rehash,
    verify_password,
)
from Database.models import User
from Database.repositories import UserRepository

logger = get_logger(__name__)

_REVOKED_JTI_PREFIX = "auth:revoked_jti:"


class AuthService:
    """Manages user signup, login, token rotation, and logout."""

    def __init__(
        self,
        settings: Settings | None = None,
        redis_client: redis.Redis | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.redis_client = redis_client

    def signup(
        self,
        db: Session,
        *,
        email: str,
        password: str,
        full_name: str | None = None,
    ) -> tuple[User, str, str]:
        normalized_email = email.strip().lower()
        existing = UserRepository.get_by_email(db, normalized_email)
        if existing is not None:
            raise ConflictError("An account with this email already exists")

        pw_hash = hash_password(password)
        user = UserRepository.create_user(
            db,
            email=normalized_email,
            password_hash=pw_hash,
            full_name=full_name,
        )
        access_token, refresh_token = self._issue_token_pair(db, user=user)
        db.commit()
        logger.info("user_signed_up", user_id=str(user.id))
        return user, access_token, refresh_token

    def login(self, db: Session, *, email: str, password: str) -> tuple[User, str, str]:
        normalized_email = email.strip().lower()
        user = UserRepository.get_by_email(db, normalized_email)
        if user is None or not verify_password(password, user.password_hash):
            raise AuthenticationError("Invalid email or password")
        if not user.is_active:
            raise AuthenticationError("Account is disabled")

        if password_needs_rehash(user.password_hash):
            user.password_hash = hash_password(password)

        access_token, refresh_token = self._issue_token_pair(db, user=user)
        db.commit()
        logger.info("user_logged_in", user_id=str(user.id))
        return user, access_token, refresh_token

    def refresh(self, db: Session, *, refresh_token: str) -> tuple[User, str, str]:
        """Rotate a refresh token, revoking the entire family on reuse detection."""
        payload = decode_token(
            refresh_token, expected_type="refresh", settings=self.settings
        )
        token_digest = hash_token(refresh_token)
        record = UserRepository.get_refresh_token_for_update(db, token_digest)
        if record is None or str(record.user_id) != str(payload.get("sub")):
            raise AuthenticationError("Refresh token is unrecognized or revoked")

        now = datetime.now(timezone.utc)
        if record.revoked or record.replaced_by_id is not None:
            # Refresh token replay/reuse detected: revoke entire session family!
            UserRepository.revoke_token_family(db, record.family_id)
            db.commit()
            logger.warning(
                "refresh_token_reuse_detected",
                user_id=str(record.user_id),
                family_id=str(record.family_id),
            )
            raise AuthenticationError("Refresh token reuse detected; session revoked")

        if record.expires_at <= now:
            record.revoked = True
            db.commit()
            raise AuthenticationError("Refresh token has expired")

        user = UserRepository.get_by_id(db, record.user_id)
        if user is None or not user.is_active:
            raise AuthenticationError("User account is inactive or missing")

        # Mark current token revoked and issue rotated replacement in the same family
        access_token, new_refresh_token = self._issue_token_pair(
            db,
            user=user,
            family_id=record.family_id,
            parent_id=record.id,
        )
        new_digest = hash_token(new_refresh_token)
        new_rec = UserRepository.get_refresh_token_for_update(db, new_digest)
        record.revoked = True
        record.replaced_by_id = new_rec.id if new_rec else None
        db.commit()
        return user, access_token, new_refresh_token

    def logout(
        self,
        db: Session,
        *,
        user_id: uuid.UUID,
        refresh_token: str | None = None,
        access_jti: str | None = None,
        access_exp: int | None = None,
    ) -> int:
        """Revoke refresh token family (or all tokens) and blacklist active access token JTI."""
        revoked_count = 0
        if refresh_token:
            try:
                decode_token(refresh_token, expected_type="refresh", settings=self.settings)
            except AuthenticationError:
                pass
            record = UserRepository.get_refresh_token_for_update(db, hash_token(refresh_token))
            if record is not None and record.user_id == user_id:
                revoked_count = UserRepository.revoke_token_family(db, record.family_id)
        else:
            revoked_count = UserRepository.revoke_all_user_tokens(db, user_id)

        if access_jti and self.redis_client is not None:
            ttl = max(60, int(access_exp - datetime.now(timezone.utc).timestamp())) if access_exp else 900
            try:
                self.redis_client.setex(f"{_REVOKED_JTI_PREFIX}{access_jti}", ttl, "1")
            except redis.RedisError as exc:
                logger.warning("redis_jti_blacklist_failed", error=str(exc))

        db.commit()
        logger.info("user_logged_out", user_id=str(user_id), revoked_tokens=revoked_count)
        return revoked_count

    def is_access_token_revoked(self, jti: str) -> bool:
        if self.redis_client is None:
            return False
        try:
            return bool(self.redis_client.exists(f"{_REVOKED_JTI_PREFIX}{jti}"))
        except redis.RedisError:
            return False

    def _issue_token_pair(
        self,
        db: Session,
        *,
        user: User,
        family_id: uuid.UUID | None = None,
        parent_id: uuid.UUID | None = None,
    ) -> tuple[str, str]:
        fid = family_id or uuid.uuid4()
        access_token, _, _ = create_access_token(
            user_id=user.id, email=user.email, settings=self.settings
        )
        refresh_token, _, refresh_exp = create_refresh_token(
            user_id=user.id, family_id=fid, settings=self.settings
        )
        UserRepository.store_refresh_token(
            db,
            user_id=user.id,
            family_id=fid,
            token_hash=hash_token(refresh_token),
            expires_at=refresh_exp,
            parent_id=parent_id,
        )
        return access_token, refresh_token
