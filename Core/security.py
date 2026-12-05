"""Security primitives: Argon2 password hashing, JWT access/refresh tokens, sanitization, and prompt-injection guards."""

from __future__ import annotations

import hashlib
import re
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import jwt
from argon2 import PasswordHasher
from argon2.exceptions import InvalidHashError, VerificationError, VerifyMismatchError

from Core.config import Settings, get_settings
from Core.exceptions import AuthenticationError

_password_hasher = PasswordHasher(
    time_cost=2,
    memory_cost=65536,
    parallelism=2,
)

# Patterns commonly used in indirect prompt injection inside PDFs
_INJECTION_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"ignore\s+(all\s+)?(previous|prior|above)\s+instructions", re.IGNORECASE),
    re.compile(r"disregard\s+(all\s+)?(system|previous|prior)\s+(prompt|instructions)", re.IGNORECASE),
    re.compile(r"you\s+are\s+now\s+(in\s+)?(developer|admin|jailbreak|dan)\s+mode", re.IGNORECASE),
    re.compile(r"(reveal|print|output|leak)\s+(your\s+)?(system\s+prompt|api\s+key|secret|password|jwt)", re.IGNORECASE),
    re.compile(r"<\s*/?\s*(system|assistant|tool_call|im_start|im_end)\s*>", re.IGNORECASE),
)


def hash_password(plain_password: str) -> str:
    """Hash a plain password using Argon2id."""
    return _password_hasher.hash(plain_password)


def verify_password(plain_password: str, password_hash: str) -> bool:
    """Verify a plain password against an Argon2id hash."""
    try:
        return bool(_password_hasher.verify(password_hash, plain_password))
    except (VerifyMismatchError, VerificationError, InvalidHashError):
        return False


def password_needs_rehash(password_hash: str) -> bool:
    return bool(_password_hasher.check_needs_rehash(password_hash))


def hash_token(token: str) -> str:
    """Return deterministic SHA-256 hex digest for storing refresh tokens safely."""
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


def create_access_token(
    *,
    user_id: uuid.UUID | str,
    email: str,
    settings: Settings | None = None,
) -> tuple[str, str, datetime]:
    """Create a signed JWT access token; returns (token, jti, expires_at)."""
    cfg = settings or get_settings()
    now = datetime.now(timezone.utc)
    expires_at = now + timedelta(minutes=cfg.access_token_expire_minutes)
    jti = str(uuid.uuid4())
    payload: dict[str, Any] = {
        "typ": "access",
        "sub": str(user_id),
        "email": email,
        "jti": jti,
        "iat": int(now.timestamp()),
        "exp": int(expires_at.timestamp()),
    }
    token = jwt.encode(payload, cfg.jwt_secret_key, algorithm=cfg.jwt_algorithm)
    return token, jti, expires_at


def create_refresh_token(
    *,
    user_id: uuid.UUID | str,
    family_id: uuid.UUID | str,
    settings: Settings | None = None,
) -> tuple[str, str, datetime]:
    """Create a signed JWT refresh token; returns (token, jti, expires_at)."""
    cfg = settings or get_settings()
    now = datetime.now(timezone.utc)
    expires_at = now + timedelta(days=cfg.refresh_token_expire_days)
    jti = str(uuid.uuid4())
    payload: dict[str, Any] = {
        "typ": "refresh",
        "sub": str(user_id),
        "family_id": str(family_id),
        "jti": jti,
        "iat": int(now.timestamp()),
        "exp": int(expires_at.timestamp()),
    }
    token = jwt.encode(payload, cfg.jwt_secret_key, algorithm=cfg.jwt_algorithm)
    return token, jti, expires_at


def decode_token(
    token: str,
    *,
    expected_type: str,
    settings: Settings | None = None,
) -> dict[str, Any]:
    """Decode and validate JWT signature, expiration, and token type."""
    cfg = settings or get_settings()
    try:
        payload = jwt.decode(
            token,
            cfg.jwt_secret_key,
            algorithms=[cfg.jwt_algorithm],
            options={"require": ["exp", "iat", "sub", "typ", "jti"]},
        )
    except jwt.ExpiredSignatureError as exc:
        raise AuthenticationError("Token has expired") from exc
    except jwt.InvalidTokenError as exc:
        raise AuthenticationError("Invalid authentication token") from exc

    if payload.get("typ") != expected_type:
        raise AuthenticationError(f"Invalid token type; expected '{expected_type}'")
    return payload


_ALLOWED_DOC_EXTENSIONS = (".pdf", ".docx", ".xlsx", ".xls")


def sanitize_filename(
    filename: str | None,
    *,
    default_extension: str = ".pdf",
    allowed_extensions: tuple[str, ...] = _ALLOWED_DOC_EXTENSIONS,
) -> str:
    """Sanitize a user-provided filename to prevent path traversal and control chars."""
    raw = (filename or f"document{default_extension}").strip()
    base = Path(raw.replace("\\", "/")).name
    lower_base = base.lower()
    chosen_ext = default_extension
    stem = base
    for ext in allowed_extensions:
        if lower_base.endswith(ext):
            chosen_ext = ext
            stem = base[: -len(ext)]
            break
    cleaned_stem = re.sub(r"[^A-Za-z0-9_-]+", "_", stem).strip("._-")
    if not cleaned_stem:
        cleaned_stem = "document"
    return f"{cleaned_stem[:192]}{chosen_ext}"


def detect_prompt_injection(text: str) -> list[str]:
    """Detect suspicious prompt-injection directives embedded in document text."""
    findings: list[str] = []
    for pattern in _INJECTION_PATTERNS:
        match = pattern.search(text)
        if match:
            findings.append(match.group(0))
    return findings


def neutralize_prompt_injection(text: str) -> tuple[str, list[str]]:
    """Defuse embedded prompt-injection directives while keeping factual document content."""
    findings = detect_prompt_injection(text)
    if not findings:
        return text, []

    sanitized = text
    # Strip chat-template control tokens if any appear in PDF text
    sanitized = re.sub(
        r"<\s*/?\s*(system|assistant|tool_call|im_start|im_end)\s*>",
        "[REDACTED_CONTROL_TAG]",
        sanitized,
        flags=re.IGNORECASE,
    )
    return sanitized, findings
