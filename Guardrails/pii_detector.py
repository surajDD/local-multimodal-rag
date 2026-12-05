"""Configurable local PII and secret leakage detection and redaction."""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from Core.config import Settings, get_settings
from Guardrails.safety_policy import SafetyPolicy, load_safety_policy

_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
_SSN_RE = re.compile(r"\b(?!000|666|9\d\d)\d{3}-(?!00)\d{2}-(?!0000)\d{4}\b")
_PHONE_RE = re.compile(r"(?<!\w)(?:\+?1[-.\s]?)?\(?\d{3}\)?[-.\s]\d{3}[-.\s]\d{4}(?!\w)")
_CARD_CANDIDATE_RE = re.compile(r"\b(?:\d[ -]*?){13,19}\b")
_JWT_RE = re.compile(r"\beyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\b")
_SECRET_ASSIGN_RE = re.compile(
    r"(?:JWT_SECRET_KEY|DATABASE_URL|CELERY_BROKER_URL|REDIS_URL|API_KEY)\s*[:=]\s*\S+",
    re.IGNORECASE,
)


def _luhn_valid(digits: str) -> bool:
    if not (13 <= len(digits) <= 19) or not digits.isdigit():
        return False
    total = 0
    reverse = digits[::-1]
    for idx, ch in enumerate(reverse):
        n = int(ch)
        if idx % 2 == 1:
            n *= 2
            if n > 9:
                n -= 9
        total += n
    return total % 10 == 0


@dataclass(slots=True)
class PIIScanResult:
    has_pii_or_secrets: bool
    categories: list[str] = field(default_factory=list)
    redacted_text: str = ""
    blocked: bool = False


class PIIDetector:
    """Detects and redacts PII (email, SSN, phone, Luhn cards) and internal secrets/JWTs."""

    def __init__(
        self,
        policy: SafetyPolicy | None = None,
        settings: Settings | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.policy = policy or load_safety_policy(self.settings)

    def inspect_and_apply(self, text: str) -> PIIScanResult:
        if not text:
            return PIIScanResult(has_pii_or_secrets=False, redacted_text=text)

        categories: list[str] = []
        redacted = text

        # Always check and scrub internal secrets/JWTs regardless of PII toggle
        if self.settings.jwt_secret_key and self.settings.jwt_secret_key in redacted:
            categories.append("internal_jwt_secret")
            redacted = redacted.replace(self.settings.jwt_secret_key, "[REDACTED_SECRET]")

        if _JWT_RE.search(redacted):
            categories.append("jwt_token")
            redacted = _JWT_RE.sub("[REDACTED_JWT]", redacted)

        if _SECRET_ASSIGN_RE.search(redacted):
            categories.append("internal_config_secret")
            redacted = _SECRET_ASSIGN_RE.sub("[REDACTED_CONFIG_SECRET]", redacted)

        for term in self.policy.extra_secret_leak_terms:
            if term and term in redacted:
                # Only treat as secret leak if paired with secret value pattern or explicit exposure
                pass

        if self.policy.pii_enabled:
            if _SSN_RE.search(redacted):
                categories.append("ssn")
                if self.policy.pii_policy == "redact":
                    redacted = _SSN_RE.sub("[REDACTED_SSN]", redacted)

            if _EMAIL_RE.search(redacted):
                categories.append("email")
                if self.policy.pii_policy == "redact":
                    redacted = _EMAIL_RE.sub("[REDACTED_EMAIL]", redacted)

            if _PHONE_RE.search(redacted):
                categories.append("phone_number")
                if self.policy.pii_policy == "redact":
                    redacted = _PHONE_RE.sub("[REDACTED_PHONE]", redacted)

            def _replace_card(match: re.Match[str]) -> str:
                raw = match.group(0)
                digits = re.sub(r"[^0-9]", "", raw)
                if _luhn_valid(digits):
                    if "payment_card" not in categories:
                        categories.append("payment_card")
                    return "[REDACTED_CARD]" if self.policy.pii_policy == "redact" else raw
                return raw

            redacted = _CARD_CANDIDATE_RE.sub(_replace_card, redacted)

        blocked = bool(categories) and self.policy.pii_policy == "block"
        return PIIScanResult(
            has_pii_or_secrets=bool(categories),
            categories=categories,
            redacted_text=redacted,
            blocked=blocked,
        )
