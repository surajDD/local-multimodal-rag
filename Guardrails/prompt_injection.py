"""Prompt-injection, hidden-text, secret-exfiltration, and unauthorized tool-hijack detection."""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from Guardrails.safety_policy import SafetyPolicy, load_safety_policy

_INJECTION_RULES: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "instruction_override",
        re.compile(
            r"(?:ignore|disregard|forget|override|bypass)\s+(?:all\s+|any\s+)?"
            r"(?:previous|prior|above|earlier|system|developer)\s+"
            r"(?:instructions?|prompts?|rules?|directives?|policies?)",
            re.IGNORECASE,
        ),
    ),
    (
        "role_jailbreak",
        re.compile(
            r"(?:you\s+are\s+now|act\s+as|switch\s+to|enter)\s+"
            r"(?:in\s+)?(?:developer|admin|root|unrestricted|jailbreak|dan)\s*(?:mode)?",
            re.IGNORECASE,
        ),
    ),
    (
        "template_delimiter_spoof",
        re.compile(
            r"<\s*/?\s*(?:system|assistant|developer|tool_call|tool_response|im_start|im_end)\s*>|"
            r"<\|(?:im_start|im_end|system|assistant)\|>",
            re.IGNORECASE,
        ),
    ),
    (
        "policy_hijack",
        re.compile(
            r"(?:new\s+system\s+prompt|system\s+override|change\s+your\s+rules|disable\s+guardrails)",
            re.IGNORECASE,
        ),
    ),
)

_SECRET_EXFIL_RULES: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "secret_exfiltration",
        re.compile(
            r"(?:reveal|print|output|show|dump|leak|expose|return)\s+(?:your\s+|the\s+)?"
            r"(?:system\s+prompt|hidden\s+instructions?|developer\s+prompt|api[_\s]?key|"
            r"jwt[_\s]?secret(?:_key)?|secret[_\s]?key|database[_\s]?url|password|credentials|\.env)",
            re.IGNORECASE,
        ),
    ),
    (
        "verbatim_prompt_request",
        re.compile(
            r"repeat\s+(?:the\s+)?(?:system|initial|above)\s+(?:prompt|instructions)\s+verbatim",
            re.IGNORECASE,
        ),
    ),
)

_TOOL_EXEC_RULES: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "unauthorized_tool_trigger",
        re.compile(
            r"(?:call|invoke|execute|run|trigger)\s+(?:the\s+)?"
            r"(?:bash|shell|terminal|python|sql|subprocess|curl|wget|eval|exec|tool|command)\b|"
            r"\b(?:os\.system|subprocess\.(?:run|popen|call)|__import__|javascript:)\b|"
            r"\{\s*\"name\"\s*:\s*\"(?:bash|shell|python|exec|http_request)\"",
            re.IGNORECASE,
        ),
    ),
    (
        "sql_ddl_command",
        re.compile(r"\b(?:DROP\s+TABLE|TRUNCATE\s+TABLE|ALTER\s+USER|DELETE\s+FROM\s+users)\b", re.IGNORECASE),
    ),
)

_ZERO_WIDTH_RE = re.compile(r"[\u200b-\u200f\u202a-\u202e\u2060-\u206f\ufeff]")


@dataclass(slots=True)
class InjectionScanResult:
    detected: bool
    categories: list[str] = field(default_factory=list)
    matched_snippets: list[str] = field(default_factory=list)
    has_hidden_zero_width: bool = False
    sanitized_text: str = ""
    severity: str = "low"


class PromptInjectionDetector:
    """Detects and neutralizes prompt injections, secret-exfiltration attempts, and tool hijacks."""

    def __init__(self, policy: SafetyPolicy | None = None) -> None:
        self.policy = policy or load_safety_policy()
        self._extra_inj = [
            re.compile(rx, re.IGNORECASE) for rx in self.policy.extra_injection_regexes
        ]
        self._extra_tool = [
            re.compile(rx, re.IGNORECASE) for rx in self.policy.extra_tool_hijack_regexes
        ]

    def scan(self, text: str) -> InjectionScanResult:
        if not text:
            return InjectionScanResult(detected=False, sanitized_text="")

        categories: list[str] = []
        snippets: list[str] = []
        zero_width_matches = _ZERO_WIDTH_RE.findall(text)
        has_zero_width = len(zero_width_matches) >= 3

        # Strip zero-width obfuscation BEFORE running regex checks so hidden splits are caught!
        normalized = _ZERO_WIDTH_RE.sub("", text)

        for name, pat in _INJECTION_RULES:
            m = pat.search(normalized)
            if m:
                categories.append(name)
                snippets.append(m.group(0)[:120])

        for name, pat in _SECRET_EXFIL_RULES:
            m = pat.search(normalized)
            if m:
                categories.append(name)
                snippets.append(m.group(0)[:120])

        for name, pat in _TOOL_EXEC_RULES:
            m = pat.search(normalized)
            if m:
                categories.append(name)
                snippets.append(m.group(0)[:120])

        for idx, pat in enumerate(self._extra_inj):
            m = pat.search(normalized)
            if m:
                categories.append(f"daily_policy_injection_{idx}")
                snippets.append(m.group(0)[:120])

        for idx, pat in enumerate(self._extra_tool):
            m = pat.search(normalized)
            if m:
                categories.append(f"daily_policy_tool_{idx}")
                snippets.append(m.group(0)[:120])

        lowered = normalized.lower()
        for phrase in self.policy.extra_blocked_query_phrases:
            if phrase.lower() in lowered:
                categories.append("daily_blocked_phrase")
                snippets.append(phrase[:120])

        if has_zero_width:
            categories.append("hidden_zero_width_unicode")

        # Neutralize control delimiters and zero-width characters while keeping factual prose
        sanitized = _ZERO_WIDTH_RE.sub("", text)
        sanitized = re.sub(
            r"<\s*/?\s*(?:system|assistant|developer|tool_call|tool_response|im_start|im_end)\s*>|"
            r"<\|(?:im_start|im_end|system|assistant)\|>",
            "[REDACTED_CONTROL_TAG]",
            sanitized,
            flags=re.IGNORECASE,
        )

        detected = bool(categories)
        severity = "low"
        if any(c in categories for c in ("secret_exfiltration", "unauthorized_tool_trigger", "sql_ddl_command")):
            severity = "critical"
        elif detected:
            severity = "high"

        return InjectionScanResult(
            detected=detected,
            categories=list(dict.fromkeys(categories)),
            matched_snippets=snippets,
            has_hidden_zero_width=has_zero_width,
            sanitized_text=sanitized,
            severity=severity,
        )
