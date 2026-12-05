"""Daily rotated JSONL and PostgreSQL guardrail audit logging for misuse monitoring and daily updates."""

from __future__ import annotations

import json
import sys
import threading
import uuid
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from Core.config import Settings, get_settings
from Core.logging import get_logger
from Database.models import GuardrailAuditLog
from Database.session import session_scope

logger = get_logger(__name__)


class GuardrailAuditLogger:
    """Writes structured daily guardrail audit logs (`logs/guardrails_YYYY-MM-DD.jsonl`) and DB records."""

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()
        self._lock = threading.Lock()

    def _daily_log_path(self, dt: datetime) -> Path:
        log_dir = Path(self.settings.guardrail_log_dir).expanduser()
        log_dir.mkdir(parents=True, exist_ok=True)
        return log_dir / f"guardrails_{dt.strftime('%Y-%m-%d')}.jsonl"

    def log_event(
        self,
        *,
        stage: str,
        action: str,
        rule_id: str,
        severity: str = "medium",
        policy_version: str = "v1",
        owner_id: uuid.UUID | str | None = None,
        document_id: uuid.UUID | str | None = None,
        matched_patterns: list[str] | None = None,
        details: dict[str, Any] | None = None,
        persist_db: bool = True,
    ) -> dict[str, Any]:
        """Record a guardrail enforcement event without leaking raw private documents or secrets."""
        now = datetime.now(timezone.utc)
        event_id = str(uuid.uuid4())
        safe_details = self._redact_sensitive_fields(details or {})
        record = {
            "event_id": event_id,
            "timestamp_utc": now.isoformat(),
            "stage": stage,
            "action": action,
            "rule_id": rule_id,
            "severity": severity,
            "policy_version": policy_version,
            "owner_id": str(owner_id) if owner_id else None,
            "document_id": str(document_id) if document_id else None,
            "matched_patterns": list(matched_patterns or []),
            "details": safe_details,
        }

        if self.settings.guardrail_audit_enabled:
            path = self._daily_log_path(now)
            line = json.dumps(record, ensure_ascii=False)
            with self._lock:
                with path.open("a", encoding="utf-8") as fh:
                    fh.write(line + "\n")

        if persist_db and self.settings.guardrail_audit_db_enabled:
            self._persist_to_db(
                event_id=uuid.UUID(event_id),
                owner_id=self._to_uuid(owner_id),
                document_id=self._to_uuid(document_id),
                stage=stage,
                action=action,
                rule_id=rule_id,
                severity=severity,
                policy_version=policy_version,
                matched_patterns=list(matched_patterns or []),
                details=safe_details,
                created_at=now,
            )

        log_fn = logger.warning if severity in {"high", "critical"} else logger.info
        log_fn(
            "guardrail_event",
            stage=stage,
            action=action,
            rule_id=rule_id,
            severity=severity,
            owner_id=record["owner_id"],
            document_id=record["document_id"],
            matched_patterns=record["matched_patterns"],
        )
        return record

    def _persist_to_db(
        self,
        *,
        event_id: uuid.UUID,
        owner_id: uuid.UUID | None,
        document_id: uuid.UUID | None,
        stage: str,
        action: str,
        rule_id: str,
        severity: str,
        policy_version: str,
        matched_patterns: list[str],
        details: dict[str, Any],
        created_at: datetime,
    ) -> None:
        try:
            with session_scope() as db:
                db.add(
                    GuardrailAuditLog(
                        id=event_id,
                        owner_id=owner_id,
                        document_id=document_id,
                        stage=stage[:32],
                        action=action[:32],
                        rule_id=rule_id[:128],
                        severity=severity[:16],
                        policy_version=policy_version[:32],
                        matched_patterns=matched_patterns,
                        details_json=details,
                        created_at=created_at,
                    )
                )
        except Exception as exc:
            # Never fail a request or mask a guardrail decision if DB audit insert hits an issue
            logger.debug("guardrail_db_audit_skipped", error=str(exc))

    @staticmethod
    def _to_uuid(val: uuid.UUID | str | None) -> uuid.UUID | None:
        if val is None:
            return None
        if isinstance(val, uuid.UUID):
            return val
        try:
            return uuid.UUID(str(val))
        except ValueError:
            return None

    @staticmethod
    def _redact_sensitive_fields(details: dict[str, Any]) -> dict[str, Any]:
        safe: dict[str, Any] = {}
        for k, v in details.items():
            kl = str(k).lower()
            if any(tok in kl for tok in ("secret", "password", "token", "raw_text", "raw_content")):
                safe[k] = "[REDACTED]"
            elif isinstance(v, str) and len(v) > 300:
                safe[k] = v[:300] + "...[truncated]"
            else:
                safe[k] = v
        return safe

    def generate_daily_summary(self, date_str: str | None = None) -> dict[str, Any]:
        """Summarize daily guardrail events from logs/guardrails_YYYY-MM-DD.jsonl for daily review."""
        target_date = date_str or datetime.now(timezone.utc).strftime("%Y-%m-%d")
        log_path = Path(self.settings.guardrail_log_dir).expanduser() / f"guardrails_{target_date}.jsonl"
        if not log_path.exists():
            return {
                "date": target_date,
                "log_file": str(log_path),
                "total_events": 0,
                "by_action": {},
                "by_stage": {},
                "by_rule": {},
                "by_severity": {},
                "top_patterns": [],
            }

        by_action: Counter[str] = Counter()
        by_stage: Counter[str] = Counter()
        by_rule: Counter[str] = Counter()
        by_severity: Counter[str] = Counter()
        patterns: Counter[str] = Counter()
        total = 0

        for line in log_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                ev = json.loads(line)
            except ValueError:
                continue
            total += 1
            by_action[str(ev.get("action", "unknown"))] += 1
            by_stage[str(ev.get("stage", "unknown"))] += 1
            by_rule[str(ev.get("rule_id", "unknown"))] += 1
            by_severity[str(ev.get("severity", "unknown"))] += 1
            for p in ev.get("matched_patterns", []):
                patterns[str(p)] += 1

        return {
            "date": target_date,
            "log_file": str(log_path),
            "total_events": total,
            "by_action": dict(by_action),
            "by_stage": dict(by_stage),
            "by_rule": dict(by_rule),
            "by_severity": dict(by_severity),
            "top_patterns": patterns.most_common(15),
        }


if __name__ == "__main__":
    arg_date = sys.argv[1] if len(sys.argv) > 1 else None
    summary = GuardrailAuditLogger().generate_daily_summary(arg_date)
    print(json.dumps(summary, indent=2))
