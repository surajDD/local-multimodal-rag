"""Add guardrail_audit_logs table for daily security and misuse review.

Revision ID: 0002_guardrail_audit
Revises: 0001_initial
Create Date: 2026-12-01
"""

from __future__ import annotations

from typing import Sequence, Union

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision: str = "0002_guardrail_audit"
down_revision: Union[str, None] = "0001_initial"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.create_table(
        "guardrail_audit_logs",
        sa.Column("id", postgresql.UUID(as_uuid=True), primary_key=True),
        sa.Column(
            "owner_id",
            postgresql.UUID(as_uuid=True),
            sa.ForeignKey("users.id", ondelete="SET NULL"),
            nullable=True,
        ),
        sa.Column("document_id", postgresql.UUID(as_uuid=True), nullable=True),
        sa.Column("stage", sa.String(32), nullable=False),
        sa.Column("action", sa.String(32), nullable=False),
        sa.Column("rule_id", sa.String(128), nullable=False),
        sa.Column("severity", sa.String(16), nullable=False, server_default=sa.text("'medium'")),
        sa.Column(
            "policy_version", sa.String(32), nullable=False, server_default=sa.text("'v1'")
        ),
        sa.Column(
            "matched_patterns",
            postgresql.JSONB(astext_type=sa.Text()),
            nullable=False,
            server_default=sa.text("'[]'::jsonb"),
        ),
        sa.Column(
            "details_json",
            postgresql.JSONB(astext_type=sa.Text()),
            nullable=False,
            server_default=sa.text("'{}'::jsonb"),
        ),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            nullable=False,
            server_default=sa.text("now()"),
        ),
    )
    op.create_index("ix_guardrail_audit_logs_owner_id", "guardrail_audit_logs", ["owner_id"])
    op.create_index(
        "ix_guardrail_audit_logs_document_id", "guardrail_audit_logs", ["document_id"]
    )
    op.create_index("ix_guardrail_audit_created", "guardrail_audit_logs", ["created_at"])
    op.create_index(
        "ix_guardrail_audit_owner_stage", "guardrail_audit_logs", ["owner_id", "stage"]
    )
    op.create_index(
        "ix_guardrail_audit_action_severity", "guardrail_audit_logs", ["action", "severity"]
    )


def downgrade() -> None:
    op.drop_table("guardrail_audit_logs")
