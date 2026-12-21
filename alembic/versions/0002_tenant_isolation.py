"""Multi-tenant isolation: tenant_id on versions, spans, scores, and eval runs (Phase 3).

Existing rows land in the legacy ``default`` tenant via server defaults, so a single-tenant
deployment upgrades in place without rewriting collections or traces.

Revision ID: 0002_tenant_isolation
Revises: 0001_initial
Create Date: 2026-12-21
"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op

revision = "0002_tenant_isolation"
down_revision = "0001_initial"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column(
        "index_versions",
        sa.Column("tenant_id", sa.Text(), nullable=False, server_default="default"),
    )
    # One active Collection per (tenant, domain) instead of per domain.
    op.drop_index("uq_active_index_per_domain", table_name="index_versions")
    op.create_index(
        "uq_active_index_per_tenant_domain",
        "index_versions",
        ["tenant_id", "domain_name"],
        unique=True,
        postgresql_where=sa.text("is_active"),
    )
    op.create_index(
        "idx_index_versions_tenant_domain",
        "index_versions",
        ["tenant_id", "domain_name"],
    )

    op.add_column(
        "otel_spans",
        sa.Column("tenant_id", sa.Text(), nullable=False, server_default="default"),
    )
    op.create_index(
        "idx_otel_spans_tenant_time", "otel_spans", ["tenant_id", "start_time"]
    )

    op.add_column(
        "trace_scores",
        sa.Column("tenant_id", sa.Text(), nullable=False, server_default="default"),
    )
    op.create_index(
        "idx_trace_scores_tenant_created", "trace_scores", ["tenant_id", "created_at"]
    )

    op.add_column(
        "eval_runs",
        sa.Column("tenant_id", sa.Text(), nullable=False, server_default="default"),
    )


def downgrade() -> None:
    op.drop_column("eval_runs", "tenant_id")
    op.drop_index("idx_trace_scores_tenant_created", table_name="trace_scores")
    op.drop_column("trace_scores", "tenant_id")
    op.drop_index("idx_otel_spans_tenant_time", table_name="otel_spans")
    op.drop_column("otel_spans", "tenant_id")
    op.drop_index("idx_index_versions_tenant_domain", table_name="index_versions")
    op.drop_index("uq_active_index_per_tenant_domain", table_name="index_versions")
    op.drop_column("index_versions", "tenant_id")
    op.create_index(
        "uq_active_index_per_domain",
        "index_versions",
        ["domain_name"],
        unique=True,
        postgresql_where=sa.text("is_active"),
    )
