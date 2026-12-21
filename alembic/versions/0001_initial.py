"""Initial relational control plane: index versions, evals, OTEL.

Revision ID: 0001_initial
Revises:
Create Date: 2026-12-19
"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision = "0001_initial"
down_revision = None
branch_labels = None
depends_on = None


def upgrade() -> None:
    # 1. Versioned Collection registry (maps each release to an Agent Retrieval Collection)
    op.create_table(
        "index_versions",
        sa.Column("version_id", sa.Uuid(), primary_key=True),
        sa.Column("domain_name", sa.Text(), nullable=False),
        sa.Column("collection_id", sa.Text(), nullable=False, unique=True),
        sa.Column("ann_index_id", sa.Text(), nullable=True),
        sa.Column("config_version", sa.Text(), nullable=False),
        sa.Column("chunking_config", postgresql.JSONB(), nullable=False),
        sa.Column(
            "quality_report",
            postgresql.JSONB(),
            nullable=False,
            server_default=sa.text("'{}'::jsonb"),
        ),
        sa.Column("status", sa.Text(), nullable=False),
        sa.Column("is_active", sa.Boolean(), nullable=False, server_default=sa.text("false")),
        sa.Column(
            "created_at",
            sa.TIMESTAMP(timezone=True),
            nullable=False,
            server_default=sa.text("NOW()"),
        ),
    )
    # Guarantee at most one active Collection per domain
    op.create_index(
        "uq_active_index_per_domain",
        "index_versions",
        ["domain_name"],
        unique=True,
        postgresql_where=sa.text("is_active"),
    )

    # 2. Offline golden-set evaluation runs
    op.create_table(
        "eval_runs",
        sa.Column("run_id", sa.Uuid(), primary_key=True),
        sa.Column(
            "version_id",
            sa.Uuid(),
            sa.ForeignKey("index_versions.version_id"),
            nullable=False,
        ),
        sa.Column("config_version", sa.Text(), nullable=False),
        sa.Column("precision_at_k", sa.Float(), nullable=False),
        sa.Column("recall_at_k", sa.Float(), nullable=False),
        sa.Column("f1_at_k", sa.Float(), nullable=False),
        sa.Column("pre_rerank_recall", sa.Float(), nullable=False),
        sa.Column("router_f1", sa.Float(), nullable=True),
        sa.Column("citation_valid_rate", sa.Float(), nullable=True),
        sa.Column("p50_latency_ms", sa.Integer(), nullable=True),
        sa.Column("p95_latency_ms", sa.Integer(), nullable=True),
        sa.Column("cost_per_1k_usd", sa.Float(), nullable=True),
        sa.Column("passed_gate", sa.Boolean(), nullable=False),
        sa.Column(
            "created_at",
            sa.TIMESTAMP(timezone=True),
            nullable=False,
            server_default=sa.text("NOW()"),
        ),
    )

    op.create_table(
        "eval_results",
        sa.Column("result_id", sa.Uuid(), primary_key=True),
        sa.Column(
            "run_id",
            sa.Uuid(),
            sa.ForeignKey("eval_runs.run_id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column("query_id", sa.Text(), nullable=False),
        sa.Column("precision_at_k", sa.Float(), nullable=False),
        sa.Column("recall_at_k", sa.Float(), nullable=False),
        sa.Column("f1_at_k", sa.Float(), nullable=False),
        sa.Column("citation_valid", sa.Boolean(), nullable=True),
        sa.Column("latency_ms", sa.Integer(), nullable=True),
        sa.Column("failure_bucket", sa.Text(), nullable=True),
        sa.Column(
            "details",
            postgresql.JSONB(),
            nullable=False,
            server_default=sa.text("'{}'::jsonb"),
        ),
    )

    # 3. OpenTelemetry spans & online scores (observability = postgres | both)
    op.create_table(
        "otel_spans",
        sa.Column("trace_id", sa.Text(), nullable=False),
        sa.Column("span_id", sa.Text(), primary_key=True),
        sa.Column("parent_span_id", sa.Text(), nullable=True),
        sa.Column("name", sa.Text(), nullable=False),
        sa.Column("start_time", sa.TIMESTAMP(timezone=True), nullable=False),
        sa.Column("end_time", sa.TIMESTAMP(timezone=True), nullable=False),
        sa.Column("status_code", sa.Text(), nullable=False, server_default=sa.text("'OK'")),
        sa.Column(
            "attributes",
            postgresql.JSONB(),
            nullable=False,
            server_default=sa.text("'{}'::jsonb"),
        ),
    )
    op.create_index("idx_otel_spans_trace_id", "otel_spans", ["trace_id", "start_time"])

    op.create_table(
        "trace_scores",
        sa.Column("score_id", sa.Uuid(), primary_key=True),
        sa.Column("trace_id", sa.Text(), nullable=False),
        sa.Column("name", sa.Text(), nullable=False),
        sa.Column("value", sa.Float(), nullable=False),
        sa.Column(
            "metadata",
            postgresql.JSONB(),
            nullable=False,
            server_default=sa.text("'{}'::jsonb"),
        ),
        sa.Column(
            "created_at",
            sa.TIMESTAMP(timezone=True),
            nullable=False,
            server_default=sa.text("NOW()"),
        ),
    )


def downgrade() -> None:
    op.drop_table("trace_scores")
    op.drop_index("idx_otel_spans_trace_id", table_name="otel_spans")
    op.drop_table("otel_spans")
    op.drop_table("eval_results")
    op.drop_table("eval_runs")
    op.drop_index("uq_active_index_per_domain", table_name="index_versions")
    op.drop_table("index_versions")
