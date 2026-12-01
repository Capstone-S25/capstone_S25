"""add alerts, push subscriptions and reports

Revision ID: 23f59418e7cb
Revises: d41f7c2a9b10
Create Date: 2026-12-01 15:37:45.926751

"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

# revision identifiers, used by Alembic.
revision: str = "23f59418e7cb"
down_revision: str | Sequence[str] | None = "d41f7c2a9b10"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    """Upgrade schema."""
    op.create_table(
        "push_subscriptions",
        sa.Column("id", sa.Integer(), nullable=False),
        sa.Column("endpoint", sa.Text(), nullable=False),
        sa.Column("p256dh", sa.String(length=256), nullable=False),
        sa.Column("auth", sa.String(length=256), nullable=False),
        sa.Column("user_id", sa.Integer(), nullable=False),
        sa.Column("is_admin", sa.Boolean(), nullable=False),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.func.now(),
            nullable=False,
        ),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint("endpoint"),
    )

    op.create_table(
        "reports",
        sa.Column("id", sa.Integer(), nullable=False),
        sa.Column("kind", sa.String(length=6), nullable=False),
        sa.Column("period_start", sa.Date(), nullable=False),
        sa.Column("period_end", sa.Date(), nullable=False),
        sa.Column("summary", postgresql.JSONB(), nullable=False),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.func.now(),
            nullable=False,
        ),
        sa.Column("created_by", sa.Integer(), nullable=True),
        sa.CheckConstraint(
            "kind IN ('daily', 'weekly', 'custom')", name="ck_reports_kind"
        ),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index("ix_reports_period_start", "reports", ["period_start"])
    op.create_index(
        "uq_reports_scheduled_period",
        "reports",
        ["kind", "period_start", "period_end"],
        unique=True,
        postgresql_where=sa.text("kind <> 'custom'"),
    )

    op.create_table(
        "alerts",
        sa.Column("id", sa.Integer(), nullable=False),
        sa.Column("incident_id", sa.Integer(), nullable=False),
        sa.Column("kind", sa.String(length=17), nullable=False),
        sa.Column("audience", sa.String(length=6), nullable=False),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.func.now(),
            nullable=False,
        ),
        sa.Column("notified_at", sa.DateTime(timezone=True), nullable=True),
        sa.CheckConstraint(
            "kind IN ('critical_incident', 'escalation')", name="ck_alerts_kind"
        ),
        sa.CheckConstraint("audience IN ('all', 'admins')", name="ck_alerts_audience"),
        sa.ForeignKeyConstraint(["incident_id"], ["incidents.id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint("incident_id", "kind", name="uq_alerts_incident_id_kind"),
    )
    op.create_index(
        "ix_alerts_waiting_to_notify",
        "alerts",
        ["id"],
        postgresql_where=sa.text("notified_at IS NULL"),
    )

    op.create_table(
        "alert_acknowledgements",
        sa.Column("alert_id", sa.Integer(), nullable=False),
        sa.Column("user_id", sa.Integer(), nullable=False),
        sa.Column(
            "acknowledged_at",
            sa.DateTime(timezone=True),
            server_default=sa.func.now(),
            nullable=False,
        ),
        sa.ForeignKeyConstraint(["alert_id"], ["alerts.id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("alert_id", "user_id"),
    )


def downgrade() -> None:
    """Downgrade schema."""
    op.drop_table("alert_acknowledgements")
    op.drop_index("ix_alerts_waiting_to_notify", table_name="alerts")
    op.drop_table("alerts")
    op.drop_index("uq_reports_scheduled_period", table_name="reports")
    op.drop_index("ix_reports_period_start", table_name="reports")
    op.drop_table("reports")
    op.drop_table("push_subscriptions")
