from datetime import date, datetime
from enum import StrEnum
from typing import Any

from sqlalchemy import Date, DateTime, Enum, Index, func, text
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Mapped, mapped_column

from data_pipeline.database.base import Base


class ReportKind(StrEnum):
    """Daily and weekly reports are made automatically; custom ones on request."""

    DAILY = "daily"
    WEEKLY = "weekly"
    CUSTOM = "custom"


class Report(Base):
    """A workload report for a date range.

    The figures are stored, not a PDF file: each admin downloads their own
    copy, locked with their own password, so the PDF is made per download.

    Attributes:
        id: Auto-generated primary key.
        kind: ReportKind.
        period_start: First day covered.
        period_end: Last day covered, inclusive.
        summary: The report's figures (see repositories.reports.build_summary).
        created_at: Timezone-aware time, set by the database.
        created_by: Admin who asked for a custom report; None when scheduled.
    """

    __tablename__ = "reports"
    __table_args__ = (
        # One daily and one weekly report per period; custom ones can repeat.
        Index(
            "uq_reports_scheduled_period",
            "kind",
            "period_start",
            "period_end",
            unique=True,
            postgresql_where=text("kind <> 'custom'"),
        ),
        Index("ix_reports_period_start", "period_start"),
    )

    id: Mapped[int] = mapped_column(primary_key=True)
    kind: Mapped[ReportKind] = mapped_column(
        Enum(
            ReportKind,
            values_callable=lambda members: [member.value for member in members],
            native_enum=False,
            create_constraint=True,
            validate_strings=True,
            name="ck_reports_kind",
        )
    )
    period_start: Mapped[date] = mapped_column(Date)
    period_end: Mapped[date] = mapped_column(Date)
    summary: Mapped[dict[str, Any]] = mapped_column(JSONB)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now()
    )
    created_by: Mapped[int | None]
