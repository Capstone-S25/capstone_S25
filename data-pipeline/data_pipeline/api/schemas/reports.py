from datetime import date, datetime
from typing import Any, Self

from pydantic import BaseModel, ConfigDict, model_validator

from data_pipeline.database.models import ReportKind


class ReportListItem(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    kind: ReportKind
    period_start: date
    period_end: date
    created_at: datetime
    created_by: int | None
    # Headline figure for the list, from the summary.
    incidents: int


class ReportPage(BaseModel):
    items: list[ReportListItem]
    total: int
    page: int
    page_size: int


class ReportDetail(ReportListItem):
    """A report with all its figures (see repositories.reports.build_summary)."""

    summary: dict[str, Any]


class ReportGenerate(BaseModel):
    """Body for making a report for any date range (#50); both days inclusive."""

    model_config = ConfigDict(extra="forbid")

    date_from: date
    date_to: date

    @model_validator(mode="after")
    def check_range(self) -> Self:
        if self.date_from > self.date_to:
            raise ValueError("date_from must be on or before date_to")
        if (self.date_to - self.date_from).days >= 366:
            raise ValueError("A report can cover at most 366 days")
        return self
