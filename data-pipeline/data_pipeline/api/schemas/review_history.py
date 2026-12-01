from datetime import datetime

from pydantic import BaseModel

from data_pipeline.database.models import ReviewOutcome, Severity


class ReviewHistoryItem(BaseModel):
    """One row of the review history table.

    id is the incident ID, which the dashboard shows as the clip ID (#012).
    description is the newest VLM description, for the row's subtitle.
    """

    id: int
    camera_id: str
    location_id: int | None
    event_type: str
    corrected_type: str | None
    severity: Severity
    first_anomaly_at: datetime
    description: str | None
    review_id: int
    outcome: ReviewOutcome
    notes: str | None
    reviewer_id: int
    reviewed_at: datetime
    edited_at: datetime | None


class ReviewHistoryPage(BaseModel):
    items: list[ReviewHistoryItem]
    total: int
    page: int
    page_size: int


class ReviewHistoryCounts(BaseModel):
    """Tab counts; all is the sum of the three outcomes."""

    all: int
    accepted: int
    dismissed: int
    escalated: int
