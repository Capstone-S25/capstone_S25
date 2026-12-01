import re
from dataclasses import dataclass
from datetime import datetime

from sqlalchemy import ColumnElement, Select, func, or_, select
from sqlalchemy.orm import Session, aliased

from data_pipeline.database.models import (
    Incident,
    Review,
    ReviewOutcome,
    Severity,
    VLMResult,
)
from data_pipeline.database.repositories.incidents import (
    incident_filters,
    latest_vlm_results,
)

# "12", "#12", "#012", "clip 12" and "clip #12" all find incident 12, matching
# the clip IDs the dashboard shows.
_CLIP_ID = re.compile(r"^(?:clip\s*)?#?\s*(\d{1,9})$", re.IGNORECASE)


@dataclass(frozen=True)
class ReviewHistoryFilters:
    """Filters shared by the review history table, tab counts and export.

    Attributes:
        location_id: Keep only incidents at this location.
        camera_id: Keep only incidents from this camera.
        event_type: Keep only incidents of this detected event type.
        severity: Keep only incidents with this severity.
        occurred_from: Keep incidents first detected at or after this time.
        occurred_before: Keep incidents first detected before this time.
        search: Free text matched against the clip ID, camera, event type,
            corrected type and review notes, ignoring case.
    """

    location_id: int | None = None
    camera_id: str | None = None
    event_type: str | None = None
    severity: Severity | None = None
    occurred_from: datetime | None = None
    occurred_before: datetime | None = None
    search: str | None = None

    def conditions(self) -> list[ColumnElement[bool]]:
        """Build WHERE conditions on Incident and Review."""
        conditions = incident_filters(
            location_id=self.location_id,
            camera_id=self.camera_id,
            event_type=self.event_type,
            severity=self.severity,
        )
        if self.occurred_from is not None:
            conditions.append(Incident.first_anomaly_at >= self.occurred_from)
        if self.occurred_before is not None:
            conditions.append(Incident.first_anomaly_at < self.occurred_before)
        search = (self.search or "").strip()
        if search:
            matches = [
                Incident.camera_id.icontains(search, autoescape=True),
                Incident.event_type.icontains(search, autoescape=True),
                Review.corrected_type.icontains(search, autoescape=True),
                Review.notes.icontains(search, autoescape=True),
            ]
            clip_id = _CLIP_ID.match(search)
            if clip_id:
                matches.append(Incident.id == int(clip_id.group(1)))
            conditions.append(or_(*matches))
        return conditions


def _reviewed(statement: Select) -> Select:
    return statement.join(Review, Review.incident_id == Incident.id)


def list_review_history(
    db: Session,
    filters: ReviewHistoryFilters,
    *,
    outcome: ReviewOutcome | None = None,
    limit: int,
    offset: int = 0,
) -> tuple[list[tuple[Incident, Review, str | None]], int]:
    """Read one page of reviewed incidents, newest first, with the total.

    Args:
        db: Session whose transaction is managed by the caller.
        filters: Filters shared with the counts and export.
        outcome: Keep only reviews with this outcome; None keeps all.
        limit: Maximum number of rows to return.
        offset: Number of matching rows to skip.

    Returns:
        A (rows, total) tuple. Each row is (incident, review, newest VLM
        description or None), ordered by first_anomaly_at then id, both
        descending. total counts every match, ignoring limit and offset.
    """
    conditions = filters.conditions()
    if outcome is not None:
        conditions.append(Review.outcome == outcome)
    total = db.scalar(_reviewed(select(func.count(Incident.id))).where(*conditions))
    latest_vlm = aliased(VLMResult, latest_vlm_results())
    statement = (
        _reviewed(select(Incident, Review, latest_vlm.description))
        .outerjoin(latest_vlm, latest_vlm.incident_id == Incident.id)
        .where(*conditions)
        .order_by(Incident.first_anomaly_at.desc(), Incident.id.desc())
        .limit(limit)
        .offset(offset)
    )
    rows = [tuple(row) for row in db.execute(statement)]
    return rows, total


def count_review_history(
    db: Session, filters: ReviewHistoryFilters
) -> dict[ReviewOutcome, int]:
    """Count reviewed incidents by outcome under the given filters.

    Returns:
        A count for every ReviewOutcome, including those with none.
    """
    statement = (
        _reviewed(select(Review.outcome, func.count(Incident.id)))
        .where(*filters.conditions())
        .group_by(Review.outcome)
    )
    counts = dict.fromkeys(ReviewOutcome, 0)
    counts.update({outcome: count for outcome, count in db.execute(statement)})
    return counts
