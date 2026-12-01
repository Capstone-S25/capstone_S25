from datetime import UTC, date, datetime, timedelta
from typing import Annotated

from fastapi import APIRouter, Depends, Query, Response
from sqlalchemy.orm import Session

from data_pipeline.api.auth import CurrentUser, get_current_user
from data_pipeline.api.database import get_db
from data_pipeline.api.dates import day_range
from data_pipeline.api.pdf import review_history_pdf
from data_pipeline.api.schemas.review_history import (
    ReviewHistoryCounts,
    ReviewHistoryItem,
    ReviewHistoryPage,
)
from data_pipeline.database.models import Incident, Review, ReviewOutcome, Severity
from data_pipeline.database.repositories import review_history as repository
from data_pipeline.database.repositories.review_history import ReviewHistoryFilters

router = APIRouter(
    prefix="/api/v1/review-history",
    tags=["review history"],
    dependencies=[Depends(get_current_user)],
)

# The export holds at most this many rows; its header says when it is cut short.
EXPORT_LIMIT = 5000

DbSession = Annotated[Session, Depends(get_db)]


def history_filters(
    location_id: int | None = None,
    camera_id: str | None = None,
    event_type: str | None = None,
    severity: Severity | None = None,
    date_from: Annotated[date | None, Query(description="First day, inclusive")] = None,
    date_to: Annotated[date | None, Query(description="Last day, inclusive")] = None,
    search: Annotated[
        str | None,
        Query(
            max_length=200,
            description="Clip ID (12, #012, clip 12), camera, event type or notes",
        ),
    ] = None,
) -> ReviewHistoryFilters:
    """Query parameters shared by the table, tab counts and export."""
    occurred_from, occurred_before = day_range(date_from, date_to)
    return ReviewHistoryFilters(
        location_id=location_id,
        camera_id=camera_id,
        event_type=event_type,
        severity=severity,
        occurred_from=occurred_from,
        occurred_before=occurred_before,
        search=search,
    )


Filters = Annotated[ReviewHistoryFilters, Depends(history_filters)]


def _item(incident: Incident, review: Review, description: str | None):
    return ReviewHistoryItem(
        id=incident.id,
        camera_id=incident.camera_id,
        location_id=incident.location_id,
        event_type=incident.event_type,
        corrected_type=review.corrected_type,
        severity=incident.severity,
        first_anomaly_at=incident.first_anomaly_at,
        description=description,
        review_id=review.id,
        outcome=review.outcome,
        notes=review.notes,
        reviewer_id=review.reviewer_id,
        reviewed_at=review.created_at,
        edited_at=review.updated_at,
    )


@router.get("", response_model=ReviewHistoryPage)
def list_review_history(
    db: DbSession,
    filters: Filters,
    outcome: ReviewOutcome | None = None,
    page: Annotated[int, Query(ge=1)] = 1,
    page_size: Annotated[int, Query(ge=1, le=100)] = 20,
) -> ReviewHistoryPage:
    """List reviewed incidents, newest first (API List #27)."""
    rows, total = repository.list_review_history(
        db,
        filters,
        outcome=outcome,
        limit=page_size,
        offset=(page - 1) * page_size,
    )
    return ReviewHistoryPage(
        items=[_item(*row) for row in rows],
        total=total,
        page=page,
        page_size=page_size,
    )


@router.get("/counts", response_model=ReviewHistoryCounts)
def count_review_history(db: DbSession, filters: Filters) -> ReviewHistoryCounts:
    """Count reviewed incidents for the All/Accepted/Dismissed/Escalated tabs (#28).

    Takes the same filters as the table except outcome, since each tab is
    one outcome.
    """
    counts = repository.count_review_history(db, filters)
    return ReviewHistoryCounts(
        all=sum(counts.values()),
        accepted=counts[ReviewOutcome.ACCEPTED],
        dismissed=counts[ReviewOutcome.DISMISSED],
        escalated=counts[ReviewOutcome.ESCALATED],
    )


def _describe(filters: ReviewHistoryFilters, outcome: ReviewOutcome | None):
    parts = [
        ("Outcome", outcome),
        ("Severity", filters.severity),
        ("Location", filters.location_id),
        ("Camera", filters.camera_id),
        ("Event type", filters.event_type),
        ("From", filters.occurred_from and filters.occurred_from.date()),
        (
            "To",
            filters.occurred_before
            and filters.occurred_before.date() - timedelta(days=1),
        ),
        ("Search", filters.search and f'"{filters.search.strip()}"'),
    ]
    return [f"{name}: {value}" for name, value in parts if value not in (None, "")]


@router.get(
    "/export",
    response_class=Response,
    responses={200: {"content": {"application/pdf": {}}}},
)
def export_review_history(
    db: DbSession,
    user: Annotated[CurrentUser, Depends(get_current_user)],
    filters: Filters,
    outcome: ReviewOutcome | None = None,
) -> Response:
    """Download the filtered review history as a PDF (#29).

    Uses the same filters as the table, so the file matches what is on
    screen (every page of it, up to EXPORT_LIMIT rows).
    TODO: Decide whether this is admin-only like reports (Open Items);
    open to all for now.
    """
    rows, total = repository.list_review_history(
        db, filters, outcome=outcome, limit=EXPORT_LIMIT
    )
    now = datetime.now(UTC)
    content = review_history_pdf(
        [_item(*row) for row in rows],
        total=total,
        filters=_describe(filters, outcome),
        generated_at=now,
        generated_by=user.name,
    )
    filename = f"review-history-{now:%Y%m%d-%H%M}.pdf"
    return Response(
        content,
        media_type="application/pdf",
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )
