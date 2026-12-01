import statistics
from collections import Counter
from datetime import UTC, date, datetime, time, timedelta
from typing import Any

from sqlalchemy import distinct, func, select
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.orm import Session

from data_pipeline.database.models import (
    Incident,
    Report,
    ReportKind,
    Review,
    ReviewOutcome,
    Settlement,
    Severity,
    VideoSegment,
)

# How many critical incidents a report lists by name.
CRITICAL_LISTED = 20


def period_bounds(start: date, end: date) -> tuple[datetime, datetime]:
    """Turn first and last days (inclusive) into a [from, before) time range.

    TODO: Use the site's time zone once settings exist; days are UTC for now.
    """
    return (
        datetime.combine(start, time.min, tzinfo=UTC),
        datetime.combine(end + timedelta(days=1), time.min, tzinfo=UTC),
    )


def _footage(db: Session, since: datetime, before: datetime) -> tuple[float, int]:
    """Hours of recording inside the period, and how many cameras recorded."""
    lo, hi = int(since.timestamp() * 1000), int(before.timestamp() * 1000)
    overlap = func.least(VideoSegment.end_at_ms, hi) - func.greatest(
        VideoSegment.start_at_ms, lo
    )
    milliseconds, cameras = db.execute(
        select(
            func.coalesce(func.sum(func.greatest(overlap, 0)), 0),
            func.count(distinct(VideoSegment.source_id)),
        ).where(VideoSegment.end_at_ms > lo, VideoSegment.start_at_ms < hi)
    ).one()
    # SUM of BIGINT is NUMERIC, which arrives as Decimal; JSON needs a float.
    return round(float(milliseconds) / 3_600_000, 1), cameras


def build_summary(db: Session, start: date, end: date) -> dict[str, Any]:
    """Work out a report's figures for incidents first seen in a date range.

    "Real" incidents are the ones reviewers accepted or escalated; "false"
    ones they dismissed; "pending" ones are not reviewed yet.

    Args:
        db: Session whose transaction is managed by the caller.
        start: First day, inclusive.
        end: Last day, inclusive.

    Returns:
        A JSON-ready dict: incident and outcome counts, confirmed-real
        percentage, escalations, counts by severity, type, camera and day,
        footage hours, median review time and the critical incidents.
    """
    since, before = period_bounds(start, end)
    rows = db.execute(
        select(
            Incident.id,
            Incident.event_type,
            Incident.camera_id,
            Incident.severity,
            Incident.first_anomaly_at,
            Review.outcome,
            Review.created_at,
            Settlement.outcome,
        )
        .outerjoin(Review, Review.incident_id == Incident.id)
        .outerjoin(Settlement, Settlement.incident_id == Incident.id)
        .where(Incident.first_anomaly_at >= since, Incident.first_anomaly_at < before)
        .order_by(Incident.first_anomaly_at.desc(), Incident.id.desc())
    ).all()

    outcomes = Counter(row[5] or "pending" for row in rows)
    real = outcomes[ReviewOutcome.ACCEPTED] + outcomes[ReviewOutcome.ESCALATED]
    reviewed = real + outcomes[ReviewOutcome.DISMISSED]
    settled = Counter(row[7] for row in rows if row[7] is not None)

    days = {
        (start + timedelta(days=n)).isoformat(): {"real": 0, "false": 0, "pending": 0}
        for n in range((end - start).days + 1)
    }
    for row in rows:
        bucket = days[row[4].astimezone(UTC).date().isoformat()]
        if row[5] is None:
            bucket["pending"] += 1
        elif row[5] == ReviewOutcome.DISMISSED:
            bucket["false"] += 1
        else:
            bucket["real"] += 1

    review_seconds = [
        (row[6] - row[4]).total_seconds() for row in rows if row[6] is not None
    ]
    hours, cameras = _footage(db, since, before)

    return {
        "incidents": len(rows),
        "outcomes": {
            "accepted": outcomes[ReviewOutcome.ACCEPTED],
            "dismissed": outcomes[ReviewOutcome.DISMISSED],
            "escalated": outcomes[ReviewOutcome.ESCALATED],
            "pending": outcomes["pending"],
        },
        "confirmed_real_pct": round(100 * real / reviewed, 1) if reviewed else None,
        "escalations": {
            "total": outcomes[ReviewOutcome.ESCALATED],
            "open": outcomes[ReviewOutcome.ESCALATED] - sum(settled.values()),
            "resolved": settled["resolved"],
            "dismissed": settled["dismissed"],
        },
        "by_severity": {
            severity.value: sum(row[3] == severity for row in rows)
            for severity in Severity
        },
        "by_type": [
            {"event_type": name, "count": count}
            for name, count in Counter(row[1] for row in rows).most_common()
        ],
        "by_camera": [
            {"camera_id": name, "count": count}
            for name, count in Counter(row[2] for row in rows).most_common()
        ],
        "per_day": [{"date": day, **counts} for day, counts in days.items()],
        "footage_hours": hours,
        "cameras_recording": cameras,
        "median_review_seconds": (
            round(statistics.median(review_seconds)) if review_seconds else None
        ),
        "critical_incidents": [
            {
                "id": row[0],
                "event_type": row[1],
                "camera_id": row[2],
                "first_anomaly_at": row[4].isoformat(),
                "outcome": row[5] or "pending",
                "settlement": row[7],
            }
            for row in rows
            if row[3] == Severity.CRITICAL
        ][:CRITICAL_LISTED],
    }


def create_report(
    db: Session,
    kind: ReportKind,
    start: date,
    end: date,
    *,
    created_by: int | None = None,
) -> Report | None:
    """Work out and save a report without committing.

    Returns:
        The new report. For daily and weekly reports, None if that period
        already has one, so the scheduler can safely run more than once.
    """
    statement = insert(Report).values(
        kind=kind,
        period_start=start,
        period_end=end,
        summary=build_summary(db, start, end),
        created_by=created_by,
    )
    if kind != ReportKind.CUSTOM:
        statement = statement.on_conflict_do_nothing(
            index_elements=["kind", "period_start", "period_end"],
            index_where=Report.kind != ReportKind.CUSTOM,
        )
    return db.scalars(statement.returning(Report)).one_or_none()


def get_report(db: Session, report_id: int) -> Report | None:
    return db.get(Report, report_id)


def list_reports(
    db: Session, *, kind: ReportKind | None = None, limit: int, offset: int = 0
) -> tuple[list[Report], int]:
    """Read one page of reports, latest period first, with the total."""
    conditions = [Report.kind == kind] if kind else []
    total = db.scalar(select(func.count(Report.id)).where(*conditions))
    reports = db.scalars(
        select(Report)
        .where(*conditions)
        .order_by(Report.period_end.desc(), Report.created_at.desc(), Report.id.desc())
        .limit(limit)
        .offset(offset)
    )
    return list(reports), total
