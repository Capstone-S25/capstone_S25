from enum import StrEnum

from sqlalchemy import func, select
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.orm import Session, contains_eager, joinedload

from data_pipeline.database.models import (
    Incident,
    Review,
    ReviewOutcome,
    Settlement,
    SettlementOutcome,
    Severity,
)
from data_pipeline.database.repositories.incidents import incident_filters
from data_pipeline.database.repositories.reviews import SEVERITY_RANK


class EscalationStatus(StrEnum):
    """Whether an escalated incident still waits for an admin."""

    OPEN = "open"
    SETTLED = "settled"


def list_escalations(
    db: Session,
    *,
    status: EscalationStatus,
    location_id: int | None = None,
    camera_id: str | None = None,
    event_type: str | None = None,
    severity: Severity | None = None,
    limit: int,
    offset: int = 0,
) -> tuple[list[Incident], int, dict[EscalationStatus, int]]:
    """Read one page of escalated incidents, with open and settled counts.

    An incident is escalated when its review's outcome is escalated. It is
    open until an admin settles it.

    Args:
        db: Session whose transaction is managed by the caller.
        status: Which side to list, open or settled.
        location_id: Keep only incidents at this location.
        camera_id: Keep only incidents from this camera.
        event_type: Keep only incidents of this event type.
        severity: Keep only incidents with this severity.
        limit: Maximum number of incidents to return.
        offset: Number of matching incidents to skip.

    Returns:
        A (incidents, total, counts) tuple. Each incident has review and
        settlement loaded. Open incidents are critical first, then longest
        waiting; settled ones are most recently settled first. total counts
        every match for status; counts holds both statuses under the same
        filters, so the dashboard can label its tabs.
    """
    filters = [
        Review.outcome == ReviewOutcome.ESCALATED,
        *incident_filters(
            location_id=location_id,
            camera_id=camera_id,
            event_type=event_type,
            severity=severity,
        ),
    ]
    is_settled = Settlement.id.is_not(None)
    open_count, settled_count = db.execute(
        select(
            func.count(Incident.id).filter(~is_settled),
            func.count(Incident.id).filter(is_settled),
        )
        .select_from(Incident)
        .join(Review, Review.incident_id == Incident.id)
        .outerjoin(Settlement, Settlement.incident_id == Incident.id)
        .where(*filters)
    ).one()
    counts = {
        EscalationStatus.OPEN: open_count,
        EscalationStatus.SETTLED: settled_count,
    }

    if status == EscalationStatus.OPEN:
        order = (SEVERITY_RANK, Incident.first_anomaly_at, Incident.id)
        filters.append(Settlement.id.is_(None))
    else:
        order = (Settlement.created_at.desc(), Incident.id.desc())
        filters.append(is_settled)
    statement = (
        select(Incident)
        .join(Incident.review)
        .outerjoin(Incident.settlement)
        .options(contains_eager(Incident.review), contains_eager(Incident.settlement))
        .where(*filters)
        .order_by(*order)
        .limit(limit)
        .offset(offset)
    )
    return list(db.scalars(statement)), counts[status], counts


def get_incident_for_settling(db: Session, incident_id: int) -> Incident | None:
    """Read an incident with its review and settlement loaded, or None."""
    statement = (
        select(Incident)
        .where(Incident.id == incident_id)
        .options(joinedload(Incident.review), joinedload(Incident.settlement))
    )
    return db.scalars(statement).one_or_none()


def create_settlement(
    db: Session,
    *,
    incident_id: int,
    outcome: SettlementOutcome,
    notes: str | None,
    settled_by: int,
) -> Settlement | None:
    """Insert an incident's settlement without committing.

    The caller checks the incident is escalated first.

    Args:
        db: Session whose transaction is managed by the caller.
        incident_id: Existing, escalated incident primary key.
        outcome: Admin's decision.
        notes: Optional admin notes.
        settled_by: Admin settling the incident.

    Returns:
        The new settlement, or None if the incident is already settled.
    """
    statement = (
        insert(Settlement)
        .values(
            incident_id=incident_id,
            outcome=outcome,
            notes=notes,
            settled_by=settled_by,
        )
        .on_conflict_do_nothing(index_elements=[Settlement.incident_id])
        .returning(Settlement)
    )
    return db.scalars(statement).one_or_none()


def get_settlement(db: Session, settlement_id: int) -> Settlement | None:
    """Read a settlement by primary key, or None."""
    return db.get(Settlement, settlement_id)


def update_settlement(
    db: Session, settlement: Settlement, *, updated_by: int, **changes: object
) -> Settlement:
    """Apply changes to a settlement and stamp who edited it, without committing.

    Args:
        db: Session whose transaction is managed by the caller.
        settlement: Settlement to change.
        updated_by: Admin making the edit.
        **changes: New values for outcome and notes.

    Returns:
        The settlement, refreshed so updated_at holds the database time.
    """
    for name, value in changes.items():
        setattr(settlement, name, value)
    settlement.updated_at = func.now()
    settlement.updated_by = updated_by
    db.flush()
    db.refresh(settlement)
    return settlement
