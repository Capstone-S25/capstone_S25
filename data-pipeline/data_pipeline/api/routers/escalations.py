from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Query, status
from sqlalchemy.orm import Session

from data_pipeline.api import audit
from data_pipeline.api.auth import CurrentUser, require_admin
from data_pipeline.api.database import get_db
from data_pipeline.api.schemas.escalations import (
    EscalationCounts,
    EscalationItem,
    EscalationPage,
    Settlement,
    SettlementCreate,
    SettlementUpdate,
)
from data_pipeline.api.schemas.reviews import Review
from data_pipeline.database.models import ReviewOutcome, Severity
from data_pipeline.database.repositories import escalations as repository
from data_pipeline.database.repositories.escalations import EscalationStatus

# Every escalation route is for admins (API List section 5).
router = APIRouter(
    prefix="/api/v1",
    tags=["escalations"],
    dependencies=[Depends(require_admin)],
)

DbSession = Annotated[Session, Depends(get_db)]
Admin = Annotated[CurrentUser, Depends(require_admin)]


@router.get("/escalations", response_model=EscalationPage)
def list_escalations(
    db: DbSession,
    status_: Annotated[
        EscalationStatus, Query(alias="status", description="open or settled")
    ] = EscalationStatus.OPEN,
    location_id: int | None = None,
    camera_id: str | None = None,
    event_type: str | None = None,
    severity: Severity | None = None,
    page: Annotated[int, Query(ge=1)] = 1,
    page_size: Annotated[int, Query(ge=1, le=100)] = 20,
) -> EscalationPage:
    """List escalated incidents, split into open and settled (API List #24).

    Open ones are critical first, then longest waiting; settled ones are
    most recently settled first. counts gives both sides for the tabs.
    """
    incidents, total, counts = repository.list_escalations(
        db,
        status=status_,
        location_id=location_id,
        camera_id=camera_id,
        event_type=event_type,
        severity=severity,
        limit=page_size,
        offset=(page - 1) * page_size,
    )
    items = [
        EscalationItem(
            id=incident.id,
            camera_id=incident.camera_id,
            location_id=incident.location_id,
            event_type=incident.event_type,
            severity=incident.severity,
            first_anomaly_at=incident.first_anomaly_at,
            last_anomaly_at=incident.last_anomaly_at,
            status=status_,
            review=Review.model_validate(incident.review),
            settlement=(
                Settlement.model_validate(incident.settlement)
                if incident.settlement
                else None
            ),
        )
        for incident in incidents
    ]
    return EscalationPage(
        items=items,
        total=total,
        page=page,
        page_size=page_size,
        counts=EscalationCounts(
            open=counts[EscalationStatus.OPEN],
            settled=counts[EscalationStatus.SETTLED],
        ),
    )


@router.post(
    "/incidents/{incident_id}/settle",
    response_model=Settlement,
    status_code=status.HTTP_201_CREATED,
)
def settle_incident(
    db: DbSession, admin: Admin, incident_id: int, body: SettlementCreate
) -> Settlement:
    """Settle an escalated incident as resolved or dismissed (#25).

    Each incident is settled once; change it with PATCH /settlements/{id}.
    The settlement is written to the audit trail.
    """
    incident = repository.get_incident_for_settling(db, incident_id)
    if incident is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Incident not found")
    if incident.review is None or incident.review.outcome != ReviewOutcome.ESCALATED:
        raise HTTPException(
            status.HTTP_409_CONFLICT, "Only escalated incidents can be settled"
        )
    settlement = repository.create_settlement(
        db,
        incident_id=incident_id,
        outcome=body.outcome,
        notes=body.notes,
        settled_by=admin.id,
    )
    if settlement is None:
        raise HTTPException(
            status.HTTP_409_CONFLICT,
            "Incident already settled; edit the existing settlement instead",
        )
    result = Settlement.model_validate(settlement)
    audit.record(
        db,
        actor_id=admin.id,
        action="create",
        entity_type="settlement",
        entity_id=settlement.id,
        new=result.model_dump(include={"incident_id", "outcome", "notes"}),
    )
    return result


@router.patch("/settlements/{settlement_id}", response_model=Settlement)
def edit_settlement(
    db: DbSession, admin: Admin, settlement_id: int, body: SettlementUpdate
) -> Settlement:
    """Edit a settlement, recording who edited it and when (#26).

    The audit trail gets the old and new values of what changed.
    """
    settlement = repository.get_settlement(db, settlement_id)
    if settlement is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Settlement not found")
    changes = body.model_dump(exclude_unset=True)
    old = {name: getattr(settlement, name) for name in changes}
    settlement = repository.update_settlement(
        db, settlement, updated_by=admin.id, **changes
    )
    audit.record(
        db,
        actor_id=admin.id,
        action="update",
        entity_type="settlement",
        entity_id=settlement.id,
        old=old,
        new={name: getattr(settlement, name) for name in changes},
    )
    return Settlement.model_validate(settlement)
