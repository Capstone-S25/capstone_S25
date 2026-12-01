from datetime import date
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Query, status
from sqlalchemy.orm import Session

from data_pipeline.api.auth import CurrentUser, get_current_user
from data_pipeline.api.database import get_db
from data_pipeline.api.dates import day_range
from data_pipeline.api.incident_cards import incident_cards
from data_pipeline.api.schemas.escalations import Settlement
from data_pipeline.api.schemas.incidents import (
    CameraRef,
    Detection,
    EditHistoryEntry,
    IncidentDetail,
    IncidentListItem,
    IncidentPage,
    LocationRef,
    OutcomeFilter,
    SimilarIncident,
    VLMRerunRequest,
    VLMVerdict,
)
from data_pipeline.api.schemas.reviews import Review
from data_pipeline.database.models import Severity
from data_pipeline.database.repositories import incidents as repository

router = APIRouter(
    prefix="/api/v1/incidents",
    tags=["incidents"],
    dependencies=[Depends(get_current_user)],
)

DbSession = Annotated[Session, Depends(get_db)]


@router.get("", response_model=IncidentPage, response_model_exclude_unset=True)
def list_incidents(
    db: DbSession,
    location_id: int | None = None,
    camera_id: str | None = None,
    event_type: str | None = None,
    severity: Severity | None = None,
    outcome: OutcomeFilter | None = None,
    date_from: Annotated[date | None, Query(description="First day, inclusive")] = None,
    date_to: Annotated[date | None, Query(description="Last day, inclusive")] = None,
    page: Annotated[int, Query(ge=1)] = 1,
    page_size: Annotated[int, Query(ge=1, le=100)] = 20,
    include_card: bool = False,
) -> IncidentPage:
    """List incidents, newest first (API List #15)."""
    occurred_from, occurred_before = day_range(date_from, date_to)
    rows, total = repository.list_incidents(
        db,
        location_id=location_id,
        camera_id=camera_id,
        event_type=event_type,
        severity=severity,
        outcome=outcome,
        occurred_from=occurred_from,
        occurred_before=occurred_before,
        limit=page_size,
        offset=(page - 1) * page_size,
    )
    cards = (
        incident_cards(db, [incident for incident, _ in rows], include_notes=True)
        if include_card
        else {}
    )
    items = [
        IncidentListItem(
            id=incident.id,
            camera_id=incident.camera_id,
            location_id=incident.location_id,
            event_type=incident.event_type,
            severity=incident.severity,
            first_anomaly_at=incident.first_anomaly_at,
            last_anomaly_at=incident.last_anomaly_at,
            review_outcome=review_outcome,
            **({"card": cards[incident.id]} if include_card else {}),
        )
        for incident, review_outcome in rows
    ]
    return IncidentPage(items=items, total=total, page=page, page_size=page_size)


@router.get("/{incident_id}", response_model=IncidentDetail)
def get_incident(db: DbSession, incident_id: int) -> IncidentDetail:
    """Return one incident with everything the incident page shows (#16)."""
    incident = repository.get_incident(db, incident_id)
    if incident is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Incident not found")
    latest_vlm = incident.vlm_results[-1] if incident.vlm_results else None
    return IncidentDetail(
        id=incident.id,
        camera=CameraRef(id=incident.camera_id),
        location=LocationRef(id=incident.location_id),
        event_type=incident.event_type,
        severity=incident.severity,
        first_anomaly_at=incident.first_anomaly_at,
        last_anomaly_at=incident.last_anomaly_at,
        evidence_start_at=incident.evidence_start_at,
        evidence_end_at=incident.evidence_end_at,
        created_at=incident.created_at,
        detections=[
            Detection.from_model(detection, incident.evidence_start_at)
            for detection in incident.detections
        ],
        vlm_verdict=VLMVerdict.model_validate(latest_vlm) if latest_vlm else None,
        vlm_history=[
            VLMVerdict.model_validate(result) for result in incident.vlm_results
        ],
        vlm_rerun_requested_at=incident.vlm_rerun_requested_at,
        review=Review.model_validate(incident.review) if incident.review else None,
        edit_history=[
            EditHistoryEntry(
                occurred_at=entry.occurred_at,
                actor_id=entry.actor_user_id,
                actor_name=name,
                action=entry.action,
                entity_type=entry.entity_type,
                entity_id=entry.entity_id,
                old=entry.old_values,
                new=entry.new_values,
            )
            for entry, name in repository.edit_history(db, incident)
        ],
        settlement=(
            Settlement.model_validate(incident.settlement)
            if incident.settlement
            else None
        ),
    )


@router.get("/{incident_id}/detections", response_model=list[Detection])
def list_flagged_detections(db: DbSession, incident_id: int) -> list[Detection]:
    """Return flagged YOLO boxes in time order, for drawing on the clip (#18)."""
    clip_start = repository.get_evidence_start(db, incident_id)
    if clip_start is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Incident not found")
    return [
        Detection.from_model(detection, clip_start)
        for detection in repository.list_flagged_detections(db, incident_id)
    ]


@router.get("/{incident_id}/similar", response_model=list[SimilarIncident])
def list_similar_incidents(
    db: DbSession,
    incident_id: int,
    limit: Annotated[int, Query(ge=1, le=20)] = 5,
) -> list[SimilarIncident]:
    """List look-alike past incidents, most similar first (#19).

    Empty if this incident's clip has no embedding yet.
    """
    if not repository.incident_exists(db, incident_id):
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Incident not found")
    return [
        SimilarIncident(
            id=incident.id,
            camera_id=incident.camera_id,
            location_id=incident.location_id,
            event_type=incident.event_type,
            severity=incident.severity,
            first_anomaly_at=incident.first_anomaly_at,
            last_anomaly_at=incident.last_anomaly_at,
            review_outcome=review_outcome,
            similarity=round(similarity, 4),
        )
        for incident, review_outcome, similarity in repository.find_similar_incidents(
            db, incident_id, limit=limit
        )
    ]


@router.post(
    "/{incident_id}/rerun-vlm",
    response_model=VLMRerunRequest,
    status_code=status.HTTP_202_ACCEPTED,
)
def rerun_vlm(
    db: DbSession,
    user: Annotated[CurrentUser, Depends(get_current_user)],
    incident_id: int,
) -> VLMRerunRequest:
    """Ask for the VLM to check the clip again (#20).

    The VLM worker picks the request up later; asking again while one is
    waiting returns the waiting request.
    TODO: Decide whether this is admin-only (Open Items); open to all for now.
    """
    incident = repository.request_vlm_rerun(db, incident_id, requested_by=user.id)
    if incident is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Incident not found")
    return VLMRerunRequest(
        incident_id=incident.id,
        requested_at=incident.vlm_rerun_requested_at,
        requested_by=incident.vlm_rerun_requested_by,
    )
