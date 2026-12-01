from datetime import datetime
from typing import Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

from data_pipeline.api.schemas.reviews import Review
from data_pipeline.database.models import SettlementOutcome, Severity
from data_pipeline.database.repositories.escalations import EscalationStatus


class Settlement(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    incident_id: int
    outcome: SettlementOutcome
    notes: str | None
    settled_by: int
    created_at: datetime
    updated_at: datetime | None
    updated_by: int | None


class SettlementCreate(BaseModel):
    """Body for settling an escalated incident (#25)."""

    model_config = ConfigDict(extra="forbid")

    outcome: SettlementOutcome
    notes: str | None = Field(default=None, max_length=5000)


class SettlementUpdate(BaseModel):
    """Body for editing a settlement (#26); only the fields sent are changed.

    Send notes as null to clear them.
    """

    model_config = ConfigDict(extra="forbid")

    outcome: SettlementOutcome | None = None
    notes: str | None = Field(default=None, max_length=5000)

    @model_validator(mode="after")
    def check_changes(self) -> Self:
        if not self.model_fields_set:
            raise ValueError("Send at least one of outcome, notes")
        if "outcome" in self.model_fields_set and self.outcome is None:
            raise ValueError("outcome cannot be null")
        return self


class EscalationItem(BaseModel):
    """An escalated incident with the review that escalated it."""

    id: int
    camera_id: str
    location_id: int | None
    event_type: str
    severity: Severity
    first_anomaly_at: datetime
    last_anomaly_at: datetime
    status: EscalationStatus
    review: Review
    settlement: Settlement | None


class EscalationCounts(BaseModel):
    open: int
    settled: int


class EscalationPage(BaseModel):
    items: list[EscalationItem]
    total: int
    page: int
    page_size: int
    counts: EscalationCounts
