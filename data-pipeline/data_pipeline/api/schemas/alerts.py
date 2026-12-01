from datetime import datetime

from pydantic import BaseModel, ConfigDict, Field, field_validator

from data_pipeline.database.models import Alert, AlertKind, Incident, Severity


class AlertIncident(BaseModel):
    """The incident an alert is about, enough to show it in a list."""

    model_config = ConfigDict(from_attributes=True)

    id: int
    camera_id: str
    location_id: int | None
    event_type: str
    severity: Severity
    first_anomaly_at: datetime


class AlertItem(BaseModel):
    """An alert; acknowledged_at is when you said you'd seen it, or None."""

    id: int
    kind: AlertKind
    created_at: datetime
    acknowledged_at: datetime | None
    incident: AlertIncident

    @classmethod
    def from_row(
        cls, alert: Alert, incident: Incident, acknowledged_at: datetime | None
    ) -> "AlertItem":
        return cls(
            id=alert.id,
            kind=alert.kind,
            created_at=alert.created_at,
            acknowledged_at=acknowledged_at,
            incident=AlertIncident.model_validate(incident),
        )


class AlertPage(BaseModel):
    items: list[AlertItem]
    total: int
    page: int
    page_size: int
    # How many of your alerts are unacknowledged, for the bell's badge.
    unacknowledged: int


class PushKeys(BaseModel):
    p256dh: str = Field(min_length=1, max_length=256)
    auth: str = Field(min_length=1, max_length=256)


class PushSubscribe(BaseModel):
    """The browser's PushSubscription.toJSON(), sent as is (#33)."""

    endpoint: str = Field(max_length=2048)
    keys: PushKeys

    @field_validator("endpoint")
    @classmethod
    def https_only(cls, endpoint: str) -> str:
        if not endpoint.startswith("https://"):
            raise ValueError("endpoint must be an https:// URL")
        return endpoint


class PushUnsubscribe(BaseModel):
    endpoint: str = Field(max_length=2048)


class PushSubscriptionOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    endpoint: str
    created_at: datetime


class VapidKey(BaseModel):
    """Public key the browser needs to subscribe (applicationServerKey)."""

    public_key: str
