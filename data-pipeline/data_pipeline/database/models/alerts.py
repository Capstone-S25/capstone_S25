from datetime import datetime
from enum import StrEnum
from typing import TYPE_CHECKING

from sqlalchemy import (
    DateTime,
    Enum,
    ForeignKey,
    Index,
    UniqueConstraint,
    func,
    text,
)
from sqlalchemy.orm import Mapped, mapped_column, relationship

from data_pipeline.database.base import Base

if TYPE_CHECKING:
    from data_pipeline.database.models.incidents import Incident


class AlertKind(StrEnum):
    """Why an alert was raised (Notifications sheet)."""

    CRITICAL_INCIDENT = "critical_incident"
    ESCALATION = "escalation"


class AlertAudience(StrEnum):
    """Who sees an alert: everyone, or admins only."""

    ALL = "all"
    ADMINS = "admins"


AUDIENCE_FOR = {
    AlertKind.CRITICAL_INCIDENT: AlertAudience.ALL,
    AlertKind.ESCALATION: AlertAudience.ADMINS,
}


def _enum(enum: type[StrEnum], name: str) -> Enum:
    return Enum(
        enum,
        values_callable=lambda members: [member.value for member in members],
        native_enum=False,
        create_constraint=True,
        validate_strings=True,
        name=name,
    )


class Alert(Base):
    """Something staff should see now: a critical incident or an escalation.

    Each incident raises at most one alert of each kind. New alerts appear
    on open dashboards (the alert stream) and are sent as desktop popups
    and emails by the notification dispatcher, which stamps notified_at.

    Attributes:
        id: Auto-generated primary key; also the alert stream's event ID.
        incident_id: Incident the alert is about; deleted with it.
        kind: AlertKind.
        audience: AlertAudience, set from the kind.
        created_at: Timezone-aware creation time, set by the database.
        notified_at: When popups and emails were sent, or None if waiting.
    """

    __tablename__ = "alerts"
    __table_args__ = (
        UniqueConstraint("incident_id", "kind", name="uq_alerts_incident_id_kind"),
        Index(
            "ix_alerts_waiting_to_notify",
            "id",
            postgresql_where=text("notified_at IS NULL"),
        ),
    )

    id: Mapped[int] = mapped_column(primary_key=True)
    incident_id: Mapped[int] = mapped_column(
        ForeignKey("incidents.id", ondelete="CASCADE")
    )
    kind: Mapped[AlertKind] = mapped_column(_enum(AlertKind, "ck_alerts_kind"))
    audience: Mapped[AlertAudience] = mapped_column(
        _enum(AlertAudience, "ck_alerts_audience")
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now()
    )
    notified_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))

    incident: Mapped["Incident"] = relationship()


class AlertAcknowledgement(Base):
    """One user's "I've seen this" on an alert.

    Attributes:
        alert_id: Acknowledged alert; deleted with it.
        user_id: User who acknowledged it. Not a foreign key until the users
            table exists.
        acknowledged_at: Timezone-aware time, set by the database.
    """

    __tablename__ = "alert_acknowledgements"

    alert_id: Mapped[int] = mapped_column(
        ForeignKey("alerts.id", ondelete="CASCADE"), primary_key=True
    )
    user_id: Mapped[int] = mapped_column(primary_key=True)
    acknowledged_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now()
    )
