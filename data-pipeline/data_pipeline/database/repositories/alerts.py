from datetime import datetime

from sqlalchemy import ColumnElement, and_, func, select, update
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.orm import Session, aliased

from data_pipeline.database.models import (
    AUDIENCE_FOR,
    Alert,
    AlertAcknowledgement,
    AlertAudience,
    AlertKind,
    Incident,
)

AlertRow = tuple[Alert, Incident, datetime | None]


def raise_alert(db: Session, incident_id: int, kind: AlertKind) -> Alert | None:
    """Add an alert for an incident without committing.

    An incident raises at most one alert of each kind, so escalating the
    same incident twice alerts admins once.

    Returns:
        The new alert, or None if the incident already has one of this kind.
    """
    statement = (
        insert(Alert)
        .values(incident_id=incident_id, kind=kind, audience=AUDIENCE_FOR[kind])
        .on_conflict_do_nothing(constraint="uq_alerts_incident_id_kind")
        .returning(Alert)
    )
    return db.scalars(statement).one_or_none()


def _visible_to(is_admin: bool) -> list[ColumnElement[bool]]:
    return [] if is_admin else [Alert.audience == AlertAudience.ALL]


def _with_acknowledgement(user_id: int):
    """SELECT alerts with their incident and this user's acknowledgement time."""
    mine = aliased(AlertAcknowledgement)
    statement = (
        select(Alert, Incident, mine.acknowledged_at)
        .join(Incident, Incident.id == Alert.incident_id)
        .outerjoin(mine, and_(mine.alert_id == Alert.id, mine.user_id == user_id))
    )
    return statement, mine


def list_alerts(
    db: Session,
    *,
    user_id: int,
    is_admin: bool,
    unacknowledged_only: bool = False,
    limit: int,
    offset: int = 0,
) -> tuple[list[AlertRow], int, int]:
    """Read one page of the alerts a user can see.

    Members see alerts for everyone; admins also see admin-only ones.

    Args:
        db: Session whose transaction is managed by the caller.
        user_id: User whose acknowledgements to read.
        is_admin: Whether the user is an admin.
        unacknowledged_only: Keep only alerts this user has not acknowledged.
        limit: Maximum number of alerts to return.
        offset: Number of matching alerts to skip.

    Returns:
        A (rows, total, unacknowledged) tuple. Each row is (alert, incident,
        when this user acknowledged it or None). Unacknowledged alerts come
        first, newest first within each group. total counts every match;
        unacknowledged counts the user's unacknowledged alerts, for a badge.
    """
    statement, mine = _with_acknowledgement(user_id)
    conditions = _visible_to(is_admin)
    unacknowledged = count_unacknowledged(db, user_id=user_id, is_admin=is_admin)
    if unacknowledged_only:
        conditions.append(mine.acknowledged_at.is_(None))
    base = statement.where(*conditions)
    total = db.scalar(select(func.count()).select_from(base.subquery()))
    rows = db.execute(
        base.order_by(
            mine.acknowledged_at.is_not(None), Alert.created_at.desc(), Alert.id.desc()
        )
        .limit(limit)
        .offset(offset)
    ).all()
    return [tuple(row) for row in rows], total, unacknowledged


def count_unacknowledged(db: Session, *, user_id: int, is_admin: bool) -> int:
    """Count the alerts a user can see and has not acknowledged."""
    statement, mine = _with_acknowledgement(user_id)
    return db.scalar(
        select(func.count()).select_from(
            statement.where(
                *_visible_to(is_admin), mine.acknowledged_at.is_(None)
            ).subquery()
        )
    )


def acknowledge(
    db: Session, alert_id: int, *, user_id: int, is_admin: bool
) -> AlertRow | None:
    """Record that a user has seen an alert, without committing.

    Acknowledging twice keeps the first time.

    Returns:
        The (alert, incident, acknowledged_at) row, or None if the alert does
        not exist or the user cannot see it.
    """
    visible = db.scalar(
        select(Alert.id).where(Alert.id == alert_id, *_visible_to(is_admin))
    )
    if visible is None:
        return None
    db.execute(
        insert(AlertAcknowledgement)
        .values(alert_id=alert_id, user_id=user_id)
        .on_conflict_do_nothing()
    )
    statement, _ = _with_acknowledgement(user_id)
    return tuple(db.execute(statement.where(Alert.id == alert_id)).one())


def latest_alert_id(db: Session) -> int:
    """Return the newest alert's ID, or 0 if there are none."""
    return db.scalar(select(func.coalesce(func.max(Alert.id), 0)))


def alerts_after(
    db: Session, after_id: int, *, user_id: int, is_admin: bool, limit: int = 50
) -> list[AlertRow]:
    """Read alerts newer than after_id that a user can see, oldest first."""
    statement, _ = _with_acknowledgement(user_id)
    rows = db.execute(
        statement.where(Alert.id > after_id, *_visible_to(is_admin))
        .order_by(Alert.id)
        .limit(limit)
    ).all()
    return [tuple(row) for row in rows]


def claim_alerts_to_notify(
    db: Session, *, limit: int = 20
) -> list[tuple[Alert, Incident]]:
    """Mark waiting alerts as notified and return them, without committing.

    Rows are locked with SKIP LOCKED, so two dispatchers never claim the
    same alert. Marking before sending means a crash can miss a popup but
    never sends one twice.
    """
    rows = db.execute(
        select(Alert, Incident)
        .join(Incident, Incident.id == Alert.incident_id)
        .where(Alert.notified_at.is_(None))
        .order_by(Alert.id)
        .limit(limit)
        .with_for_update(of=Alert, skip_locked=True)
    ).all()
    if rows:
        db.execute(
            update(Alert)
            .where(Alert.id.in_([alert.id for alert, _ in rows]))
            .values(notified_at=func.now())
        )
    return [tuple(row) for row in rows]
