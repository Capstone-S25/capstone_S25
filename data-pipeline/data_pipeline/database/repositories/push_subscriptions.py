from collections.abc import Iterable

from sqlalchemy import delete, select
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.orm import Session

from data_pipeline.database.models import AlertAudience, PushSubscription


def subscribe(
    db: Session,
    *,
    endpoint: str,
    p256dh: str,
    auth: str,
    user_id: int,
    is_admin: bool,
) -> PushSubscription:
    """Save a browser's push subscription without committing.

    A browser keeps its endpoint, so subscribing again (or as another user
    on the same PC) updates the existing row.
    """
    values = dict(p256dh=p256dh, auth=auth, user_id=user_id, is_admin=is_admin)
    statement = (
        insert(PushSubscription)
        .values(endpoint=endpoint, **values)
        .on_conflict_do_update(index_elements=[PushSubscription.endpoint], set_=values)
        .returning(PushSubscription)
    )
    return db.scalars(statement, execution_options={"populate_existing": True}).one()


def unsubscribe(db: Session, endpoint: str) -> bool:
    """Delete a browser's push subscription without committing.

    Returns:
        True if there was one.
    """
    result = db.execute(
        delete(PushSubscription).where(PushSubscription.endpoint == endpoint)
    )
    return result.rowcount > 0


def subscriptions_for(db: Session, audience: AlertAudience) -> list[PushSubscription]:
    """Read the subscriptions that should get an alert for this audience."""
    statement = select(PushSubscription).order_by(PushSubscription.id)
    if audience == AlertAudience.ADMINS:
        statement = statement.where(PushSubscription.is_admin)
    return list(db.scalars(statement))


def remove_endpoints(db: Session, endpoints: Iterable[str]) -> None:
    """Delete subscriptions the push service says no longer exist."""
    endpoints = list(endpoints)
    if endpoints:
        db.execute(
            delete(PushSubscription).where(PushSubscription.endpoint.in_(endpoints))
        )
