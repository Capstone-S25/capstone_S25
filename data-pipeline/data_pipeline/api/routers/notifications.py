from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Request, Response, status
from sqlalchemy.orm import Session

from data_pipeline.api.auth import CurrentUser, get_current_user
from data_pipeline.api.database import get_db
from data_pipeline.api.schemas.alerts import (
    PushSubscribe,
    PushSubscriptionOut,
    PushUnsubscribe,
    VapidKey,
)
from data_pipeline.database.repositories import push_subscriptions as repository
from data_pipeline.notifications.config import NotificationSettings

router = APIRouter(
    prefix="/api/v1/notifications",
    tags=["notifications"],
    dependencies=[Depends(get_current_user)],
)

DbSession = Annotated[Session, Depends(get_db)]
User = Annotated[CurrentUser, Depends(get_current_user)]


def _settings(request: Request) -> NotificationSettings:
    return request.app.state.notification_settings


@router.get("/vapid-public-key", response_model=VapidKey)
def get_vapid_public_key(request: Request) -> VapidKey:
    """The key a browser needs to turn on desktop popups.

    Not on the API List: #33 needs it, since the browser must have this key
    before it can create the subscription #33 saves. 503 when this server
    has no VAPID keys, so popups are off.
    """
    settings = _settings(request)
    if not settings.push_enabled:
        raise HTTPException(
            status.HTTP_503_SERVICE_UNAVAILABLE,
            "Desktop popups are not set up on this server",
        )
    return VapidKey(public_key=settings.vapid_public_key)


@router.post("/subscribe", response_model=PushSubscriptionOut)
def subscribe(db: DbSession, user: User, body: PushSubscribe) -> PushSubscriptionOut:
    """Turn on desktop popups for this PC's browser (#33).

    Send the browser's PushSubscription.toJSON(). Subscribing again updates
    the saved one. Everyone gets critical incident popups; admins also get
    escalations.
    """
    subscription = repository.subscribe(
        db,
        endpoint=body.endpoint,
        p256dh=body.keys.p256dh,
        auth=body.keys.auth,
        user_id=user.id,
        is_admin=user.is_admin,
    )
    return PushSubscriptionOut.model_validate(subscription)


@router.delete("/subscribe", status_code=status.HTTP_204_NO_CONTENT)
def unsubscribe(db: DbSession, body: PushUnsubscribe) -> Response:
    """Turn off desktop popups for this PC's browser (#34).

    Succeeds even if popups were already off.
    """
    repository.unsubscribe(db, body.endpoint)
    return Response(status_code=status.HTTP_204_NO_CONTENT)
