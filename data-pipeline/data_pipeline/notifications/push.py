"""Desktop popups through the browsers' push services (web push)."""

import json
import logging
from dataclasses import dataclass
from enum import Enum

from pywebpush import WebPushException, webpush

from data_pipeline.notifications.config import NotificationSettings

logger = logging.getLogger(__name__)


class PushResult(Enum):
    SENT = "sent"
    # The browser unsubscribed or the subscription expired; delete it.
    GONE = "gone"
    FAILED = "failed"


@dataclass(frozen=True)
class PushTarget:
    """A browser to send to; a plain copy of a PushSubscription row."""

    id: int
    endpoint: str
    p256dh: str
    auth: str


def send_push(
    settings: NotificationSettings, subscription: PushTarget, payload: dict
) -> PushResult:
    """Send one popup to one browser. Never raises."""
    try:
        webpush(
            subscription_info={
                "endpoint": subscription.endpoint,
                "keys": {"p256dh": subscription.p256dh, "auth": subscription.auth},
            },
            data=json.dumps(payload),
            vapid_private_key=settings.vapid_private_key,
            vapid_claims={"sub": settings.vapid_subject},
            ttl=3600,
            timeout=10,
        )
    except WebPushException as error:
        status = getattr(error.response, "status_code", None)
        if status in (404, 410):
            return PushResult.GONE
        logger.warning("Push to subscription %s failed: %s", subscription.id, error)
        return PushResult.FAILED
    except Exception:
        logger.exception("Push to subscription %s failed", subscription.id)
        return PushResult.FAILED
    return PushResult.SENT
