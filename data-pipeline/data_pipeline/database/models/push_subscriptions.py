from datetime import datetime

from sqlalchemy import Boolean, DateTime, String, Text, func
from sqlalchemy.orm import Mapped, mapped_column

from data_pipeline.database.base import Base


class PushSubscription(Base):
    """A browser on one PC that gets desktop popups (web push).

    Attributes:
        id: Auto-generated primary key.
        endpoint: Push service URL the browser gave; unique per browser.
        p256dh: Browser's public key for encrypting messages.
        auth: Browser's authentication secret.
        user_id: User who turned popups on. Not a foreign key until the users
            table exists.
        is_admin: Whether that user was an admin when subscribing, so
            admin-only alerts reach only admins.
            TODO(Person A): Read the role from the users table instead.
        created_at: Timezone-aware time, set by the database.
    """

    __tablename__ = "push_subscriptions"

    id: Mapped[int] = mapped_column(primary_key=True)
    endpoint: Mapped[str] = mapped_column(Text, unique=True)
    p256dh: Mapped[str] = mapped_column(String(256))
    auth: Mapped[str] = mapped_column(String(256))
    user_id: Mapped[int]
    is_admin: Mapped[bool] = mapped_column(Boolean)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now()
    )
