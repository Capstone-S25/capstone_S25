"""Who gets alert and report emails: active staff accounts in the users table."""

from dataclasses import dataclass
from datetime import date

from sqlalchemy import select
from sqlalchemy.orm import Session

from data_pipeline.database.models import User


@dataclass(frozen=True)
class Recipient:
    """A plain copy of a user, usable after the session ends.

    staff_id and date_of_birth lock their copy of the weekly report PDF.
    """

    name: str
    email: str
    is_admin: bool
    staff_id: str | None = None
    date_of_birth: date | None = None


def list_recipients(db: Session, *, admins_only: bool) -> list[Recipient]:
    """Active users with an email address, optionally admins only."""
    statement = (
        select(User).where(User.is_active, User.email != "").order_by(User.user_id)
    )
    if admins_only:
        statement = statement.where(User.role == "admin")
    return [
        Recipient(
            name=user.name,
            email=user.email,
            is_admin=user.role == "admin",
            staff_id=user.staff_id,
            date_of_birth=user.date_of_birth,
        )
        for user in db.scalars(statement)
    ]
