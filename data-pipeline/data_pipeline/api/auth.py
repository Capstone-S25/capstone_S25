"""Temporary login used until Person A's real login and role check exist.

TODO(Person A): Replace this module's get_current_user with the real login
and role check. Every route imports get_current_user from here and nowhere
else, so the swap is one line: import the real dependency in place of the
fake one below (keeping the name get_current_user).
"""

import os
from dataclasses import dataclass
from datetime import date
from enum import StrEnum
from typing import Annotated

from fastapi import Depends, HTTPException, status


class Role(StrEnum):
    ADMIN = "admin"
    MEMBER = "member"


@dataclass(frozen=True)
class CurrentUser:
    """The logged-in user.

    Attributes:
        id: User primary key, stored as reviewer_id, settled_by and updated_by.
        name: Display name.
        role: Role.ADMIN or Role.MEMBER.
        staff_id: Staff ID, half of the password on downloaded report PDFs.
        date_of_birth: The other half of that password.
    """

    id: int
    name: str
    role: Role
    staff_id: str | None = None
    date_of_birth: date | None = None

    @property
    def is_admin(self) -> bool:
        return self.role == Role.ADMIN


def get_current_user() -> CurrentUser:
    """Return a hard-coded user for development.

    TODO(Person A): Replace with the real login and role check.

    The role comes from DEV_USER_ROLE ("admin" or "member"), defaulting to
    admin, so member-only behaviour can be tried without a login. The staff
    ID and date of birth come from DEV_USER_STAFF_ID and DEV_USER_DOB
    (YYYY-MM-DD), defaulting to S0001 and 1990-01-01.
    """
    role = os.environ.get("DEV_USER_ROLE", Role.ADMIN)
    if role not in Role:
        raise RuntimeError(f"DEV_USER_ROLE must be admin or member, not {role!r}")
    return CurrentUser(
        id=1,
        name="Dev User",
        role=Role(role),
        staff_id=os.environ.get("DEV_USER_STAFF_ID", "S0001"),
        date_of_birth=date.fromisoformat(os.environ.get("DEV_USER_DOB", "1990-01-01")),
    )


def require_admin(
    user: Annotated[CurrentUser, Depends(get_current_user)],
) -> CurrentUser:
    """Return the logged-in user, or reject with 403 unless they are an admin.

    Builds on get_current_user, so it keeps working after Person A's swap.
    """
    if user.role != Role.ADMIN:
        raise HTTPException(status.HTTP_403_FORBIDDEN, "Admins only")
    return user
