"""Who gets emails, until Person A's users table is reachable from here.

TODO(Person A): Replace list_recipients with a query on the users table
(active users with an email; admins only when admins_only). Everything that
sends email calls list_recipients and nothing else, so that is the swap.

Until then the list is a JSON file named by NOTIFY_RECIPIENTS_FILE:

    [
      {"name": "Sam Lee", "email": "sam@example.com", "role": "admin",
       "staff_id": "S0001", "date_of_birth": "1990-01-01"}
    ]

staff_id and date_of_birth lock each admin's weekly report PDF. Without the
file nobody is emailed, and the dispatcher logs that it skipped sending.
"""

import json
import logging
from dataclasses import dataclass
from datetime import date
from pathlib import Path

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class Recipient:
    name: str
    email: str
    is_admin: bool
    staff_id: str | None = None
    date_of_birth: date | None = None


def list_recipients(path: Path | None, *, admins_only: bool) -> list[Recipient]:
    """Read email recipients, optionally admins only. Empty if not set up."""
    if path is None:
        return []
    try:
        entries = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        logger.exception("Could not read recipients from %s", path)
        return []
    recipients = []
    for entry in entries:
        recipient = Recipient(
            name=entry["name"],
            email=entry["email"],
            is_admin=entry.get("role") == "admin",
            staff_id=entry.get("staff_id"),
            date_of_birth=(
                date.fromisoformat(entry["date_of_birth"])
                if entry.get("date_of_birth")
                else None
            ),
        )
        if recipient.is_admin or not admins_only:
            recipients.append(recipient)
    return recipients
