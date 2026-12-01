"""Settings for popups, emails and reports, read from the environment.

See .env.example. Every setting is optional: without SMTP_HOST emails are
written to the log, and without VAPID keys desktop popups are off.
"""

import os
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class NotificationSettings:
    """Attributes:
    dashboard_url: Where the dashboard runs; links in emails and popups.
    smtp_host: SMTP server; empty to write emails to the log instead.
        Amazon SES has an SMTP interface, so this also sends through SES.
    smtp_port, smtp_user, smtp_password, smtp_starttls: SMTP connection.
    smtp_from: From address.
    vapid_public_key, vapid_private_key: Web push keys
        (scripts/generate_vapid_keys.py makes a pair).
    vapid_subject: Contact the push services can reach, "mailto:...".
    recipients_file: JSON list of who gets emails; see directory.py.
    """

    dashboard_url: str = "http://localhost:5173"
    smtp_host: str = ""
    smtp_port: int = 587
    smtp_user: str = ""
    smtp_password: str = ""
    smtp_starttls: bool = True
    smtp_from: str = "InSight <no-reply@insight.local>"
    vapid_public_key: str = ""
    vapid_private_key: str = ""
    vapid_subject: str = "mailto:admin@insight.local"
    recipients_file: Path | None = None

    @property
    def push_enabled(self) -> bool:
        return bool(self.vapid_public_key and self.vapid_private_key)

    @classmethod
    def from_env(cls) -> "NotificationSettings":
        env = os.environ.get
        recipients = env("NOTIFY_RECIPIENTS_FILE")
        return cls(
            dashboard_url=env("DASHBOARD_URL", cls.dashboard_url).rstrip("/"),
            smtp_host=env("SMTP_HOST", ""),
            smtp_port=int(env("SMTP_PORT", str(cls.smtp_port))),
            smtp_user=env("SMTP_USER", ""),
            smtp_password=env("SMTP_PASSWORD", ""),
            smtp_starttls=env("SMTP_STARTTLS", "true").lower() == "true",
            smtp_from=env("SMTP_FROM", cls.smtp_from),
            vapid_public_key=env("VAPID_PUBLIC_KEY", ""),
            vapid_private_key=env("VAPID_PRIVATE_KEY", ""),
            vapid_subject=env("VAPID_SUBJECT", cls.vapid_subject),
            recipients_file=Path(recipients) if recipients else None,
        )

    def incident_url(self, incident_id: int) -> str:
        """Dashboard page for one incident; report and email links open it."""
        return f"{self.dashboard_url}/incidents/{incident_id}"
