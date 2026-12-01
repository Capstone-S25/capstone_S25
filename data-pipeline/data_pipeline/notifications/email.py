"""Sending email over SMTP, matching Person A's mailer in cayla-backend.

Amazon SES (the planned provider) has an SMTP interface, so the same code
sends through SES once SMTP_HOST and the SES SMTP credentials are set.
With no SMTP_HOST the email is written to the log instead, so nothing
breaks while developing. `npm run mail:up` starts Mailpit, a local server
that catches every email (SMTP_HOST=127.0.0.1, SMTP_PORT=1025,
SMTP_STARTTLS=false; read them at http://localhost:8025).
"""

import logging
import smtplib
import ssl
from dataclasses import dataclass, field
from email.message import EmailMessage

from data_pipeline.notifications.config import NotificationSettings

logger = logging.getLogger(__name__)


class EmailError(Exception):
    pass


@dataclass(frozen=True)
class Attachment:
    filename: str
    content: bytes
    mime_type: str = "application/pdf"


@dataclass(frozen=True)
class Email:
    subject: str
    text: str
    html: str | None = None
    attachments: list[Attachment] = field(default_factory=list)


def send_email(settings: NotificationSettings, to: str, email: Email) -> None:
    """Send one email, or log it when SMTP_HOST is not set.

    Raises:
        EmailError: The SMTP server could not be reached or refused it.
    """
    if not settings.smtp_host:
        logger.info(
            "Email not sent (SMTP_HOST is not set)\nTo: %s\nSubject: %s\n\n%s%s",
            to,
            email.subject,
            email.text,
            "".join(f"\n[attachment: {a.filename}]" for a in email.attachments),
        )
        return

    message = EmailMessage()
    message["From"] = settings.smtp_from
    message["To"] = to
    message["Subject"] = email.subject
    message.set_content(email.text)
    if email.html:
        message.add_alternative(email.html, subtype="html")
    for attachment in email.attachments:
        maintype, subtype = attachment.mime_type.split("/", 1)
        message.add_attachment(
            attachment.content,
            maintype=maintype,
            subtype=subtype,
            filename=attachment.filename,
        )
    try:
        with smtplib.SMTP(settings.smtp_host, settings.smtp_port, timeout=15) as smtp:
            if settings.smtp_starttls:
                smtp.starttls(context=ssl.create_default_context())
            if settings.smtp_user:
                smtp.login(settings.smtp_user, settings.smtp_password)
            smtp.send_message(message)
    except (OSError, smtplib.SMTPException) as error:
        raise EmailError(str(error)) from error
