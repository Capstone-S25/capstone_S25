"""Work the API does in the background: sending alerts and making reports.

BackgroundJobs runs both on a thread beside the API (see api/app.py). Each
pass is safe to run on several API workers at once: alerts are claimed
with SKIP LOCKED, and each daily or weekly period gets one report.
"""

import logging
import threading
from collections.abc import Callable
from datetime import UTC, date, datetime, timedelta

from data_pipeline.api.database import SessionScope
from data_pipeline.database.models import (
    Alert,
    AlertAudience,
    AlertKind,
    Incident,
    Report,
    ReportKind,
)
from data_pipeline.database.repositories import alerts as alert_repository
from data_pipeline.database.repositories import push_subscriptions
from data_pipeline.database.repositories import reports as report_repository
from data_pipeline.notifications import email as email_module
from data_pipeline.notifications import push as push_module
from data_pipeline.notifications.config import NotificationSettings
from data_pipeline.notifications.directory import Recipient, list_recipients
from data_pipeline.reports.pdf import (
    TITLES,
    describe_period,
    report_password,
    report_pdf,
)

logger = logging.getLogger(__name__)

SendPush = Callable[..., push_module.PushResult]
SendEmail = Callable[[NotificationSettings, str, email_module.Email], None]


def _label(name: str) -> str:
    return name.replace("_", " ")


def alert_message(
    alert: Alert, incident: Incident, settings: NotificationSettings
) -> tuple[str, str, str]:
    """Return an alert's (title, body, link) for popups and emails."""
    what = f"{_label(incident.event_type).capitalize()} at {incident.camera_id}"
    clip = f"#{incident.id:03d}"
    if alert.kind == AlertKind.CRITICAL_INCIDENT:
        title = f"Critical incident {clip}"
        body = f"{what}, {incident.first_anomaly_at:%H:%M} UTC. Review it now."
    else:
        title = f"Escalated to admins {clip}"
        body = f"{what} ({incident.severity}) was escalated and needs settling."
    return title, body, settings.incident_url(incident.id)


def dispatch_alerts(
    scope: SessionScope,
    settings: NotificationSettings,
    *,
    send_push: SendPush = push_module.send_push,
    send_email: SendEmail = email_module.send_email,
) -> int:
    """Send waiting alerts as desktop popups and emails (Notifications sheet).

    Critical incidents go to everyone; escalations to admins only.

    Returns:
        Number of alerts sent.
    """
    with scope() as db:
        claimed = alert_repository.claim_alerts_to_notify(db)
        messages = [
            (alert.audience, alert.id, *alert_message(alert, incident, settings))
            for alert, incident in claimed
        ]
        # Plain copies, usable after the transaction ends.
        subscriptions = {
            audience: [
                push_module.PushTarget(s.id, s.endpoint, s.p256dh, s.auth)
                for s in push_subscriptions.subscriptions_for(db, audience)
            ]
            for audience in {m[0] for m in messages}
        }
        recipients_for = {
            audience: list_recipients(db, admins_only=audience == AlertAudience.ADMINS)
            for audience in subscriptions
        }

    gone: set[str] = set()
    for audience, alert_id, title, body, link in messages:
        if settings.push_enabled:
            payload = {
                "title": title,
                "body": body,
                "url": link,
                "tag": f"alert-{alert_id}",
            }
            for sub in subscriptions[audience]:
                if sub.endpoint in gone:
                    continue
                if send_push(settings, sub, payload) == push_module.PushResult.GONE:
                    gone.add(sub.endpoint)
        recipients = recipients_for[audience]
        if not recipients:
            logger.info("Alert %s: no email recipients set up", alert_id)
        for recipient in recipients:
            try:
                send_email(
                    settings,
                    recipient.email,
                    email_module.Email(
                        subject=title,
                        text=f"Hi {recipient.name},\n\n{body}\n\nOpen it: {link}\n",
                    ),
                )
            except email_module.EmailError:
                logger.exception(
                    "Alert %s: email to %s failed", alert_id, recipient.email
                )

    if gone:
        with scope() as db:
            push_subscriptions.remove_endpoints(db, gone)
    return len(messages)


def scheduled_periods(today: date) -> list[tuple[ReportKind, date, date]]:
    """The daily and weekly periods that should have a report by today.

    Daily: yesterday. Weekly: the last full Monday-to-Sunday week.
    """
    yesterday = today - timedelta(days=1)
    last_sunday = today - timedelta(days=today.weekday() + 1)
    return [
        (ReportKind.DAILY, yesterday, yesterday),
        (ReportKind.WEEKLY, last_sunday - timedelta(days=6), last_sunday),
    ]


def _weekly_email(
    report: Report, recipient: Recipient, settings: NotificationSettings
) -> email_module.Email:
    period = describe_period(report.period_start, report.period_end)
    summary = report.summary
    outcomes = summary["outcomes"]
    text = (
        f"Hi {recipient.name},\n\n"
        f"The weekly report for {period} is ready.\n\n"
        f"Incidents flagged: {summary['incidents']}\n"
        f"Real: {outcomes['accepted'] + outcomes['escalated']}, "
        f"false alarms: {outcomes['dismissed']}, waiting: {outcomes['pending']}\n"
        f"Escalations still open: {summary['escalations']['open']}\n\n"
    )
    attachments = []
    if recipient.staff_id and recipient.date_of_birth:
        text += (
            "Your copy is attached. To open it, enter your staff ID followed by "
            "your date of birth as DDMMYYYY.\n"
        )
        attachments.append(
            email_module.Attachment(
                filename=f"weekly-report-{report.period_start:%Y%m%d}.pdf",
                content=report_pdf(
                    kind=report.kind,
                    period_start=report.period_start,
                    period_end=report.period_end,
                    summary=summary,
                    created_at=report.created_at,
                    reader=recipient.name,
                    password=report_password(
                        recipient.staff_id, recipient.date_of_birth
                    ),
                    incident_url=settings.incident_url,
                ),
            )
        )
    text += f"\nView it on the dashboard: {settings.dashboard_url}/admin/workload?report={report.id}\n"
    return email_module.Email(
        subject=f"{TITLES[report.kind]}: {period}", text=text, attachments=attachments
    )


def make_scheduled_reports(
    scope: SessionScope,
    settings: NotificationSettings,
    *,
    today: date | None = None,
    send_email: SendEmail = email_module.send_email,
) -> list[int]:
    """Make any missing daily or weekly report, emailing admins new weekly ones.

    Returns:
        IDs of the reports made.
    """
    today = today or datetime.now(UTC).date()
    made: list[Report] = []
    with scope() as db:
        admins = list_recipients(db, admins_only=True)
        for kind, start, end in scheduled_periods(today):
            report = report_repository.create_report(db, kind, start, end)
            if report is not None:
                db.flush()
                db.refresh(report)
                db.expunge(report)
                made.append(report)

    for report in made:
        logger.info(
            "Made %s report %s for %s to %s",
            report.kind,
            report.id,
            report.period_start,
            report.period_end,
        )
        if report.kind != ReportKind.WEEKLY:
            continue
        for recipient in admins:
            try:
                send_email(
                    settings,
                    recipient.email,
                    _weekly_email(report, recipient, settings),
                )
            except email_module.EmailError:
                logger.exception(
                    "Weekly report %s: email to %s failed", report.id, recipient.email
                )
    return [report.id for report in made]


class BackgroundJobs:
    """Run dispatch_alerts and make_scheduled_reports on a daemon thread."""

    def __init__(
        self,
        scope: SessionScope,
        settings: NotificationSettings,
        *,
        alert_seconds: float = 3.0,
        report_seconds: float = 600.0,
    ) -> None:
        self.scope = scope
        self.settings = settings
        self.alert_seconds = alert_seconds
        self.report_seconds = report_seconds
        self._stop = threading.Event()
        self._thread = threading.Thread(
            target=self._run, name="background-jobs", daemon=True
        )

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        self._thread.join(timeout=30)

    def _run(self) -> None:
        next_reports = 0.0
        clock = 0.0
        while not self._stop.is_set():
            try:
                dispatch_alerts(self.scope, self.settings)
            except Exception:
                logger.exception("Sending alerts failed")
            if clock >= next_reports:
                try:
                    make_scheduled_reports(self.scope, self.settings)
                except Exception:
                    logger.exception("Making scheduled reports failed")
                next_reports = clock + self.report_seconds
            self._stop.wait(self.alert_seconds)
            clock += self.alert_seconds
