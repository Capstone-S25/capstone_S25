import io
from contextlib import contextmanager
from datetime import UTC, date, datetime

import pytest
from pypdf import PdfReader
from sqlalchemy import select

from data_pipeline.database.models import (
    Alert,
    AlertKind,
    PushSubscription,
    Report,
    ReportKind,
    User,
)
from data_pipeline.database.repositories.alerts import raise_alert
from data_pipeline.notifications.config import NotificationSettings
from data_pipeline.notifications.jobs import (
    dispatch_alerts,
    make_scheduled_reports,
    scheduled_periods,
)
from data_pipeline.notifications.push import PushResult
from scripts.seed_test_data import seed_test_data

NOW = datetime(2026, 11, 1, 12, 0, tzinfo=UTC)


@pytest.fixture
def scope(postgres_session):
    @contextmanager
    def scope():
        yield postgres_session
        postgres_session.flush()

    return scope


@pytest.fixture
def recipients(postgres_session):
    """An admin with a staff ID and date of birth, a staff member, and an
    inactive admin who must get nothing."""
    postgres_session.add_all(
        [
            User(
                name="Ada Admin",
                email="ada@example.com",
                role="admin",
                staff_id="S0009",
                date_of_birth=date(1985, 3, 4),
            ),
            User(name="Max Staff", email="max@example.com", role="staff"),
            User(
                name="Old Admin",
                email="old@example.com",
                role="admin",
                is_active=False,
            ),
        ]
    )
    postgres_session.flush()


@pytest.fixture
def settings(recipients):
    return NotificationSettings(vapid_public_key="pub", vapid_private_key="priv")


class Outbox:
    """Records what would have been sent."""

    def __init__(self, push_result=PushResult.SENT):
        self.pushes = []
        self.emails = []
        self.push_result = push_result

    def push(self, settings, target, payload):
        self.pushes.append((target.endpoint, payload))
        return self.push_result

    def email(self, settings, to, email):
        self.emails.append((to, email))


def subscribe(db, endpoint, *, is_admin):
    db.add(
        PushSubscription(
            endpoint=endpoint, p256dh="k", auth="a", user_id=1, is_admin=is_admin
        )
    )
    db.flush()


@pytest.fixture
def incidents(postgres_session):
    return seed_test_data(postgres_session, now=NOW)


def test_critical_alert_reaches_everyone(scope, postgres_session, incidents, settings):
    subscribe(postgres_session, "https://push/admin", is_admin=True)
    subscribe(postgres_session, "https://push/member", is_admin=False)
    incident = next(i for i in incidents if i.severity != "critical")
    alert = raise_alert(postgres_session, incident.id, AlertKind.CRITICAL_INCIDENT)
    outbox = Outbox()

    sent = dispatch_alerts(
        scope, settings, send_push=outbox.push, send_email=outbox.email
    )

    assert sent == 1
    assert {endpoint for endpoint, _ in outbox.pushes} == {
        "https://push/admin",
        "https://push/member",
    }
    payload = outbox.pushes[0][1]
    assert payload["title"] == f"Critical incident #{incident.id:03d}"
    assert payload["url"] == f"http://localhost:5173/incidents/{incident.id}"
    assert {to for to, _ in outbox.emails} == {"ada@example.com", "max@example.com"}
    postgres_session.refresh(alert)
    assert alert.notified_at is not None


def test_escalation_reaches_admins_only(scope, postgres_session, incidents, settings):
    subscribe(postgres_session, "https://push/admin", is_admin=True)
    subscribe(postgres_session, "https://push/member", is_admin=False)
    incident = next(i for i in incidents if i.review is None)
    raise_alert(postgres_session, incident.id, AlertKind.ESCALATION)
    outbox = Outbox()

    dispatch_alerts(scope, settings, send_push=outbox.push, send_email=outbox.email)

    assert [endpoint for endpoint, _ in outbox.pushes] == ["https://push/admin"]
    assert [to for to, _ in outbox.emails] == ["ada@example.com"]


def test_each_alert_is_sent_once(scope, postgres_session, incidents, settings):
    raise_alert(postgres_session, incidents[0].id, AlertKind.ESCALATION)
    outbox = Outbox()

    first = dispatch_alerts(
        scope, settings, send_push=outbox.push, send_email=outbox.email
    )
    second = dispatch_alerts(
        scope, settings, send_push=outbox.push, send_email=outbox.email
    )

    # Seeded alerts are already marked sent, so only the new one goes out.
    assert (first, second) == (1, 0)


def test_gone_subscriptions_are_removed(scope, postgres_session, incidents, settings):
    subscribe(postgres_session, "https://push/expired", is_admin=True)
    raise_alert(postgres_session, incidents[0].id, AlertKind.ESCALATION)

    dispatch_alerts(
        scope,
        settings,
        send_push=Outbox(PushResult.GONE).push,
        send_email=Outbox().email,
    )

    assert list(postgres_session.scalars(select(PushSubscription))) == []


def test_no_popups_without_vapid_keys(scope, postgres_session, incidents, recipients):
    subscribe(postgres_session, "https://push/admin", is_admin=True)
    raise_alert(postgres_session, incidents[0].id, AlertKind.ESCALATION)
    outbox = Outbox()

    dispatch_alerts(
        scope,
        NotificationSettings(),
        send_push=outbox.push,
        send_email=outbox.email,
    )

    assert outbox.pushes == []
    assert len(outbox.emails) == 1


def test_seeded_alerts_are_not_resent(scope, postgres_session, incidents, settings):
    assert postgres_session.scalars(select(Alert)).first() is not None
    outbox = Outbox()

    assert (
        dispatch_alerts(scope, settings, send_push=outbox.push, send_email=outbox.email)
        == 0
    )


def test_scheduled_periods():
    # Wednesday 4 Nov 2026: yesterday, and Mon 26 Oct - Sun 1 Nov.
    assert scheduled_periods(date(2026, 11, 4)) == [
        (ReportKind.DAILY, date(2026, 11, 3), date(2026, 11, 3)),
        (ReportKind.WEEKLY, date(2026, 10, 26), date(2026, 11, 1)),
    ]
    # On a Monday the week just finished is the one reported.
    assert scheduled_periods(date(2026, 11, 2))[1] == (
        ReportKind.WEEKLY,
        date(2026, 10, 26),
        date(2026, 11, 1),
    )


def test_makes_daily_and_weekly_reports_once(
    scope, postgres_session, incidents, settings
):
    outbox = Outbox()

    made = make_scheduled_reports(
        scope, settings, today=date(2026, 11, 2), send_email=outbox.email
    )
    again = make_scheduled_reports(
        scope, settings, today=date(2026, 11, 2), send_email=outbox.email
    )

    assert len(made) == 2
    assert again == []
    kinds = {r.kind for r in postgres_session.scalars(select(Report))}
    assert kinds == {ReportKind.DAILY, ReportKind.WEEKLY}


def test_weekly_report_emails_admins_their_locked_copy(
    scope, postgres_session, incidents, settings
):
    outbox = Outbox()

    make_scheduled_reports(
        scope, settings, today=date(2026, 11, 2), send_email=outbox.email
    )

    [(to, email)] = outbox.emails
    assert to == "ada@example.com"
    assert email.subject == "Weekly report: 26 Oct to 01 Nov 2026"
    [attachment] = email.attachments
    reader = PdfReader(io.BytesIO(attachment.content))
    assert reader.decrypt("S000904031985")
    assert "Prepared for Ada Admin" in reader.pages[0].extract_text()
