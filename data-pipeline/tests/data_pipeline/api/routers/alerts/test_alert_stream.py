import json

from data_pipeline.api.auth import CurrentUser, Role, get_current_user
from data_pipeline.database.models import AlertKind
from data_pipeline.database.repositories.alerts import raise_alert

URL = "/api/v1/alerts/stream"


def read_events(client, **kwargs):
    """Read the (short, in tests) stream to its end and parse its events."""
    with client.stream("GET", URL, **kwargs) as response:
        assert response.status_code == 200
        assert response.headers["content-type"].startswith("text/event-stream")
        text = "".join(response.iter_text())
    events = []
    for block in text.split("\n\n"):
        fields = dict(
            line.split(": ", 1) for line in block.splitlines() if ": " in line
        )
        if fields.get("event") == "alert":
            events.append((int(fields["id"]), json.loads(fields["data"])))
    return text, events


def new_alert(postgres_session, seeded, kind=AlertKind.CRITICAL_INCIDENT):
    incident = next(i for i in seeded if i.severity != "critical" and i.review is None)
    alert = raise_alert(postgres_session, incident.id, kind)
    postgres_session.flush()
    return alert


def test_starts_with_a_retry_hint_and_sends_no_old_alerts(client, seeded):
    text, events = read_events(client)

    assert text.startswith("retry: 3000\n")
    assert events == []


def test_sends_alerts_raised_while_connected(client, seeded, postgres_session):
    alert = new_alert(postgres_session, seeded)

    # The stream starts after the newest alert, so ask from just before it.
    _, events = read_events(client, params={"after": alert.id - 1})

    assert [event_id for event_id, _ in events] == [alert.id]
    data = events[0][1]
    assert data["kind"] == "critical_incident"
    assert data["incident"]["id"] == alert.incident_id


def test_resumes_after_last_event_id(client, seeded):
    first_ids = sorted(
        i["id"] for i in client.get("/api/v1/alerts?page_size=100").json()["items"]
    )

    _, events = read_events(client, headers={"Last-Event-ID": str(first_ids[-3])})

    assert [event_id for event_id, _ in events] == first_ids[-2:]


def test_members_are_not_sent_admin_alerts(client, seeded, postgres_session):
    alert = new_alert(postgres_session, seeded, AlertKind.ESCALATION)
    client.app.dependency_overrides[get_current_user] = lambda: CurrentUser(
        id=2, name="Member", role=Role.MEMBER
    )

    _, events = read_events(client, params={"after": alert.id - 1})

    assert events == []
