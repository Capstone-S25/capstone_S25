import pytest

from data_pipeline.api.auth import CurrentUser, Role, get_current_user
from data_pipeline.database.models import AlertKind, ReviewOutcome, Severity

URL = "/api/v1/alerts"


def member():
    return CurrentUser(id=2, name="Member", role=Role.MEMBER)


def expected_kinds(seeded, *, admin=True):
    kinds = [
        AlertKind.CRITICAL_INCIDENT for i in seeded if i.severity == Severity.CRITICAL
    ]
    if admin:
        kinds += [
            AlertKind.ESCALATION
            for i in seeded
            if i.review and i.review.outcome == ReviewOutcome.ESCALATED
        ]
    return kinds


def get(client, **params):
    response = client.get(URL, params={"page_size": 100, **params})
    assert response.status_code == 200, response.text
    return response.json()


def test_admins_see_critical_and_escalation_alerts(client, seeded):
    body = get(client)

    assert body["total"] == len(expected_kinds(seeded)) == 14
    assert sorted(i["kind"] for i in body["items"]) == sorted(expected_kinds(seeded))
    assert body["unacknowledged"] == 14


def test_members_see_only_critical_alerts(client, seeded):
    client.app.dependency_overrides[get_current_user] = member

    body = get(client)

    assert body["total"] == 9
    assert {i["kind"] for i in body["items"]} == {"critical_incident"}
    assert body["unacknowledged"] == 9


def test_item_carries_its_incident(client, seeded):
    item = get(client)["items"][0]
    incident = next(i for i in seeded if i.id == item["incident"]["id"])

    assert item["incident"]["camera_id"] == incident.camera_id
    assert item["incident"]["severity"] == incident.severity
    assert item["acknowledged_at"] is None


def test_newest_first_with_unacknowledged_on_top(client, seeded):
    items = get(client)["items"]
    oldest = items[-1]
    client.post(f"{URL}/{items[0]['id']}/acknowledge")

    items = get(client)["items"]

    assert items[-1]["acknowledged_at"] is not None
    unacknowledged = [i for i in items if i["acknowledged_at"] is None]
    times = [i["created_at"] for i in unacknowledged]
    assert times == sorted(times, reverse=True)
    assert unacknowledged[-1]["id"] == oldest["id"]


def test_acknowledge_marks_it_seen_for_you_only(client, seeded):
    alert = get(client)["items"][0]

    response = client.post(f"{URL}/{alert['id']}/acknowledge")

    assert response.status_code == 200
    assert response.json()["acknowledged_at"] is not None
    assert get(client)["unacknowledged"] == 13
    if alert["kind"] == "critical_incident":
        client.app.dependency_overrides[get_current_user] = member
        assert get(client)["unacknowledged"] == 9


def test_acknowledging_twice_keeps_the_first_time(client, seeded):
    alert_id = get(client)["items"][0]["id"]

    first = client.post(f"{URL}/{alert_id}/acknowledge").json()["acknowledged_at"]
    second = client.post(f"{URL}/{alert_id}/acknowledge").json()["acknowledged_at"]

    assert first == second


def test_unacknowledged_filter(client, seeded):
    alert_id = get(client)["items"][0]["id"]
    client.post(f"{URL}/{alert_id}/acknowledge")

    body = get(client, unacknowledged=True)

    assert body["total"] == 13
    assert alert_id not in [i["id"] for i in body["items"]]


def test_members_cannot_acknowledge_admin_alerts(client, seeded):
    escalation = next(i for i in get(client)["items"] if i["kind"] == "escalation")
    client.app.dependency_overrides[get_current_user] = member

    response = client.post(f"{URL}/{escalation['id']}/acknowledge")

    assert response.status_code == 404


def test_missing_alert_returns_404(client, seeded):
    assert client.post(f"{URL}/999999/acknowledge").status_code == 404


def test_escalating_a_review_raises_one_admin_alert(client, seeded):
    incident = next(i for i in seeded if i.review is None)
    review = client.post(
        f"/api/v1/incidents/{incident.id}/review", json={"outcome": "escalated"}
    ).json()
    client.patch(f"/api/v1/reviews/{review['id']}", json={"outcome": "accepted"})
    client.patch(f"/api/v1/reviews/{review['id']}", json={"outcome": "escalated"})

    alerts = [
        i
        for i in get(client)["items"]
        if i["incident"]["id"] == incident.id and i["kind"] == "escalation"
    ]

    assert len(alerts) == 1
    assert alerts[0]["acknowledged_at"] is None


@pytest.mark.parametrize("outcome", ["accepted", "dismissed"])
def test_other_outcomes_raise_no_alert(client, seeded, outcome):
    incident = next(i for i in seeded if i.review is None and i.severity != "critical")

    client.post(f"/api/v1/incidents/{incident.id}/review", json={"outcome": outcome})

    assert incident.id not in [i["incident"]["id"] for i in get(client)["items"]]
