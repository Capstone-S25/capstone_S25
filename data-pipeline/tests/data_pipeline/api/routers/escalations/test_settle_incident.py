import pytest

from data_pipeline.database.models import ReviewOutcome


def url(incident_id):
    return f"/api/v1/incidents/{incident_id}/settle"


def open_escalation(seeded):
    return next(
        i
        for i in seeded
        if i.review
        and i.review.outcome == ReviewOutcome.ESCALATED
        and i.settlement is None
    )


def test_settles_an_escalated_incident(client, seeded, account):
    incident = open_escalation(seeded)

    response = client.post(
        url(incident.id), json={"outcome": "resolved", "notes": "Cleaned up."}
    )

    assert response.status_code == 201
    body = response.json()
    assert body["incident_id"] == incident.id
    assert body["outcome"] == "resolved"
    assert body["notes"] == "Cleaned up."
    assert body["settled_by"] == account.user_id
    assert body["updated_at"] is None


def test_settlement_shows_on_the_incident_and_moves_it_to_settled(client, seeded):
    incident = open_escalation(seeded)

    body = client.post(url(incident.id), json={"outcome": "dismissed"}).json()

    assert client.get(f"/api/v1/incidents/{incident.id}").json()["settlement"] == body
    escalations = client.get("/api/v1/escalations", params={"status": "settled"})
    assert escalations.json()["items"][0]["id"] == incident.id
    assert escalations.json()["counts"] == {"open": 2, "settled": 3}


def test_second_settlement_is_rejected(client, seeded):
    incident = next(i for i in seeded if i.settlement is not None)

    response = client.post(url(incident.id), json={"outcome": "resolved"})

    assert response.status_code == 409


@pytest.mark.parametrize("outcome", [None, "accepted", "dismissed"])
def test_only_escalated_incidents_can_be_settled(client, seeded, outcome):
    incident = next(
        i for i in seeded if (i.review.outcome if i.review else None) == outcome
    )

    response = client.post(url(incident.id), json={"outcome": "resolved"})

    assert response.status_code == 409


def test_missing_incident_returns_404(client, seeded):
    missing_id = max(i.id for i in seeded) + 1000

    response = client.post(url(missing_id), json={"outcome": "resolved"})

    assert response.status_code == 404


@pytest.mark.parametrize(
    "body",
    [{}, {"outcome": "escalated"}, {"outcome": None}, {"outcome": "resolved", "x": 1}],
)
def test_rejects_invalid_bodies(client, seeded, body):
    response = client.post(url(open_escalation(seeded).id), json=body)

    assert response.status_code == 422
