import pytest


def url(settlement_id):
    return f"/api/v1/settlements/{settlement_id}"


def a_settlement(seeded):
    return next(i.settlement for i in seeded if i.settlement is not None)


def test_changes_only_the_fields_sent(client, seeded):
    settlement = a_settlement(seeded)
    outcome = settlement.outcome

    response = client.patch(url(settlement.id), json={"notes": "Follow-up done."})

    assert response.status_code == 200
    body = response.json()
    assert body["notes"] == "Follow-up done."
    assert body["outcome"] == outcome
    assert body["settled_by"] == settlement.settled_by


def test_records_who_edited_and_when(client, seeded, account):
    settlement = a_settlement(seeded)
    new_outcome = "dismissed" if settlement.outcome == "resolved" else "resolved"

    body = client.patch(url(settlement.id), json={"outcome": new_outcome}).json()

    assert body["outcome"] == new_outcome
    assert body["updated_by"] == account.user_id
    assert body["updated_at"] is not None
    assert (
        client.get(f"/api/v1/incidents/{settlement.incident_id}").json()["settlement"]
        == body
    )


def test_null_clears_notes(client, seeded):
    body = client.patch(url(a_settlement(seeded).id), json={"notes": None}).json()

    assert body["notes"] is None


def test_missing_settlement_returns_404(client, seeded):
    missing_id = a_settlement(seeded).id + 1000

    response = client.patch(url(missing_id), json={"notes": "x"})

    assert response.status_code == 404


@pytest.mark.parametrize(
    "body", [{}, {"outcome": None}, {"outcome": "escalated"}, {"settled_by": 2}]
)
def test_rejects_invalid_bodies(client, seeded, body):
    response = client.patch(url(a_settlement(seeded).id), json=body)

    assert response.status_code == 422
