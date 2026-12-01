import pytest


@pytest.mark.parametrize(
    ("method", "path", "body"),
    [
        ("GET", "/api/v1/escalations", None),
        ("POST", "/api/v1/incidents/{incident}/settle", {"outcome": "resolved"}),
        ("PATCH", "/api/v1/settlements/{settlement}", {"notes": "x"}),
    ],
)
def test_staff_are_refused(client, seeded, sign_in_as_staff, method, path, body):
    incident = next(i for i in seeded if i.settlement is not None)
    path = path.format(incident=incident.id, settlement=incident.settlement.id)
    sign_in_as_staff()

    response = client.request(method, path, json=body)

    assert response.status_code == 403


def test_staff_can_still_see_settlements_on_the_incident(
    client, seeded, sign_in_as_staff
):
    incident = next(i for i in seeded if i.settlement is not None)
    sign_in_as_staff()

    response = client.get(f"/api/v1/incidents/{incident.id}")

    assert response.status_code == 200
    assert response.json()["settlement"]["id"] == incident.settlement.id
