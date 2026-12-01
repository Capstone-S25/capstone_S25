import pytest

from data_pipeline.api.auth import CurrentUser, Role, get_current_user


def member():
    return CurrentUser(id=2, name="Member", role=Role.MEMBER)


@pytest.mark.parametrize(
    ("method", "path", "body"),
    [
        ("GET", "/api/v1/escalations", None),
        ("POST", "/api/v1/incidents/{incident}/settle", {"outcome": "resolved"}),
        ("PATCH", "/api/v1/settlements/{settlement}", {"notes": "x"}),
    ],
)
def test_members_are_refused(client, seeded, method, path, body):
    incident = next(i for i in seeded if i.settlement is not None)
    path = path.format(incident=incident.id, settlement=incident.settlement.id)
    client.app.dependency_overrides[get_current_user] = member

    response = client.request(method, path, json=body)

    assert response.status_code == 403


def test_members_can_still_see_settlements_on_the_incident(client, seeded):
    incident = next(i for i in seeded if i.settlement is not None)
    client.app.dependency_overrides[get_current_user] = member

    response = client.get(f"/api/v1/incidents/{incident.id}")

    assert response.status_code == 200
    assert response.json()["settlement"]["id"] == incident.settlement.id
