import dataclasses

import pytest
from sqlalchemy import select

from data_pipeline.api.auth import CurrentUser, Role, get_current_user
from data_pipeline.database.models import PushSubscription

URL = "/api/v1/notifications/subscribe"
ENDPOINT = "https://push.example.com/send/abc123"


def body(endpoint=ENDPOINT, **keys):
    return {
        "endpoint": endpoint,
        "expirationTime": None,
        "keys": {"p256dh": "BPublicKey", "auth": "secret", **keys},
    }


def saved(postgres_session):
    return list(postgres_session.scalars(select(PushSubscription)))


def test_subscribe_saves_the_browser(client, seeded, postgres_session):
    response = client.post(URL, json=body())

    assert response.status_code == 200
    assert response.json()["endpoint"] == ENDPOINT
    [subscription] = saved(postgres_session)
    assert subscription.p256dh == "BPublicKey"
    assert subscription.user_id == 1
    assert subscription.is_admin


def test_subscribing_again_updates_it(client, seeded, postgres_session):
    client.post(URL, json=body())
    client.app.dependency_overrides[get_current_user] = lambda: CurrentUser(
        id=2, name="Member", role=Role.MEMBER
    )

    client.post(URL, json=body(auth="new-secret"))

    [subscription] = saved(postgres_session)
    assert subscription.auth == "new-secret"
    assert subscription.user_id == 2
    assert not subscription.is_admin


def test_unsubscribe_removes_it_and_can_repeat(client, seeded, postgres_session):
    client.post(URL, json=body())

    first = client.request("DELETE", URL, json={"endpoint": ENDPOINT})
    second = client.request("DELETE", URL, json={"endpoint": ENDPOINT})

    assert first.status_code == second.status_code == 204
    assert saved(postgres_session) == []


@pytest.mark.parametrize(
    "payload",
    [
        body(endpoint="http://push.example.com/insecure"),
        body(p256dh=""),
        {"endpoint": ENDPOINT},
    ],
)
def test_rejects_invalid_subscriptions(client, seeded, payload):
    assert client.post(URL, json=payload).status_code == 422


def test_public_key_is_503_until_set_up(client, seeded):
    client.app.state.notification_settings = dataclasses.replace(
        client.app.state.notification_settings,
        vapid_public_key="",
        vapid_private_key="",
    )

    response = client.get("/api/v1/notifications/vapid-public-key")

    assert response.status_code == 503


def test_public_key_when_set_up(client, seeded):
    settings = client.app.state.notification_settings
    client.app.state.notification_settings = dataclasses.replace(
        settings, vapid_public_key="BPub", vapid_private_key="priv"
    )

    response = client.get("/api/v1/notifications/vapid-public-key")

    assert response.json() == {"public_key": "BPub"}
