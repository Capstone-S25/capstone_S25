import pytest

from data_pipeline.database.models import ReviewOutcome

URL = "/api/v1/escalations"
SEVERITY_ORDER = {"critical": 0, "moderate": 1, "minor": 2}


def escalated(seeded):
    return [
        i for i in seeded if i.review and i.review.outcome == ReviewOutcome.ESCALATED
    ]


def get(client, **params):
    response = client.get(URL, params={"page_size": 100, **params})
    assert response.status_code == 200, response.text
    return response.json()


def test_open_lists_unsettled_escalations_most_urgent_first(client, seeded):
    expected = [
        i.id
        for i in sorted(
            (i for i in escalated(seeded) if i.settlement is None),
            key=lambda i: (SEVERITY_ORDER[i.severity], i.first_anomaly_at, i.id),
        )
    ]

    body = get(client)

    assert len(expected) == 3
    assert [item["id"] for item in body["items"]] == expected
    assert {item["status"] for item in body["items"]} == {"open"}
    assert all(item["settlement"] is None for item in body["items"])
    assert body["total"] == 3


def test_settled_lists_most_recently_settled_first(client, seeded):
    settled = [i for i in seeded if i.settlement is not None]
    expected = [
        i.id
        for i in sorted(
            settled, key=lambda i: (i.settlement.created_at, i.id), reverse=True
        )
    ]

    body = get(client, status="settled")

    assert len(expected) == 2
    assert [item["id"] for item in body["items"]] == expected
    item = body["items"][0]
    incident = next(i for i in settled if i.id == item["id"])
    assert item["status"] == "settled"
    assert item["settlement"]["outcome"] == incident.settlement.outcome
    assert item["settlement"]["settled_by"] == incident.settlement.settled_by
    assert item["review"]["outcome"] == "escalated"


def test_counts_cover_both_sides(client, seeded):
    assert get(client)["counts"] == {"open": 3, "settled": 2}
    assert get(client, status="settled")["counts"] == {"open": 3, "settled": 2}


def test_filters_apply_to_items_and_counts(client, seeded):
    incident = next(i for i in escalated(seeded) if i.settlement is None)

    body = get(client, camera_id=incident.camera_id, severity=incident.severity)

    expected = [
        i
        for i in escalated(seeded)
        if i.camera_id == incident.camera_id and i.severity == incident.severity
    ]
    assert incident.id in [item["id"] for item in body["items"]]
    assert sum(body["counts"].values()) == len(expected)
    for item in body["items"]:
        assert item["camera_id"] == incident.camera_id
        assert item["severity"] == incident.severity


def test_pages(client, seeded):
    first = client.get(URL, params={"page_size": 2}).json()
    second = client.get(URL, params={"page_size": 2, "page": 2}).json()

    assert [i["id"] for i in first["items"] + second["items"]] == [
        i["id"] for i in get(client)["items"]
    ]
    assert first["total"] == second["total"] == 3


@pytest.mark.parametrize(
    "params", [{"status": "closed"}, {"page": 0}, {"severity": "high"}]
)
def test_rejects_invalid_params(client, seeded, params):
    assert client.get(URL, params=params).status_code == 422
