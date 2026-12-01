from datetime import timedelta

import pytest

URL = "/api/v1/review-history"


def reviewed(seeded):
    """Reviewed incidents, newest first (seeded is already newest first)."""
    return [i for i in seeded if i.review is not None]


def get(client, **params):
    response = client.get(URL, params={"page_size": 100, **params})
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["total"] == len(body["items"])
    return body["items"]


def ids(client, **params):
    return [item["id"] for item in get(client, **params)]


def test_lists_reviewed_incidents_newest_first(client, seeded):
    assert len(reviewed(seeded)) == 15
    assert ids(client) == [i.id for i in reviewed(seeded)]


def test_row_has_the_table_columns(client, seeded):
    incident = next(i for i in reviewed(seeded) if i.review.updated_at)

    item = next(item for item in get(client) if item["id"] == incident.id)

    assert item["camera_id"] == incident.camera_id
    assert item["location_id"] == incident.location_id
    assert item["event_type"] == incident.event_type
    assert item["severity"] == incident.severity
    assert item["outcome"] == incident.review.outcome
    assert item["reviewer_id"] == incident.review.reviewer_id
    assert item["review_id"] == incident.review.id
    assert item["notes"] == incident.review.notes
    assert item["description"] == incident.vlm_results[-1].description
    assert item["reviewed_at"] is not None
    assert item["edited_at"] is not None


@pytest.mark.parametrize("outcome", ["accepted", "dismissed", "escalated"])
def test_filters_by_outcome(client, seeded, outcome):
    expected = [i.id for i in reviewed(seeded) if i.review.outcome == outcome]

    assert expected
    assert ids(client, outcome=outcome) == expected


def test_filters_by_severity_and_location(client, seeded):
    expected = [
        i.id
        for i in reviewed(seeded)
        if i.severity == "critical" and i.location_id == 1
    ]

    assert ids(client, severity="critical", location_id=1) == expected


def test_filters_by_date_range(client, seeded, now):
    day_from = (now - timedelta(days=7)).date()
    day_to = (now - timedelta(days=2)).date()
    expected = [
        i.id
        for i in reviewed(seeded)
        if day_from <= i.first_anomaly_at.date() <= day_to
    ]

    assert expected
    assert ids(client, date_from=day_from, date_to=day_to) == expected


def test_rejects_reversed_date_range(client, seeded):
    response = client.get(
        URL, params={"date_from": "2026-11-05", "date_to": "2026-11-01"}
    )

    assert response.status_code == 422


@pytest.mark.parametrize("text", ["{id}", "#{id:03d}", "clip {id}", "Clip #{id}"])
def test_search_finds_a_clip_id(client, seeded, text):
    incident = reviewed(seeded)[3]

    assert incident.id in ids(client, search=text.format(id=incident.id))


def test_search_matches_camera_event_type_and_notes(client, seeded):
    review = reviewed(seeded)[0].review

    assert ids(client, search="CAMERA_03") == [
        i.id for i in reviewed(seeded) if i.camera_id == "camera_03"
    ]
    assert ids(client, search="loiter") == [
        i.id
        for i in reviewed(seeded)
        if "loiter" in i.event_type or "loiter" in (i.review.corrected_type or "")
    ]
    assert reviewed(seeded)[0].id in ids(client, search=review.notes[:14])


def test_search_treats_like_wildcards_literally(client, seeded):
    assert ids(client, search="%") == []
    assert ids(client, search="_") == [
        i.id
        for i in reviewed(seeded)
        if "_" in i.camera_id
        or "_" in i.event_type
        or "_" in (i.review.corrected_type or "")
    ]


def test_pages(client, seeded):
    first = client.get(URL, params={"page_size": 10}).json()
    second = client.get(URL, params={"page_size": 10, "page": 2}).json()

    assert [i["id"] for i in first["items"] + second["items"]] == ids(client)
    assert first["total"] == second["total"] == 15


@pytest.mark.parametrize(
    "params",
    [{"outcome": "unreviewed"}, {"severity": "high"}, {"page_size": 101}],
)
def test_rejects_invalid_params(client, seeded, params):
    assert client.get(URL, params=params).status_code == 422
