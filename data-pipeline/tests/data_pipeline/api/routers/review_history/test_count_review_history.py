from collections import Counter

URL = "/api/v1/review-history/counts"


def expected_counts(incidents):
    counts = Counter(i.review.outcome for i in incidents if i.review)
    return {
        "all": sum(counts.values()),
        "accepted": counts["accepted"],
        "dismissed": counts["dismissed"],
        "escalated": counts["escalated"],
    }


def test_counts_each_outcome(client, seeded):
    response = client.get(URL)

    assert response.status_code == 200
    assert response.json() == expected_counts(seeded)
    assert response.json()["all"] == 15


def test_counts_use_the_table_filters(client, seeded):
    matching = [i for i in seeded if i.camera_id == "camera_01"]

    body = client.get(URL, params={"camera_id": "camera_01"}).json()

    assert body == expected_counts(matching)


def test_counts_match_the_table(client, seeded):
    params = {"severity": "moderate"}
    counts = client.get(URL, params=params).json()

    for outcome in ("accepted", "dismissed", "escalated"):
        table = client.get(
            "/api/v1/review-history", params={**params, "outcome": outcome}
        ).json()
        assert table["total"] == counts[outcome]


def test_an_outcome_with_no_reviews_counts_zero(client, seeded):
    body = client.get(URL, params={"search": "no such text"}).json()

    assert body == {"all": 0, "accepted": 0, "dismissed": 0, "escalated": 0}
