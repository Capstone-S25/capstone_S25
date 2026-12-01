from data_pipeline.database.models import ReviewOutcome


def history(client, incident_id):
    return client.get(f"/api/v1/incidents/{incident_id}").json()["edit_history"]


def test_settling_and_editing_are_in_the_edit_history(client, seeded, account):
    incident = next(
        i
        for i in seeded
        if i.review
        and i.review.outcome == ReviewOutcome.ESCALATED
        and i.settlement is None
    )
    settlement = client.post(
        f"/api/v1/incidents/{incident.id}/settle",
        json={"outcome": "resolved", "notes": "Bag collected."},
    ).json()
    client.patch(
        f"/api/v1/settlements/{settlement['id']}", json={"outcome": "dismissed"}
    )
    client.patch(f"/api/v1/reviews/{incident.review.id}", json={"notes": "Seen twice."})

    entries = history(client, incident.id)

    assert [(e["entity_type"], e["action"]) for e in entries] == [
        ("settlement", "create"),
        ("settlement", "update"),
        ("review", "update"),
    ]
    assert all(e["actor_id"] == account.user_id for e in entries)
    assert entries[0]["actor_name"] == "Test admin"
    assert entries[0]["new"]["outcome"] == "resolved"
    assert entries[1]["old"] == {"outcome": "resolved"}
    assert entries[1]["new"] == {"outcome": "dismissed"}
    assert entries[2]["new"] == {"notes": "Seen twice."}


def test_submitting_a_review_is_recorded(client, seeded):
    incident = next(i for i in seeded if i.review is None)

    review = client.post(
        f"/api/v1/incidents/{incident.id}/review", json={"outcome": "accepted"}
    ).json()

    [entry] = history(client, incident.id)
    assert (entry["entity_type"], entry["action"]) == ("review", "create")
    assert entry["entity_id"] == str(review["id"])
    assert entry["new"]["outcome"] == "accepted"


def test_an_edit_that_changes_nothing_is_not_recorded(client, seeded):
    incident = next(i for i in seeded if i.review and i.settlement is None)

    client.patch(
        f"/api/v1/reviews/{incident.review.id}",
        json={"outcome": incident.review.outcome},
    )

    assert history(client, incident.id) == []
