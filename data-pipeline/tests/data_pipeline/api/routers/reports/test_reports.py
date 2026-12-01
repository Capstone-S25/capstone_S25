import io
from datetime import date, timedelta

import pytest
from pypdf import PdfReader

from data_pipeline.api.auth import CurrentUser, Role, get_current_user

URL = "/api/v1/reports"


@pytest.fixture
def week(now):
    """The seven days before the seed's fixed time, which hold seeded incidents."""
    end = now.date()
    return end - timedelta(days=6), end


def generate(client, start, end):
    response = client.post(
        f"{URL}/generate",
        json={"date_from": start.isoformat(), "date_to": end.isoformat()},
    )
    assert response.status_code == 201, response.text
    return response.json()


def test_generate_works_out_the_figures(client, seeded, week):
    start, end = week
    in_range = [i for i in seeded if start <= i.first_anomaly_at.date() <= end]

    report = generate(client, start, end)

    summary = report["summary"]
    assert report["kind"] == "custom"
    assert report["created_by"] == 1
    assert report["incidents"] == summary["incidents"] == len(in_range)
    outcomes = summary["outcomes"]
    assert outcomes["pending"] == sum(i.review is None for i in in_range)
    assert outcomes["accepted"] == sum(
        bool(i.review) and i.review.outcome == "accepted" for i in in_range
    )
    assert [d["date"] for d in summary["per_day"]] == [
        (start + timedelta(days=n)).isoformat() for n in range(7)
    ]
    assert sum(
        d["real"] + d["false"] + d["pending"] for d in summary["per_day"]
    ) == len(in_range)
    assert {c["id"] for c in summary["critical_incidents"]} == {
        i.id for i in in_range if i.severity == "critical"
    }


def test_list_and_view(client, seeded, week):
    older = generate(client, week[0] - timedelta(days=7), week[1] - timedelta(days=7))
    newer = generate(client, *week)

    listed = client.get(URL).json()
    viewed = client.get(f"{URL}/{older['id']}").json()

    assert [r["id"] for r in listed["items"]] == [newer["id"], older["id"]]
    assert listed["total"] == 2
    assert "summary" not in listed["items"][0]
    assert viewed == older


def test_list_filters_by_kind(client, seeded, week):
    generate(client, *week)

    assert client.get(URL, params={"kind": "weekly"}).json()["total"] == 0
    assert client.get(URL, params={"kind": "custom"}).json()["total"] == 1


def test_download_is_locked_with_staff_id_and_date_of_birth(client, seeded, week):
    report = generate(client, *week)

    response = client.get(f"{URL}/{report['id']}/download")

    assert response.status_code == 200
    assert response.headers["content-type"] == "application/pdf"
    reader = PdfReader(io.BytesIO(response.content))
    assert reader.is_encrypted
    assert not reader.decrypt("wrong")
    # The dev user: staff ID S0001, born 1 Jan 1990.
    assert reader.decrypt("S000101011990")
    text = reader.pages[0].extract_text()
    assert "Prepared for Dev User" in text
    assert f"Incidents flagged {report['incidents']}" in text


def test_download_needs_a_staff_id(client, seeded, week):
    report = generate(client, *week)
    client.app.dependency_overrides[get_current_user] = lambda: CurrentUser(
        id=3, name="No ID", role=Role.ADMIN
    )

    response = client.get(f"{URL}/{report['id']}/download")

    assert response.status_code == 409


@pytest.mark.parametrize(
    "dates",
    [
        ("2026-11-05", "2026-11-01"),
        ("2025-01-01", "2026-11-01"),
        ("2026-11-01", (date.today() + timedelta(days=2)).isoformat()),
    ],
)
def test_generate_rejects_bad_ranges(client, seeded, dates):
    response = client.post(
        f"{URL}/generate", json={"date_from": dates[0], "date_to": dates[1]}
    )

    assert response.status_code == 422


def test_missing_report_returns_404(client, seeded):
    assert client.get(f"{URL}/999999").status_code == 404
    assert client.get(f"{URL}/999999/download").status_code == 404


@pytest.mark.parametrize(
    ("method", "path"),
    [
        ("GET", URL),
        ("GET", f"{URL}/1"),
        ("GET", f"{URL}/1/download"),
        ("POST", f"{URL}/generate"),
    ],
)
def test_members_are_refused(client, seeded, method, path):
    client.app.dependency_overrides[get_current_user] = lambda: CurrentUser(
        id=2, name="Member", role=Role.MEMBER
    )

    assert client.request(method, path, json={}).status_code == 403
