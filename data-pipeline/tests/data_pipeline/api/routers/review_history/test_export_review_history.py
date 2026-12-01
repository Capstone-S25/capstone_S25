import re
import zlib

from data_pipeline.api.routers import review_history

URL = "/api/v1/review-history/export"


def pdf_text(content: bytes) -> str:
    """Decompress the PDF's content streams so their text can be searched."""
    streams = re.findall(rb"stream\r?\n(.*?)\r?\nendstream", content, re.DOTALL)
    text = []
    for stream in streams:
        try:
            text.append(zlib.decompress(stream).decode("latin-1"))
        except zlib.error:
            text.append(stream.decode("latin-1"))
    return "".join(text)


def test_downloads_a_pdf(client, seeded):
    response = client.get(URL)

    assert response.status_code == 200
    assert response.headers["content-type"] == "application/pdf"
    assert response.headers["content-disposition"].startswith(
        'attachment; filename="review-history-'
    )
    assert response.content.startswith(b"%PDF-")


def test_pdf_lists_the_filtered_rows(client, seeded):
    accepted = [i for i in seeded if i.review and i.review.outcome == "accepted"]
    other = next(i for i in seeded if i.review and i.review.outcome == "dismissed")

    text = pdf_text(client.get(URL, params={"outcome": "accepted"}).content)

    for incident in accepted:
        assert f"#{incident.id:03d}" in text
    assert f"#{other.id:03d}" not in text
    assert "Outcome: accepted" in text
    assert f"{len(accepted)} reviewed clips" in text


def test_empty_export_says_so(client, seeded):
    text = pdf_text(client.get(URL, params={"search": "no such text"}).content)

    assert "No reviewed clips match these filters." in text


def test_export_is_capped(client, seeded, monkeypatch):
    monkeypatch.setattr(review_history, "EXPORT_LIMIT", 4)

    text = pdf_text(client.get(URL).content)

    assert "First 4 of 15 reviewed clips" in text


def test_rejects_reversed_date_range(client, seeded):
    response = client.get(
        URL, params={"date_from": "2026-11-05", "date_to": "2026-11-01"}
    )

    assert response.status_code == 422
