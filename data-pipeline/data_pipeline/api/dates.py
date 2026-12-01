from datetime import UTC, date, datetime, time, timedelta

from fastapi import HTTPException, status


def start_of_day(day: date) -> datetime:
    # TODO: Use the site's time zone once settings exist; days are UTC for now.
    return datetime.combine(day, time.min, tzinfo=UTC)


def day_range(
    date_from: date | None, date_to: date | None
) -> tuple[datetime | None, datetime | None]:
    """Turn inclusive first and last days into a [from, before) time range.

    Raises:
        HTTPException: 422 if date_from is after date_to.
    """
    if date_from and date_to and date_from > date_to:
        raise HTTPException(
            status.HTTP_422_UNPROCESSABLE_CONTENT,
            "date_from must be on or before date_to",
        )
    return (
        start_of_day(date_from) if date_from else None,
        start_of_day(date_to + timedelta(days=1)) if date_to else None,
    )
