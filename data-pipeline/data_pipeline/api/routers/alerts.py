import asyncio
from collections.abc import AsyncIterator
from typing import Annotated

from fastapi import APIRouter, Depends, Header, HTTPException, Query, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import StreamingResponse
from sqlalchemy.orm import Session

from data_pipeline.api.auth import CurrentUser, get_current_user
from data_pipeline.api.database import SessionScope, get_db, get_session_scope
from data_pipeline.api.schemas.alerts import AlertItem, AlertPage
from data_pipeline.database.repositories import alerts as repository

router = APIRouter(
    prefix="/api/v1/alerts",
    tags=["alerts"],
    dependencies=[Depends(get_current_user)],
)

DbSession = Annotated[Session, Depends(get_db)]
User = Annotated[CurrentUser, Depends(get_current_user)]
Scope = Annotated[SessionScope, Depends(get_session_scope)]

# A comment line every so often stops proxies closing a quiet stream.
KEEP_ALIVE_SECONDS = 15.0


@router.get("", response_model=AlertPage)
def list_alerts(
    db: DbSession,
    user: User,
    unacknowledged: Annotated[
        bool, Query(description="Only alerts you have not acknowledged")
    ] = False,
    page: Annotated[int, Query(ge=1)] = 1,
    page_size: Annotated[int, Query(ge=1, le=100)] = 20,
) -> AlertPage:
    """List your alerts, unacknowledged first, then newest (API List #30).

    Critical incidents alert everyone; escalations alert admins only.
    """
    rows, total, unacknowledged_count = repository.list_alerts(
        db,
        user_id=user.id,
        is_admin=user.is_admin,
        unacknowledged_only=unacknowledged,
        limit=page_size,
        offset=(page - 1) * page_size,
    )
    return AlertPage(
        items=[AlertItem.from_row(*row) for row in rows],
        total=total,
        page=page,
        page_size=page_size,
        unacknowledged=unacknowledged_count,
    )


@router.post("/{alert_id}/acknowledge", response_model=AlertItem)
def acknowledge_alert(db: DbSession, user: User, alert_id: int) -> AlertItem:
    """Mark an alert as seen by you (#31). Doing it again keeps the first time."""
    row = repository.acknowledge(db, alert_id, user_id=user.id, is_admin=user.is_admin)
    if row is None:
        raise HTTPException(404, "Alert not found")
    return AlertItem.from_row(*row)


@router.get(
    "/stream",
    response_class=StreamingResponse,
    responses={200: {"content": {"text/event-stream": {}}}},
)
async def stream_alerts(
    request: Request,
    user: User,
    scope: Scope,
    after: Annotated[
        int | None, Query(ge=0, description="Send alerts newer than this ID first")
    ] = None,
    last_event_id: Annotated[str | None, Header()] = None,
) -> StreamingResponse:
    """Push new alerts to an open dashboard as they happen (#32).

    A Server-Sent Events stream: open it with the browser's EventSource.
    Each alert arrives as an "alert" event whose data is an AlertItem and
    whose id is the alert ID. The stream ends after a few minutes and
    EventSource reconnects by itself, sending Last-Event-ID so no alert is
    missed in between. Without after or Last-Event-ID only alerts raised
    from now on are sent; GET /alerts lists the earlier ones.
    """
    poll_seconds: float = request.app.state.alert_poll_seconds
    stream_seconds: float = request.app.state.alert_stream_seconds

    def read_after(cursor: int) -> list[AlertItem]:
        with scope() as db:
            return [
                AlertItem.from_row(*row)
                for row in repository.alerts_after(
                    db, cursor, user_id=user.id, is_admin=user.is_admin
                )
            ]

    def latest() -> int:
        with scope() as db:
            return repository.latest_alert_id(db)

    if after is None and last_event_id and last_event_id.isdigit():
        after = int(last_event_id)
    cursor = after if after is not None else await run_in_threadpool(latest)

    async def events() -> AsyncIterator[str]:
        nonlocal cursor
        loop = asyncio.get_running_loop()
        started = last_sent = loop.time()
        yield "retry: 3000\n: connected\n\n"
        while not await request.is_disconnected():
            for item in await run_in_threadpool(read_after, cursor):
                cursor = item.id
                last_sent = loop.time()
                yield f"id: {item.id}\nevent: alert\ndata: {item.model_dump_json()}\n\n"
            now = loop.time()
            if now - started >= stream_seconds:
                break
            if now - last_sent >= KEEP_ALIVE_SECONDS:
                last_sent = now
                yield ": keep-alive\n\n"
            await asyncio.sleep(poll_seconds)

    return StreamingResponse(
        events(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )
