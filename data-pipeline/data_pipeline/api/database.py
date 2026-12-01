from collections.abc import Callable, Iterator
from contextlib import AbstractContextManager

from fastapi import Request
from sqlalchemy.orm import Session

SessionScope = Callable[[], AbstractContextManager[Session]]


def get_session_scope(request: Request) -> SessionScope:
    """Return a way to open short transactions, for long-lived requests.

    A streaming response outlives get_db's one transaction, so it opens a
    fresh one for each poll instead: ``with scope() as db: ...``.
    """
    return request.app.state.session_factory.begin


def get_db(request: Request) -> Iterator[Session]:
    """Yield a session for one request.

    The transaction commits when the request succeeds and rolls back if
    it raises.
    """
    with request.app.state.session_factory.begin() as db:
        yield db
