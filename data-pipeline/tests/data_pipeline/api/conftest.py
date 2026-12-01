import os
from contextlib import contextmanager
from datetime import UTC, datetime

import pytest
from fastapi.testclient import TestClient

from data_pipeline.api.app import create_app
from data_pipeline.api.database import get_db, get_session_scope
from scripts.seed_test_data import seed_test_data


def scope_using(session):
    """A session scope that reuses the test session instead of opening one."""

    @contextmanager
    def scope():
        yield session
        session.flush()
        session.expire_all()

    return scope


@pytest.fixture
def now():
    """Fixed seed time so date filters are tested on known days."""
    return datetime(2026, 11, 1, 12, 0, tzinfo=UTC)


@pytest.fixture
def seeded(postgres_session, now):
    """Seed incidents into the test schema; returns them newest first."""
    incidents = seed_test_data(postgres_session, now=now)
    return sorted(incidents, key=lambda i: (i.first_anomaly_at, i.id), reverse=True)


@pytest.fixture
def recordings_dir(tmp_path):
    """Empty recordings folder the API reads evidence clips from."""
    path = tmp_path / "recordings"
    path.mkdir()
    return path


@pytest.fixture
def account(make_account):
    """The staff member the client is signed in as."""
    return make_account()


@pytest.fixture
def client(postgres_session, seeded, recordings_dir, account):
    """API client, signed in as account, whose requests use the test session."""
    app = create_app(
        os.environ["TEST_DATABASE_URL"],
        storage_root=recordings_dir,
        background_jobs=False,
    )

    def override_get_db():
        yield postgres_session
        # Like a fresh session per request: later reads see the request's writes.
        postgres_session.expire_all()

    app.dependency_overrides[get_db] = override_get_db
    app.dependency_overrides[get_session_scope] = lambda: scope_using(postgres_session)
    # A short alert stream, so tests reading it to the end finish quickly.
    app.state.alert_poll_seconds = 0.05
    app.state.alert_stream_seconds = 0.3
    with TestClient(app) as test_client:
        test_client.cookies.update(account.cookies)
        yield test_client
