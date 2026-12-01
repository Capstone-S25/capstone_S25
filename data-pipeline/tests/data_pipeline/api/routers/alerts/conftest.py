import pytest


@pytest.fixture
def account(make_account):
    """These routes are mostly for admins, so the client signs in as one."""
    return make_account(role="admin")


@pytest.fixture
def sign_in_as_staff(client, make_account):
    """Switch the client to a new staff account; returns that account."""

    def switch():
        staff = make_account(role="staff")
        client.cookies.clear()
        client.cookies.update(staff.cookies)
        return staff

    return switch
