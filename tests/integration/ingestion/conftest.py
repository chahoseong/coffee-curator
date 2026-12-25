from unittest.mock import Mock

import psycopg
import pytest


@pytest.fixture
def no_database(monkeypatch: pytest.MonkeyPatch) -> Mock:
    """An attempted connection is a failure even if the transaction would roll back."""
    connect = Mock(
        side_effect=AssertionError("Rejected input must not reach PostgreSQL")
    )
    monkeypatch.setattr(psycopg, "connect", connect)
    return connect
