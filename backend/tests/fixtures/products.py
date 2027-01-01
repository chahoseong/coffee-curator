import pytest

from coffee_curator.ingestion.adapters import postgres
from tests.fixtures.curation import bean


def provide_products(monkeypatch: pytest.MonkeyPatch, count: int) -> None:
    """Stub the read boundary. PostgreSQL round trips have their own tests."""
    products = [bean(i, name=f"Hidden doc {i}").product for i in range(count)]
    monkeypatch.setattr(postgres, "read_products", lambda: products)
