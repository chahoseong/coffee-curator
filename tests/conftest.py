from pathlib import Path
from unittest.mock import Mock

import pytest

from coffee_curator.ingestion import unspecialty


@pytest.fixture
def source_documents() -> dict[str, bytes | BaseException]:
    root = Path(__file__).parent / "fixtures" / "unspecialty"
    return {
        unspecialty.CATALOG_URL: (root / "catalog.json").read_bytes(),
        f"{unspecialty.ORIGIN}/ai/products/blend.json": (
            root / "categories/blend.json"
        ).read_bytes(),
        f"{unspecialty.ORIGIN}/ai/products/single-origin.json": (
            root / "categories/single-origin.json"
        ).read_bytes(),
    }


@pytest.fixture
def source_request(
    monkeypatch: pytest.MonkeyPatch, source_documents: dict[str, bytes | BaseException]
) -> Mock:
    def request(url: str) -> bytes:
        value = source_documents[url]
        if isinstance(value, BaseException):
            raise value
        return value

    transport = Mock(side_effect=request)
    monkeypatch.setattr(unspecialty, "_request", transport)
    return transport
