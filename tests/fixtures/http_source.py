"""Serve versioned source bytes at urllib's I/O boundary, without opening a socket."""

from contextlib import closing
from dataclasses import dataclass, field
from email.message import Message
from io import BytesIO
from pathlib import Path
from unittest.mock import Mock
from urllib.request import OpenerDirector, Request

import pytest

from coffee_curator.ingestion import unspecialty

CATALOG = "https://api.unspecialty.com/ai/catalog.json"
BLEND = "https://api.unspecialty.com/ai/products/blend.json"
SINGLE = "https://api.unspecialty.com/ai/products/single-origin.json"
type Response = bytes | BaseException | Mock


def json_response(body: bytes, content_type: str = "application/json") -> Mock:
    headers = Message()
    headers["Content-Type"] = content_type
    return Mock(
        status=200,
        headers=headers,
        length=len(body),
        read=Mock(side_effect=BytesIO(body).read),
    )


@dataclass
class UnspecialtyHTTP:
    replies: dict[str, Response | list[Response]] = field(default_factory=dict)
    requests: list[str] = field(default_factory=list)
    waits: list[float] = field(default_factory=list)

    def open(self, request: Request, *, timeout: float) -> closing[Mock]:
        url = request.full_url
        self.requests.append(url)
        assert request.get_method() == "GET"
        if url not in self.replies:
            pytest.fail(
                "Unexpected HTTP request; provide an Unspecialty response or work offline"
            )
        response = self.replies[url]
        if isinstance(response, list):
            if not response:
                pytest.fail("The expected sequence of HTTP replies is exhausted")
            response = response.pop(0)
        if isinstance(response, BaseException):
            raise response
        return closing(
            json_response(response) if isinstance(response, bytes) else response
        )


@pytest.fixture
def http(monkeypatch: pytest.MonkeyPatch) -> UnspecialtyHTTP:
    source = UnspecialtyHTTP()
    monkeypatch.setattr(OpenerDirector, "open", source.open)
    monkeypatch.setattr(unspecialty, "_sleep", source.waits.append)
    return source


@pytest.fixture
def catalog_api(http: UnspecialtyHTTP) -> UnspecialtyHTTP:
    root = Path(__file__).parent / "unspecialty"
    http.replies = {
        CATALOG: (root / "catalog.json").read_bytes(),
        BLEND: (root / "categories/blend.json").read_bytes(),
        SINGLE: (root / "categories/single-origin.json").read_bytes(),
    }
    return http
