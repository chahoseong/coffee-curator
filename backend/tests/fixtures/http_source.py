"""Serve versioned Unspecialty fixtures through httpx2.MockTransport without sockets."""

from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace

import httpx2
import pytest

from coffee_curator.ingestion.unspecialty import client as unspecialty_client

CATALOG = "https://api.unspecialty.com/ai/catalog.json"
BLEND = "https://api.unspecialty.com/ai/products/blend.json"
SINGLE = "https://api.unspecialty.com/ai/products/single-origin.json"
type Reply = bytes | httpx2.Response | BaseException


@dataclass
class UnspecialtyHTTP:
    replies: dict[str, Reply | list[Reply]] = field(default_factory=dict)
    requests: list[str] = field(default_factory=list)
    waits: list[float] = field(default_factory=list)

    def handle(self, request: httpx2.Request) -> httpx2.Response:
        url = str(request.url)
        self.requests.append(url)
        assert request.method == "GET"
        if url not in self.replies:
            pytest.fail(
                f"Unexpected HTTP request to {url}; configure replies or work offline"
            )
        reply = self.replies[url]
        if isinstance(reply, list):
            if not reply:
                pytest.fail(f"Configured HTTP replies exhausted for {url}")
            reply = reply.pop(0)
        if isinstance(reply, BaseException):
            raise reply
        if isinstance(reply, httpx2.Response):
            return reply
        return httpx2.Response(
            200, content=reply, headers={"Content-Type": "application/json"}
        )

    @property
    def transport(self) -> httpx2.MockTransport:
        return httpx2.MockTransport(self.handle)


@pytest.fixture
def http(monkeypatch: pytest.MonkeyPatch) -> UnspecialtyHTTP:
    source = UnspecialtyHTTP()
    original_init = unspecialty_client.UnspecialtyClient.__init__

    def patched_init(
        self: unspecialty_client.UnspecialtyClient,
        *,
        transport: httpx2.BaseTransport | None = None,
    ) -> None:
        original_init(self, transport=transport or source.transport)

    monkeypatch.setattr(unspecialty_client.UnspecialtyClient, "__init__", patched_init)
    monkeypatch.setattr(
        unspecialty_client, "time", SimpleNamespace(sleep=source.waits.append)
    )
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
