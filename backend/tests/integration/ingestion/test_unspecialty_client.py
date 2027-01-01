import httpx2
import pytest

from coffee_curator.ingestion.unspecialty import client
from tests.fixtures.http_source import CATALOG, UnspecialtyHTTP


def test_detail_for_another_category_is_rejected_even_when_its_json_is_valid() -> None:
    body = b'{"category": "single-origin", "products": []}'

    with pytest.raises(client.SourceError) as error:
        client.parse_category(body, "2026-01-01T00:00:00Z", "blend")

    assert error.value.kind == "data"
    assert error.value.code == "category_mismatch"


def test_transient_http_and_timeout_errors_retry_with_backoff(
    http: UnspecialtyHTTP,
) -> None:
    catalog = b'{"sources": []}'
    http.replies[CATALOG] = [
        httpx2.Response(429, text="rate limit"),
        httpx2.ReadTimeout("timeout"),
        catalog,
    ]

    with client.UnspecialtyClient() as api:
        result = api.fetch_catalog()

    assert result.body == catalog
    assert http.requests == [CATALOG] * 3
    assert http.waits == [1.0, 2.0]


@pytest.mark.parametrize("status", [404, 302], ids=["not-found", "redirect"])
def test_permanent_errors_and_redirects_fail_immediately(
    status: int, http: UnspecialtyHTTP
) -> None:
    http.replies[CATALOG] = httpx2.Response(status, text="hidden secret")

    with (
        client.UnspecialtyClient() as api,
        pytest.raises(client.SourceError) as caught,
    ):
        api.fetch_catalog()

    assert caught.value.http_status == status
    assert "hidden secret" not in str(caught.value)
    assert http.requests == [CATALOG]
    assert http.waits == []


def test_three_timeouts_exhaust_the_retry_budget(http: UnspecialtyHTTP) -> None:
    http.replies[CATALOG] = httpx2.ReadTimeout("timeout")

    with (
        client.UnspecialtyClient() as api,
        pytest.raises(client.SourceError) as caught,
    ):
        api.fetch_catalog()

    assert caught.value.code == "timeout"
    assert http.requests == [CATALOG] * 3
    assert http.waits == [1.0, 2.0]


def test_html_response_is_rejected_as_unexpected_content_type(
    http: UnspecialtyHTTP,
) -> None:
    http.replies[CATALOG] = httpx2.Response(
        200, content=b"<html>error</html>", headers={"Content-Type": "text/html"}
    )

    with (
        client.UnspecialtyClient() as api,
        pytest.raises(client.SourceError) as caught,
    ):
        api.fetch_catalog()

    assert caught.value.code == "unexpected_content_type"
