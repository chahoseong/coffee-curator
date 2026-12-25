from email.message import Message
from urllib.error import HTTPError

import pytest

from coffee_curator.ingestion import unspecialty
from tests.fixtures.http_source import CATALOG, UnspecialtyHTTP, json_response


def http_error(status: int, retry_after: str | None = None) -> HTTPError:
    headers = Message()
    if retry_after is not None:
        headers["Retry-After"] = retry_after
    return HTTPError(CATALOG, status, "hidden secret", headers, None)


def test_rate_limit_waits_for_retry_after_then_a_timeout_uses_backoff(
    http: UnspecialtyHTTP,
) -> None:
    catalog = b'{"sources": []}'
    http.replies[CATALOG] = [http_error(429, "3"), TimeoutError(), catalog]

    result = unspecialty.fetch_catalog()

    assert result.document.download.body == catalog
    assert result.document.download.attempts == 3
    assert http.requests == [CATALOG] * 3
    assert http.waits == [3, 2]


@pytest.mark.parametrize(
    ("status", "retry_after"),
    [(404, None), (302, None), (429, "120")],
    ids=["not-found", "redirect", "retry-after-exceeds-budget"],
)
def test_permanent_errors_redirects_and_excessive_waits_end_the_request_immediately(
    status: int, retry_after: str | None, http: UnspecialtyHTTP
) -> None:
    http.replies[CATALOG] = http_error(status, retry_after)

    with pytest.raises(unspecialty.SourceError) as caught:
        unspecialty.fetch_catalog()

    assert caught.value.http_status == status
    assert caught.value.attempts == 1
    assert "hidden secret" not in str(caught.value)
    assert http.requests == [CATALOG]
    assert http.waits == []


def test_three_timeouts_exhaust_the_retry_budget_after_one_and_two_second_waits(
    http: UnspecialtyHTTP,
) -> None:
    http.replies[CATALOG] = TimeoutError()

    with pytest.raises(unspecialty.SourceError) as caught:
        unspecialty.fetch_catalog()

    assert caught.value.code == "timeout"
    assert caught.value.attempts == 3
    assert http.requests == [CATALOG] * 3
    assert http.waits == [1, 2]


def test_a_successful_http_status_with_html_is_rejected_before_reading_the_body(
    http: UnspecialtyHTTP,
) -> None:
    html = json_response(b"<html>private page</html>", content_type="text/html")
    http.replies[CATALOG] = html

    with pytest.raises(unspecialty.SourceError) as caught:
        unspecialty.fetch_catalog()

    assert caught.value.code == "unexpected_content_type"
    html.read.assert_not_called()
