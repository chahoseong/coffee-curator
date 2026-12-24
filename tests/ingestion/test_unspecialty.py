from email.message import Message
from unittest.mock import MagicMock, Mock, call
from urllib.error import HTTPError

import pytest

from coffee_curator.ingestion import unspecialty


def test_get_retries_temporary_failures_and_honors_retry_after(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    headers = Message()
    headers["Retry-After"] = "3"
    url = unspecialty.CATALOG_URL
    body = b'{"sources": []}'
    request = Mock(
        side_effect=[
            HTTPError(url, 429, "Too many requests", headers, None),
            TimeoutError(),
            body,
        ]
    )
    wait = Mock()
    monkeypatch.setattr(unspecialty, "_request", request)
    monkeypatch.setattr(unspecialty, "_sleep", wait)

    result = unspecialty.fetch_catalog()

    assert result.document.download.body == body
    assert result.document.download.attempts == 3
    assert request.call_args_list == [call(url), call(url), call(url)]
    assert wait.call_args_list == [call(3), call(2)]


@pytest.mark.parametrize(
    ("status", "retry_after"), [(404, None), (302, None), (429, "120")]
)
def test_get_stops_on_permanent_failures_redirects_or_retry_after_beyond_wait_budget(
    status: int, retry_after: str | None, monkeypatch: pytest.MonkeyPatch
) -> None:
    headers = Message()
    if retry_after is not None:
        headers["Retry-After"] = retry_after
    request = Mock(
        side_effect=HTTPError(
            unspecialty.CATALOG_URL, status, "hidden secret", headers, None
        )
    )
    wait = Mock()
    monkeypatch.setattr(unspecialty, "_request", request)
    monkeypatch.setattr(unspecialty, "_sleep", wait)

    with pytest.raises(unspecialty.SourceError) as error:
        unspecialty.fetch_catalog()

    assert error.value.http_status == status
    assert error.value.attempts == 1
    assert "hidden secret" not in str(error.value)
    request.assert_called_once()
    wait.assert_not_called()


def test_get_stops_after_three_temporary_failures(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    request = Mock(side_effect=TimeoutError())
    wait = Mock()
    monkeypatch.setattr(unspecialty, "_request", request)
    monkeypatch.setattr(unspecialty, "_sleep", wait)

    with pytest.raises(unspecialty.SourceError) as error:
        unspecialty.fetch_catalog()

    assert error.value.code == "timeout"
    assert error.value.attempts == 3
    assert request.call_count == 3
    assert wait.call_args_list == [call(1), call(2)]


def test_category_response_must_match_requested_category(source_request: Mock) -> None:
    catalog = unspecialty.fetch_catalog()
    source_request.side_effect = None
    source_request.return_value = b'{"category": "different-category", "products": []}'

    with pytest.raises(unspecialty.SourceError) as error:
        unspecialty.fetch_category(catalog.references[0])

    assert error.value.kind == "data"
    assert error.value.code == "category_mismatch"


def test_successful_http_status_with_html_is_rejected_before_reading_the_body(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    response = MagicMock()
    response.status = 200
    response.headers.get_content_type.return_value = "text/html"
    opener = Mock()
    opener.open.return_value.__enter__ = Mock(return_value=response)
    opener.open.return_value.__exit__ = Mock(return_value=False)
    monkeypatch.setattr(unspecialty, "build_opener", Mock(return_value=opener))

    with pytest.raises(unspecialty.SourceError) as error:
        unspecialty.fetch_catalog()

    assert error.value.code == "unexpected_content_type"
    response.read.assert_not_called()
