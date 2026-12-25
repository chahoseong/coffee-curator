import pytest

from coffee_curator.ingestion import unspecialty


def test_detail_for_another_category_is_rejected_even_when_its_json_is_valid() -> None:
    response = unspecialty.Download(
        b'{"category": "single-origin", "products": []}', "2026-01-01T00:00:00Z", 1
    )

    with pytest.raises(unspecialty.SourceError) as error:
        unspecialty.parse_category(response, "blend")

    assert error.value.kind == "data"
    assert error.value.code == "category_mismatch"
