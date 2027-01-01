"""Independent contracts for the draft, candidate identity and citations."""

import pytest
from pydantic import ValidationError

from coffee_curator.recommendation.mediation.service import (
    Choice,
    Draft,
    InvalidRecommendation,
    identify,
    validate_evidence,
)
from tests.fixtures.curation import bean, catalog, choice, draft


@pytest.mark.parametrize(
    "bad",
    [
        pytest.param(draft({**choice(), "id": "11:2"}), id="provider-id"),
        pytest.param(
            draft({**choice(), "url": "https://example.org"}), id="provider-url"
        ),
        pytest.param(draft({**choice(), "reason": "  "}), id="blank-reason"),
        pytest.param(draft(choice(), choice(), choice(), choice()), id="four-cards"),
    ],
)
def test_draft_rejects_unsupported_fields_blank_reasons_and_excess_cards(
    bad: dict[str, object],
) -> None:
    with pytest.raises(ValidationError):
        Draft.model_validate(bad)


@pytest.mark.parametrize(
    "selection",
    [
        pytest.param(choice("11:2"), id="outside-candidates"),
        pytest.param({**choice(), "name": "다른 원두"}, id="unknown-name"),
        pytest.param({**choice(), "roastery": "다른 로스터리"}, id="wrong-roaster"),
    ],
)
def test_seller_and_name_must_match_the_same_selected_bean(
    selection: dict[str, object],
) -> None:
    items = catalog(bean(), bean(2))
    assert identify(Choice.model_validate(selection), ["11:1"], items) is None


def test_ambiguous_pair_is_not_resolved_by_rank() -> None:
    items = catalog(bean(), bean(2, name="원두 1"))
    selected = Choice.model_validate(choice())
    assert identify(selected, ["11:1", "11:2"], items) is None
    assert identify(selected, ["11:2"], items) == "11:2"


@pytest.mark.parametrize(
    ("keys", "knowledge"),
    [
        (["F1"], []),
        (["S99"], []),
        (["S1", "F999"], []),
        (["S1"], ["SEN-99"]),
    ],
)
def test_citations_require_a_real_paragraph_and_only_known_keys(
    keys: list[str], knowledge: list[str]
) -> None:
    with pytest.raises(InvalidRecommendation, match="invalid_evidence"):
        validate_evidence(bean(), keys, knowledge, {"SEN-07": "커피 지식"})
