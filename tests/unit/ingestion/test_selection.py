import pytest

from coffee_curator.ingestion import normalization
from coffee_curator.ingestion.models import Roastery


@pytest.mark.parametrize("event", ["월픽", "스몰 월픽", "글로벌 월픽"])
def test_coffee_events_select_the_seller_as_a_roastery(event: str) -> None:
    listing: dict[str, object] = {
        "title": f"[{event}] 예시 로스터리",
        "company": "EXAMPLE",
    }

    assert normalization.select_roastery(listing) == Roastery(
        "EXAMPLE", "예시 로스터리"
    )


def test_special_pick_excludes_the_seller() -> None:
    listing: dict[str, object] = {
        "title": "[스페셜 월픽] 예시 로스터리",
        "company": "EXAMPLE",
    }

    assert normalization.select_roastery(listing) is None


@pytest.mark.parametrize(
    "title",
    [
        "[12월 커피 월픽 (12/1~12/31)] 예시 로스터리",
        "[12월 커피 스몰월픽 (12/18~12/31)] 예시 로스터리",
        "[3월 커피 월픽 (3/1~3/31)] 예시 로스터리",
        "[7월 커피 스몰월픽 (7/5~7/20)] 예시 로스터리",
        "[글로벌 월픽 (12/24~12/30)] 예시 로스터리",
    ],
)
def test_promotion_and_sale_period_are_removed_from_the_roastery_name(
    title: str,
) -> None:
    listing: dict[str, object] = {"title": title, "company": "EXAMPLE"}

    assert normalization.select_roastery(listing) == Roastery(
        "EXAMPLE", "예시 로스터리"
    )


@pytest.mark.parametrize(
    "category", ["single-origin", "special-single", "blend", "unspecialty-blend"]
)
def test_both_single_origin_and_both_blend_categories_are_beans(category: str) -> None:
    assert normalization.is_bean(category)
