import pytest
from weaviate import WeaviateClient

from coffee_curator.ingestion.adapters.weaviate import WeaviateIndex
from coffee_curator.recommendation.adapters.weaviate import WeaviateRetriever
from coffee_curator.recommendation.models import RecommendationError
from tests.fixtures.weaviate import indexed_bean


def test_search_limits_by_cosine_distance_and_preserves_product_metadata(
    vector_db: WeaviateClient,
) -> None:
    # Different magnitudes distinguish cosine from dot product and Euclidean order.
    rows = [
        indexed_bean(4, [-1.0, 0.0]),
        indexed_bean(1, [0.3, 0.4]),
        indexed_bean(3, [0.0, 2.0]),
        indexed_bean(5, [-3.0, 4.0]),
        indexed_bean(2, [10.0, 0.0]),
    ]
    WeaviateIndex.from_environment().replace(rows)

    found = WeaviateRetriever.from_environment().search([1.0, 0.0], limit=4)

    assert [bean.code for bean in found] == ["bean-2", "bean-1", "bean-3", "bean-5"]
    assert [bean.distance for bean in found] == pytest.approx(
        [0.0, 0.4, 1.0, 1.6], abs=1e-6
    )
    assert found[0].display_name == "원두 2"
    assert found[0].snapshot_id == "snap-1"
    assert (
        found[0].page_url
        == "https://unspecialty.com/product/detail.html?product_no=102"
    )


def test_retriever_fails_clearly_when_index_does_not_exist(
    vector_db: WeaviateClient,
) -> None:
    with pytest.raises(RecommendationError) as caught:
        WeaviateRetriever.from_environment().search([1.0, 0.0], limit=5)

    assert caught.value.stage == "retrieve"
    assert caught.value.reason == "index_not_found"


def test_retriever_reports_indexed_snapshot_ids(
    vector_db: WeaviateClient,
) -> None:
    WeaviateIndex.from_environment().replace(
        [indexed_bean(1, [1.0, 0.0]), indexed_bean(2, [0.9, 0.1])]
    )

    assert WeaviateRetriever.from_environment().indexed_snapshot_ids() == {"snap-1"}
