import pytest
from weaviate import WeaviateClient
from weaviate.classes.query import MetadataQuery

from coffee_curator.ingestion.adapters import weaviate as storage
from coffee_curator.ingestion.documents import Document
from coffee_curator.ingestion.ports import EmbeddedDocument, IndexFailure


def row(code: str, vector: list[float], snapshot: str = "initial") -> EmbeddedDocument:
    return EmbeddedDocument(
        Document(
            42,
            code,
            snapshot,
            f"https://unspecialty.com/product/{code}",
            "Coffee " + code,
        ),
        vector,
    )


def test_rebuild_switches_alias_and_deletes_previous_collection(
    vector_db: WeaviateClient,
) -> None:
    store = storage.WeaviateIndex.from_environment()
    store.replace([row("old", [1.0, 0.0]), row("kept", [0.0, 1.0])])
    previous = vector_db.alias.get(alias_name=storage.ALIAS)
    assert previous is not None

    new_rows = [row("kept", [1.0, 0.0], "new"), row("next", [0.0, 1.0], "new")]
    store.replace(new_rows)

    current = vector_db.collections.use(storage.ALIAS)
    assert {
        obj.uuid: (obj.properties["snapshotId"], obj.properties["pageUrl"])
        for obj in current.iterator()
    } == {r.document.id: ("new", r.document.page_url) for r in new_rows}
    assert not vector_db.collections.exists(previous.collection)
    assert len(vector_db.collections.list_all()) == 1


def test_cosine_distance_orders_by_direction_not_magnitude(
    vector_db: WeaviateClient,
) -> None:
    rows = [
        row("opposite", [-1.0, 0.0]),
        row("orthogonal", [0.0, 2.0]),
        row("nearest", [0.3, 0.4]),
    ]
    storage.WeaviateIndex.from_environment().replace(rows)

    response = vector_db.collections.use(storage.ALIAS).query.near_vector(
        near_vector=[1.0, 0.0], limit=3, return_metadata=MetadataQuery(distance=True)
    )

    assert [o.properties["code"] for o in response.objects] == [
        "nearest",
        "orthogonal",
        "opposite",
    ]
    assert [o.metadata.distance for o in response.objects] == pytest.approx(
        [0.4, 1.0, 2.0], abs=1e-6
    )


def test_insert_failure_preserves_previous_index_and_cleans_up_candidate(
    vector_db: WeaviateClient,
) -> None:
    store = storage.WeaviateIndex.from_environment()
    store.replace([row("original", [1.0, 0.0])])
    before = vector_db.alias.get(alias_name=storage.ALIAS)

    with pytest.raises(IndexFailure) as captured:
        store.replace(
            [row("first", [1.0, 0.0]), row("different-size", [1.0, 0.0, 1.0])]
        )

    assert captured.value.stage == "insert"
    assert captured.value.replacement == "unchanged"
    assert vector_db.alias.get(alias_name=storage.ALIAS) == before
    assert len(vector_db.collections.list_all()) == 1
    target = vector_db.collections.use(storage.ALIAS)
    assert [
        v.properties["code"]
        for v in target.query.near_vector(near_vector=[1.0, 0.0], limit=3).objects
    ] == ["original"]


def test_lost_alias_update_response_reports_unknown_replacement(
    vector_db: WeaviateClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = storage.WeaviateIndex.from_environment()
    store.replace([row("before", [0.0, 1.0])])
    alias_api = type(vector_db.alias)
    original = vector_db.alias.update

    def commit_then_lose_response(*args: object, **kwargs: str) -> None:
        original(**kwargs)
        raise TimeoutError("lost response after alias switch")

    monkeypatch.setattr(alias_api, "update", commit_then_lose_response)

    with pytest.raises(IndexFailure) as captured:
        store.replace([row("after", [1.0, 0.0])])

    assert captured.value.stage == "publish"
    assert captured.value.replacement == "unknown"
