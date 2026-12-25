from unittest.mock import Mock

import pytest
from weaviate import WeaviateClient
from weaviate.classes.query import MetadataQuery

from coffee_curator.ingestion import weaviate as storage
from coffee_curator.ingestion.documents import Document
from coffee_curator.ingestion.ports import EmbeddedDocument, IndexFailure


def row(code: str, vector: list[float], snapshot: str = "initial") -> EmbeddedDocument:
    return EmbeddedDocument(Document(42, code, snapshot, "Coffee " + code), vector)


def test_rebuild_switches_the_alias_and_removes_obsolete_products_without_duplicates(
    vector_db: WeaviateClient,
) -> None:
    store = storage.WeaviateIndex.from_environment()
    original = [row("old", [1.0, 0.0]), row("kept", [0.0, 1.0])]
    assert store.replace(original) is None
    previous = vector_db.alias.get(alias_name=storage.ALIAS)
    assert previous
    new = [row("kept", [1.0, 0.0], "new"), row("next", [0.0, 1.0], "new")]
    assert store.replace(new) is None
    assert store.replace(new) is None

    current = vector_db.collections.use(storage.ALIAS)
    assert {obj.uuid: obj.properties["snapshotId"] for obj in current.iterator()} == {
        r.document.id: "new" for r in new
    }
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


def test_second_insert_failure_leaves_only_the_previous_index_searchable(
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
    assert vector_db.alias.get(alias_name=storage.ALIAS) == before
    target = vector_db.collections.use(storage.ALIAS)
    assert [
        v.properties["code"]
        for v in target.query.near_vector(near_vector=[1.0, 0.0], limit=3).objects
    ] == ["original"]


def test_verification_rejects_different_text_for_an_existing_key_before_publication(
    vector_db: WeaviateClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = storage.WeaviateIndex.from_environment()
    store.replace([row("active", [0.0, 1.0])])
    before = vector_db.alias.get(alias_name=storage.ALIAS)
    original = storage._verify

    def corrupt(
        client: WeaviateClient, name: str, rows: list[EmbeddedDocument]
    ) -> None:
        client.collections.use(name).data.update(
            uuid=rows[0].document.id, properties={"text": "damaged"}
        )
        original(client, name, rows)

    monkeypatch.setattr(storage, "_verify", corrupt)
    with pytest.raises(IndexFailure) as error:
        store.replace([row("new", [1.0, 0.0])])

    assert error.value.reason == "document_mismatch"
    assert vector_db.alias.get(alias_name=storage.ALIAS) == before


@pytest.mark.parametrize("committed", [False, True], ids=["old-target", "new-target"])
def test_a_lost_switch_response_is_resolved_by_reading_the_alias_back(
    vector_db: WeaviateClient,
    monkeypatch: pytest.MonkeyPatch,
    committed: bool,
) -> None:
    store = storage.WeaviateIndex.from_environment()
    store.replace([row("before", [0.0, 1.0])])
    alias_api = type(vector_db.alias)
    original = vector_db.alias.update

    def lose_response(*args: object, **kwargs: str) -> None:
        if committed:
            original(**kwargs)
        raise TimeoutError("no acknowledgement")

    monkeypatch.setattr(alias_api, "update", lose_response)

    if committed:
        assert store.replace([row("after", [1.0, 0.0])]) is None
    else:
        with pytest.raises(IndexFailure) as failure:
            store.replace([row("after", [1.0, 0.0])])
        assert failure.value.reason == "alias_not_switched"

    collection = vector_db.collections.use(storage.ALIAS)
    assert [o.properties["code"] for o in collection.iterator()] == [
        "after" if committed else "before"
    ]


def test_uncertain_publication_preserves_both_collections_until_a_confirmed_rebuild(
    vector_db: WeaviateClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store = storage.WeaviateIndex.from_environment()
    store.replace([row("before", [0.0, 1.0])])
    before = vector_db.alias.get(alias_name=storage.ALIAS)
    assert before is not None
    with monkeypatch.context() as fault:
        fault.setattr(
            storage, "_target", Mock(side_effect=[before.collection, TimeoutError()])
        )
        with pytest.raises(IndexFailure) as failure:
            store.replace([row("after", [1.0, 0.0])])
    assert failure.value.replacement == "unknown"
    assert len(vector_db.collections.list_all()) == 2
    assert store.replace([row("retry", [1.0, 1.0])]) is None
    assert len(vector_db.collections.list_all()) == 1


def test_cleanup_failure_is_a_warning_after_verified_publication(
    vector_db: WeaviateClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = storage.WeaviateIndex.from_environment()
    store.replace([row("before", [0.0, 1.0])])

    with monkeypatch.context() as fault:
        fault.setattr(
            type(vector_db.collections), "delete", Mock(side_effect=TimeoutError())
        )
        assert store.replace([row("current", [1.0, 0.0])]) == "cleanup_failed"

    assert [
        v.properties["code"]
        for v in vector_db.collections.use(storage.ALIAS).iterator()
    ] == ["current"]
    assert store.replace([row("retry", [1.0, 1.0])]) is None
    assert len(vector_db.collections.list_all()) == 1
