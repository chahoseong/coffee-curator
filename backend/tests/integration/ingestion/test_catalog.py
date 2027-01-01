"""Verify compatibility with fresh and archived source manifests."""

import hashlib
import json
from dataclasses import replace
from pathlib import Path

import pytest

from coffee_curator.catalog.repository import load_catalog
from coffee_curator.ingestion import transform
from coffee_curator.ingestion.adapters import postgres
from coffee_curator.ingestion.models import CoffeeProduct
from tests.fixtures.snapshots import SnapshotFactory


def test_attach_current_snapshot_and_verify_legacy_digest(
    snapshot_factory: SnapshotFactory, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    version = snapshot_factory(
        [
            {
                "availability": {
                    "listed": True,
                    "available": True,
                    "variants": [
                        {
                            "option": "200g",
                            "price": 15000,
                            "available": True,
                            "selling": True,
                        }
                    ],
                }
            }
        ]
    )
    saved: list[CoffeeProduct] = []
    monkeypatch.setattr(postgres, "replace", saved.extend)
    monkeypatch.setattr(postgres, "read_products", lambda: saved)
    assert transform.run(version, tmp_path).replaced
    catalog = load_catalog(tmp_path)
    assert catalog["41:no0"].offers[0].price == 15000

    folder = tmp_path / version
    manifest = folder / "manifest.json"
    data = json.loads(manifest.read_bytes())
    resource = data["categories"][0]["resource"]
    path = folder / resource["path"]
    raw = path.read_bytes()
    resource["sha256"] = hashlib.sha256(raw).hexdigest()
    manifest.write_text(json.dumps(data), encoding="utf8")
    assert load_catalog(tmp_path) == catalog
    path.write_bytes(raw.replace(b"15000", b"16000"))
    with pytest.raises(ValueError, match="snapshot_changed"):
        load_catalog(tmp_path)


@pytest.mark.parametrize(
    ("change", "reason"),
    [
        ("mixed", "empty_or_mixed_catalog"),
        ("negative-index", "invalid_product_source"),
        ("past-end", "invalid_product_source"),
        ("wrong-code", "snapshot_product_mismatch"),
        ("different-name", "snapshot_product_mismatch"),
        ("duplicate", "duplicate_product"),
    ],
)
def test_catalog_refuses_to_attach_options_to_unverified_database_rows(
    snapshot_factory: SnapshotFactory,
    monkeypatch: pytest.MonkeyPatch,
    change: str,
    reason: str,
) -> None:
    version = snapshot_factory(
        [{"availability": {"listed": True, "available": True, "variants": []}}]
    )
    saved: list[CoffeeProduct] = []
    monkeypatch.setattr(postgres, "replace", saved.extend)
    assert transform.run(version, snapshot_factory.root).replaced
    (product,) = saved
    source = product.source
    if change == "mixed":
        saved.append(replace(product, source=replace(source, snapshot_id="another")))
    elif change == "duplicate":
        saved.append(product)
    elif change == "different-name":
        saved[0] = replace(product, name="changed")
    elif change == "wrong-code":
        saved[0] = replace(product, source=replace(source, code="another"))
    else:
        saved[0] = replace(
            product,
            source=replace(source, index=-1 if change == "negative-index" else 1),
        )
    monkeypatch.setattr(postgres, "read_products", lambda: saved)
    with pytest.raises(ValueError, match=reason):
        load_catalog(snapshot_factory.root)
