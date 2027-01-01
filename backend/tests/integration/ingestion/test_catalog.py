"""Verify compatibility with fresh and archived source manifests."""

import hashlib
import json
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
