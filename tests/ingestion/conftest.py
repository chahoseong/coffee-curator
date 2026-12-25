"""Build small real snapshots through Collect with only HTTP replaced."""

import json
from collections.abc import Callable
from pathlib import Path
from unittest.mock import Mock

import pytest

from coffee_curator.ingestion import collect, transform, unspecialty


@pytest.fixture
def snapshot_factory(
    tmp_path: Path, source_request: Mock, monkeypatch: pytest.MonkeyPatch
) -> Callable[..., str]:
    monkeypatch.setattr(transform, "ERROR_FILE", tmp_path / "errors.jsonl")

    def create(
        products: list[dict[str, object]],
        event: str = "월픽",
        summaries: list[dict[str, object]] | None = None,
    ) -> str:
        title = f"[{event} (1/1~1/31)] Test Roaster"
        records = [
            {
                "productNo": 41,
                "code": f"no{i}",
                "name": f"Bean {i}",
                "category": "single-origin",
                "sourceTitle": title,
                **product,
            }
            for i, product in enumerate(products)
        ]
        categories: list[dict[str, object]] = []
        documents: dict[str, bytes] = {}
        for slug in dict.fromkeys(str(product["category"]) for product in records):
            url = unspecialty.category_url(slug)
            assert url is not None
            matching = [r for r in records if r["category"] == slug]
            categories.append({"slug": slug, "count": len(matching), "file": url})
            documents[url] = json.dumps(
                {"category": slug, "products": matching}
            ).encode()
        if summaries is None:
            summaries = [
                {"code": r["code"], "category": r["category"], "name": r["name"]}
                for r in records
            ]
        source = {
            "title": title,
            "productNo": 41,
            "company": "TEST",
            "categories": categories,
            "pageUrl": "https://unspecialty.com/product/detail.html?product_no=41",
            "products": summaries,
        }
        documents[unspecialty.CATALOG_URL] = json.dumps({"sources": [source]}).encode()
        source_request.side_effect = documents.__getitem__
        result = collect.run(tmp_path)
        assert result.failure is None
        source_request.side_effect = AssertionError("Transform must work offline")
        return result.snapshot.id

    return create
