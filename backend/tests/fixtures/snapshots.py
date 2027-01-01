"""Arrange local source snapshots for Transform using real Collect and fake HTTP."""

import json
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import pytest

from coffee_curator.ingestion import collect
from coffee_curator.ingestion.adapters import snapshots

from .http_source import CATALOG, UnspecialtyHTTP

type Product = dict[str, object]


def listing_title(seller: str, *, event: str = "월픽") -> str:
    return f"[{event}] {seller}"


@dataclass
class SnapshotFactory:
    root: Path
    http: UnspecialtyHTTP

    def __call__(
        self,
        products: list[Product],
        *,
        event: str = "월픽",
        summaries: Sequence[Product | None] | None = None,
        page_url: str | None = None,
        company: str = "TEST",
    ) -> str:
        title = listing_title("Test Roaster", event=event)
        records = [
            {
                "productNo": 41,
                "code": f"no{i}",
                "name": f"Bean {i}",
                "category": "single-origin",
                "sourceTitle": title,
                **item,
            }
            for i, item in enumerate(products)
        ]
        categories: list[Product] = []
        for slug in dict.fromkeys(str(r["category"]) for r in records):
            url = f"https://api.unspecialty.com/ai/products/{slug}.json"
            matching = [r for r in records if r["category"] == slug]
            categories.append({"slug": slug, "count": len(matching), "file": url})
            self.http.replies[url] = json.dumps(
                {"category": slug, "products": matching}
            ).encode()
        if summaries is None:
            summaries = [
                {k: r[k] for k in ("code", "category", "name")} for r in records
            ]
        source = {
            "title": title,
            "productNo": 41,
            "company": company,
            "categories": categories,
            "pageUrl": page_url
            if page_url is not None
            else "https://unspecialty.com/product/detail.html?product_no=41",
            "products": summaries,
        }
        self.http.replies[CATALOG] = json.dumps({"sources": [source]}).encode()
        return self.publish()

    def publish(self) -> str:
        """Collect the arranged documents, then refuse further HTTP requests."""
        result = collect.run(self.root)
        assert result.failure is None, result.failure
        self.http.replies.clear()
        verified = snapshots.inspect(self.root, result.snapshot.id)
        assert verified.status == "complete", verified
        return result.snapshot.id


@pytest.fixture
def snapshot_factory(tmp_path: Path, http: UnspecialtyHTTP) -> SnapshotFactory:
    return SnapshotFactory(tmp_path, http)
