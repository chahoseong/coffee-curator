"""Match Unspecialty summaries and details within one snapshot."""

from dataclasses import dataclass, field

from . import diagnostics
from .models import Source
from .normalization import ProductError, page_url, required_text
from .snapshots import Outcome

type Json = dict[str, object]
type Key = tuple[int, str]


@dataclass(frozen=True)
class CatalogEntry:
    key: Key
    source_index: int
    item_index: int
    source: Json
    item: Json
    category: str

    @property
    def location(self) -> str:
        return f"/sources/{self.source_index}/products/{self.item_index}"

    def origin(self, snapshot_id: str, path: str, index: int, url: str) -> Source:
        number, code = self.key
        return Source(
            snapshot_id, path, index, url, number, code, page_url(self.source, number)
        )

    def field_location(self, error: ProductError) -> str | None:
        if error.owner == "summary":
            return f"{self.location}/{error.field}"
        if error.owner == "listing":
            return f"/sources/{self.source_index}/{error.field}"
        return None


def detail_products(page: Json) -> list[Json]:
    return _objects(page["products"], "products")


def _objects(value: object, field_name: str) -> list[Json]:
    if not isinstance(value, list) or any(
        not isinstance(entry, dict) for entry in value
    ):
        raise ProductError(field_name, "expected_array_of_objects")
    return value


def _key(source: Json, product: Json) -> Key:
    number = source.get("productNo")
    if type(number) is not int or not 0 < number < 2**63:
        raise ProductError("productNo", "expected_positive_product_number", number)
    return number, required_text(product.get("code"), "code")


@dataclass
class CatalogLinks:
    """Track rejected and seen keys separately to avoid cascading missing-item reports."""

    entries: dict[Key, CatalogEntry] = field(default_factory=dict)
    rejected: set[Key] = field(default_factory=set)
    seen: set[Key] = field(default_factory=set)

    def match(self, item: Json, outcome: Outcome) -> CatalogEntry | None:
        key = _key(item, item)
        if key in self.seen:
            raise ProductError("code", "duplicate_detail_key", key[1])
        self.seen.add(key)
        if key in self.rejected:
            return None
        if key not in self.entries:
            raise ProductError("code", "missing_catalog_product", key[1])
        entry = self.entries[key]
        category = entry.category
        if category != item.get("category") or category != outcome.slug:
            raise ProductError(
                "category", "catalog_category_mismatch", item.get("category")
            )
        if not any(
            ref.source_index == entry.source_index for ref in outcome.references
        ):
            raise ProductError("productNo", "category_not_referenced_by_source", key[0])
        return entry

    def missing_details(self) -> list[Json]:
        problems = []
        for key in sorted(self.entries.keys() - self.seen):
            entry = self.entries[key]
            problems.append(
                diagnostics.missing_detail(entry.location, entry.item.get("name"), key)
            )
        return problems


def index_catalog(catalog: Json, failures: list[Json]) -> CatalogLinks:
    links = CatalogLinks()
    for i, source in enumerate(_objects(catalog.get("sources"), "sources")):
        items = source.get("products")
        if not isinstance(items, list):
            raise ProductError(f"sources[{i}].products", "expected_array", items)
        for j, item in enumerate(items):
            key = None
            try:
                if not isinstance(item, dict):
                    raise ProductError("products", "expected_object", item)
                key = _key(source, item)
                if key in links.entries or key in links.rejected:
                    raise ProductError("code", "duplicate_catalog_key", key[1])
                links.entries[key] = CatalogEntry(
                    key,
                    i,
                    j,
                    source,
                    item,
                    required_text(item.get("category"), "category"),
                )
            except ProductError as error:
                if key is not None:
                    links.rejected.add(key)
                    links.entries.pop(key, None)
                failures.append(diagnostics.catalog_failure(i, j, source, item, error))
    return links
