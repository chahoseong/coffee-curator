"""Run Transform synchronously against a complete, read-only local snapshot."""

import logging
from dataclasses import dataclass, field
from pathlib import Path
from uuid import uuid4

from . import diagnostics, linking, normalization, postgres, snapshots
from .models import CoffeeProduct
from .normalization import ProductError

logger = logging.getLogger(__name__)
ERROR_FILE = Path("data/unspecialty/transform-errors.jsonl")
type Json = dict[str, object]


@dataclass
class TransformResult:
    snapshot_id: str
    run_id: str = field(default_factory=lambda: uuid4().hex)
    total: int = 0
    excluded: int = 0
    transformed: int = 0
    failures: list[Json] = field(default_factory=list)
    replaced: bool = False

    def record_exclusion(self, path: str, index: int, reason: str) -> None:
        self.excluded += 1
        logger.debug(
            "product_excluded",
            extra={
                "run_id": self.run_id,
                "context": {
                    "snapshot_id": self.snapshot_id,
                    "path": path,
                    "index": index,
                    "reason": reason,
                },
            },
        )


def _transform_all(
    directory: Path, inspected: snapshots.Inspection, result: TransformResult
) -> list[CoffeeProduct]:
    catalog = snapshots.read_catalog(directory, inspected)
    links = linking.index_catalog(catalog, result.failures)
    products: list[CoffeeProduct] = []
    roasteries: dict[str, str] = {}
    for outcome, resource, page in snapshots.read_categories(directory, inspected):
        for index, item in enumerate(linking.detail_products(page)):
            result.total += 1
            stage = "link"
            entry: linking.CatalogEntry | None = None
            try:
                entry = links.match(item, outcome)
                if entry is None:
                    continue
                source = entry.source
                stage = "select"
                roastery = normalization.select_roastery(source)
                if roastery is None or not normalization.is_bean(entry.category):
                    result.record_exclusion(
                        resource.path,
                        index,
                        "non_coffee_event" if roastery is None else "non_bean_category",
                    )
                    continue
                stage = "normalize"
                normalization.check_roastery(roastery, roasteries, source)
                origin = entry.origin(
                    result.snapshot_id, resource.path, index, resource.url
                )
                products.append(normalization.coffee_product(origin, roastery, item))
                roasteries[roastery.company] = roastery.name
            except Exception as error:  # noqa: BLE001 - isolate the item and sanitize unexpected errors
                location = (
                    entry.field_location(error)
                    if entry and isinstance(error, ProductError)
                    else None
                )
                result.failures.append(
                    diagnostics.item_failure(
                        resource.path, index, item, stage, error, location
                    )
                )
    result.failures.extend(links.missing_details())
    result.transformed = len(products)
    return products


def run(
    snapshot_id: str, snapshot_root: Path = snapshots.DEFAULT_ROOT
) -> TransformResult:
    result = TransformResult(snapshot_id)
    inspected = snapshots.inspect(snapshot_root, snapshot_id)
    if inspected.status != "complete":
        result.failures.append(
            {
                "stage": "inspect",
                "kind": "input",
                "reason": inspected.problem or inspected.status,
            }
        )
        return result
    context = {"snapshot_id": snapshot_id}
    logger.info(
        "transform_started", extra={"run_id": result.run_id, "context": context}
    )
    try:
        products = _transform_all(snapshot_root / snapshot_id, inspected, result)
        if result.failures:
            return result
        if not products:
            result.failures.append(
                {"stage": "select", "kind": "data", "reason": "no_coffee_products"}
            )
            return result
        logger.info(
            "products_ready",
            extra={
                "run_id": result.run_id,
                "context": {**context, "products": len(products)},
            },
        )
        postgres.replace(products)
        result.replaced = True
    except (ProductError, snapshots.ReadError) as error:
        result.failures.append(diagnostics.read_failure(error))
    except postgres.StorageError as error:
        result.failures.append(diagnostics.storage_failure(error))
    except OSError as error:
        result.failures.append(
            {
                "stage": "read",
                "kind": "external_dependency",
                "reason": type(error).__name__,
            }
        )
    except Exception as error:  # noqa: BLE001 - sanitize unexpected errors at the stage boundary
        result.failures.append(
            {"stage": "transform", "kind": "internal", "reason": type(error).__name__}
        )
    return result
